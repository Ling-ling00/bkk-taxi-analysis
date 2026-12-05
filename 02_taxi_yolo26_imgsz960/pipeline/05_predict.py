"""Step 5: detect taxis on every camera that was NOT used for training (the remaining 94).

Outputs in outputs/predictions/<experiment>/:
  csv/labels_<cam>_taxi_pred.csv   Make Sense columns + confidence, one file per camera
  yolo/<cam>/*.txt + labels.txt    YOLO labels (original image names) -> import into Make Sense to review
  preview/<cam>/*.jpg              annotated sample frames
  summary_per_camera.csv           images, frames with taxi, taxi count, blank/unreadable frames
  all_predictions.csv              every detection of every camera

Re-runnable: cameras already finished (done/<cam>.json with the same image count and weights)
are skipped; use --force to redo them.
"""
from __future__ import annotations

import csv
import hashlib
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from common import LABEL_CSV_RE, get_args, list_camera_dirs, list_images, load_config, nfc, read_json, \
    setup_logging, write_json
from infer import blank_reason, load_rgb, predict_batches

COLS = ["label_name", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "image_name", "image_width",
        "image_height", "confidence"]


def file_sig(path: Path) -> str:
    st = path.stat()
    return hashlib.md5(f"{path.resolve()}|{st.st_size}|{int(st.st_mtime)}".encode()).hexdigest()[:12]


def labeled_cameras(cfg) -> set[str]:
    cams = read_json(cfg["paths"]["reports"] / "labeled_cameras.json")
    if cams:
        return set(map(str, cams))
    return {m.group("cam") for f in cfg["paths"]["labels_dir"].glob("*.csv") if (m := LABEL_CSV_RE.search(f.name))}


def draw_preview(path, boxes, scores, dst):
    im = load_rgb(path)
    d = ImageDraw.Draw(im)
    for (x1, y1, x2, y2), s in zip(boxes, scores):
        d.rectangle([x1, y1, x2, y2], outline=(255, 0, 255), width=2)
        d.text((x1 + 2, max(0, y1 - 11)), f"taxi {s:.2f}", fill=(255, 0, 255))
    im = im.resize((im.width * 2, im.height * 2), Image.BILINEAR)
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=90)


def main():
    args = get_args(__doc__, lambda p: (
        p.add_argument("--weights", help="default: weights/<experiment>/best.pt"),
        p.add_argument("--cameras", nargs="*", help="only these camera ids"),
        p.add_argument("--conf", type=float, help="override confidence threshold"),
        p.add_argument("--include-labeled", action="store_true", help="also predict the training cameras"),
        p.add_argument("--force", action="store_true"),
    ))
    cfg = load_config(args.config)
    log = setup_logging(cfg, "05_predict")
    from ultralytics import YOLO

    P, pc = cfg["paths"], cfg["predict"]
    weights = Path(args.weights or P["weights"] / "best.pt")
    if not weights.exists():
        raise FileNotFoundError(f"{weights} missing - run 03_train.py first")
    conf = args.conf or pc.get("conf") or (read_json(P["eval"] / "best_conf.json") or {}).get("conf") \
        or cfg["evaluate"]["conf_fallback"]
    sig = file_sig(weights)
    log.info("weights=%s conf=%.3f", weights, conf)

    skip = set() if args.include_labeled else labeled_cameras(cfg)
    cams = [d for d in list_camera_dirs(P["images_dir"]) if d.name not in skip]
    if args.cameras:
        cams = [d for d in cams if d.name in set(args.cameras)]
    log.info("%d cameras to predict (excluded labeled: %s)", len(cams), sorted(skip, key=int))
    if not cams:
        log.warning("no cameras found in %s - run 01_extract_images.py", P["images_dir"])

    out = P["predictions"]
    for sub in ("csv", "yolo", "preview", "done"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    model = YOLO(str(weights))
    d = cfg["data"]
    skip_fn = lambda im: blank_reason(im, d["blank_std_threshold"], d["blank_unique_threshold"])
    cls = d["class_names"][0]

    for k, cam_dir in enumerate(cams, 1):
        cam = cam_dir.name
        imgs = list_images(cam_dir)
        done = read_json(out / "done" / f"{cam}.json")
        if done and not args.force and done.get("images") == len(imgs) and done.get("weights_sig") == sig \
                and abs(done.get("conf", -1) - conf) < 1e-9:
            log.info("[%d/%d] cam %s: already done, skip", k, len(cams), cam)
            continue
        yolo_dir = out / "yolo" / cam
        if yolo_dir.exists():
            shutil.rmtree(yolo_dir)
        yolo_dir.mkdir(parents=True)
        (yolo_dir / "labels.txt").write_text(f"{cls}\n", encoding="utf-8")
        prev_dir = out / "preview" / cam
        if prev_dir.exists():
            shutil.rmtree(prev_dir)
        n_prev, step = pc["samples_per_camera"], max(1, len(imgs) // max(pc["samples_per_camera"], 1))
        stats = {"camera": cam, "images": len(imgs), "ok": 0, "blank_frame": 0, "unreadable": 0,
                 "images_with_taxi": 0, "taxis": 0, "max_per_image": 0, "conf_sum": 0.0}
        tmp_csv = out / "csv" / f"labels_{cam}_taxi_pred.csv.part"
        with open(tmp_csv, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            for i, (p, size, xyxy, sc, status) in enumerate(
                    predict_batches(model, imgs, conf, pc["iou"], pc["imgsz"], pc["batch"], skip_fn)):
                stats[status] = stats.get(status, 0) + 1
                name = nfc(p.name)
                lines = []
                if status == "ok" and len(xyxy):
                    W, H = size
                    for (x1, y1, x2, y2), s in zip(xyxy, sc):
                        w.writerow([cls, round(x1, 1), round(y1, 1), round(x2 - x1, 1), round(y2 - y1, 1), name,
                                    W, H, round(float(s), 4)])
                        lines.append(f"0 {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} {(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
                    stats["images_with_taxi"] += 1
                    stats["taxis"] += len(xyxy)
                    stats["max_per_image"] = max(stats["max_per_image"], len(xyxy))
                    stats["conf_sum"] += float(sc.sum())
                if status != "unreadable":
                    (yolo_dir / f"{p.stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                if status == "ok" and i % step == 0 and n_prev > 0:
                    draw_preview(p, xyxy, sc, prev_dir / f"{p.stem}.jpg")
                    n_prev -= 1
        tmp_csv.replace(tmp_csv.with_suffix(""))
        stats["mean_conf"] = round(stats.pop("conf_sum") / stats["taxis"], 4) if stats["taxis"] else None
        stats["taxis_per_frame"] = round(stats["taxis"] / max(stats["ok"], 1), 3)
        write_json(out / "done" / f"{cam}.json", {**stats, "weights_sig": sig, "conf": conf})
        log.info("[%d/%d] cam %s: %d imgs, %d with taxi, %d taxis, blank=%d unreadable=%d", k, len(cams), cam,
                 stats["images"], stats["images_with_taxi"], stats["taxis"], stats["blank_frame"], stats["unreadable"])

    # summaries over every finished camera (so partial reruns still give a full table)
    rows = [read_json(p) for p in sorted((out / "done").glob("*.json"))]
    rows = [r for r in rows if r and (args.include_labeled or r["camera"] not in skip)]
    if rows:
        summ = pd.DataFrame(rows).drop(columns=["weights_sig"], errors="ignore")
        summ = summ.sort_values("camera", key=lambda s: s.astype(int))
        summ.to_csv(out / "summary_per_camera.csv", index=False)
        parts = []
        for r in rows:
            f = out / "csv" / f"labels_{r['camera']}_taxi_pred.csv"
            if f.exists():
                parts.append(pd.read_csv(f, encoding="utf-8-sig").assign(camera=r["camera"]))
        if parts:
            pd.concat(parts, ignore_index=True).to_csv(out / "all_predictions.csv", index=False, encoding="utf-8-sig")
        log.info("summary: %d cameras, %d images, %d taxis -> %s", len(summ), int(summ.images.sum()),
                 int(summ.taxis.sum()), out / "summary_per_camera.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
