"""Step 4: evaluate weights/<experiment>/best.pt (results in train/<experiment>/eval/).

  * picks the F1-optimal confidence threshold on the VAL split (used by 05_predict)
  * reports mAP50 / mAP50-95 / precision / recall on the held-out TEST split
  * per-camera mAP on TEST, plus detection P/R/F1 and taxi-count error at the chosen threshold
"""
from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import yaml

from common import get_args, load_config, setup_logging, write_json
from infer import match, predict_batches, read_yolo_label


def box_metrics(m) -> dict:
    b = m.box
    return {"precision": float(b.mp), "recall": float(b.mr), "mAP50": float(b.map50), "mAP50-95": float(b.map)}


def f1_optimal_conf(m, fallback):
    try:
        f1 = np.asarray(m.box.f1_curve).mean(0)
        px = np.asarray(m.box.px)
        i = int(f1.argmax())
        return float(px[i]), float(f1[i])
    except Exception:
        return fallback, None


def main():
    args = get_args(__doc__, lambda p: p.add_argument("--weights", help="default: weights/<experiment>/best.pt"))
    cfg = load_config(args.config)
    log = setup_logging(cfg, "04_evaluate")
    from ultralytics import YOLO

    P = cfg["paths"]
    weights = args.weights or str(P["weights"] / "best.pt")
    data_yaml = P["dataset"] / "data.yaml"
    out = P["eval"]
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    if not __import__("pathlib").Path(weights).exists():
        raise FileNotFoundError(f"{weights} missing - run 03_train.py first")
    model = YOLO(weights)
    imgsz, iou = cfg["train"]["imgsz"], cfg["evaluate"]["iou"]
    common_kw = dict(imgsz=imgsz, iou=iou, batch=cfg["predict"]["batch"], plots=True, verbose=False,
                     project=str(out), exist_ok=True)

    val_m = model.val(data=str(data_yaml), split="val", name="val", **common_kw)
    conf, f1 = f1_optimal_conf(val_m, cfg["evaluate"]["conf_fallback"])
    log.info("val: %s | F1-optimal conf=%.3f (F1=%s)", box_metrics(val_m), conf, f1)
    write_json(out / "best_conf.json", {"conf": conf, "val_f1": f1, "weights": weights})

    test_m = model.val(data=str(data_yaml), split="test", name="test", **common_kw)
    results = {"experiment": cfg["experiment"], "imgsz": imgsz, "weights": weights, "conf": conf, "val": box_metrics(val_m), "test": box_metrics(test_m)}
    log.info("test: %s", results["test"])

    # per-camera mAP on test
    rows = []
    man = pd.read_csv(P["reports"] / "manifest.csv", dtype={"camera": str}, encoding="utf-8-sig")
    test_dir = P["dataset"] / "images" / "test"
    files = {p.stem: p for p in test_dir.glob("*")}
    for cam, g in man[man.split == "test"].groupby("camera"):
        lst = out / f"test_cam_{cam}.txt"  # image list built here so paths are valid on this machine
        lst.write_text("\n".join(str(files[n]) for n in g.dataset_name if n in files) + "\n", encoding="utf-8")
        y = {"train": str(P["dataset"] / "images" / "train"), "val": str(lst), "names": {0: cfg["data"]["class_names"][0]}}
        ypath = out / f"data_cam_{cam}.yaml"
        ypath.write_text(yaml.safe_dump(y, allow_unicode=True), encoding="utf-8")
        m = model.val(data=str(ypath), split="val", name=f"cam_{cam}", **dict(common_kw, plots=False))
        rows.append({"camera": cam, **box_metrics(m)})

    # detection + counting metrics at the chosen threshold (what 05_predict will output)
    test_imgs = sorted((P["dataset"] / "images" / "test").glob("*"))
    man = man.set_index("dataset_name")
    agg = {}
    for path, size, xyxy, sc, status in predict_batches(model, test_imgs, conf, iou, imgsz, cfg["predict"]["batch"]):
        if status != "ok":
            continue
        gt = read_yolo_label(P["dataset"] / "labels" / "test" / f"{path.stem}.txt", *size)
        tp, fp, fn = match(xyxy, sc, gt)
        cam = str(man.loc[path.stem, "camera"]) if path.stem in man.index else path.stem.split("_")[0]
        a = agg.setdefault(cam, {"tp": 0, "fp": 0, "fn": 0, "abs_count_err": 0, "images": 0, "gt_taxis": 0})
        a["tp"] += tp; a["fp"] += fp; a["fn"] += fn; a["images"] += 1; a["gt_taxis"] += len(gt)
        a["abs_count_err"] += abs(len(xyxy) - len(gt))
    det = pd.DataFrame([{"camera": c, **v} for c, v in agg.items()])
    if len(det):
        tot = det[["tp", "fp", "fn", "abs_count_err", "images", "gt_taxis"]].sum().to_dict()
        det["P@conf"] = det.tp / (det.tp + det.fp).clip(lower=1)
        det["R@conf"] = det.tp / (det.tp + det.fn).clip(lower=1)
        det["F1@conf"] = 2 * det["P@conf"] * det["R@conf"] / (det["P@conf"] + det["R@conf"]).clip(lower=1e-9)
        det["count_MAE"] = det.abs_count_err / det.images
        p = tot["tp"] / max(tot["tp"] + tot["fp"], 1); r = tot["tp"] / max(tot["tp"] + tot["fn"], 1)
        results["test_at_conf"] = {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-9),
                                   "count_MAE_per_image": tot["abs_count_err"] / max(tot["images"], 1),
                                   "images": int(tot["images"]), "gt_taxis": int(tot["gt_taxis"])}
    per_cam = pd.DataFrame(rows)
    if len(per_cam) and len(det):
        per_cam = per_cam.merge(det, on="camera", how="outer")
    per_cam.to_csv(out / "per_camera_test.csv", index=False)
    write_json(out / "metrics.json", results)
    log.info("results: %s", results)
    log.info("per camera:\n%s", per_cam.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
