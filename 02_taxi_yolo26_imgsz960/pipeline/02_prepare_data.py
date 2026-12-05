"""Step 2: data preparation & cleaning -> YOLO dataset + EDA report.

  1. Load and validate every Make Sense CSV (schema, numbers, label names, filenames).
  2. QC every image of the labeled cameras: unreadable/corrupt, wrong size, blank/no-signal
     frames, exact duplicate frames (md5).
  3. Clean boxes: rescale if the CSV size differs, clip to the image, drop tiny/out-of-bounds
     boxes, duplicate rows and overlapping duplicate boxes (IoU > dup_iou).
  4. Add background (negative) frames from the labeled cameras.
  5. Split train/val/test by (camera, date) so near-identical frames from the same day
     never leak between splits; subsample negatives in train only.
  6. Write the YOLO dataset (ASCII file names), data.yaml, manifests, cleaning log, EDA plots.

Every removed row/image is written to reports/cleaning_log.csv with its reason.
Deterministic for a given config (seeded), and the dataset folder is rebuilt on every run.
"""
from __future__ import annotations

import hashlib
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageOps

from common import (LABEL_CSV_RE, get_args, list_images, load_config, nfc, parse_fname, setup_logging,
                    write_json)

CSV_COLS = ["label_name", "bbox_x", "bbox_y", "bbox_width", "bbox_height", "image_name", "image_width",
            "image_height"]
NUM_COLS = CSV_COLS[1:5] + CSV_COLS[6:]


# ----------------------------------------------------------------------------- labels
def load_label_csvs(cfg, log, drops):
    files = sorted(cfg["paths"]["labels_dir"].glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV in {cfg['paths']['labels_dir']}")
    classes = [c.lower() for c in cfg["data"]["class_names"]]
    frames = []
    for f in files:
        m = LABEL_CSV_RE.search(f.name)
        csv_cam = m.group("cam") if m else None
        df = pd.read_csv(f, dtype=str, encoding="utf-8-sig", keep_default_na=False)
        if list(df.columns) != CSV_COLS:
            if len(df.columns) == len(CSV_COLS):  # header missing or renamed: assume Make Sense order
                df = pd.read_csv(f, dtype=str, header=None, names=CSV_COLS, encoding="utf-8-sig",
                                 keep_default_na=False)
                df = df[df["bbox_x"].str.strip().str.lstrip("-").str.replace(".", "", regex=False).str.isdigit()]
                log.warning("%s: unexpected header, parsed by column position", f.name)
            else:
                raise ValueError(f"{f.name}: expected columns {CSV_COLS}, got {list(df.columns)}")
        df["source_csv"] = f.name
        df["csv_camera"] = csv_cam
        frames.append(df)
        log.info("loaded %-45s rows=%d", f.name, len(df))
    df = pd.concat(frames, ignore_index=True)
    df["row_id"] = np.arange(len(df))
    n0 = len(df)

    def drop(mask, reason):
        nonlocal df
        if mask.any():
            for r in df[mask].itertuples():
                drops.append({"level": "box", "reason": reason, "image": r.image_name, "source": r.source_csv,
                              "detail": f"{r.bbox_x},{r.bbox_y},{r.bbox_width},{r.bbox_height}"})
        df = df[~mask].copy()

    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c].str.strip(), errors="coerce")
    drop(df[NUM_COLS].isna().any(axis=1), "invalid_number")
    df["label_name"] = df["label_name"].str.strip().str.lower()
    drop(~df["label_name"].isin(classes), "unknown_label")
    df["image_name"] = df["image_name"].map(lambda s: nfc(s.strip()))
    meta = df["image_name"].map(parse_fname)
    drop(meta.isna(), "bad_filename")
    meta = df["image_name"].map(parse_fname)
    df["camera"] = meta.map(lambda d: d["cam"])
    mism = df["csv_camera"].notna() & (df["csv_camera"] != df["camera"])
    if mism.any():
        log.warning("%d rows have image camera != csv camera (image name wins)", int(mism.sum()))
    drop((df["bbox_width"] <= 0) | (df["bbox_height"] <= 0), "non_positive_size")
    log.info("label rows: %d raw -> %d valid", n0, len(df))
    return df


# ----------------------------------------------------------------------------- image QC
def qc_image(path: Path, cfg) -> dict:
    d = {"md5": None, "width": None, "height": None, "gray_std": None, "gray_unique": None, "status": "ok"}
    try:
        raw = path.read_bytes()
        d["md5"] = hashlib.md5(raw).hexdigest()
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            im.load()
            d["width"], d["height"] = im.size
            g = np.asarray(im.convert("L"), dtype=np.uint8)
    except Exception as e:
        d["status"] = f"corrupt:{type(e).__name__}"
        return d
    d["gray_std"] = float(g.std())
    d["gray_unique"] = int(np.unique(g).size)
    if d["gray_std"] < cfg["data"]["blank_std_threshold"] or d["gray_unique"] < cfg["data"]["blank_unique_threshold"]:
        d["status"] = "blank_frame"
    return d


def run_image_qc(cameras, cfg, log):
    cache_path = cfg["paths"]["reports"] / "image_qc_cache.csv"
    cache = {}
    if cache_path.exists():
        c = pd.read_csv(cache_path, dtype={"camera": str})
        cache = {(r.path, int(r.size), int(r.mtime)): r._asdict() for r in c.itertuples(index=False)}
    rows, hits = [], 0
    for cam in cameras:
        cam_dir = cfg["paths"]["images_dir"] / cam
        if not cam_dir.exists():
            raise FileNotFoundError(f"camera {cam} has labels but {cam_dir} does not exist - run 01_extract_images.py")
        for p in list_images(cam_dir):
            st = p.stat()
            key = (str(p), st.st_size, int(st.st_mtime))
            if key in cache:
                r = dict(cache[key]); hits += 1
            else:
                r = {"path": str(p), "size": st.st_size, "mtime": int(st.st_mtime), **qc_image(p, cfg)}
            r["camera"], r["image_name"] = cam, nfc(p.name)
            rows.append(r)
    qc = pd.DataFrame(rows)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    qc.to_csv(cache_path, index=False)
    exp_w, exp_h = cfg["data"]["image_size"]
    bad_size = (qc["status"] == "ok") & ((qc["width"] != exp_w) | (qc["height"] != exp_h))
    if bad_size.any():
        log.warning("%d images are not %dx%d (kept, boxes are rescaled/normalized)", int(bad_size.sum()), exp_w, exp_h)
    meta = qc["image_name"].map(parse_fname)
    qc.loc[meta.isna() & (qc["status"] == "ok"), "status"] = "bad_filename"
    log.info("image QC: %d images (%d cached) %s", len(qc), hits, dict(Counter(qc["status"])))
    return qc


# ----------------------------------------------------------------------------- boxes
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def clean_boxes(df, qc_ok, cfg, log, drops):
    info = qc_ok.set_index(["camera", "image_name"])[["width", "height", "path"]]
    min_px, dup_iou = cfg["data"]["min_box_px"], cfg["data"]["dup_iou"]
    kept, counts = [], Counter()
    for (cam, img), g in df.groupby(["camera", "image_name"], sort=True):
        if (cam, img) not in info.index:
            for r in g.itertuples():
                drops.append({"level": "box", "reason": "image_missing_or_rejected", "image": img,
                              "source": r.source_csv, "detail": ""})
            counts["image_missing_or_rejected"] += len(g)
            continue
        W, H, path = info.loc[(cam, img)]
        boxes = []
        seen = set()
        for r in g.itertuples():
            sx = W / r.image_width if r.image_width > 0 else 1.0
            sy = H / r.image_height if r.image_height > 0 else 1.0
            if abs(sx - 1) > 1e-6 or abs(sy - 1) > 1e-6:
                counts["rescaled"] += 1
            x1, y1 = r.bbox_x * sx, r.bbox_y * sy
            x2, y2 = x1 + r.bbox_width * sx, y1 + r.bbox_height * sy
            cx1, cy1, cx2, cy2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
            reason = None
            if cx2 <= cx1 or cy2 <= cy1:
                reason = "out_of_bounds"
            elif (cx2 - cx1) < min_px or (cy2 - cy1) < min_px:
                reason = "too_small"
            else:
                key = tuple(round(v, 1) for v in (cx1, cy1, cx2, cy2))
                if key in seen:
                    reason = "duplicate_row"
                elif any(iou(key, b[:4]) > dup_iou for b in boxes):
                    reason = "duplicate_box"
                seen.add(key)
            if reason:
                counts[reason] += 1
                drops.append({"level": "box", "reason": reason, "image": img, "source": r.source_csv,
                              "detail": f"{r.bbox_x},{r.bbox_y},{r.bbox_width},{r.bbox_height}"})
                continue
            if (cx1, cy1, cx2, cy2) != (x1, y1, x2, y2):
                counts["clipped"] += 1
            boxes.append((cx1, cy1, cx2, cy2))
        for b in boxes:
            kept.append({"camera": cam, "image_name": img, "path": path, "width": W, "height": H,
                         "x1": b[0], "y1": b[1], "x2": b[2], "y2": b[3]})
    log.info("box cleaning: %s", dict(counts))
    return pd.DataFrame(kept), dict(counts)


# ----------------------------------------------------------------------------- split
def assign_splits(images: pd.DataFrame, cfg) -> pd.Series:
    fr = cfg["data"]["split"]
    t_train, t_val = fr["train"], fr["train"] + fr["val"]
    split = pd.Series(index=images.index, dtype=object)
    for cam, g in images.groupby("camera"):
        rng = random.Random(f"{cfg['data']['seed']}-{cam}")
        dates = sorted(g["date"].unique())
        rng.shuffle(dates)
        sizes = g.groupby("date").size()
        total, cum, assign = len(g), 0, {}
        for d in dates:
            mid = (cum + sizes[d] / 2) / total
            assign[d] = "train" if mid < t_train else ("val" if mid < t_val else "test")
            cum += sizes[d]
        if len(dates) >= 3:  # guarantee every split gets at least one day
            for s in ("val", "test"):
                if s not in assign.values():
                    donor = [d for d in dates if assign[d] == "train"][-1]
                    assign[donor] = s
        split[g.index] = g["date"].map(assign)
    return split


# ----------------------------------------------------------------------------- dataset
def write_dataset(images, boxes, cfg, log):
    ds = cfg["paths"]["dataset"]
    if ds.exists():
        shutil.rmtree(ds)
    by_img = defaultdict(list)
    for b in boxes.itertuples():
        by_img[(b.camera, b.image_name)].append(b)
    used = set()
    names = []
    for r in images.itertuples():
        stem = r.safe_name
        k = 1
        while stem in used:
            k += 1
            stem = f"{r.safe_name}_{k}"
        used.add(stem)
        names.append(stem)
        img_dst = ds / "images" / r.split / f"{stem}{Path(r.path).suffix.lower()}"
        lbl_dst = ds / "labels" / r.split / f"{stem}.txt"
        img_dst.parent.mkdir(parents=True, exist_ok=True)
        lbl_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(r.path, img_dst)
        lines = []
        for b in by_img.get((r.camera, r.image_name), []):
            cx, cy = (b.x1 + b.x2) / 2 / b.width, (b.y1 + b.y2) / 2 / b.height
            w, h = (b.x2 - b.x1) / b.width, (b.y2 - b.y1) / b.height
            lines.append(f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        lbl_dst.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
    images = images.assign(dataset_name=names)
    # no "path" key: ultralytics then resolves train/val/test relative to data.yaml itself,
    # so the dataset folder can be moved or used from another OS
    data_yaml = {"train": "images/train", "val": "images/val", "test": "images/test",
                 "names": {i: n for i, n in enumerate(cfg["data"]["class_names"])}}
    (ds / "data.yaml").write_text(yaml.safe_dump(data_yaml, allow_unicode=True, sort_keys=False), encoding="utf-8")
    log.info("dataset written to %s", ds)
    return images


# ----------------------------------------------------------------------------- EDA
def eda(images, boxes, drops, qc, box_counts, cfg, log):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rep = cfg["paths"]["reports"]
    plots = rep / "eda"
    plots.mkdir(parents=True, exist_ok=True)
    b = boxes.assign(w=boxes.x2 - boxes.x1, h=boxes.y2 - boxes.y1,
                     cx=(boxes.x1 + boxes.x2) / 2 / boxes.width, cy=(boxes.y1 + boxes.y2) / 2 / boxes.height)
    b["area"] = b.w * b.h
    n_box = images.set_index(["camera", "image_name"]).index.map(
        b.groupby(["camera", "image_name"]).size()).fillna(0).astype(int)
    images = images.assign(n_boxes=np.asarray(n_box))

    per_cam = images.groupby("camera").agg(images=("image_name", "size"),
                                           positive=("n_boxes", lambda s: int((s > 0).sum())),
                                           boxes=("n_boxes", "sum")).reset_index()
    per_cam["negative"] = per_cam["images"] - per_cam["positive"]
    split_tab = images.pivot_table(index="camera", columns="split", values="n_boxes",
                                   aggfunc=["size", "sum"], fill_value=0)
    split_tab.columns = [f"{'images' if a == 'size' else 'boxes'}_{s}" for a, s in split_tab.columns]

    fig, ax = plt.subplots(1, 3, figsize=(16, 4))
    x = np.arange(len(per_cam))
    ax[0].bar(x, per_cam.positive, label="with taxi"); ax[0].bar(x, per_cam.negative, bottom=per_cam.positive, label="background")
    ax[0].set_xticks(x, per_cam.camera); ax[0].set_title("images per camera (after cleaning)"); ax[0].legend()
    ax[1].bar(x, per_cam.boxes); ax[1].set_xticks(x, per_cam.camera); ax[1].set_title("taxi boxes per camera")
    pos = images[images.n_boxes > 0]
    ax[2].hist(pos.n_boxes, bins=range(1, int(pos.n_boxes.max() if len(pos) else 1) + 2), align="left", rwidth=.8)
    ax[2].set_title("boxes per positive image"); fig.tight_layout(); fig.savefig(plots / "counts.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    for cam, g in b.groupby("camera"):
        ax[0].scatter(g.w, g.h, s=4, alpha=.4, label=cam)
    ax[0].set_xlabel("width px"); ax[0].set_ylabel("height px"); ax[0].set_title("box size"); ax[0].legend(markerscale=3, fontsize=7)
    ax[1].hist(np.sqrt(b.area), bins=40); ax[1].axvline(16, color="r", ls="--", label="16px")
    ax[1].axvline(32, color="orange", ls="--", label="32px"); ax[1].set_title("sqrt(box area) px"); ax[1].legend()
    ax[2].hist2d(b.cx, b.cy, bins=30, range=[[0, 1], [0, 1]], cmap="magma"); ax[2].invert_yaxis(); ax[2].set_title("box centers (normalized)")
    fig.tight_layout(); fig.savefig(plots / "boxes.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    hr = images.groupby("hour").agg(images=("n_boxes", "size"), taxis=("n_boxes", "sum"))
    ax[0].bar(hr.index, hr.taxis / hr.images); ax[0].set_title("mean taxis per frame by hour"); ax[0].set_xlabel("hour")
    qc_counts = Counter(qc.status)
    ax[1].barh(list(qc_counts), list(qc_counts.values())); ax[1].set_title("image QC status (labeled cameras)")
    fig.tight_layout(); fig.savefig(plots / "time_qc.png", dpi=110); plt.close(fig)

    drop_counts = Counter(d["reason"] for d in drops)
    size_q = np.sqrt(b.area).quantile([.05, .25, .5, .75, .95]).round(1).to_dict() if len(b) else {}
    summary = {
        "images_total": int(len(images)), "positive_images": int((images.n_boxes > 0).sum()),
        "background_images": int((images.n_boxes == 0).sum()), "boxes_total": int(images.n_boxes.sum()),
        "split_images": images.split.value_counts().to_dict(),
        "split_boxes": images.groupby("split").n_boxes.sum().astype(int).to_dict(),
        "removed": dict(drop_counts), "box_fixes": box_counts,
        "box_sqrt_area_quantiles_px": size_q,
        "small_boxes_lt16px": int((np.sqrt(b.area) < 16).sum()),
        "image_qc": dict(qc_counts),
    }
    write_json(rep / "data_summary.json", summary)
    per_cam.to_csv(rep / "per_camera.csv", index=False)
    split_tab.to_csv(rep / "split_by_camera.csv")
    md = ["# Data preparation report", "", "## Summary", "```", yaml.safe_dump(summary, allow_unicode=True, sort_keys=False), "```",
          "## Per camera", "```", per_cam.to_string(index=False), "```",
          "", "## Split by camera", "```", split_tab.to_string(), "```", "",
          "![counts](eda/counts.png)", "![boxes](eda/boxes.png)", "![time](eda/time_qc.png)"]
    (rep / "data_report.md").write_text("\n".join(md), encoding="utf-8")
    log.info("summary: %s", summary)
    return images


def main():
    args = get_args(__doc__)
    cfg = load_config(args.config)
    log = setup_logging(cfg, "02_prepare")
    rep = cfg["paths"]["reports"]
    rep.mkdir(parents=True, exist_ok=True)
    drops: list[dict] = []

    labels = load_label_csvs(cfg, log, drops)
    cameras = sorted(labels["camera"].unique(), key=int)
    log.info("labeled cameras: %s", cameras)
    qc = run_image_qc(cameras, cfg, log)

    # images rejected by QC
    for r in qc[qc.status != "ok"].itertuples():
        drops.append({"level": "image", "reason": r.status, "image": r.image_name, "source": r.camera, "detail": r.path})
    ok = qc[qc.status == "ok"].copy()
    # exact duplicate frames: keep the labeled copy (or the first by name)
    labeled_set = set(zip(labels.camera, labels.image_name))
    ok["has_label"] = [(c, n) in labeled_set for c, n in zip(ok.camera, ok.image_name)]
    ok = ok.sort_values(["camera", "has_label", "image_name"], ascending=[True, False, True])
    dup = ok.duplicated(["camera", "md5"], keep="first")
    for r in ok[dup].itertuples():
        drops.append({"level": "image", "reason": "duplicate_image", "image": r.image_name, "source": r.camera, "detail": r.md5})
    ok = ok[~dup]
    log.info("images after QC+dedup: %d (%d duplicates removed)", len(ok), int(dup.sum()))

    boxes, box_counts = clean_boxes(labels, ok, cfg, log, drops)
    pos_keys = set(zip(boxes.camera, boxes.image_name))
    ok["positive"] = [(c, n) in pos_keys for c, n in zip(ok.camera, ok.image_name)]
    images = ok if cfg["data"]["use_negatives"] else ok[ok.positive]
    meta = images["image_name"].map(parse_fname)
    images = images.assign(date=meta.map(lambda d: d["date"]), hour=meta.map(lambda d: d["hour"]),
                           safe_name=meta.map(lambda d: d["safe_name"])).reset_index(drop=True)
    images["split"] = assign_splits(images, cfg)

    ratio = cfg["data"]["negative_ratio"]
    if cfg["data"]["use_negatives"] and ratio is not None:
        keep = pd.Series(True, index=images.index)
        for cam, g in images[images.split == "train"].groupby("camera"):
            neg = g[~g.positive]
            n_keep = int(round(ratio * g.positive.sum()))
            if len(neg) > n_keep:
                drop_idx = neg.sample(len(neg) - n_keep, random_state=cfg["data"]["seed"]).index
                keep[drop_idx] = False
                for r in images.loc[drop_idx].itertuples():
                    drops.append({"level": "image", "reason": "negative_subsampled_train", "image": r.image_name,
                                  "source": r.camera, "detail": ""})
        images = images[keep].reset_index(drop=True)

    images = images.sort_values(["camera", "image_name"]).reset_index(drop=True)
    images = write_dataset(images, boxes, cfg, log)
    images = eda(images, boxes, drops, qc, box_counts, cfg, log)

    images[["dataset_name", "split", "camera", "date", "hour", "n_boxes", "image_name", "path"]].to_csv(
        rep / "manifest.csv", index=False, encoding="utf-8-sig")
    out = boxes.assign(label_name=cfg["data"]["class_names"][0], bbox_x=boxes.x1.round(2), bbox_y=boxes.y1.round(2),
                       bbox_width=(boxes.x2 - boxes.x1).round(2), bbox_height=(boxes.y2 - boxes.y1).round(2),
                       image_width=boxes.width, image_height=boxes.height)
    out[CSV_COLS].to_csv(rep / "clean_labels.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(drops, columns=["level", "reason", "image", "source", "detail"]).to_csv(
        rep / "cleaning_log.csv", index=False, encoding="utf-8-sig")
    write_json(rep / "labeled_cameras.json", cameras)
    log.info("done. report: %s", rep / "data_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
