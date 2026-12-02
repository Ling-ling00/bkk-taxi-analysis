"""
Clean the YOLO taxi predictions into one row per CCTV image.

Input : data/raw/taxi_pred/all_predictions.csv      one row per detected taxi box (images with no taxi are absent)
        data/raw/taxi_pred/summary_per_camera.csv   optional: one row per camera from the pipeline, used only to check
        cctv_images/<camera_id>/*.jpg                the images themselves (to list every frame + find blank ones)
Output: data/interim/taxi_pred/image_qc.csv          every image: camera, timestamp, ok / blank_frame / unreadable
                                                     (cached: the images are read only once; delete it to redo)
        data/interim/taxi_pred/taxi_counts_clean.csv 1 row per usable image: camera_id, timestamp, taxi_count, ...

Why the images are needed: all_predictions.csv only lists boxes, so a frame with 0 taxis is missing
from it, and so is a blank / no-signal frame. Both look the same in that file but must be treated
differently: 0 taxis is a real observation (keep, count = 0); a blank frame is no observation (drop).
The blank check is the same one the YOLO pipeline used (taxi_yolo26_imgsz960/pipeline/infer.py,
thresholds from its config.yaml), so the result matches summary_per_camera.csv.
"""
from __future__ import annotations

import argparse
import re
import time
import unicodedata

import numpy as np
import pandas as pd
from PIL import Image

from clean_utils import CLEAN, DATA, RAW, Steps, save

PRED = RAW / "taxi_pred"
IMAGES_DIR = DATA.parent / "cctv_images"
QC_CACHE = CLEAN / "taxi_pred" / "image_qc.csv"

# Same blank / no-signal rule and thresholds as the YOLO pipeline (config.yaml: data.blank_*)
BLANK_STD = 6.0
BLANK_UNIQUE = 12

NAME_RE = re.compile(r"^(?P<cam>\d+)_.*_(?P<date>\d{8})_(?P<time>\d{6})\.(jpe?g|png)$", re.I)


def nfc(s: str) -> str:
    """Thai file names can be stored in different Unicode forms; normalize so they match."""
    return unicodedata.normalize("NFC", s)


def find_camera_dirs():
    """Images are in cctv_images/<cam>/ or, if the zip was extracted twice, cctv_images/cctv_images/<cam>/."""
    root = IMAGES_DIR / "cctv_images" if (IMAGES_DIR / "cctv_images").is_dir() else IMAGES_DIR
    return sorted(d for d in root.iterdir() if d.is_dir() and d.name.isdigit())


def image_status(path) -> str:
    try:
        with Image.open(path) as im:
            g = np.asarray(im.convert("L"), dtype=np.uint8)
    except Exception:  # noqa: BLE001
        return "unreadable"
    if g.std() < BLANK_STD or np.unique(g).size < BLANK_UNIQUE:
        return "blank_frame"
    return "ok"


def update_image_qc(cameras: set[str], max_seconds: float | None = None) -> pd.DataFrame:
    """List every image of the given cameras with its timestamp and ok/blank/unreadable status.

    Results are appended to QC_CACHE after each camera, so an interrupted run continues where it
    stopped. With max_seconds the function stops early (call it again to continue).
    """
    qc = pd.read_csv(QC_CACHE, parse_dates=["timestamp"]) if QC_CACHE.exists() else pd.DataFrame()
    done = set(qc["camera_id"].astype(str)) if len(qc) else set()
    todo = [d for d in find_camera_dirs() if d.name in cameras and d.name not in done]
    start = time.time()
    for k, d in enumerate(todo, 1):
        if max_seconds and time.time() - start > max_seconds:
            print(f"  stopped after {max_seconds:.0f} s: {len(todo) - k + 1} cameras left - run again to continue")
            return qc
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        print(f"  [{k}/{len(todo)}] reading camera {d.name}: {len(files)} images", flush=True)
        rows = []
        for p in files:
            m = NAME_RE.match(nfc(p.name))
            rows.append({
                "camera_id": int(d.name),
                "image_name": nfc(p.name),
                "timestamp": pd.to_datetime(m["date"] + m["time"], format="%Y%m%d%H%M%S") if m else pd.NaT,
                "status": image_status(p),
            })
        qc = pd.concat([qc, pd.DataFrame(rows)], ignore_index=True)
        QC_CACHE.parent.mkdir(parents=True, exist_ok=True)
        qc.to_csv(QC_CACHE, index=False, encoding="utf-8-sig")
    return qc


def clean_taxi_pred(max_seconds: float | None = None) -> pd.DataFrame | None:
    print("\n=== taxi_pred")
    boxes = pd.read_csv(PRED / "all_predictions.csv")
    cameras = set(boxes["camera"].astype(str))   # cameras the model was run on
    print(f"  {len(boxes)} boxes, {len(cameras)} predicted cameras")

    # 1) every image of the predicted cameras + blank check (cached in image_qc.csv; only new cameras are read)
    qc = update_image_qc(cameras, max_seconds)
    checked = set(qc["camera_id"].astype(str)) if len(qc) else set()
    if not cameras <= checked:
        return None   # stopped early (--max-seconds), not all cameras checked yet
    qc = qc[qc["camera_id"].astype(str).isin(cameras)].copy()

    # 2) boxes -> taxi count per image
    boxes["image_name"] = boxes["image_name"].map(nfc)
    boxes = boxes.drop_duplicates(["image_name", "bbox_x", "bbox_y", "bbox_width", "bbox_height"])
    per_image = boxes.groupby("image_name").agg(taxi_count=("confidence", "size"),
                                                mean_conf=("confidence", "mean"))

    df = qc.join(per_image, on="image_name")
    steps = Steps("taxi_pred", df)
    unmatched = set(per_image.index) - set(df["image_name"])
    if unmatched:
        print(f"  WARNING: {len(unmatched)} predicted images not found in cctv_images/")

    df = steps.add("drop unreadable images", df[df["status"] != "unreadable"])
    df = steps.add("drop blank / no-signal frames", df[df["status"] != "blank_frame"])
    df = steps.add("drop images with no timestamp in the name", df[df["timestamp"].notna()])
    df = steps.add("drop duplicate camera + timestamp", df.drop_duplicates(["camera_id", "timestamp"]))
    df["taxi_count"] = df["taxi_count"].fillna(0).astype(int)   # no box = 0 taxis (a real observation)
    df["has_taxi"] = df["taxi_count"] > 0

    # 3) check against the pipeline's own summary, if it is there
    if (PRED / "summary_per_camera.csv").exists():
        summary = pd.read_csv(PRED / "summary_per_camera.csv")
        mine = df.groupby("camera_id").agg(ok=("taxi_count", "size"), taxis=("taxi_count", "sum"))
        ref = summary.set_index("camera")[["ok", "taxis"]]
        diff = (mine - ref.reindex(mine.index)).abs()
        print(f"  check vs summary_per_camera: cameras with different frame count = {(diff['ok'] > 0).sum()}, "
              f"different taxi total = {(diff['taxis'] > 0).sum()}")

    df = df[["camera_id", "timestamp", "taxi_count", "has_taxi", "mean_conf", "image_name"]]
    df = df.sort_values(["camera_id", "timestamp"])
    save(df, "taxi_pred", "taxi_counts_clean")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seconds", type=float, help="stop the image check after this long (rerun to continue)")
    clean_taxi_pred(ap.parse_args().max_seconds)
