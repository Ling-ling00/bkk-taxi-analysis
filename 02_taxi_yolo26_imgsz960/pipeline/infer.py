"""Batch inference helpers shared by 04_evaluate and 05_predict."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_rgb(path: Path):
    """PIL load works with Thai/Unicode paths on Windows (cv2.imread does not)."""
    with Image.open(path) as im:
        return im.convert("RGB")


def blank_reason(im, std_thr: float, uniq_thr: int):
    g = np.asarray(im.convert("L"), dtype=np.uint8)
    if g.std() < std_thr or np.unique(g).size < uniq_thr:
        return "blank_frame"
    return None


def predict_batches(model, paths, conf, iou, imgsz, batch, skip_fn=None):
    """Yield (path, size(w,h), boxes Nx4 xyxy, scores N, status) for every image path.

    status is "ok", "unreadable" or whatever skip_fn(image) returns (e.g. "blank_frame");
    skipped images are not sent to the model.
    """
    paths = list(paths)
    for i in range(0, len(paths), batch):
        imgs, ok = [], []
        for p in paths[i:i + batch]:
            try:
                im = load_rgb(p)
            except Exception:
                yield p, None, None, None, "unreadable"
                continue
            reason = skip_fn(im) if skip_fn else None
            if reason:
                yield p, im.size, np.zeros((0, 4)), np.zeros(0), reason
                continue
            imgs.append(im); ok.append(p)
        if not imgs:
            continue
        results = model.predict(imgs, conf=conf, iou=iou, imgsz=imgsz, verbose=False)
        for p, im, r in zip(ok, imgs, results):
            b = r.boxes
            xyxy = b.xyxy.cpu().numpy() if len(b) else np.zeros((0, 4))
            sc = b.conf.cpu().numpy() if len(b) else np.zeros(0)
            yield p, im.size, xyxy, sc, "ok"


def match(pred, scores, gt, thr=0.5):
    """Greedy IoU matching. Returns (tp, fp, fn)."""
    if len(gt) == 0:
        return 0, len(pred), 0
    if len(pred) == 0:
        return 0, 0, len(gt)
    order = np.argsort(-scores)
    used = np.zeros(len(gt), bool)
    tp = 0
    for i in order:
        p = pred[i]
        ix = np.clip(np.minimum(p[2], gt[:, 2]) - np.maximum(p[0], gt[:, 0]), 0, None)
        iy = np.clip(np.minimum(p[3], gt[:, 3]) - np.maximum(p[1], gt[:, 1]), 0, None)
        inter = ix * iy
        union = (p[2] - p[0]) * (p[3] - p[1]) + (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1]) - inter
        ious = np.where(used, -1, inter / np.maximum(union, 1e-9))
        j = int(ious.argmax())
        if ious[j] >= thr:
            used[j] = True
            tp += 1
    return tp, len(pred) - tp, len(gt) - tp


def read_yolo_label(path: Path, w: int, h: int) -> np.ndarray:
    if not path.exists():
        return np.zeros((0, 4))
    rows = [list(map(float, l.split()[1:5])) for l in path.read_text().splitlines() if l.strip()]
    if not rows:
        return np.zeros((0, 4))
    a = np.array(rows)
    cx, cy, bw, bh = a[:, 0] * w, a[:, 1] * h, a[:, 2] * w, a[:, 3] * h
    return np.stack([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 1)
