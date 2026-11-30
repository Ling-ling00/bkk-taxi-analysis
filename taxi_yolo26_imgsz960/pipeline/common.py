"""Shared helpers for the taxi pipeline (config, paths, filename parsing, logging)."""
from __future__ import annotations

import argparse
import json
import logging
import re
import sys
import unicodedata
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / "config.yaml"

# <camera>_<location...>_<YYYYMMDD>_<HHMMSS>.jpg
FNAME_RE = re.compile(r"^(?P<cam>\d+)_.*_(?P<date>\d{8})_(?P<time>\d{6})\.(?:jpe?g|png)$", re.I)
LABEL_CSV_RE = re.compile(r"labels_(?:taxi_)?(?P<cam>\d+)", re.I)
IMG_EXT = {".jpg", ".jpeg", ".png"}


def nfc(s: str) -> str:
    """Thai names may come in NFC or NFD depending on the OS/tool; compare in NFC."""
    return unicodedata.normalize("NFC", s)


def parse_fname(name: str) -> dict | None:
    m = FNAME_RE.match(nfc(Path(name).name))
    if not m:
        return None
    d = m.groupdict()
    d["hour"] = int(d["time"][:2])
    d["safe_name"] = f"{d['cam']}_{d['date']}_{d['time']}"  # ASCII stem, unique per camera frame
    return d


def get_args(description: str, extra=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to config.yaml")
    if extra:
        extra(p)
    return p.parse_args()


def _deep_merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read_yaml_with_base(path: Path) -> tuple[dict, Path]:
    """A config may say `base: ../config.yaml` and override only some keys.
    Returns the merged dict and the folder that relative `paths` are resolved against
    (the folder of the file that defines `paths`, i.e. the base config)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if "base" in data:
        parent, paths_dir = _read_yaml_with_base((path.parent / data.pop("base")).resolve())
        if "paths" in data:
            paths_dir = path.parent
        return _deep_merge(parent, data), paths_dir
    return data, path.parent


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg, base = _read_yaml_with_base(path)
    cfg["_config_path"] = str(path)
    for k, v in cfg["paths"].items():
        cfg["paths"][k] = (base / v).resolve() if v else None
    P = cfg["paths"]
    out = P["work_dir"]                    # outputs/: dataset, reports, logs, predictions
    exp = cfg.get("experiment") or "default"
    cfg["experiment"] = exp
    P.setdefault("train_dir", out / "train")
    P.setdefault("weights_dir", out / "weights")
    P.update(
        reports=out / "reports",           # data preparation reports (shared by all experiments)
        dataset=out / "dataset",           # shared dataset
        exp_dir=P["train_dir"] / exp,      # train/<exp>/: ultralytics run files, train_summary.json, eval/
        run_dir=P["train_dir"] / exp,
        eval=P["train_dir"] / exp / "eval",
        weights=P["weights_dir"] / exp,    # weights/<exp>/best.pt, last.pt
        predictions=out / "predictions" / exp,
    )
    # pretrained model: use weights/pretrained/<name> if present, otherwise ultralytics downloads it
    m = cfg["train"]["model"]
    local = P["weights_dir"] / "pretrained" / Path(m).name
    if local.exists():
        cfg["train"]["model"] = str(local)
    if cfg.get("predict", {}).get("imgsz") is None:
        cfg["predict"]["imgsz"] = cfg["train"]["imgsz"]   # predict at the size the model was trained at
    return cfg


def setup_logging(cfg: dict, step: str) -> logging.Logger:
    logdir = cfg["paths"]["work_dir"] / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger(step)
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s", "%H:%M:%S")
    name = step if step.startswith(("01_", "02_")) else f"{cfg.get('experiment', 'default')}_{step}"
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(logdir / f"{name}.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    return log


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def read_json(path: Path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def list_camera_dirs(images_dir: Path) -> list[Path]:
    if not images_dir.exists():
        return []
    return sorted((p for p in images_dir.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))


def list_images(cam_dir: Path) -> list[Path]:
    return sorted(p for p in cam_dir.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith("."))
