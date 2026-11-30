"""Step 3: fine-tune COCO-pretrained YOLO26s on the taxi dataset.

Each `experiment` gets its own train/<experiment>/ (curves, plots, results.csv, train_summary.json)
and weights/<experiment>/ (best.pt, last.pt), so different settings never overwrite each other.
--resume continues an interrupted run from train/<experiment>/weights/last.pt; a fresh run of the
same experiment overwrites it.
"""
from __future__ import annotations

import shutil
import time

from common import get_args, load_config, setup_logging, write_json


def main():
    args = get_args(__doc__, lambda p: (
        p.add_argument("--resume", action="store_true", help="continue train/<experiment>/weights/last.pt"),
        p.add_argument("--epochs", type=int, help="override config epochs (e.g. 1 for a quick test)"),
    ))
    cfg = load_config(args.config)
    log = setup_logging(cfg, "03_train")
    from ultralytics import YOLO

    data_yaml = cfg["paths"]["dataset"] / "data.yaml"
    if not data_yaml.exists():
        raise FileNotFoundError(f"{data_yaml} missing - run 02_prepare_data.py first")
    t = cfg["train"]
    run_dir = cfg["paths"]["run_dir"]
    last = run_dir / "weights" / "last.pt"   # only exists while a run is unfinished
    t0 = time.time()
    if args.resume and last.exists():
        log.info("resuming from %s", last)
        YOLO(str(last)).train(resume=True)
    else:
        if args.resume:
            log.warning("no %s, starting a new run", last)
        model = YOLO(t["model"])
        kw = dict(
            data=str(data_yaml), epochs=args.epochs or t["epochs"], imgsz=t["imgsz"], batch=t["batch"],
            patience=t["patience"], workers=t["workers"], cache=t["cache"], seed=cfg["data"]["seed"],
            deterministic=True, single_cls=True, project=str(run_dir.parent), name=run_dir.name,
            exist_ok=True, plots=True, verbose=True,
        )
        if t.get("device") is not None:
            kw["device"] = t["device"]
        kw.update(t.get("extra") or {})
        log.info("train args: %s", kw)
        model.train(**kw)

    # move best.pt / last.pt out of the run folder into weights/<experiment>/
    src = run_dir / "weights"
    if not (src / "best.pt").exists():
        raise FileNotFoundError(f"training finished but {src / 'best.pt'} is missing")
    dst = cfg["paths"]["weights"]
    dst.mkdir(parents=True, exist_ok=True)
    for name in ("best.pt", "last.pt"):
        if (src / name).exists():
            shutil.move(str(src / name), str(dst / name))
    try:
        src.rmdir()
    except OSError:
        pass
    summary = {"experiment": cfg["experiment"], "best": str(cfg["paths"]["weights"] / "best.pt"), "run_dir": str(run_dir),
               "train_config": {k: v for k, v in t.items()},
               "minutes": round((time.time() - t0) / 60, 1)}
    res_csv = run_dir / "results.csv"
    if res_csv.exists():
        import pandas as pd
        r = pd.read_csv(res_csv)
        r.columns = [c.strip() for c in r.columns]
        col = next((c for c in r.columns if "mAP50-95" in c), None)
        if col:
            i = r[col].idxmax()
            summary["best_epoch"] = int(r.loc[i, "epoch"]) if "epoch" in r else int(i)
            summary["best_val"] = {c: float(r.loc[i, c]) for c in r.columns if c.startswith("metrics/")}
    write_json(cfg["paths"]["exp_dir"] / "train_summary.json", summary)
    log.info("done: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
