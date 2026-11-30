"""Run the whole pipeline: extract -> prepare -> train -> evaluate -> predict.

  python run_all.py                     # everything
  python run_all.py --from train        # start at a given step
  python run_all.py --only prepare      # a single step
  python run_all.py --resume            # resume an interrupted training run
  python run_all.py --auto --config experiments/imgsz960.yaml
                                        # pick the start step from what already exists
Each step is itself re-runnable; run a step script directly for its own options (e.g. 03_train.py --epochs 1).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
STEPS = [("extract", "01_extract_images.py"), ("prepare", "02_prepare_data.py"), ("train", "03_train.py"),
         ("evaluate", "04_evaluate.py"), ("predict", "05_predict.py")]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    names = [s for s, _ in STEPS]
    p.add_argument("--config", default=str(HERE / "config.yaml"))
    p.add_argument("--from", dest="start", choices=names, default="extract")
    p.add_argument("--to", dest="end", choices=names, default="predict")
    p.add_argument("--only", choices=names)
    p.add_argument("--resume", action="store_true", help="pass --resume to 03_train.py")
    p.add_argument("--auto", action="store_true",
                   help="finished training -> evaluate+predict; interrupted -> resume; no dataset -> prepare")
    args = p.parse_args()
    if args.auto:
        sys.path.insert(0, str(HERE))
        from common import load_config
        P = load_config(args.config)["paths"]
        if (P["weights"] / "best.pt").exists():
            args.start = "evaluate"
        elif (P["run_dir"] / "weights" / "last.pt").exists():
            args.start, args.resume = "train", True
        elif (P["dataset"] / "data.yaml").exists():
            args.start = "train"
        else:
            args.start = "prepare"
        print(f"--auto: starting at '{args.start}'{' (resume)' if args.resume else ''}")
    i0, i1 = names.index(args.only or args.start), names.index(args.only or args.end)
    for name, script in STEPS[i0:i1 + 1]:
        cmd = [sys.executable, str(HERE / script), "--config", args.config]
        if name == "train" and args.resume:
            cmd.append("--resume")
        print(f"\n===== {name}: {' '.join(cmd)}", flush=True)
        t = time.time()
        r = subprocess.run(cmd, cwd=HERE)
        if r.returncode:
            print(f"step '{name}' failed (exit {r.returncode}); fix it and rerun with --from {name}")
            return r.returncode
        print(f"===== {name} ok ({time.time() - t:.0f}s)")
    subprocess.run([sys.executable, str(HERE / "compare_experiments.py"), "--config", args.config], cwd=HERE)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
