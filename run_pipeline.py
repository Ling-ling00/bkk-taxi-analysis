"""
End-to-end pipeline: raw CCTV images + scraped data  ->  cleaned data  ->  features  ->  analysis  ->  dashboard.

    python run_pipeline.py                 # run every step that needs no internet / GPU (03 -> 07)
    python run_pipeline.py --scrape        # also re-scrape the 3 web sources first (needs internet)
    python run_pipeline.py --yolo          # also run YOLO taxi detection on the images (needs ultralytics, best.pt)
    python run_pipeline.py --all           # = --scrape --yolo
    python run_pipeline.py --from 05       # start at a step (03, 04, 05, 06, 07 or a step name)
    python run_pipeline.py --only 06       # run one step
    python run_pipeline.py --list          # show the steps
    python run_pipeline.py --dashboard     # open the Streamlit dashboard at the end

Steps (each one reads the previous steps' files in data/ and writes its own):

  01 web_scraping      01_web_scraping/run_all.py                    -> data/raw/{bma_win,metro_map,osm}/
  02 taxi_detection    02_taxi_yolo26_imgsz960/pipeline/05_predict.py -> data/raw/taxi_pred/all_cameras_detections.csv
                       (YOLO predictions for every camera folder in cctv_images/, written straight to data/raw/)
  03 cleaning          03_data_cleansing/run_all.py + clean_taxi_pred.py -> data/interim/
  04 features          04_feature_extraction/build_camera_features.py   -> data/processed/camera_features.csv
  05 merging           05_data_merging/merge.py                         -> data/processed/taxi_panel.csv
  06 analysis          06_regression_model_and_analysis/run_all.py      -> 06_.../outputs/{tables,figures}/
  07 dashboard         07_visualization/app.py (checks its inputs; --dashboard opens it)

Inputs the pipeline needs: data/raw/cctv/cctv_info.csv, cctv_images/, and either the scraped files in data/raw/
or --scrape; and either data/raw/taxi_pred/all_cameras_detections.csv or --yolo.

After every step its outputs are checked (file exists, row counts, required columns, no duplicates...).
The run stops at the first failed step or check (use --keep-going to continue). A log of everything is written
to logs/pipeline_<date>_<time>.log.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW, INTERIM, PROCESSED = DATA / "raw", DATA / "interim", DATA / "processed"
YOLO = ROOT / "02_taxi_yolo26_imgsz960"
YOLO_PRED = YOLO / "outputs" / "predictions" / "imgsz960"
DETECTIONS = RAW / "taxi_pred" / "all_cameras_detections.csv"
ANALYSIS_OUT = ROOT / "06_regression_model_and_analysis" / "outputs"
LOGS = ROOT / "logs"


# ------------------------------------------------------------------ logging
class Log:
    def __init__(self):
        LOGS.mkdir(exist_ok=True)
        self.path = LOGS / f"pipeline_{datetime.now():%Y%m%d_%H%M%S}.log"
        self.f = open(self.path, "w", encoding="utf-8")

    def __call__(self, msg: str = "") -> None:
        print(msg, flush=True)
        self.f.write(msg + "\n")
        self.f.flush()


log: Log | None = None


# ------------------------------------------------------------------ checks (data quality gates between steps)
class CheckFailed(Exception):
    pass


def read(path: Path, **kw) -> pd.DataFrame:
    if not path.exists():
        raise CheckFailed(f"missing output: {path.relative_to(ROOT)}")
    return pd.read_csv(path, low_memory=False, **kw)


def expect(cond: bool, msg: str) -> None:
    if not cond:
        raise CheckFailed(msg)
    log(f"     ✓ {msg}")


def has_cols(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [c for c in cols if c not in df]
    expect(not missing, f"{name}: columns {', '.join(cols)}" + (f" (missing {missing})" if missing else ""))


def check_raw_inputs() -> None:
    cctv = read(RAW / "cctv" / "cctv_info.csv")
    expect(len(cctv) > 0, f"cctv_info.csv: {len(cctv)} cameras")
    for f in ["bma_win/bma_win_raw.csv", "metro_map/metro_stations_raw.csv", "metro_map/metro_lines_raw.csv",
              "osm/osm_malls_raw.csv", "osm/osm_restaurants_raw.csv", "osm/osm_bus_stops_raw.csv",
              "osm/osm_bus_routes_raw.csv"]:
        n = len(read(RAW / f))
        expect(n > 0, f"data/raw/{f}: {n:,} rows")


def check_detections() -> None:
    d = read(DETECTIONS)
    has_cols(d, ["image_name", "camera", "bbox_x", "bbox_y"], DETECTIONS.name)
    src = d["source"].value_counts().to_dict() if "source" in d else {"model": len(d)}
    expect(len(d) > 0, f"{DETECTIONS.name}: {len(d):,} taxi boxes, {d['camera'].nunique()} cameras, source {src}")


def check_cleaning() -> None:
    cctv = read(INTERIM / "cctv" / "cctv_clean.csv")
    expect(cctv["camera_id"].is_unique, f"cctv_clean: {len(cctv)} cameras, camera_id unique")
    expect(cctv[["lat", "lon"]].notna().all().all(), "cctv_clean: every camera has coordinates")
    for f, key in [("bma_win/bma_win_clean.csv", "win_id"), ("metro_map/metro_stations_clean.csv", "station_id"),
                   ("osm/malls_clean.csv", "osm_id"), ("osm/restaurants_clean.csv", "osm_id"),
                   ("osm/bus_stops_clean.csv", "osm_id")]:
        df = read(INTERIM / f)
        ok = df[key].is_unique and df[["lat", "lon"]].notna().all().all()
        expect(ok, f"{f}: {len(df):,} rows, {key} unique, no missing coordinates")
    t = read(INTERIM / "taxi_pred" / "taxi_counts_clean.csv")
    has_cols(t, ["camera_id", "timestamp", "taxi_count", "source"], "taxi_counts_clean")
    expect(not t.duplicated(["camera_id", "timestamp"]).any() and (t["taxi_count"] >= 0).all(),
           f"taxi_counts_clean: {len(t):,} frames, {t['camera_id'].nunique()} cameras, "
           f"{t['taxi_count'].sum():,} taxis, no duplicate frames, no negative counts")
    det = read(DETECTIONS)
    expect(t["taxi_count"].sum() == len(det), f"every detected box is counted ({len(det):,} boxes = taxi total)")
    missing = set(t["camera_id"]) - set(cctv["camera_id"])
    expect(not missing, "every camera with taxi counts is in cctv_clean" + (f" (missing {missing})" if missing else ""))


def check_features() -> None:
    f = read(PROCESSED / "camera_features.csv")
    cctv = read(INTERIM / "cctv" / "cctv_clean.csv")
    expect(len(f) == len(cctv), f"camera_features: 1 row per camera ({len(f)})")
    dist = [c for c in f if c.startswith("dist_")]
    expect(f[dist].notna().all().all(), f"camera_features: no missing distances ({len(dist)} distance columns)")


def check_merge() -> None:
    p = read(PROCESSED / "taxi_panel.csv")
    t = read(INTERIM / "taxi_pred" / "taxi_counts_clean.csv")
    expect(len(p) == len(t), f"taxi_panel: {len(p):,} rows = taxi_counts_clean rows (no rows lost or duplicated)")
    expect(p["lat"].notna().all(), "taxi_panel: every frame has its camera features")
    has_cols(p, ["session", "day_type", "hour", "taxi_count", "dist_station_m"], "taxi_panel")
    expect(set(p["session"]) <= {"morning", "afternoon", "evening"}, "taxi_panel: sessions are morning/afternoon/evening")


def check_analysis() -> None:
    tables = list((ANALYSIS_OUT / "tables").glob("*.csv"))
    figures = list((ANALYSIS_OUT / "figures").glob("*.png"))
    expect(len(tables) >= 12 and len(figures) >= 7, f"analysis: {len(tables)} tables, {len(figures)} figures")
    c = read(ANALYSIS_OUT / "tables" / "correlation_by_slice.csv")
    n = c.loc[c["slice"] == "all_week", "n_cameras"].max()
    expect(n > 0, f"correlation_by_slice: {c['slice'].nunique()} time slices, {n} cameras in all_week")


def check_dashboard() -> None:
    for f in [PROCESSED / "taxi_panel.csv", INTERIM / "metro_map" / "metro_lines_clean.csv",
              ANALYSIS_OUT / "tables" / "correlation_by_slice.csv"]:
        expect(f.exists(), f"dashboard input: {f.relative_to(ROOT)}")
    try:
        import altair, pydeck, streamlit  # noqa: F401
        log("     ✓ streamlit / pydeck / altair installed")
    except ImportError as e:
        log(f"     ! dashboard libraries not installed ({e.name}): pip install -r 07_visualization/requirements.txt")


# ------------------------------------------------------------------ step 02 helper: build the detections file
def collect_predictions() -> None:
    """Write the YOLO run's results straight into data/raw/taxi_pred/ (the input of step 03):
    all_cameras_detections.csv (every predicted box of every camera, source = "model") and summary_per_camera.csv.
    Works for any set of cameras: whatever 05_predict.py predicted is used, nothing is special-cased."""
    pred = pd.read_csv(YOLO_PRED / "all_predictions.csv")
    pred["source"] = "model"
    DETECTIONS.parent.mkdir(parents=True, exist_ok=True)
    if DETECTIONS.exists():   # keep the previous file once, in case it had hand labels or another model's output
        shutil.copy2(DETECTIONS, DETECTIONS.with_suffix(".previous.csv"))
    pred.to_csv(DETECTIONS, index=False, encoding="utf-8-sig")
    log(f"     wrote {DETECTIONS.relative_to(ROOT)}: {len(pred):,} boxes, {pred['camera'].nunique()} cameras")
    summary = YOLO_PRED / "summary_per_camera.csv"
    if summary.exists():
        shutil.copy2(summary, DETECTIONS.parent / "summary_per_camera.csv")
        log(f"     wrote {(DETECTIONS.parent / 'summary_per_camera.csv').relative_to(ROOT)} (used by step 03 as a check)")


def find_images_dir() -> Path:
    """Images are in cctv_images/<camera>/ or, if the zip was extracted twice, cctv_images/cctv_images/<camera>/."""
    base = ROOT / "cctv_images"
    return base / "cctv_images" if (base / "cctv_images").is_dir() else base


def make_yolo_config() -> Path:
    """Run config for the YOLO pipeline: the imgsz960 experiment, with absolute paths so it works on any machine
    and wherever the images were extracted. The teammate's own config files are not changed."""
    cfg = LOGS / "yolo_run_config.yaml"
    paths = {"zip": ROOT / "cctv_images.zip", "images_dir": find_images_dir(), "labels_dir": ROOT / "labels",
             "work_dir": YOLO / "outputs", "train_dir": YOLO / "train", "weights_dir": YOLO / "weights"}
    exp = (YOLO / "pipeline" / "experiments" / "imgsz960.yaml").resolve()
    lines = ["# generated by run_pipeline.py - do not edit", f"base: '{exp.as_posix()}'", "paths:"]
    lines += [f"  {k}: '{v.resolve().as_posix()}'" for k, v in paths.items()]
    LOGS.mkdir(exist_ok=True)
    cfg.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return cfg


def run_yolo() -> None:
    weights = YOLO / "weights" / "imgsz960" / "best.pt"
    if not weights.exists():
        raise CheckFailed(f"model weights not found: {weights.relative_to(ROOT)}")
    try:
        import ultralytics  # noqa: F401
    except ImportError:
        raise CheckFailed("ultralytics is not installed: pip install -r 02_taxi_yolo26_imgsz960/pipeline/requirements.txt")
    cfg = make_yolo_config()
    log(f"   images: {find_images_dir().relative_to(ROOT)} · weights: {weights.relative_to(ROOT)}")
    # --include-labeled: predict every camera folder, also the ones used to train the model, so all cameras are
    # counted the same way and new cameras need no special handling.
    # Cameras already predicted with the same weights + threshold are skipped by 05_predict.py itself.
    run_command("02_taxi_yolo26_imgsz960/pipeline", ["05_predict.py", "--config", str(cfg), "--include-labeled"])


# ------------------------------------------------------------------ steps
@dataclass
class Step:
    num: str
    name: str
    desc: str
    commands: list[tuple[str, list[str]]] = field(default_factory=list)  # (working folder, argv after python)
    action: Callable[[], None] | None = None   # Python function run instead of / before commands
    after: Callable[[], None] | None = None
    check: Callable[[], None] | None = None
    optional_flag: str | None = None   # step runs only with this flag (otherwise its inputs are just checked)
    skip_check: Callable[[], None] | None = None


STEPS = [
    Step("01", "web_scraping", "scrape BMA GIS, metro-map.net, OpenStreetMap",
         [("01_web_scraping", ["run_all.py"])], check=check_raw_inputs,
         optional_flag="scrape", skip_check=check_raw_inputs),
    Step("02", "taxi_detection", "YOLO taxi detection on every CCTV image",
         action=run_yolo, after=collect_predictions, check=check_detections,
         optional_flag="yolo", skip_check=check_detections),
    Step("03", "cleaning", "clean scraped data + turn taxi boxes into counts per image",
         [("03_data_cleansing", ["run_all.py"]), ("03_data_cleansing", ["clean_taxi_pred.py"])],
         check=check_cleaning),
    Step("04", "features", "what is near each camera",
         [("04_feature_extraction", ["build_camera_features.py"])], check=check_features),
    Step("05", "merging", "taxi counts + time features + camera features",
         [("05_data_merging", ["merge.py"])], check=check_merge),
    Step("06", "analysis", "correlation, ANOVA, chi-square, regression per time slice",
         [("06_regression_model_and_analysis", ["run_all.py"])], check=check_analysis),
    Step("07", "dashboard", "check the Streamlit dashboard's inputs",
         [], check=check_dashboard),
]


def run_command(folder: str, argv: list[str]) -> None:
    cmd = [sys.executable, "-u", *argv]
    log(f"   $ cd {folder} && python {' '.join(argv)}")
    proc = subprocess.Popen(cmd, cwd=ROOT / folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace")
    for line in proc.stdout:
        log("     | " + line.rstrip())
    if proc.wait() != 0:
        raise RuntimeError(f"{argv[0]} exited with code {proc.returncode}")


def run_step(step: Step, flags: set[str]) -> str:
    log(f"\n{'=' * 78}\n[{step.num}] {step.name} — {step.desc}\n{'=' * 78}")
    t0 = time.time()
    if step.optional_flag and step.optional_flag not in flags:
        log(f"   skipped (add --{step.optional_flag} to run it) — checking its existing outputs instead")
        step.skip_check()
        return f"existing ({time.time() - t0:.0f}s)"
    if step.action:
        step.action()
    for folder, argv in step.commands:
        run_command(folder, argv)
    if step.after:
        step.after()
    if step.check:
        log("   checks:")
        step.check()
    return f"done ({time.time() - t0:.0f}s)"


def main() -> None:
    global log
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scrape", action="store_true", help="run step 01 (web scraping, needs internet)")
    ap.add_argument("--yolo", action="store_true", help="run step 02 (YOLO detection, needs ultralytics + best.pt)")
    ap.add_argument("--all", action="store_true", help="--scrape and --yolo")
    ap.add_argument("--from", dest="start", help="start at this step (number or name)")
    ap.add_argument("--only", nargs="+", help="run only these steps")
    ap.add_argument("--keep-going", action="store_true", help="continue after a failed step")
    ap.add_argument("--dashboard", action="store_true", help="open the Streamlit dashboard at the end")
    ap.add_argument("--list", action="store_true", help="list the steps and exit")
    args = ap.parse_args()

    if args.list:
        for s in STEPS:
            opt = f"  (only with --{s.optional_flag})" if s.optional_flag else ""
            print(f"{s.num} {s.name:<15} {s.desc}{opt}")
        return

    flags = {"scrape", "yolo"} if args.all else {f for f in ("scrape", "yolo") if getattr(args, f)}
    match = lambda s, keys: any(k in (s.num, s.name, s.num.lstrip("0")) for k in keys)  # noqa: E731
    steps = STEPS
    if args.start:
        i = next((i for i, s in enumerate(STEPS) if match(s, [args.start])), None)
        if i is None:
            ap.error(f"unknown step {args.start}")
        steps = STEPS[i:]
    if args.only:
        steps = [s for s in STEPS if match(s, args.only)]
        flags |= {s.optional_flag for s in steps if s.optional_flag}   # --only 02 means: run it

    log = Log()
    log(f"Bangkok taxi pipeline — {datetime.now():%Y-%m-%d %H:%M:%S}")
    log(f"python {sys.version.split()[0]} · steps {', '.join(s.num for s in steps)} · "
        f"options {', '.join(sorted(flags)) or 'none'}")
    t0, results, failed = time.time(), [], False
    for s in steps:
        try:
            results.append((s, "✓ " + run_step(s, flags)))
        except (CheckFailed, RuntimeError, FileNotFoundError) as e:
            log(f"\n   ✗ FAILED: {e}")
            results.append((s, f"✗ failed: {e}"))
            failed = True
            if not args.keep_going:
                break

    log(f"\n{'=' * 78}\nSummary ({time.time() - t0:.0f}s) — log: {log.path.relative_to(ROOT)}\n{'=' * 78}")
    for s, r in results:
        log(f"  [{s.num}] {s.name:<15} {r}")
    if failed:
        log("\nPipeline stopped with errors. Fix the step above and rerun with --from <step>.")
        sys.exit(1)
    log("\nAll steps passed. Dashboard: cd 07_visualization && streamlit run app.py")
    if args.dashboard:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "app.py"], cwd=ROOT / "07_visualization")


if __name__ == "__main__":
    main()
