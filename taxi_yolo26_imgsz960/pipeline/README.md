# Taxi detection pipeline (YOLO26s, CCTV)

## Folder layout
```
taxi_yolo26\
  pipeline\   <- you are here: the .py files, config.yaml, experiments\, RUN_*.bat, .venv
  train\      training run of each experiment: results.csv, curves, plots, args.yaml,
              train_summary.json, eval\ (test metrics, per camera); comparison.md of all experiments
  weights\    pretrained\yolo26s.pt, <experiment>\best.pt + last.pt
  outputs\    dataset\ (YOLO), reports\ (cleaning + EDA), logs\, predictions\<experiment>\
```
Paths are set in `config.yaml` (`paths:`) relative to the `pipeline` folder; images and labels are read from
`..\..\cctv_images` and `..\..\label_file`.

Fine-tune COCO-pretrained **YOLO26s** to detect taxis using the 6 hand-labeled cameras
(11, 18, 26, 251, 619, 1408), then predict on the other 94 cameras. Every step is a Python
file that can be re-run safely; all settings live in `config.yaml`.

## Quick start on Windows
Double-click **`RUN_ON_WINDOWS.bat`**. It checks the GPU, creates `.venv`, installs the matching CUDA PyTorch + requirements, then runs train → evaluate → predict. Everything is logged to `outputs\logs\windows_run_<config>.log`. Running it again resumes an interrupted training run, or only re-evaluates/predicts if training already finished (delete `weights\<experiment>` to retrain).

## Manual setup (once, on a machine with an NVIDIA GPU)
```bash
cd Downloads\cctv_images_extract\taxi_yolo26\pipeline
python -m venv .venv && .venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124   # CUDA build of PyTorch
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"   # should print True
```

## Run
```bash
python run_all.py                 # 01 → 05
python run_all.py --from train    # start from a step (extract|prepare|train|evaluate|predict)
python run_all.py --only predict  # one step
python run_all.py --resume --from train   # continue an interrupted training run
```
Each step can also be run directly, e.g. `python 03_train.py --epochs 1` (quick test).

| Step | File | What it does | Main outputs |
|---|---|---|---|
| 1 | `01_extract_images.py` | extracts all 100 cameras from the zip; skips files already present, atomic writes, `--max-seconds` to stop/resume | `../../cctv_images/<cam>/`, `outputs/reports/extract_report.json` |
| 2 | `02_prepare_data.py` | cleaning + EDA + YOLO dataset (see below) | `outputs/dataset/`, `outputs/reports/` (data_report.md, cleaning_log.csv, eda/*.png) |
| 3 | `03_train.py` | fine-tunes `yolo26s.pt` (seeded, deterministic, early stopping) | `train/<exp>/`, `weights/<exp>/best.pt` |
| 4 | `04_evaluate.py` | picks the F1-optimal confidence on **val**; reports mAP50/mAP50-95/P/R on **test**, per camera, plus P/R/F1 and count error at the chosen threshold | `train/<exp>/eval/` (metrics.json, per_camera_test.csv, best_conf.json) |
| 5 | `05_predict.py` | predicts the 94 unlabeled cameras; skips cameras already done with the same weights/threshold | `outputs/predictions/<exp>/` (csv/, yolo/<cam>/, preview/, summary_per_camera.csv) |

## Experiments (comparing settings)
`config.yaml` is experiment **imgsz640**. Another experiment is a small YAML in `experiments/` that starts with
`base: ../config.yaml` and overrides only what changes (see `experiments/imgsz960.yaml`).
Each experiment writes to its own `train/<exp>/`, `weights/<exp>/` and `outputs/predictions/<exp>/`, so nothing is
overwritten; the dataset is shared. Windows: double-click `RUN_imgsz960.bat`, or
`python run_all.py --auto --config experiments/imgsz960.yaml`.
After every run `compare_experiments.py` updates `train/comparison.md` (+ `.csv`, per-camera CSV).

## Data preparation (step 2)
1. **Label validation**: schema check, non-numeric / non-positive sizes, unknown labels, bad file names, camera mismatch, Thai Unicode normalization (NFC).
2. **Image QC** (every frame of the labeled cameras): corrupt/unreadable, unexpected size, **blank/no-signal frames** (gray std / distinct levels), **exact duplicate frames** (md5).
3. **Box cleaning**: rescale if the CSV image size differs, clip to the frame, drop tiny/out-of-bounds boxes, duplicate rows and overlapping duplicates (IoU > 0.8).
4. **Background frames**: unlabeled frames of the labeled cameras are kept as negatives (assumes each camera was labeled exhaustively); train keeps at most `negative_ratio` × positives, val/test keep all.
5. **Leak-free split** by (camera, date): 70/15/15, so frames from the same day never appear in both train and test.
6. **YOLO dataset** with ASCII file names (`<cam>_<date>_<time>.jpg`); `outputs/reports/manifest.csv` maps them back to the original names.

Every removed row/image is listed with its reason in `outputs/reports/cleaning_log.csv`.

## Reviewing predictions in Make Sense
Load the images of `../../cctv_images/<cam>/`, choose Object Detection, then
Actions → Import Annotations → YOLO, and drop every file of `outputs/predictions/<exp>/yolo/<cam>/` (with `labels.txt`).

## Tips
* Low recall on small/far taxis → try `train.imgsz: 800` or `960`; out of GPU memory → lower `train.batch`.
* Windows dataloader issues → set `train.workers: 0`.
* Changing `config.yaml` and re-running from `prepare` rebuilds the dataset from scratch.
