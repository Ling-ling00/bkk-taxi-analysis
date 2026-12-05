# Data merging

Joins the per-image taxi counts with time features and the camera features into one analysis table.

```
data/interim/taxi_pred/taxi_counts_clean.csv  ─┐
                                               ├──►  merge.py  ──►  data/processed/taxi_panel.csv
data/processed/camera_features.csv            ─┘                    1 row per camera x 10-minute frame
```

## How to run
```
cd 05_data_merging
python merge.py
```
Run `03_data_cleansing/clean_taxi_pred.py` and `04_feature_extraction/build_camera_features.py` first.

## Result
**60,815 rows** (100 cameras x ~608 frames) x 48 columns, 25–31 August 2026, 06:00–21:59, one frame every 10 minutes.

| Date | Day | Frames |
|---|---|---:|
| 2026-08-25 | Tuesday | 8,922 |
| 2026-08-26 | Wednesday | 8,842 |
| 2026-08-27 | Thursday | 7,367 |
| 2026-08-28 | Friday | 8,907 |
| 2026-08-29 | Saturday | 8,900 |
| 2026-08-30 | Sunday | 8,929 |
| 2026-08-31 | Monday | 8,948 |

Thursday 27 has ~1,500 fewer frames: the images for part of that day are missing in the source data (not removed by cleaning).

## Columns
| Column | Meaning |
|---|---|
| `camera_id`, `timestamp` | which camera, when (key) |
| `taxi_count` | taxis detected by YOLO in the frame (0 = none) |
| `has_taxi` | True if `taxi_count > 0` |
| `mean_conf` | average YOLO confidence of the boxes (empty if 0 taxis or hand-labelled) |
| `source` | `model` (YOLO, 94 cameras) or `manual` (hand labels, 6 training cameras) |
| `date`, `day_name`, `hour` | from `timestamp` |
| `is_weekend`, `day_type` | Saturday / Sunday = weekend |
| `session` | **morning** 06:00–11:59, **afternoon** 12:00–16:59, **evening** 17:00–21:59 (set in `SESSIONS` at the top of `merge.py`) |
| all columns of `camera_features.csv` | what is near the camera (see `04_feature_extraction/README.md`); the same values repeat on every frame of a camera |

The join is `many_to_one` on `camera_id` and is checked: every frame found its camera's features.
