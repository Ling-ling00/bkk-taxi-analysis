# Bangkok taxi presence — CCTV + open data

2110531 Data Sci & Eng Tools project: extract taxis from ~61,000 Bangkok CCTV images (100 cameras, 25–31 Aug 2026) with a fine-tuned YOLO model, combine them with scraped data (BMA GIS, metro-map.net, OpenStreetMap), and analyse how taxi presence relates to transit, malls and restaurants over time.

## Pipeline

```
INPUTS                                                  run_pipeline.py
data/raw/cctv/cctv_info.csv ─────────────────────────────┐
cctv_images/<camera>/*.jpg ──► 02 YOLO taxi detection ────┤
web (BMA GIS, metro-map.net, OSM) ──► 01 web scraping ────┤
                                                          ▼
                              03 cleaning ──► 04 features ──► 05 merging ──► 06 analysis ──► 07 dashboard
                              data/interim/   data/processed/  data/processed/  outputs/        Streamlit
```

| Step | Folder | What it does | Output |
|---|---|---|---|
| 01 | `01_web_scraping/` | scrape motorcycle-taxi stands (BMA GIS), rail stations/lines (metro-map.net), malls, food places, bus stops (OSM) | `data/raw/{bma_win,metro_map,osm}/` |
| 02 | `02_taxi_yolo26_imgsz960/` | fine-tuned YOLO26s detects taxis in every image of every camera folder | `data/raw/taxi_pred/all_cameras_detections.csv` + `summary_per_camera.csv` |
| 03 | `03_data_cleansing/` | clean each dataset, drop duplicates / junk; taxi boxes → taxi count per image (0 if none), blank frames removed | `data/interim/` |
| 04 | `04_feature_extraction/` | what is near each camera: distances + counts within 300 m / 500 m / 1 km | `data/processed/camera_features.csv` |
| 05 | `05_data_merging/` | taxi counts + time features (hour, session, weekday/weekend) + camera features | `data/processed/taxi_panel.csv` |
| 06 | `06_regression_model_and_analysis/` | correlation, ANOVA, chi-square, regression, repeated over 19 time slices | `06_.../outputs/{tables,figures}/` |
| 07 | `07_visualization/` | interactive Streamlit dashboard (maps, heatmaps, time patterns, relationships) | — |

Each folder has its own README with details and results.

## Run it

```
python -m venv .venv
.venv\Scripts\activate            # Windows  (macOS / Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_pipeline.py            # steps 03 → 07 from the files already in data/raw/
python run_pipeline.py --all      # also re-scrape (01) and re-run YOLO (02)
python run_pipeline.py --list     # show the steps
python run_pipeline.py --from 05  # restart from a step
python run_pipeline.py --dashboard   # open the dashboard at the end
```

- **Step 02 (`--yolo`)** predicts **every camera folder** in `cctv_images/` (also the ones used for training) and writes the result straight to `data/raw/taxi_pred/`. Add a new camera folder and it is picked up automatically. Cameras already predicted with the same model are skipped. The previous detections file is kept once as `all_cameras_detections.previous.csv`.
  - *The current `all_cameras_detections.csv` was made by the YOLO team: model predictions for 94 cameras + hand labels for the 6 training cameras (`source` = model / manual). All current results use it. Running `--yolo` replaces it with model predictions for all 100 cameras.*
- **Step 01 (`--scrape`)** needs internet. **Step 02 (`--yolo`)** needs `pip install ultralytics`, the model `02_taxi_yolo26_imgsz960/weights/imgsz960/best.pt` and the images; a GPU is strongly recommended. When they are skipped, the pipeline checks that their outputs already exist and uses them.
- After every step the outputs are **checked** (file exists, row counts, unique keys, no missing coordinates, every detected box counted, no rows lost in the merge…). The run stops at the first failure and says which step to fix; `--from <step>` restarts there.
- Every run writes a full log to `logs/pipeline_<date>_<time>.log`.
- The first run of step 03 reads every image once to find blank frames (~15 min), then caches the result in `data/interim/taxi_pred/image_qc.csv`. Later runs take well under a minute.

Dashboard only: `cd 07_visualization && streamlit run app.py`.

## Data
| Source | What | Rows |
|---|---|---:|
| BMA CCTV (given) | 100 cameras, a frame every 10 min, 06:00–21:59 | 61,319 images |
| YOLO (94 cameras) + hand labels (6 training cameras) | taxi boxes | 32,085 |
| BMA GIS (scraped) | motorcycle-taxi stands with rider counts | 5,374 |
| metro-map.net (scraped) | rail stations / lines | 179 / 9 |
| OpenStreetMap (Overpass API) | malls, food places, bus stops, bus routes | 265 / 8,014 / 3,657 / 558 |

## Main findings
- Cameras **< 500 m from a metro station see ~1.8× more taxis** than cameras > 1 km away (0.68 vs 0.37 taxis per frame); station distance is the strongest and most consistent factor (ρ ≈ −0.39 in every time slice).
- Malls, motorcycle-taxi stands and food places are also linked to more taxis (ρ 0.22–0.28), but they cluster around stations, so their separate effect cannot be shown with 100 cameras. Bus stops show no relation.
- Taxis peak at **11:00–13:00** and drop after **18:00**; **weekday and weekend look the same**.

Details and limitations: `06_regression_model_and_analysis/README.md`.
