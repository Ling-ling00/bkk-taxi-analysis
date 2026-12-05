# Data cleansing

Cleans each raw dataset **separately** (no merging yet): keeps only the columns the analysis can use, renames them consistently, and removes duplicate / invalid rows.

```
data/raw/      ──►  03_data_cleansing/  ──►  data/interim/
(as scraped)        clean_*.py            *_clean.csv  (1 file per dataset)
```

## How to run
```
cd 03_data_cleansing
python run_all.py          # clean the scraped data
python clean_taxi_pred.py  # clean the YOLO taxi counts (needs cctv_images/ the first time)
python clean_osm.py        # or one source at a time
```
Output folders are created automatically. CSVs are saved as `utf-8-sig` so Thai text opens correctly in Excel.

## Files

| Script | Input (`data/raw/`) | Output (`data/interim/`) |
|---|---|---|
| `clean_cctv.py` | `cctv/cctv_info.csv` | `cctv/cctv_clean.csv` |
| `clean_bma_win.py` | `bma_win/bma_win_raw.csv` | `bma_win/bma_win_clean.csv` |
| `clean_metro_map.py` | `metro_map/metro_stations_raw.csv`, `metro_lines_raw.csv` | `metro_map/metro_stations_clean.csv`, `metro_lines_clean.csv` |
| `clean_osm.py` | `osm/osm_malls_raw.csv`, `osm_restaurants_raw.csv`, `osm_bus_stops_raw.csv`, `osm_bus_routes_raw.csv` | `osm/malls_clean.csv`, `restaurants_clean.csv`, `bus_stops_clean.csv`, `bus_routes_clean.csv` |
| `clean_taxi_pred.py` | `taxi_pred/all_cameras_detections.csv` + the images in `cctv_images/` | `taxi_pred/taxi_counts_clean.csv`, `taxi_pred/image_qc.csv` |
| `clean_utils.py` | — | shared helpers: paths, Bangkok bounding box, distance-based duplicate removal, row-count logging, save |
| `run_all.py` | — | runs all of the above |

All cleaned point datasets use the same coordinate column names: **`lat`, `lon`**.

## Summary

| Dataset | Raw rows | Clean rows | Raw cols | Clean cols |
|---|---:|---:|---:|---:|
| CCTV cameras | 100 | 100 | 9 | 8 |
| BMA motorcycle taxi stands | 5,374 | 5,352 | 19 | 7 |
| Metro stations | 179 | 179 | 15 | 9 |
| Metro lines | 9 | 9 | 12 | 6 |
| OSM malls | 265 | 234 | 156 | 8 |
| OSM restaurants | 8,014 | 7,974 | 379 | 9 |
| OSM bus stops | 3,657 | 3,620 | 94 | 9 |
| OSM bus routes | 558 | 557 | 65 | 9 |
| Taxi counts (per image) | 32,085 boxes | 60,815 frames (100 cameras) | 11 | 7 |

---

## What was done to each dataset

### CCTV cameras — `cctv_clean.csv`
**Kept:** `camera_id, location, location_detail, location_en, location_detail_en, lat, lon, image_count`

| Step | Rows |
|---|---|
| raw | 100 |
| duplicate `camera_id` | -0 |
| missing / out-of-Bangkok coordinates | -0 |

- Renamed `latitude, longitude` → `lat, lon`.
- `location_en` / `location_detail_en` = "connect BMAcctv" (4–5 cameras) is a placeholder, not an English name → set to empty.
- **Dropped column:** `ip_address` (internal camera network address, not useful and shouldn't be shared).

### BMA motorcycle taxi stands — `bma_win_clean.csv`
**Kept:** `win_id, name, district, n_riders, status, lat, lon`

| Step | Rows |
|---|---|
| raw | 5,374 |
| empty records (no name and no district) | -11 |
| missing / out-of-Bangkok coordinates | -11 |
| exact duplicates (same name + same point) | -0 |
| **clean** | **5,352** |

- Renamed `OBJECTID → win_id`, `NAME → name`, `DISTRICT → district`, `RIDER → n_riders`, `STATUS → status`.
- **Coordinates:** used `geom_lat/geom_lon` (the point drawn on the BMA map). The typed-in `LAT/LON/COOR` columns disagree with it in 77 rows, so they were dropped.
- **Out-of-Bangkok:** 7 stands have typos in their coordinates (e.g. "วีเทรน, ดอนเมือง" at lat 13.08, lon 100.03, far outside Bangkok), and 4 have no coordinates.
- `status` converted to True/False (raw had `TRUE`, `FALSE` and one `1`). The meaning of FALSE is not documented by BMA, so these rows are **kept**; filter later if needed.
- ~87 groups of stands share exactly the same point but have **different names and rider counts** (e.g. "หน้าวัดหัวกระบือ" and "สามแยกหัวกระบือ"). They look like separate stands placed at the same pin, so they are **kept**.
- **Dropped columns:** `COOR, LAT, LON` (duplicates of the geometry), `FARE_LINK, IMAGE_LINK, DETAIL` (Google Drive links), `JOIN_COUNT, TARGET_FID` (GIS processing leftovers), `ADMIN_BMA...AREA` (100% empty), `SITE` (86% empty, inconsistent values like "/"), `source, scraped_at`.

### Metro stations — `metro_stations_clean.csv`
**Kept:** `station_id, station_name, lat, lon, line_ids, line_codes, line_names, n_lines, is_interchange`

- No duplicates or missing coordinates (179 → 179).
- Stations just outside Bangkok (Nonthaburi, Samut Prakan) are **kept**: cameras near the border can still be close to them.
- **Dropped columns:** `station_index` (just the row number), `search_keys`, `detail` (100% empty), `url`, `source`, `scraped_at`.

### Metro lines — `metro_lines_clean.csv`
**Kept:** `line_id, line_code, line_name, type, color, path_latlon_json`

- No duplicates (9 → 9). `path_latlon_json` is kept for drawing the lines on maps.
- **Dropped columns:** `text_color`, `url`, `n_segments`, `n_vertices`, `source`, `scraped_at`.

### OSM malls — `malls_clean.csv`
**Kept:** `osm_type, osm_id, name, name_en, category, approx_area_m2, lat, lon`

| Step | Rows |
|---|---|
| raw | 265 |
| duplicate OSM element / outside Bangkok | -0 |
| unnamed (can't verify they are malls) | -11 |
| mis-tagged shops (manual list) | -5 |
| points inside another mall's outline | -12 |
| same name within 300 m (keep largest) | -3 |
| **clean** | **234** |

- **Coordinates fixed:** 87% of malls are mapped as building outlines, which have a bounding box but no `lat/lon` in the raw file. `lat/lon` is filled with the **bounding-box center**.
- **Mis-tagged shops** (`shop=department_store` that are not malls, checked by hand): a glass company, a ring repair shop, Jing Shop, chơ Cuo Tua, Office Depot (Homepro Rama 9 is kept as a mall). The list is `MALL_MISTAGGED` in `clean_osm.py`.
- **Points inside another mall:** shops/zones inside a mall would double-count it, e.g. Zen, MUJI, Groove and Hug Thai Zone inside centralwOrld, Tokyu inside MBK, Robinson inside Central Rama 9, plus malls mapped both as a point and an outline (Market Place Dusit, Rain Hill). The check uses the mall's bounding box.
- **Same name within 300 m:** one mall split into several buildings or mapped twice (Terminal 21 ×2, วีมาร์เก็ต ×3). The largest is kept. Same name far apart (two "Big C", two "Robinson") = different branches, kept.
- `name` = `tag:name`, or `tag:name:th` if empty. `category` = `mall` or `department_store`.
- **Dropped columns:** ~140 `tag:*` columns (address, website, wikidata, opening hours…), bounding box, `osm_url`, `osm_version`, `osm_timestamp`, `n_tags`, `source`, `scraped_at`.

### OSM restaurants — `restaurants_clean.csv`
**Kept:** `osm_type, osm_id, name, name_en, category, cuisine, brand, lat, lon`

| Step | Rows |
|---|---|
| raw | 8,014 |
| duplicate OSM element / outside Bangkok | -0 |
| closed places (`abandoned` / `disused` / `demolished` = yes) | -7 |
| same name within 30 m (chains: 15 m) | -33 |
| **clean** | **7,974** |

- **Coordinates fixed:** 20% are building outlines without `lat/lon` → bounding-box center (same as malls).
- **Duplicates:** the same restaurant is often mapped both as a point and as its building, usually 0–20 m apart. Same normalized name within **30 m** → keep the row with the most tags.
  - **Chains** (`brand` set) use **15 m**, because two real branches can be close (two KFCs 28 m and 40 m apart, two Starbucks ~45 m apart are kept).
  - **Generic names** ("Street food", "Street Restaurants", "ร้านอาหาร"…) are never merged: they are different stalls. The list is `GENERIC_NAMES` in `clean_osm.py`.
  - **Unnamed places (1,859) are kept**: they are still food places (often street food).
- `category` = `restaurant`, `cafe`, `fast_food`, `food_court` or `ice_cream`. `cuisine` and `brand` are kept for possible features (type of food, chain or not).
- **Dropped columns:** ~360 `tag:*` columns, bounding box, OSM metadata, `source`, `scraped_at`.

### OSM bus stops — `bus_stops_clean.csv`
**Kept:** `osm_id, name, name_en, shelter, route_refs, route_rel_ids, n_routes, lat, lon`

| Step | Rows |
|---|---|
| raw | 3,657 |
| duplicate OSM element / outside Bangkok | -0 |
| merge duplicate points of the same stop (< ~15 m) | -37 |
| **clean** | **3,620** |

- **Duplicates:** one physical stop is often mapped twice (the stop pole + the stop position on the road). The scraper grouped points < ~15 m apart in `near_duplicate_group`. One row per group is kept (preferring the one with a name and the most routes), and the **routes of all points in the group are combined**, then `n_routes` is recounted.
- **Dropped columns:** bounding box (100% empty for points), ~75 `tag:*` columns (bench, bin, lit…), `near_duplicate_group`, OSM metadata, `source`, `scraped_at`.

### OSM bus routes — `bus_routes_clean.csv`
**Kept:** `osm_id, ref, name, network, operator, from, to, n_stop_members, n_way_members`

- Dropped 1 placeholder route named "Bus line XY: from => to" (editor template text that was never filled in). 558 → 557.
- One row per OSM relation. Most bus lines have **2 relations** (one per direction), so count unique `ref` for the number of lines.
- **Dropped columns:** `osm_version`, `osm_timestamp` (100% empty), ~45 `tag:*` columns, `source`, `scraped_at`.

### Taxi detections — `taxi_counts_clean.csv`
**One row per usable CCTV image:** `camera_id, timestamp, taxi_count, has_taxi, mean_conf, source, image_name`

Input: `data/raw/taxi_pred/all_cameras_detections.csv`, **one row per taxi box**, written by `run_pipeline.py --yolo` (step 02). The script works with any set of cameras: it uses every camera in the file. The current file (from the YOLO team) contains:
- `source = model`: YOLO detections for the **94** cameras the model was run on (29,497 boxes)
- `source = manual`: hand labels for the **6** cameras used to train the model, 11, 18, 26, 251, 619, 1408 (2,588 boxes)

An image with **0 taxis does not appear in it**, and neither does a **blank / no-signal frame**. These two must be treated differently: 0 taxis is a real observation (keep it, count = 0), a blank frame is no observation (drop it). So the script lists every image in `cctv_images/` and checks each one for blank frames:

| Step | Frames |
|---|---|
| every image of the 100 cameras | 61,319 |
| unreadable images | -0 |
| blank / no-signal frames | -504 |
| missing timestamp / duplicate camera + time | -0 |
| **clean** | **60,815** |

- **Blank check = the YOLO pipeline's own rule** (`02_taxi_yolo26_imgsz960/pipeline/infer.py`): grayscale std < 6.0 or fewer than 12 gray levels (thresholds from its `config.yaml`).
- **Checked against the YOLO run's per-camera summary** (`data/raw/taxi_pred/summary_per_camera.csv` if present, otherwise the YOLO team's `summary_all_cameras.csv`): frame count and taxi total are identical for **all 100 cameras**, and all 32,085 boxes are matched to an image.
- `taxi_count` = number of boxes in the image (0 if none); `has_taxi` = `taxi_count > 0`; `mean_conf` = average box confidence (empty for 0 taxis and for manual labels); `source` = `model` / `manual`.
- **Hand-labelled cameras:** frames with no labelled box count as 0 taxis, the same as the YOLO team's own summary (every frame of those cameras was labelled).
- **`image_qc.csv` is a cache** of the image check (status of every image). Reading ~61,000 images takes ~15 min, so it is done once; delete the file to redo it. Teammates without the images can still run the script as long as this file is present. `--max-seconds N` stops the check early and the next run continues where it stopped.
- If `all_cameras_detections.csv` is missing, the script falls back to the older `all_predictions.csv` (94 cameras).

---

## Known issues left for the next steps
- **Bus route numbers:** `route_refs` mixes the old and new Bangkok numbering for the same line (e.g. `34` and `34 (1-3)`), so `n_routes` can count one line twice. Normalize before using it as a feature.
- **Bus stops without routes:** ~20% of stops have `n_routes = 0`. In most cases this means OSM is incomplete, not that no bus stops there. Consider also using "number of stops nearby".
- **BMA `status`:** meaning of FALSE is unknown, so those rows are kept.
- **Mall "inside" check** uses bounding boxes, not exact outlines, so a point right next to an L-shaped mall could be dropped by mistake. Checked by hand for the 12 dropped points: all were real shops/zones inside malls or duplicates.
