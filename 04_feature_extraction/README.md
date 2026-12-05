# Feature extraction — what is near each camera

Builds **one row per CCTV camera** describing its surroundings: how far the nearest metro station, bus stop, motorcycle taxi stand, mall and food place are, and how many of each are within 300 m / 500 m / 1 km.

```
data/interim/*_clean.csv  ──►  build_camera_features.py  ──►  data/processed/camera_features.csv
(output of 03_data_cleansing/)                                   100 cameras x 37 columns
```

This table does not change over time. Later it will be joined to the YOLO taxi counts (`camera_id, timestamp, taxi_count`) on **`camera_id`**.

## How to run
```
cd 04_feature_extraction
python build_camera_features.py
```
Needs only `pandas` and `numpy`. Run `03_data_cleansing/run_all.py` first.

## How it works
- **Distances** are straight-line (haversine) distances in **metres** between the camera and each place, not walking or driving distance.
- For each place type, one function computes a camera × place distance matrix, then:
  - `dist_<type>_m` = smallest distance (the nearest one)
  - `n_<type>_<r>m` = number of places with distance ≤ r, for r = 300, 500, 1000
- The radii are set in `RADII` at the top of the script.

## Columns

### Camera
| Column | Meaning |
|---|---|
| `camera_id` | key for joining with the taxi counts |
| `location`, `location_en` | camera location name (Thai / English) |
| `lat`, `lon` | camera position |

### Metro (from metro-map.net)
Only **stations** are used: passengers can get on and off only at a station, so being close to the track itself does not create taxi demand.

| Column | Meaning |
|---|---|
| `dist_station_m` | distance to the nearest metro station |
| `n_station_300m / 500m / 1000m` | stations within the radius |
| `nearest_station_id`, `nearest_station_name` | which station is nearest |
| `nearest_station_lines` | line code(s) of that station, e.g. `S`, `BL`, `S\|SL` |
| `nearest_station_is_interchange` | True if that station serves 2+ lines (usually busier) |

### Bus (from OpenStreetMap)
| Column | Meaning |
|---|---|
| `dist_bus_stop_m` | distance to the nearest bus stop |
| `n_bus_stop_300m / 500m / 1000m` | bus stops within the radius |
| `n_bus_routes_500m` | number of **different** bus routes (OSM relations) stopping within 500 m. A route counted at several stops is counted once. |

### Motorcycle taxi stands (from BMA GIS)
| Column | Meaning |
|---|---|
| `dist_win_m` | distance to the nearest motorcycle taxi stand |
| `n_win_300m / 500m / 1000m` | stands within the radius |
| `n_win_riders_500m` | total registered riders at stands within 500 m |

### Malls (from OpenStreetMap)
| Column | Meaning |
|---|---|
| `dist_mall_m` | distance to the nearest mall / department store (to its center point) |
| `n_mall_300m / 500m / 1000m` | malls within the radius |
| `nearest_mall_name`, `nearest_mall_area_m2` | nearest mall and its approximate footprint area |
| `mall_area_1000m_m2` | total footprint area of malls within 1 km (big malls count more than small ones) |

### Food places (from OpenStreetMap)
| Column | Meaning |
|---|---|
| `dist_food_m` | distance to the nearest food place (restaurant, cafe, fast food, food court, ice cream) |
| `n_food_300m / 500m / 1000m` | all food places within the radius |
| `n_restaurant_500m`, `n_cafe_500m`, `n_fast_food_500m` | split by type within 500 m |

## Quick look at the result (100 cameras)
| Feature | Median | Max |
|---|---:|---:|
| `dist_station_m` | 736 m | 8,356 m |
| `dist_bus_stop_m` | 85 m | 1,537 m |
| `dist_win_m` | 54 m | 794 m |
| `dist_mall_m` | 636 m | 2,334 m |
| `n_food_500m` | 21.5 | 253 |
| `n_bus_routes_500m` | 21 | 116 |

## Checks done
- Nearest-station distance matches an independent plain-Python haversine for 15 random cameras (difference < 0.5 m).
- Counts always grow with the radius (300 m ≤ 500 m ≤ 1 km) for every place type.
- Spot checks look right: the 3 Ratchada–Sutthisan cameras are 25–41 m from Sutthisan MRT, and the Mitr Samphan (Pratunam) camera has 26 malls within 1 km.

## Things to keep in mind
- **Straight-line distance:** a mall 300 m away across a canal or an expressway can be much further by road.
- **Mall distance is to the mall's center**, so for a very large mall the entrance can be closer than `dist_mall_m` says.
- **`n_bus_routes_500m` can over-count lines**: in OSM one bus line is often 2 relations (one per direction, or old + new number). Use it to compare cameras, not as an exact number of lines.
- **OSM coverage is uneven**: central Bangkok is mapped in more detail than the outskirts, so food and bus stop counts are likely too low for outer cameras.
- **No missing values** except `location_en` (5 cameras, placeholder removed in cleaning) and `nearest_mall_area_m2` (5 cameras whose nearest mall is mapped only as a point, so it has no area).
- **Correlated features:** counts at 300 m, 500 m and 1 km of the same type are strongly correlated. Pick one radius per type, or reduce them, before the regression.
