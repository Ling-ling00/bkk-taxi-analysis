"""
Build a table of what is near each CCTV camera (1 row per camera).

Input : data/interim/  (output of 03_data_cleansing/)
          cctv/cctv_clean.csv
          metro_map/metro_stations_clean.csv
          osm/bus_stops_clean.csv, osm/malls_clean.csv, osm/restaurants_clean.csv
          bma_win/bma_win_clean.csv
Output: data/processed/camera_features.csv

For every camera and every place type (metro station, bus stop, motorcycle taxi stand, mall,
food place) it computes:
  dist_<type>_m           distance in metres to the nearest one
  n_<type>_<r>m           how many are within r metres (r = RADII)
plus a few extra features per type (nearest station name / interchange, mall area, rider counts...).

How to run:  python build_camera_features.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
IN = DATA / "interim"
OUT = DATA / "processed"

RADII = [300, 500, 1000]  # metres


# ------------------------------------------------------------------ helpers
def distance_matrix(cams: pd.DataFrame, places: pd.DataFrame) -> np.ndarray:
    """Haversine distance in metres, shape (n_cameras, n_places)."""
    lat1 = np.radians(cams["lat"].to_numpy())[:, None]
    lon1 = np.radians(cams["lon"].to_numpy())[:, None]
    lat2 = np.radians(places["lat"].to_numpy())[None, :]
    lon2 = np.radians(places["lon"].to_numpy())[None, :]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def basic_features(cams: pd.DataFrame, places: pd.DataFrame, name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """dist_<name>_m + n_<name>_<r>m for every radius. Also returns the distance matrix for extras."""
    d = distance_matrix(cams, places)
    f = pd.DataFrame(index=cams.index)
    f[f"dist_{name}_m"] = d.min(axis=1).round(1)
    for r in RADII:
        f[f"n_{name}_{r}m"] = (d <= r).sum(axis=1)
    return f, d


def read(path: str) -> pd.DataFrame:
    return pd.read_csv(IN / path, low_memory=False)


# ------------------------------------------------------------------ one function per place type
def metro_station_features(cams: pd.DataFrame) -> pd.DataFrame:
    st = read("metro_map/metro_stations_clean.csv")
    f, d = basic_features(cams, st, "station")
    nearest = st.iloc[d.argmin(axis=1)].reset_index(drop=True)
    nearest.index = cams.index
    f["nearest_station_id"] = nearest["station_id"]
    f["nearest_station_name"] = nearest["station_name"]
    f["nearest_station_lines"] = nearest["line_codes"]
    f["nearest_station_is_interchange"] = nearest["is_interchange"]
    return f




def bus_stop_features(cams: pd.DataFrame) -> pd.DataFrame:
    stops = read("osm/bus_stops_clean.csv")
    f, d = basic_features(cams, stops, "bus_stop")
    # Number of different bus routes (OSM relations) stopping within 500 m.
    # Note: one line can be 2 relations (one per direction / old + new number), see README.
    rel_sets = stops["route_rel_ids"].fillna("").map(lambda s: set(s.split("|")) - {""}).to_numpy()
    f["n_bus_routes_500m"] = [len(set().union(*rel_sets[row <= 500])) if (row <= 500).any() else 0 for row in d]
    return f


def win_features(cams: pd.DataFrame) -> pd.DataFrame:
    win = read("bma_win/bma_win_clean.csv")
    f, d = basic_features(cams, win, "win")
    riders = win["n_riders"].fillna(0).to_numpy()
    for r in [500]:
        f[f"n_win_riders_{r}m"] = ((d <= r) * riders).sum(axis=1).astype(int)
    return f


def mall_features(cams: pd.DataFrame) -> pd.DataFrame:
    malls = read("osm/malls_clean.csv")
    f, d = basic_features(cams, malls, "mall")
    nearest = malls.iloc[d.argmin(axis=1)].reset_index(drop=True)
    nearest.index = cams.index
    f["nearest_mall_name"] = nearest["name"]
    f["nearest_mall_area_m2"] = nearest["approx_area_m2"]
    area = malls["approx_area_m2"].fillna(0).to_numpy()  # malls mapped only as a point have no area
    f["mall_area_1000m_m2"] = ((d <= 1000) * area).sum(axis=1).round()
    return f


def food_features(cams: pd.DataFrame) -> pd.DataFrame:
    """All food places (restaurant, cafe, fast food, food court, ice cream) + a split by type at 500 m."""
    food = read("osm/restaurants_clean.csv")
    f, d = basic_features(cams, food, "food")
    within = d <= 500
    for cat in ["restaurant", "cafe", "fast_food"]:
        f[f"n_{cat}_500m"] = (within & (food["category"] == cat).to_numpy()).sum(axis=1)
    return f


# ------------------------------------------------------------------ main
FEATURES = [metro_station_features, bus_stop_features, win_features,
            mall_features, food_features]


def main() -> None:
    cams = read("cctv/cctv_clean.csv")[["camera_id", "location", "location_en", "lat", "lon"]]
    table = cams.copy()
    for fn in FEATURES:
        print(f"  {fn.__name__}")
        table = table.join(fn(cams))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "camera_features.csv"
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"saved {len(table)} cameras x {table.shape[1]} columns -> {path.relative_to(DATA.parent)}")


if __name__ == "__main__":
    main()
