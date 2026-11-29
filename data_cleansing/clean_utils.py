"""
Shared helpers for the cleaning scripts (clean_*.py).

  RAW / CLEAN               input folder data/raw/, output folder data/interim/
  Steps                     records how many rows each cleaning step removed (printed at the end)
  in_bangkok(lat, lon)      True for points inside a box around Bangkok
  bbox_center(df)           fill missing lat/lon from the bounding-box center (OSM buildings)
  drop_near_duplicates(...) drop rows with the same name within N metres of each other
  save(df, folder, name)    write data/interim/<folder>/<name>.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
CLEAN = DATA / "interim"

# Box around Bangkok province (with a small margin). Points outside are typos in the source.
BKK_LAT = (13.45, 14.00)
BKK_LON = (100.30, 100.98)


class Steps:
    """Keep track of row counts through the cleaning steps."""

    def __init__(self, name: str, df: pd.DataFrame):
        self.name = name
        self.rows = [("raw", len(df))]

    def add(self, label: str, df: pd.DataFrame) -> pd.DataFrame:
        before = self.rows[-1][1]
        self.rows.append((label, len(df)))
        print(f"  {label:<55} {before:>6} -> {len(df):<6} (-{before - len(df)})")
        return df


def in_bangkok(lat: pd.Series, lon: pd.Series) -> pd.Series:
    return lat.between(*BKK_LAT) & lon.between(*BKK_LON)


def bbox_center(df: pd.DataFrame) -> pd.DataFrame:
    """OSM buildings (way/relation) come with a bounding box but no point: use the box center."""
    df = df.copy()
    df["lat"] = df["lat"].fillna((df["bbox_minlat"] + df["bbox_maxlat"]) / 2)
    df["lon"] = df["lon"].fillna((df["bbox_minlon"] + df["bbox_maxlon"]) / 2)
    return df


def haversine_m(lat1, lon1, lat2, lon2):
    """Distance in metres between points (works on numpy arrays)."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6_371_000 * 2 * np.arcsin(np.sqrt(a))


def drop_near_duplicates(df: pd.DataFrame, key: str, radius_m: float, priority: list[str] | None = None,
                         ascending: list[bool] | None = None) -> pd.DataFrame:
    """Rows with the same `key` (e.g. normalized name) closer than `radius_m` are one place.

    Within each group the rows are sorted by `priority` and the first one is kept; any later row
    within `radius_m` of a kept row is dropped. Rows with an empty key are never dropped.
    """
    if priority:
        df = df.sort_values(priority, ascending=ascending if ascending is not None else True)
    keep = pd.Series(True, index=df.index)
    for _, g in df[df[key].notna()].groupby(key):
        if len(g) < 2:
            continue
        kept_lat, kept_lon = [], []
        for idx, lat, lon in zip(g.index, g["lat"].to_numpy(), g["lon"].to_numpy()):
            if kept_lat and (haversine_m(lat, lon, np.array(kept_lat), np.array(kept_lon)) < radius_m).any():
                keep[idx] = False
            else:
                kept_lat.append(lat)
                kept_lon.append(lon)
    return df[keep].sort_index()


def norm_name(s: pd.Series) -> pd.Series:
    """Lower-case, trim and collapse spaces so 'Big C ' and 'big  c' match."""
    return s.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


def save(df: pd.DataFrame, folder: str, name: str) -> Path:
    out = CLEAN / folder
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"  saved {len(df)} rows x {df.shape[1]} cols -> {path.relative_to(DATA.parent)}")
    return path
