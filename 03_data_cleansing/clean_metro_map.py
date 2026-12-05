"""
Clean the rail transit data from metro-map.net.

Input : data/raw/metro_map/metro_stations_raw.csv, metro_lines_raw.csv
Output: data/interim/metro_map/metro_stations_clean.csv   (1 row per station)
        data/interim/metro_map/metro_lines_clean.csv      (1 row per line)
"""
import pandas as pd

from clean_utils import RAW, Steps, save

STATION_KEEP = ["station_id", "station_name", "lat", "lon", "line_ids", "line_codes", "line_names",
                "n_lines", "is_interchange"]
LINE_KEEP = ["line_id", "line_code", "line_name", "type", "color", "path_latlon_json"]


def clean_metro_stations() -> pd.DataFrame:
    print("\n=== metro_stations")
    df = pd.read_csv(RAW / "metro_map" / "metro_stations_raw.csv")
    steps = Steps("metro_stations", df)
    df = steps.add("drop duplicate station_id", df.drop_duplicates("station_id"))
    df = steps.add("drop rows with no coordinates", df.dropna(subset=["lat", "lon"]))
    # Stations just outside Bangkok (Nonthaburi, Samut Prakan) are kept on purpose:
    # cameras near the border can still be close to them.
    df = df[STATION_KEEP]
    save(df, "metro_map", "metro_stations_clean")
    return df


def clean_metro_lines() -> pd.DataFrame:
    print("\n=== metro_lines")
    df = pd.read_csv(RAW / "metro_map" / "metro_lines_raw.csv")
    steps = Steps("metro_lines", df)
    df = steps.add("drop duplicate line_id", df.drop_duplicates("line_id"))
    df = df[LINE_KEEP]
    save(df, "metro_map", "metro_lines_clean")
    return df


if __name__ == "__main__":
    clean_metro_stations()
    clean_metro_lines()
