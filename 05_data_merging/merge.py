"""
Merge the taxi counts with time features and the camera features.

Input : data/interim/taxi_pred/taxi_counts_clean.csv   1 row per usable image (03_data_cleansing/clean_taxi_pred.py)
        data/processed/camera_features.csv              1 row per camera (04_feature_extraction/)
Output: data/processed/taxi_panel.csv                   1 row per image = camera x 10-minute frame

Time features added:
  date, day_name, hour
  is_weekend          Saturday / Sunday
  day_type            "weekday" / "weekend"
  session             morning 06:00-11:59 | afternoon 12:00-16:59 | evening 17:00-21:59
"""
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

# Time sessions (the images cover 06:00-21:59)
SESSIONS = [("morning", 6, 12), ("afternoon", 12, 17), ("evening", 17, 22)]


def session_of(hour: int) -> str:
    for name, start, end in SESSIONS:
        if start <= hour < end:
            return name
    return "other"


def main() -> None:
    counts = pd.read_csv(DATA / "interim" / "taxi_pred" / "taxi_counts_clean.csv", parse_dates=["timestamp"])
    cams = pd.read_csv(DATA / "processed" / "camera_features.csv")

    ts = counts["timestamp"]
    counts["date"] = ts.dt.date.astype(str)
    counts["day_name"] = ts.dt.day_name()
    counts["hour"] = ts.dt.hour
    counts["is_weekend"] = ts.dt.dayofweek >= 5
    counts["day_type"] = counts["is_weekend"].map({True: "weekend", False: "weekday"})
    counts["session"] = counts["hour"].map(session_of)

    panel = counts.merge(cams, on="camera_id", how="left", validate="many_to_one")
    no_feat = panel["lat"].isna().sum()
    if no_feat:
        print(f"WARNING: {no_feat} rows have a camera_id with no camera features")
    panel = panel.drop(columns=["image_name"])

    out = DATA / "processed" / "taxi_panel.csv"
    panel.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"saved {len(panel)} rows x {panel.shape[1]} cols ({panel['camera_id'].nunique()} cameras) -> "
          f"{out.relative_to(DATA.parent)}")
    print(panel.groupby(["date", "day_name"]).size().to_string())


if __name__ == "__main__":
    main()
