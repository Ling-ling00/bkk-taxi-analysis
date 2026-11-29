"""
Clean the BMA motorcycle taxi stands (win).

Input : data/raw/bma_win/bma_win_raw.csv
Output: data/interim/bma_win/bma_win_clean.csv   (1 row per stand)
"""
import pandas as pd

from clean_utils import RAW, Steps, in_bangkok, norm_name, save

KEEP = ["win_id", "name", "district", "n_riders", "status", "lat", "lon"]


def clean_bma_win() -> pd.DataFrame:
    print("\n=== bma_win")
    df = pd.read_csv(RAW / "bma_win" / "bma_win_raw.csv")
    steps = Steps("bma_win", df)

    # geom_lat/geom_lon = the point drawn on the BMA map. LAT/LON/COOR are typed-in copies that
    # sometimes disagree (77 rows), so the map geometry is used.
    df = df.rename(columns={"OBJECTID": "win_id", "NAME": "name", "DISTRICT": "district",
                            "RIDER": "n_riders", "STATUS": "status",
                            "geom_lat": "lat", "geom_lon": "lon"})
    df["name"] = df["name"].str.strip()
    df["district"] = df["district"].str.strip()
    df["status"] = df["status"].astype(str).str.upper().map({"TRUE": 1, "1": 1, "FALSE": 0})
    df["n_riders"] = df["n_riders"].astype("Int64")

    df = steps.add("drop empty records (no name and no district)",
                   df[df["name"].notna() | df["district"].notna()])
    df = steps.add("drop rows with no / out-of-Bangkok coordinates", df[in_bangkok(df["lat"], df["lon"])])
    df["_key"] = norm_name(df["name"]) + "|" + df["lat"].round(5).astype(str) + "|" + df["lon"].round(5).astype(str)
    df = steps.add("drop exact duplicates (same name + same point)", df.drop_duplicates("_key"))

    df = df[KEEP].sort_values("win_id")
    save(df, "bma_win", "bma_win_clean")
    return df


if __name__ == "__main__":
    clean_bma_win()
