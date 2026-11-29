"""
Clean the CCTV camera list.

Input : data/raw/cctv/cctv_info.csv
Output: data/interim/cctv/cctv_clean.csv   (1 row per camera)
"""
import pandas as pd

from clean_utils import RAW, Steps, in_bangkok, save

KEEP = ["camera_id", "location", "location_detail", "location_en", "location_detail_en",
        "lat", "lon", "image_count"]


def clean_cctv() -> pd.DataFrame:
    print("\n=== cctv")
    df = pd.read_csv(RAW / "cctv" / "cctv_info.csv")
    steps = Steps("cctv", df)

    df = df.rename(columns={"latitude": "lat", "longitude": "lon"})
    # "connect BMAcctv" is a placeholder, not a real English location name
    for c in ["location_en", "location_detail_en"]:
        df.loc[df[c].str.strip().eq("connect BMAcctv"), c] = pd.NA

    df = steps.add("drop duplicate camera_id", df.drop_duplicates("camera_id"))
    df = steps.add("drop rows with no / out-of-Bangkok coordinates", df[in_bangkok(df["lat"], df["lon"])])

    df = df[KEEP].sort_values("camera_id")
    save(df, "cctv", "cctv_clean")
    return df


if __name__ == "__main__":
    clean_cctv()
