"""
Shared pieces for the analysis scripts.

  load_panel()                 data/processed/taxi_panel.csv (1 row per camera x 10-minute frame)
  SLICES                       the time windows every analysis is repeated on:
                                 all_week | each day | morning / afternoon / evening |
                                 weekday / weekend | weekday-morning ... weekend-evening
  camera_table(panel, mask)    1 row per camera for one slice: taxis_per_frame, pct_frames_with_taxi + features
  FEATURES / MODEL_FEATURES    camera features used in correlation / regression
  save_table(), save_fig()     write into outputs/tables/ and outputs/figures/
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
TABLES = HERE / "outputs" / "tables"
FIGURES = HERE / "outputs" / "figures"

MIN_FRAMES = 10  # a camera needs at least this many frames in a slice to be used for that slice

# Camera features tested in the correlation analysis (one row each in the heatmaps)
FEATURES = [
    "dist_station_m", "n_station_1000m", "nearest_station_is_interchange",
    "dist_bus_stop_m", "n_bus_stop_500m", "n_bus_routes_500m",
    "dist_win_m", "n_win_500m", "n_win_riders_500m",
    "dist_mall_m", "n_mall_1000m", "mall_area_1000m_m2",
    "dist_food_m", "n_food_500m", "n_restaurant_500m", "n_cafe_500m", "n_fast_food_500m",
]
# One feature per place type for the regression (the others are strongly correlated with these)
MODEL_FEATURES = ["log_dist_station", "station_interchange", "n_bus_stop_500m", "n_win_500m",
                  "n_mall_1000m", "n_food_500m"]

# Colors (reference palette from the dataviz skill)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
SESSION_COLORS = {"morning": BLUE, "afternoon": ORANGE, "evening": AQUA}
DAYTYPE_COLORS = {"weekday": BLUE, "weekend": ORANGE}
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1757ac", "#84b9f3", "#efefef", "#f39a9a", "#c92a2b"])

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
    "ytick.color": TEXT2, "axes.titlecolor": TEXT, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "legend.frameon": False, "figure.dpi": 110, "savefig.dpi": 150,
    "savefig.bbox": "tight",
})


def load_panel() -> pd.DataFrame:
    p = pd.read_csv(DATA / "processed" / "taxi_panel.csv", parse_dates=["timestamp"])
    p["log_dist_station"] = np.log10(p["dist_station_m"])
    p["station_interchange"] = p["nearest_station_is_interchange"].astype(int)
    p["day_label"] = pd.to_datetime(p["date"]).dt.strftime("%a %d")   # e.g. "Tue 25"
    return p


def build_slices(panel: pd.DataFrame) -> dict[str, pd.Series]:
    """name -> boolean mask over the panel rows. Order = order of the heatmap columns."""
    s = {"all_week": pd.Series(True, index=panel.index)}
    for d in sorted(panel["date"].unique()):
        s[pd.Timestamp(d).strftime("%a %d")] = panel["date"] == d
    for name in ["morning", "afternoon", "evening"]:
        s[name] = panel["session"] == name
    for name in ["weekday", "weekend"]:
        s[name] = panel["day_type"] == name
    for dt in ["weekday", "weekend"]:
        for ses in ["morning", "afternoon", "evening"]:
            s[f"{dt}-{ses}"] = (panel["day_type"] == dt) & (panel["session"] == ses)
    return s


SLICE_GROUPS = {  # used to draw separators / pick subsets in figures
    "week": ["all_week"],
    "day": None,  # filled from the data (7 day labels)
    "session": ["morning", "afternoon", "evening"],
    "day_type": ["weekday", "weekend"],
    "day_type x session": [f"{d}-{s}" for d in ["weekday", "weekend"] for s in ["morning", "afternoon", "evening"]],
}


def camera_table(panel: pd.DataFrame, mask: pd.Series | None = None) -> pd.DataFrame:
    """Aggregate frames to 1 row per camera for one slice."""
    p = panel if mask is None else panel[mask]
    agg = p.groupby("camera_id").agg(frames=("taxi_count", "size"),
                                     taxis_per_frame=("taxi_count", "mean"),
                                     pct_frames_with_taxi=("has_taxi", "mean"))
    agg = agg[agg["frames"] >= MIN_FRAMES]
    feats = panel.drop_duplicates("camera_id").set_index("camera_id")[
        FEATURES + ["log_dist_station", "station_interchange", "location"]]
    return agg.join(feats)


def save_table(df: pd.DataFrame, name: str, index: bool = False) -> Path:
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"{name}.csv"
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


def save_fig(fig, name: str) -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    return path


def stars(p: float) -> str:
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""
