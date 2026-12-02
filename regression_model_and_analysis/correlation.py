"""
Correlation between taxi presence and what is near each camera, repeated for every time slice.

For each slice (all week, each day, each session, weekday/weekend, weekday/weekend x session):
  * aggregate to 1 row per camera: taxis_per_frame = average number of taxis in a frame
  * correlate taxis_per_frame with every camera feature
      Spearman rho (main: ranks, robust to skew and outliers) + Pearson r, each with a p-value

Outputs (outputs/):
  tables/correlation_by_slice.csv          slice x feature: n_cameras, spearman_rho, spearman_p, pearson_r, pearson_p
  tables/feature_correlation_matrix.csv    feature x feature Spearman (all week) - check for overlapping features
  tables/camera_rate_by_slice.csv          taxis_per_frame of each camera in each slice
  figures/corr_heatmap_by_slice.png        Spearman rho, features x slices (* p<0.05, ** p<0.01, *** p<0.001)
  figures/feature_correlation_matrix.png
  figures/camera_rank_stability.png        are the same cameras busy on every day / in every session?
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis_utils import (DIVERGING, FEATURES, TEXT, build_slices, camera_table, load_panel, save_fig,
                            save_table, stars)

LABELS = {  # short readable names for the figures
    "dist_station_m": "distance to station", "n_station_1000m": "stations within 1 km",
    "nearest_station_is_interchange": "nearest station is interchange",
    "dist_bus_stop_m": "distance to bus stop", "n_bus_stop_500m": "bus stops within 500 m",
    "n_bus_routes_500m": "bus routes within 500 m", "dist_win_m": "distance to motorcycle-taxi stand",
    "n_win_500m": "motorcycle-taxi stands within 500 m", "n_win_riders_500m": "motorcycle-taxi riders within 500 m",
    "dist_mall_m": "distance to mall", "n_mall_1000m": "malls within 1 km", "mall_area_1000m_m2": "mall area within 1 km",
    "dist_food_m": "distance to food place", "n_food_500m": "food places within 500 m",
    "n_restaurant_500m": "restaurants within 500 m", "n_cafe_500m": "cafes within 500 m",
    "n_fast_food_500m": "fast food within 500 m", "taxis_per_frame": "TAXIS PER FRAME",
}


def correlate(cam: pd.DataFrame, slice_name: str) -> list[dict]:
    rows = []
    y = cam["taxis_per_frame"]
    for f in FEATURES:
        x = cam[f].astype(float)
        ok = x.notna() & y.notna()
        rho, p_s = stats.spearmanr(x[ok], y[ok])
        r, p_p = stats.pearsonr(x[ok], y[ok])
        rows.append({"slice": slice_name, "feature": f, "n_cameras": int(ok.sum()),
                     "spearman_rho": round(rho, 3), "spearman_p": p_s, "pearson_r": round(r, 3), "pearson_p": p_p})
    return rows


def heatmap(ax, values: pd.DataFrame, annot: pd.DataFrame | None = None, vmax: float = 1.0):
    im = ax.imshow(values.to_numpy(dtype=float), cmap=DIVERGING, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(values.shape[1]), values.columns, rotation=45, ha="right")
    ax.set_yticks(range(values.shape[0]), values.index)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if annot is not None:
        for i in range(values.shape[0]):
            for j in range(values.shape[1]):
                ax.text(j, i, annot.iat[i, j], ha="center", va="center", fontsize=7.5, color=TEXT)
    return im


def run(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    print("\n=== correlation")
    panel = load_panel() if panel is None else panel
    slices = build_slices(panel)

    rows, rates = [], {}
    for name, mask in slices.items():
        cam = camera_table(panel, mask)
        rates[name] = cam["taxis_per_frame"]
        rows += correlate(cam, name)
    res = pd.DataFrame(rows)
    save_table(res, "correlation_by_slice")
    rate_tbl = pd.DataFrame(rates)
    save_table(rate_tbl.round(4), "camera_rate_by_slice", index=True)

    # Heatmap: features x slices
    rho = res.pivot(index="feature", columns="slice", values="spearman_rho").loc[FEATURES, list(slices)]
    pv = res.pivot(index="feature", columns="slice", values="spearman_p").loc[FEATURES, list(slices)]
    annot = rho.map(lambda v: f"{v:.2f}") + pv.map(stars)
    rho.index = [LABELS[f] for f in rho.index]
    fig, ax = plt.subplots(figsize=(15, 7.5))
    im = heatmap(ax, rho, annot, vmax=0.6)
    for x in [0.5, 7.5, 10.5, 12.5]:  # separators: week | days | sessions | day type | day type x session
        ax.axvline(x, color="white", lw=3)
    n = res.loc[res["slice"] == "all_week", "n_cameras"].max()
    ax.set_title(f"Spearman correlation: camera features vs taxis per frame ({n} cameras)", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.6, label="Spearman rho")
    save_fig(fig, "corr_heatmap_by_slice")

    # Feature x feature matrix (all week)
    cam = camera_table(panel)
    cols = FEATURES + ["taxis_per_frame"]
    m = cam[cols].astype(float).corr(method="spearman")
    save_table(m.round(3), "feature_correlation_matrix", index=True)
    m.index = m.columns = [LABELS[c] for c in cols]
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = heatmap(ax, m, m.map(lambda v: f"{v:.1f}"))
    ax.set_title("Spearman correlation between features (all week)", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.6)
    save_fig(fig, "feature_correlation_matrix")

    # Do the same cameras stay busy? correlation of camera rates between days / sessions
    keep = [c for c in rate_tbl.columns if c not in ("all_week",) and "-" not in c]
    stab = rate_tbl[keep].corr(method="spearman")
    fig, ax = plt.subplots(figsize=(8.5, 7))
    im = heatmap(ax, stab, stab.map(lambda v: f"{v:.2f}"))
    ax.set_title("Camera taxi rate: rank correlation between time slices", loc="left")
    fig.colorbar(im, ax=ax, shrink=0.6)
    save_fig(fig, "camera_rank_stability")

    top = res[res["slice"] == "all_week"].sort_values("spearman_p").head(6)
    print(top[["feature", "spearman_rho", "spearman_p"]].to_string(index=False))
    return res


if __name__ == "__main__":
    run()
