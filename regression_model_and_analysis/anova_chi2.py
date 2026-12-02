"""
ANOVA and Chi-square tests: does taxi presence differ between groups?

Two kinds of question, tested differently:

A) TIME - does the same camera see more taxis at some times than others?
   (session, day of week, weekday vs weekend)
   Each camera sees a different amount of road, so raw counts mostly measure the camera's view.
   To compare times fairly, every frame is divided by its camera's all-week average:
       relative_count = taxi_count / camera's mean taxi_count   (1.0 = normal for that camera)
   Tests on relative_count:  one-way ANOVA (F, eta^2) + Kruskal-Wallis (rank-based check).
   Chi-square on frames:      has_taxi (yes/no) x group, with Cramer's V as effect size.

B) LOCATION - do cameras in some kinds of places see more taxis?
   Cameras are put in groups by a feature (e.g. distance to station < 500 m / 500-1000 m / > 1 km)
   and their taxis_per_frame compared with one-way ANOVA + Kruskal-Wallis, repeated per time slice.
   Chi-square on frames: has_taxi x location group.

Note: with ~60,000 frames almost any difference is "significant" (p < 0.05). Look at the effect
size (eta^2, Cramer's V) to judge whether it matters: V ~0.1 small, ~0.3 medium, ~0.5 large.

Outputs (outputs/):
  tables/anova_time.csv, tables/chi2_time.csv, tables/time_group_means.csv
  tables/anova_location_by_slice.csv, tables/chi2_location_by_slice.csv, tables/location_group_means.csv
  figures/relative_taxis_by_hour.png, figures/relative_taxis_by_day.png
  figures/location_groups_all_week.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from analysis_utils import (BLUE, DAYTYPE_COLORS, ORANGE, SESSION_COLORS, TEXT2, build_slices, camera_table,
                            load_panel, save_fig, save_table)

# Location groups: feature -> (bin edges, labels)
LOCATION_GROUPS = {
    "dist_station_m": ([0, 500, 1000, np.inf], ["< 500 m", "500 m - 1 km", "> 1 km"]),
    "nearest_station_is_interchange": (None, None),          # already True / False
    "n_mall_1000m": ([-1, 0, 3, np.inf], ["0", "1-3", "4+"]),
    "n_food_500m": ([-1, 10, 40, np.inf], ["0-10", "11-40", "41+"]),
    "n_bus_stop_500m": ([-1, 5, 12, np.inf], ["0-5", "6-12", "13+"]),
    "n_win_500m": ([-1, 8, 18, np.inf], ["0-8", "9-18", "19+"]),
}


# ------------------------------------------------------------------ test helpers
def anova(groups: list[np.ndarray]) -> dict:
    groups = [g[~np.isnan(g)] for g in groups if len(g) > 1]
    if len(groups) < 2:
        return {}
    f, p = stats.f_oneway(*groups)
    h, p_kw = stats.kruskal(*groups)
    allv = np.concatenate(groups)
    ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
    ss_total = ((allv - allv.mean()) ** 2).sum()
    return {"n": len(allv), "k_groups": len(groups), "anova_F": round(f, 3), "anova_p": p,
            "eta_sq": round(ss_between / ss_total, 4) if ss_total else np.nan,
            "kruskal_H": round(h, 3), "kruskal_p": p_kw}


def chi2(df: pd.DataFrame, group: str) -> dict:
    tab = pd.crosstab(df[group], df["has_taxi"])
    if tab.shape[0] < 2 or tab.shape[1] < 2:
        return {}
    c, p, dof, _ = stats.chi2_contingency(tab)
    n = tab.to_numpy().sum()
    v = np.sqrt(c / (n * (min(tab.shape) - 1)))
    return {"n_frames": int(n), "chi2": round(c, 2), "dof": dof, "p": p, "cramers_v": round(v, 4)}


def location_group(cam: pd.DataFrame, feature: str) -> pd.Series:
    edges, labels = LOCATION_GROUPS[feature]
    if edges is None:
        return cam[feature].map({True: "interchange", False: "single line"})
    return pd.cut(cam[feature], edges, labels=labels).astype(str)


# ------------------------------------------------------------------ A) time
def time_tests(panel: pd.DataFrame) -> None:
    cam_mean = panel.groupby("camera_id")["taxi_count"].transform("mean")
    p = panel[cam_mean > 0].copy()                    # cameras that never saw a taxi have no "normal" level
    p["relative_count"] = p["taxi_count"] / cam_mean[cam_mean > 0]

    a_rows, c_rows, m_rows = [], [], []
    for factor in ["session", "day_label", "day_type", "hour"]:
        groups = [g["relative_count"].to_numpy() for _, g in p.groupby(factor)]
        a_rows.append({"factor": factor, **anova(groups)})
        c_rows.append({"factor": factor, **chi2(p, factor)})
        m = p.groupby(factor).agg(frames=("taxi_count", "size"), mean_taxis=("taxi_count", "mean"),
                                  mean_relative=("relative_count", "mean"), pct_with_taxi=("has_taxi", "mean"))
        m_rows.append(m.reset_index().rename(columns={factor: "group"}).assign(factor=factor))
    # session within weekday / weekend
    for dt in ["weekday", "weekend"]:
        q = p[p["day_type"] == dt]
        a_rows.append({"factor": f"session ({dt} only)",
                       **anova([g["relative_count"].to_numpy() for _, g in q.groupby("session")])})
        c_rows.append({"factor": f"session ({dt} only)", **chi2(q, "session")})

    save_table(pd.DataFrame(a_rows), "anova_time")
    save_table(pd.DataFrame(c_rows), "chi2_time")
    save_table(pd.concat(m_rows)[["factor", "group", "frames", "mean_taxis", "mean_relative", "pct_with_taxi"]]
               .round(4), "time_group_means")
    print(pd.DataFrame(a_rows)[["factor", "anova_F", "anova_p", "eta_sq"]].to_string(index=False))

    # Figure: relative taxi level by hour, weekday vs weekend
    fig, ax = plt.subplots(figsize=(9, 4.5))
    h = p.groupby(["day_type", "hour"])["relative_count"].mean().unstack(0)
    for dt in ["weekday", "weekend"]:
        ax.plot(h.index, h[dt], color=DAYTYPE_COLORS[dt], lw=2, marker="o", ms=4, label=dt)
        ax.annotate(dt, (h.index[-1], h[dt].iloc[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=TEXT2)
    ax.axhline(1, color=TEXT2, lw=1, ls="--")
    for name, (s, e) in {"morning": (6, 12), "afternoon": (12, 17), "evening": (17, 22)}.items():
        ax.text((s + e - 1) / 2, ax.get_ylim()[1], name, ha="center", va="bottom", color=TEXT2, fontsize=9)
    for x in [11.5, 16.5]:
        ax.axvline(x, color="#cccccc", lw=1)
    ax.set_xticks(range(6, 22))
    ax.set_xlabel("hour of day")
    ax.set_ylabel("taxis vs camera's own average (1 = average)")
    ax.set_title("Taxi level through the day (each camera relative to its own average)", loc="left", pad=18)
    ax.legend(loc="upper left")
    save_fig(fig, "relative_taxis_by_hour")

    # Figure: relative level by day
    fig, ax = plt.subplots(figsize=(8, 4))
    d = p.groupby(["date", "day_label", "day_type"])["relative_count"].mean().reset_index().sort_values("date")
    ax.bar(d["day_label"], d["relative_count"], color=[DAYTYPE_COLORS[t] for t in d["day_type"]], width=0.6)
    ax.axhline(1, color=TEXT2, lw=1, ls="--")
    for i, v in enumerate(d["relative_count"]):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=9, color=TEXT2)
    ax.set_ylabel("taxis vs camera's own average")
    ax.set_title("Taxi level by day (blue = weekday, orange = weekend)", loc="left")
    ax.grid(axis="x", visible=False)
    save_fig(fig, "relative_taxis_by_day")


# ------------------------------------------------------------------ B) location
def location_tests(panel: pd.DataFrame) -> None:
    a_rows, c_rows, m_rows = [], [], []
    for name, mask in build_slices(panel).items():
        cam = camera_table(panel, mask)
        frames = panel[mask]
        for feat in LOCATION_GROUPS:
            grp = location_group(cam, feat)
            groups = [cam.loc[grp == g, "taxis_per_frame"].to_numpy() for g in grp.dropna().unique()]
            a_rows.append({"slice": name, "feature": feat, **anova(groups)})
            fr = frames[["camera_id", "has_taxi"]].assign(group=frames["camera_id"].map(grp))
            c_rows.append({"slice": name, "feature": feat, **chi2(fr.dropna(), "group")})
            if name == "all_week":
                m = cam.groupby(grp)["taxis_per_frame"].agg(["size", "mean", "median"])
                m_rows.append(m.reset_index().rename(columns={feat: "group", "size": "n_cameras"})
                              .assign(feature=feat))
    a = pd.DataFrame(a_rows)
    save_table(a, "anova_location_by_slice")
    save_table(pd.DataFrame(c_rows), "chi2_location_by_slice")
    means = pd.concat(m_rows)
    means = means.rename(columns={means.columns[0]: "group"})[["feature", "group", "n_cameras", "mean", "median"]]
    save_table(means.round(4), "location_group_means")
    print(a[a["slice"] == "all_week"][["feature", "anova_F", "anova_p", "eta_sq", "kruskal_p"]].to_string(index=False))

    # Figure: camera taxis_per_frame by location group (all week), one panel per feature
    cam = camera_table(panel)
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, feat in zip(axes.flat, LOCATION_GROUPS):
        grp = location_group(cam, feat)
        order = list(LOCATION_GROUPS[feat][1] or ["single line", "interchange"])
        data = [cam.loc[grp == g, "taxis_per_frame"].to_numpy() for g in order]
        ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False,
                   boxprops={"facecolor": "#cce3fd", "edgecolor": BLUE}, medianprops={"color": BLUE, "lw": 2},
                   whiskerprops={"color": BLUE}, capprops={"color": BLUE})
        rng = np.random.default_rng(0)
        for i, d in enumerate(data, 1):
            ax.scatter(i + rng.uniform(-0.12, 0.12, len(d)), d, s=12, color=ORANGE, alpha=0.7, zorder=3)
        ax.set_xticks(range(1, len(order) + 1), [f"{g}\n(n={len(d)})" for g, d in zip(order, data)])
        r = a[(a["slice"] == "all_week") & (a["feature"] == feat)].iloc[0]
        ax.set_title(f"{feat}\nANOVA p={r['anova_p']:.3f}, Kruskal p={r['kruskal_p']:.3f}", fontsize=10)
        ax.set_ylabel("taxis per frame")
        ax.grid(axis="x", visible=False)
    fig.suptitle("Taxis per frame by location group (all week, 1 dot = 1 camera)", x=0.01, ha="left",
                 fontweight="bold")
    fig.tight_layout()
    save_fig(fig, "location_groups_all_week")


def run(panel: pd.DataFrame | None = None) -> None:
    print("\n=== anova / chi-square")
    panel = load_panel() if panel is None else panel
    time_tests(panel)
    location_tests(panel)


if __name__ == "__main__":
    run()
