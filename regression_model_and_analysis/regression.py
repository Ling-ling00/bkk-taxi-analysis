"""
Regression: how much do the location features explain taxi presence, together?

Correlation looks at one feature at a time; features overlap (busy areas have stations AND malls
AND restaurants). Regression estimates each feature's effect while holding the others fixed.

1) Camera-level OLS, repeated for every time slice
     y = log(1 + taxis_per_frame) of each camera in that slice
     X = MODEL_FEATURES (one per place type), standardized (z-scores) so coefficients are comparable:
         coefficient = change in log(1 + taxis per frame) for +1 standard deviation of the feature
     Robust (HC3) standard errors. Also reports R^2 and VIF (overlap between features).

2) Frame-level Poisson GLM (all frames)
     taxi_count ~ location features + session + day_type + session x day_type
     Standard errors clustered by camera (frames from the same camera are not independent).
     exp(coefficient) = rate ratio, e.g. 1.20 = 20 % more taxis per frame.

Outputs (outputs/):
  tables/ols_by_slice.csv            slice x feature: coef, std_err, p, + n_cameras, r2, adj_r2
  tables/ols_vif.csv
  tables/poisson_frame_model.csv     coef, rate_ratio, 95% CI, p
  figures/ols_coefficients_by_slice.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

from analysis_utils import (BLUE, MODEL_FEATURES, ORANGE, TEXT2, build_slices, camera_table, load_panel,
                            save_fig, save_table)

NICE = {"log_dist_station": "distance to station (log)", "station_interchange": "nearest station is interchange",
        "n_bus_stop_500m": "bus stops within 500 m", "n_win_500m": "motorcycle-taxi stands within 500 m",
        "n_mall_1000m": "malls within 1 km", "n_food_500m": "food places within 500 m"}


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean()) / df.std(ddof=0)


def ols_slice(cam: pd.DataFrame, name: str) -> list[dict]:
    X = sm.add_constant(zscore(cam[MODEL_FEATURES].astype(float)))
    y = np.log1p(cam["taxis_per_frame"])
    fit = sm.OLS(y, X).fit(cov_type="HC3")
    return [{"slice": name, "feature": f, "coef": fit.params[f], "std_err": fit.bse[f], "p": fit.pvalues[f],
             "n_cameras": int(fit.nobs), "r2": fit.rsquared, "adj_r2": fit.rsquared_adj}
            for f in MODEL_FEATURES]


def run(panel: pd.DataFrame | None = None) -> pd.DataFrame:
    print("\n=== regression")
    panel = load_panel() if panel is None else panel
    slices = build_slices(panel)

    # 1) OLS per slice
    rows = []
    for name, mask in slices.items():
        rows += ols_slice(camera_table(panel, mask), name)
    ols = pd.DataFrame(rows)
    save_table(ols.round(5), "ols_by_slice")
    cam = camera_table(panel)
    Xv = sm.add_constant(cam[MODEL_FEATURES].astype(float))
    vif = pd.DataFrame({"feature": MODEL_FEATURES,
                        "VIF": [round(variance_inflation_factor(Xv.values, i + 1), 2) for i in range(len(MODEL_FEATURES))]})
    save_table(vif, "ols_vif")
    wk = ols[ols["slice"] == "all_week"]
    print(f"OLS all week: n={wk['n_cameras'].iat[0]}, R2={wk['r2'].iat[0]:.3f}, adj R2={wk['adj_r2'].iat[0]:.3f}")
    print(wk[["feature", "coef", "p"]].round(4).to_string(index=False))
    print(vif.to_string(index=False))

    # Figure: coefficient +- 95% CI per feature, for the main slices
    show = ["all_week", "morning", "afternoon", "evening", "weekday", "weekend"]
    colors = {"all_week": "#191919", "morning": BLUE, "afternoon": ORANGE, "evening": "#00b894",
              "weekday": "#6a4ce2", "weekend": "#ee7fac"}
    fig, ax = plt.subplots(figsize=(10, 6.5))
    offsets = np.linspace(-0.3, 0.3, len(show))
    for off, s in zip(offsets, show):
        d = ols[ols["slice"] == s].set_index("feature").loc[MODEL_FEATURES]
        y = np.arange(len(MODEL_FEATURES)) + off
        ax.errorbar(d["coef"], y, xerr=1.96 * d["std_err"], fmt="o", ms=6, color=colors[s], lw=1.5,
                    capsize=0, label=f"{s} (R²={d['r2'].iat[0]:.2f})")
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_yticks(range(len(MODEL_FEATURES)), [NICE[f] for f in MODEL_FEATURES])
    ax.invert_yaxis()
    ax.set_xlabel("effect of +1 SD of the feature on log(1 + taxis per frame)  (95% CI)")
    ax.set_title("Camera-level regression: effect of each feature, holding the others fixed", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8.5, ncol=3)
    ax.grid(axis="y", visible=False)
    save_fig(fig, "ols_coefficients_by_slice")

    # 2) Poisson on all frames, SE clustered by camera
    p = panel.dropna(subset=MODEL_FEATURES).copy()
    z = zscore(p.drop_duplicates("camera_id").set_index("camera_id")[MODEL_FEATURES].astype(float))
    p = p.drop(columns=MODEL_FEATURES).join(z, on="camera_id")
    formula = ("taxi_count ~ " + " + ".join(MODEL_FEATURES) +
               " + C(session, Treatment('morning')) * C(day_type, Treatment('weekday'))")
    fit = smf.glm(formula, data=p, family=sm.families.Poisson()).fit(
        cov_type="cluster", cov_kwds={"groups": p["camera_id"]})
    ci = fit.conf_int()
    pois = pd.DataFrame({"term": fit.params.index, "coef": fit.params.values, "rate_ratio": np.exp(fit.params.values),
                         "rr_ci_low": np.exp(ci[0].values), "rr_ci_high": np.exp(ci[1].values),
                         "p": fit.pvalues.values})
    pois["n_frames"] = int(fit.nobs)
    pois["n_cameras"] = p["camera_id"].nunique()
    save_table(pois.round(5), "poisson_frame_model")
    print(pois[["term", "rate_ratio", "p"]].round(4).to_string(index=False))
    return ols


if __name__ == "__main__":
    run()
