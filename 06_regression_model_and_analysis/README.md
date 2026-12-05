# Regression model and analysis

How does taxi presence at the 100 CCTV cameras relate to transit, malls and restaurants, and does that change over time?

```
data/processed/taxi_panel.csv  ──►  run_all.py  ──►  outputs/tables/*.csv
(60,815 frames, 100 cameras)        correlation.py     outputs/figures/*.png
                                    anova_chi2.py
                                    regression.py
```

## How to run
```
cd 06_regression_model_and_analysis
pip install pandas numpy scipy statsmodels matplotlib
python run_all.py            # or run one script: python correlation.py
```
Or as part of the whole pipeline: `python run_pipeline.py` from the project root.

## Data
- **100 cameras**, 25–31 Aug 2026, 06:00–21:59, one frame every 10 minutes, 60,815 usable frames.
- Taxi counts: **YOLO detections for 94 cameras** + **hand labels for the 6 cameras used to train the model** (11, 18, 26, 251, 619, 1408). The `source` column in `taxi_panel.csv` says which.

## Time slices
Every location analysis is repeated on **19 slices** (`build_slices` in `analysis_utils.py`):

| Group | Slices |
|---|---|
| whole week | `all_week` |
| each day | Tue 25, Wed 26, Thu 27, Fri 28, Sat 29, Sun 30, Mon 31 |
| time session | morning (06–12), afternoon (12–17), evening (17–22) |
| day type | weekday, weekend |
| day type x session | weekday-morning … weekend-evening |

For a slice, frames are averaged per camera: **`taxis_per_frame`** = average number of taxis visible in one frame (a camera needs ≥ 10 frames in the slice).

## Methods

| Script | Question | Method |
|---|---|---|
| `correlation.py` | Which features go together with more taxis? Does that differ by day / session? | **Spearman ρ** (main; ranks, robust to outliers) and Pearson r between each camera feature and `taxis_per_frame`, for every slice. Plus a feature × feature matrix (overlap check). |
| `anova_chi2.py` (time) | Does the same camera see more taxis at some times? | Counts divided by the camera's own average (removes "how much road the camera sees"). **One-way ANOVA** + Kruskal–Wallis on that, and **Chi-square** of has-taxi (yes/no) × session / day / day type / hour, with Cramér's V. |
| `anova_chi2.py` (location) | Do cameras in some kinds of places see more taxis? | Cameras grouped by a feature (e.g. station < 500 m / 500 m–1 km / > 1 km). **ANOVA** + Kruskal–Wallis on `taxis_per_frame`, and **Chi-square** has-taxi × group. Per slice. |
| `regression.py` | Which features matter when looked at together? | **OLS** per slice: log(1 + taxis_per_frame) ~ 6 standardized features (one per place type), robust SE. **Poisson GLM** on all frames: taxi_count ~ features + session × day type, SE clustered by camera. |

**Reading the numbers:** with 60,815 frames almost every frame-level test is "significant". Judge by the **effect size**: Cramér's V (~0.1 small, ~0.3 medium, ~0.5 large) and η² (~0.01 small, ~0.06 medium, ~0.14 large). With 100 cameras, |ρ| ≈ 0.20 is needed for p < 0.05.

---

## Results

### 1. Being near a metro station is the clearest location effect
`figures/corr_heatmap_by_slice.png`, `tables/correlation_by_slice.csv`

| Feature (all week) | Spearman ρ | p |
|---|---:|---:|
| stations within 1 km | **+0.39** | < 0.001 |
| distance to station | **−0.39** | < 0.001 |
| distance to mall | −0.34 | < 0.001 |
| mall area within 1 km | +0.28 | 0.004 |
| motorcycle-taxi stands within 500 m | +0.26 | 0.008 |
| distance to motorcycle-taxi stand | −0.26 | 0.009 |
| malls within 1 km | +0.25 | 0.01 |
| food places within 500 m | +0.22 | 0.03 |
| bus stops within 500 m | −0.02 | 0.9 |
| nearest station is interchange | +0.02 | 0.8 |

Grouped (`figures/location_groups_all_week.png`): cameras **< 500 m from a station** see **0.68 taxis per frame** on average (median 0.52), cameras **> 1 km away 0.37** (median 0.24). ANOVA p = 0.004, Kruskal p < 0.001, **η² = 0.11 (medium)**. Chi-square on frames: V = 0.15.

Motorcycle-taxi stands (19+ within 500 m: 0.71 vs 0–8: 0.43, ANOVA p = 0.047) are the only other grouping with p < 0.05. Malls (p = 0.09), food (p = 0.13), bus stops (p = 0.42) and interchange (p = 0.80) are not significant as groups.

### 2. Together, station distance carries most of the signal
`figures/ols_coefficients_by_slice.png`, `tables/ols_by_slice.csv`, `tables/poisson_frame_model.csv`

- **Poisson (all frames, SE clustered by camera):** +1 SD in log distance to station → **0.83× taxis** (17 % fewer, **p = 0.03**). No other location feature is significant.
- **OLS (all week, 100 cameras): R² = 0.16** (adj. 0.11). Distance to station (log) has the largest effect (−0.059 per SD) but is now borderline (p = 0.052). Malls and motorcycle-taxi stands point in the positive direction but are not significant once station distance is in the model: busy areas have all of them at once.
- VIF ≤ 2.3: the 6 features do not overlap too much to estimate.
- **R² ≈ 0.13–0.18 in every slice:** location explains about a sixth of the difference between cameras. Most of the rest is likely **the camera itself** (how much road it sees, zoom, angle, road type), which is not in the data.

### 3. Time: strong pattern within the day, almost no weekday/weekend difference
`figures/relative_taxis_by_hour.png`, `figures/relative_taxis_by_day.png`, `tables/anova_time.csv`, `tables/chi2_time.csv`

| Session | Taxis vs camera's own average | Frames with a taxi |
|---|---:|---:|
| morning 06–12 | 1.01× | 36.1 % |
| afternoon 12–17 | **1.24×** | **42.1 %** |
| evening 17–22 | **0.71×** | **26.7 %** |

- Session: ANOVA F = 362, p < 0.001; Chi-square V = 0.13; Poisson: afternoon **1.21×**, evening **0.68×** vs morning (both p < 0.001). Peak at **11:00–13:00**, lowest at **19:00–21:00**.
- **Weekday vs weekend: no meaningful difference.** 1.01× vs 0.98×. The ANOVA is just under 0.05 (p = 0.04) only because of the 60,815 frames; the effect is tiny (η² = 0.0001), the Chi-square is not significant (p = 0.06, V = 0.008) and neither is the Poisson model (weekend 0.95×, p = 0.20). The daily curve has the same shape on both (session × day type interaction p > 0.6).
- **Day of week:** all days are within ±6 % of the average (Chi-square p = 0.15, V = 0.01).

### 4. The location pattern is stable across days and sessions
`figures/camera_rank_stability.png`, `tables/camera_rate_by_slice.csv`

- The same cameras are busy in every slice: the rank correlation of camera taxi rates between any two days or sessions is **≥ 0.80**.
- Correlation with station distance is between **−0.35 and −0.41 in all 19 slices**. The relationships do **not** change much by day.
- Possible small differences (not tested formally; with 100 cameras such differences in ρ are within noise):
  - **mall area within 1 km** relates more strongly in the **afternoon/evening** (ρ 0.31–0.37; weekday-evening 0.39) than in the **morning** (0.20; weekend-morning 0.16). This fits people leaving malls later in the day.
  - **food places** relate most in the **weekend morning** (0.27) and least in the **evening** (0.18).

---

## Limitations (put these in the report)
- **Two counting methods.** 94 cameras are counted by YOLO, the 6 training cameras by hand. Hand labels are likely a bit more complete than the model (which misses some taxis), so those 6 cameras may look slightly busier. Filter `source == "model"` to check that a result does not depend on them.
- **Evening drop may partly be the model, not the taxis.** After sunset (~18:30) the average YOLO confidence falls from ~0.73 (noon) to ~0.70 (19:00–20:00), so taxis are probably missed more in the dark. Ask the model team for test recall by hour before reading 0.71× as "fewer taxis".
- **Camera view is a hidden confounder.** A camera over a wide 8-lane road sees more cars than one on a side street, wherever it is. The time analysis handles this (each camera vs its own average); the location analysis cannot.
- **One week only** (25–31 Aug 2026), so "weekday vs weekend" is 5 days vs 2 days.
- **Many tests.** 17 features × 19 slices = 323 correlations; ~16 would reach p < 0.05 by chance. Trust patterns that hold across slices (station, motorcycle-taxi stands, malls), not a single star.
- **Taxis visible ≠ taxi demand.** A frame counts taxis passing or waiting, not passengers getting in.
- Straight-line distances and uneven OSM coverage (see `04_feature_extraction/README.md`).

## Outputs
| File | Content |
|---|---|
| `tables/correlation_by_slice.csv` | slice × feature: n, Spearman ρ / p, Pearson r / p |
| `tables/feature_correlation_matrix.csv` | feature × feature Spearman (all week) |
| `tables/camera_rate_by_slice.csv` | taxis per frame of each camera in each slice |
| `tables/anova_time.csv`, `chi2_time.csv`, `time_group_means.csv` | time tests and group means |
| `tables/anova_location_by_slice.csv`, `chi2_location_by_slice.csv`, `location_group_means.csv` | location group tests per slice |
| `tables/ols_by_slice.csv`, `ols_vif.csv` | camera-level regression per slice |
| `tables/poisson_frame_model.csv` | frame-level Poisson: rate ratios + 95 % CI |
| `figures/corr_heatmap_by_slice.png` | Spearman ρ, features × 19 slices |
| `figures/feature_correlation_matrix.png` | overlap between features |
| `figures/camera_rank_stability.png` | are the same cameras busy in every slice |
| `figures/relative_taxis_by_hour.png`, `relative_taxis_by_day.png` | time pattern |
| `figures/location_groups_all_week.png` | taxis per frame by location group (box + dots) |
| `figures/ols_coefficients_by_slice.png` | regression coefficients with 95 % CI |
