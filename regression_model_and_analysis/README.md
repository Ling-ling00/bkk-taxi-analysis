# Regression model and analysis

How does taxi presence at the 94 CCTV cameras relate to transit, malls and restaurants, and does that change over time?

```
data/processed/taxi_panel.csv  ──►  run_all.py  ──►  outputs/tables/*.csv
(57,172 frames, 94 cameras)         correlation.py     outputs/figures/*.png
                                    anova_chi2.py
                                    regression.py
```

## How to run
```
cd regression_model_and_analysis
pip install pandas numpy scipy statsmodels matplotlib
python run_all.py            # or run one script: python correlation.py
```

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

**Reading the numbers:** with 57,172 frames almost every frame-level test is "significant". Judge by the **effect size**: Cramér's V (~0.1 small, ~0.3 medium, ~0.5 large) and η² (~0.01 small, ~0.06 medium, ~0.14 large). With 94 cameras, |ρ| ≈ 0.20 is needed for p < 0.05.

---

## Results

### 1. Being near a metro station is the clearest location effect
`figures/corr_heatmap_by_slice.png`, `tables/correlation_by_slice.csv`

| Feature (all week) | Spearman ρ | p |
|---|---:|---:|
| stations within 1 km | **+0.42** | < 0.001 |
| distance to station | **−0.42** | < 0.001 |
| distance to mall | −0.33 | 0.001 |
| distance to motorcycle-taxi stand | −0.30 | 0.004 |
| mall area within 1 km | +0.28 | 0.005 |
| motorcycle-taxi stands within 500 m | +0.28 | 0.006 |
| food places within 500 m | +0.23 | 0.03 |
| bus stops within 500 m | +0.01 | 0.9 |
| nearest station is interchange | +0.06 | 0.6 |

Grouped (`figures/location_groups_all_week.png`): cameras **< 500 m from a station** see **0.68 taxis per frame** on average (median 0.55), cameras **> 1 km away 0.35** (median 0.23). ANOVA p = 0.002, Kruskal p = 0.001, **η² = 0.13 (medium–large)**. Chi-square on frames: V = 0.16.

Motorcycle-taxi stands (19+ within 500 m: 0.69 vs 0–8: 0.40, ANOVA p = 0.046) are the only other grouping with p < 0.05. Malls (p = 0.14), food (p = 0.23), bus stops (p = 0.22) and interchange (p = 0.94) are not significant as groups.

### 2. Together, only station distance stays significant
`figures/ols_coefficients_by_slice.png`, `tables/ols_by_slice.csv`, `tables/poisson_frame_model.csv`

- **OLS (all week, 94 cameras): R² = 0.19** (adj. 0.13). Distance to station (log) is the only significant feature: −0.069 per SD, p = 0.02. Malls, motorcycle-taxi stands and food places point in the positive direction but are not significant once station distance is in the model. Busy areas have all of them at once, and station distance carries most of the signal.
- **Poisson (all frames):** +1 SD in log distance to station → **0.80× taxis** (20 % fewer, p = 0.009). No other location feature is significant.
- VIF ≤ 2.3: the 6 features do not overlap too much to estimate.
- **R² ≈ 0.15–0.20 in every slice:** location explains about a fifth of the difference between cameras. Most of the rest is likely **the camera itself** (how much road it sees, zoom, angle, road type), which is not in the data.

### 3. Time: strong pattern within the day, no weekday/weekend difference
`figures/relative_taxis_by_hour.png`, `figures/relative_taxis_by_day.png`, `tables/anova_time.csv`, `tables/chi2_time.csv`

| Session | Taxis vs camera's own average | Frames with a taxi |
|---|---:|---:|
| morning 06–12 | 1.01× | 35.8 % |
| afternoon 12–17 | **1.23×** | **41.6 %** |
| evening 17–22 | **0.70×** | **26.4 %** |

- Session: ANOVA F = 332, p < 0.001; Chi-square V = 0.13; Poisson: afternoon **1.22×**, evening **0.68×** vs morning (both p < 0.001). Peak at **11:00–13:00**, lowest at **19:00–21:00**.
- **Weekday vs weekend: no real difference.** 1.01× vs 0.98× (ANOVA p = 0.06, Chi-square p = 0.12, V = 0.007; Poisson weekend 0.98×, p = 0.47). The daily curve has the same shape on both (session × day type interaction p > 0.7).
- **Day of week:** all days are within ±7 % of the average (Chi-square p = 0.22, V = 0.01).

### 4. The location pattern is stable across days and sessions
`figures/camera_rank_stability.png`, `tables/camera_rate_by_slice.csv`

- The same cameras are busy in every slice: the rank correlation of camera taxi rates between any two days or sessions is **≥ 0.79**.
- Correlation with station distance is between **−0.38 and −0.43 in all 19 slices**. The relationships do **not** change much by day.
- Possible small differences (not tested formally; with 94 cameras such differences in ρ are within noise):
  - **mall area within 1 km** relates more strongly in the **afternoon/evening** (ρ 0.31–0.36; weekday-evening 0.39) than in the **morning** (0.20; weekend-morning 0.15). This fits people leaving malls later in the day.
  - **food places** relate most in the **weekend morning** (0.27) and least in the **evening** (0.17).

---

## Limitations (put these in the report)
- **Evening drop may partly be the model, not the taxis.** After sunset (~18:30) the average YOLO confidence falls from ~0.73 to ~0.70 (19:00–20:00), so taxis are probably missed more in the dark. Ask the model team for test recall by hour (the labelled cameras include evening frames) before reading 0.70× as "fewer taxis".
- **Camera view is a hidden confounder.** A camera over a wide 8-lane road sees more cars than one on a side street, wherever it is. The time analysis handles this (each camera vs its own average); the location analysis cannot.
- **94 of 100 cameras.** The 6 training cameras are missing until `05_predict.py --include-labeled` is rerun. Then rerun `clean_taxi_pred.py` → `merge.py` → `run_all.py`.
- **One week only** (25–31 Aug 2026), so "weekday vs weekend" is 5 days vs 2 days.
- **Many tests.** 17 features × 19 slices = 323 correlations; ~16 would reach p < 0.05 by chance. Trust patterns that hold across slices (station, motorcycle-taxi stands, malls), not a single star.
- **Taxis visible ≠ taxi demand.** A frame counts taxis passing or waiting, not passengers getting in.
- Straight-line distances and uneven OSM coverage (see `feature_extraction/README.md`).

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
