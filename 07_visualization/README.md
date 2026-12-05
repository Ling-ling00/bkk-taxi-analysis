# Visualization — interactive map & explorer (Streamlit)

An interactive app to explore **where and when taxis gather** at the 100 CCTV cameras, together with metro stations, malls, food places, motorcycle-taxi stands and bus stops.

## How to run
```
pip install -r requirements.txt
cd 07_visualization
streamlit run app.py
```
It opens in the browser at http://localhost:8501. The base map (CARTO light) needs an internet connection; everything else is read from the project's own files:

| File | Made by |
|---|---|
| `data/processed/taxi_panel.csv` | `05_data_merging/merge.py` |
| `data/interim/metro_map/*`, `osm/*`, `bma_win/*` | `03_data_cleansing/` |
| `06_regression_model_and_analysis/outputs/tables/correlation_by_slice.csv` | `06_regression_model_and_analysis/` (optional) |

## What's in it

**Sidebar filters** (apply to every tab): day type, session (morning 06–12 / afternoon 12–17 / evening 17–22), hour range, days. The header shows the average taxis per frame, % of frames with a taxi, cameras near vs far from stations, and the busiest camera for the current filters.

| Tab | Shows |
|---|---|
| 🗺️ **Map** | Two view modes. **Overlay:** heatmap A + heatmap B on one map, each in its own color; where the colors mix, both are dense. **Side by side:** two maps, each with its own heatmap and dots, to compare their shapes. A shared **Zoom to area** picker (whole city, Siam/Pratunam, Sukhumvit, Silom, Chatuchak, Ratchada) puts both maps on the same place. Heatmap layers: *taxis* (camera rate spread over the area) or any place type. Optional dots per place type, **metro lines** in their real colors, cameras (bigger & darker = more taxis per frame), 500 m rings. Below the map an **overlap score** (Spearman ρ) says how similar the two chosen layers are. Hover anything for details. |
| ⏱️ **Time patterns** | Taxi level through the day (each camera vs its own average) for weekday vs weekend, an **hour × day heatmap**, and the session comparison. |
| 📈 **What relates to taxis** | Scatter of each camera's taxis per frame vs one place feature with a smoothed trend and Spearman ρ, a plain-language verdict, and a **ρ heatmap per time slice** showing whether the relation changes by day / session. |
| 📷 **Camera explorer** | Pick a camera: zoomed map of everything within 1 km (500 m / 1 km rings), its numbers (nearest station, malls, food, stands, bus stops) and its hourly taxi profile vs all cameras. |

## Overlap score
How alike two layers are in space (Spearman rank correlation, −1 to 1):
- **Taxis vs a place type:** each camera's taxis per frame vs the number of those places within 1 km of it (follows the sidebar filters).
- **Two place types:** their counts on a ~1 km grid over Bangkok (cells where at least one of them exists).

With all filters on: taxis vs metro stations **+0.39**, malls +0.25, moto-taxi stands +0.20, food places +0.16, bus stops −0.07. Malls vs food places +0.40.

## Design choices
- **Colors:** taxi amount (a magnitude) uses one blue scale, light → dark. Place types (identities) each have one fixed color: stations violet, malls orange, food aqua, moto-taxi stands yellow, bus stops pink. Metro lines keep their official colors. Every color is named in a legend, so nothing relies on color alone.
- **Fair time comparison:** the time charts divide each frame by its camera's own average, so a camera over a big road doesn't dominate.
- Everything has hover tooltips; filters are in one place (the sidebar).

## Notes
- Built for Streamlit ≥ 1.50 (uses `width="stretch"`). Tested with Streamlit 1.65–1.68, pydeck 0.9, Altair 6.
- Data are loaded once and cached; changing filters is instant.
- The evening dip may partly be detection, not fewer taxis (YOLO confidence drops after sunset); see `06_regression_model_and_analysis/README.md`.
