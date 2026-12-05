"""
Bangkok taxi presence — interactive map & explorer (Streamlit).

    cd 07_visualization
    streamlit run app.py

Reads only files already produced by the pipeline:
  data/processed/taxi_panel.csv                 taxi count per camera x 10-minute frame (+ camera features)
  data/interim/metro_map/*_clean.csv            metro stations + line shapes
  data/interim/osm/*_clean.csv                  malls, food places, bus stops
  data/interim/bma_win/bma_win_clean.csv        motorcycle taxi stands
  06_regression_model_and_analysis/outputs/tables  correlation results (optional)
"""
from __future__ import annotations

import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TABLES = ROOT / "06_regression_model_and_analysis" / "outputs" / "tables"

st.set_page_config(page_title="Bangkok taxi presence", page_icon="🚕", layout="wide")

# ------------------------------------------------------------------ colors
# Cameras = magnitude -> one sequential hue (blue, light -> dark).
# Place types = identity -> fixed categorical hues (never reused for magnitude).
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
PLACE_TYPES = {  # key: (label, hex)
    "station": ("Metro stations", "#6a4ce2"),
    "mall": ("Malls", "#f47230"),
    "food": ("Food places", "#00b894"),
    "win": ("Motorcycle-taxi stands", "#f2a600"),
    "bus": ("Bus stops", "#ee7fac"),
}
SESSIONS = ["morning", "afternoon", "evening"]
SESSION_HOURS = {"morning": "06–12", "afternoon": "12–17", "evening": "17–22"}


def hex_rgb(h: str, a: int = 255) -> list[int]:
    h = h.lstrip("#")
    return [int(h[i:i + 2], 16) for i in (0, 2, 4)] + [a]


def ramp_for(hex_color: str, n: int = 6) -> list[list[int]]:
    """Single-hue sequential ramp from near-white to the given color (for density heatmaps)."""
    end = np.array(hex_rgb(hex_color)[:3], dtype=float)
    start = np.array([245, 245, 245], dtype=float)
    return [list((start + (end - start) * t).astype(int)) + [int(60 + 195 * t)] for t in np.linspace(0.15, 1, n)]


# ------------------------------------------------------------------ data
@st.cache_data(show_spinner="Loading data…")
def load():
    panel = pd.read_csv(DATA / "processed" / "taxi_panel.csv", parse_dates=["timestamp"])
    panel["day_label"] = panel["timestamp"].dt.strftime("%a %d %b")
    places = {
        "station": pd.read_csv(DATA / "interim" / "metro_map" / "metro_stations_clean.csv")
                     .rename(columns={"station_name": "name"}).assign(detail=lambda d: "lines: " + d["line_codes"]),
        "mall": pd.read_csv(DATA / "interim" / "osm" / "malls_clean.csv")
                  .assign(detail=lambda d: d["category"].str.replace("_", " ")),
        "food": pd.read_csv(DATA / "interim" / "osm" / "restaurants_clean.csv")
                  .assign(detail=lambda d: d["category"].str.replace("_", " ")),
        "win": pd.read_csv(DATA / "interim" / "bma_win" / "bma_win_clean.csv")
                 .assign(detail=lambda d: d["n_riders"].fillna(0).astype(int).astype(str) + " riders"),
        "bus": pd.read_csv(DATA / "interim" / "osm" / "bus_stops_clean.csv")
                 .assign(detail=lambda d: d["n_routes"].astype(str) + " routes"),
    }
    for k, df in places.items():
        df["name"] = df["name"].fillna("(no name)")
        df["kind"] = PLACE_TYPES[k][0]
    lines = pd.read_csv(DATA / "interim" / "metro_map" / "metro_lines_clean.csv")
    paths = []
    for _, ln in lines.iterrows():
        for seg in json.loads(ln["path_latlon_json"]):
            if len(seg) > 1:
                paths.append({"name": ln["line_name"], "code": ln["line_code"], "kind": "Metro line",
                              "detail": f"line {ln['line_code']}",
                              "path": [[lon, lat] for lat, lon in seg], "color": hex_rgb(ln["color"], 200)})
    corr = pd.read_csv(TABLES / "correlation_by_slice.csv") if (TABLES / "correlation_by_slice.csv").exists() else None
    return panel, places, pd.DataFrame(paths), corr


panel, places, metro_paths, corr = load()
cam_info = panel.drop_duplicates("camera_id").set_index("camera_id")
DAYS = list(dict.fromkeys(panel.sort_values("timestamp")["day_label"]))


def filter_panel(day_types, sessions, hours, days) -> pd.DataFrame:
    m = (panel["day_type"].isin(day_types) & panel["session"].isin(sessions)
         & panel["hour"].between(*hours) & panel["day_label"].isin(days))
    return panel[m]


def camera_rates(frames: pd.DataFrame) -> pd.DataFrame:
    """1 row per camera: taxis per frame in the selected window (+ features for tooltips)."""
    g = frames.groupby("camera_id").agg(frames=("taxi_count", "size"), taxis_per_frame=("taxi_count", "mean"),
                                        pct_with_taxi=("has_taxi", "mean"))
    g = g[g["frames"] >= 5].join(cam_info[["location", "location_en", "lat", "lon", "dist_station_m",
                                           "nearest_station_name", "n_mall_1000m", "n_food_500m",
                                           "n_win_500m", "n_bus_stop_500m"]])
    return g.reset_index()


# ------------------------------------------------------------------ sidebar: filters (apply to every tab)
st.sidebar.title("🚕 Filters")
st.sidebar.caption("Apply to every tab.")
day_types = st.sidebar.multiselect("Day type", ["weekday", "weekend"], ["weekday", "weekend"])
sessions = st.sidebar.multiselect("Session", SESSIONS, SESSIONS,
                                  format_func=lambda s: f"{s} ({SESSION_HOURS[s]})")
hours = st.sidebar.slider("Hour of day", 6, 21, (6, 21))
days = st.sidebar.multiselect("Days", DAYS, DAYS)
frames = filter_panel(day_types or ["weekday", "weekend"], sessions or SESSIONS, hours, days or DAYS)
if frames.empty:
    st.warning("No frames match these filters — widen the selection in the sidebar.")
    st.stop()
rates = camera_rates(frames)
st.sidebar.markdown(f"**{len(frames):,}** frames · **{rates['camera_id'].nunique()}** cameras")
st.sidebar.divider()
st.sidebar.caption("Data: BMA CCTV (25–31 Aug 2026, every 10 min), taxis detected with a fine-tuned YOLO model; "
                   "places from metro-map.net, OpenStreetMap and BMA GIS.")

# ------------------------------------------------------------------ header + KPIs
st.title("Where and when do taxis gather in Bangkok?")
st.markdown("Taxis detected by YOLO in BMA CCTV images, compared with **metro stations, malls, food places, "
            "motorcycle-taxi stands and bus stops** around each camera.")
k1, k2, k3, k4 = st.columns(4)
k1.metric("Taxis per frame (avg)", f"{frames['taxi_count'].mean():.2f}")
k2.metric("Frames with ≥ 1 taxi", f"{frames['has_taxi'].mean():.0%}")
near = rates.loc[rates["dist_station_m"] < 500, "taxis_per_frame"].mean()
far = rates.loc[rates["dist_station_m"] > 1000, "taxis_per_frame"].mean()
k3.metric("Cameras < 500 m from a station", f"{near:.2f} taxis/frame",
          f"{(near / far - 1):+.0%} vs > 1 km away" if far else None)
busiest = rates.sort_values("taxis_per_frame").iloc[-1]
k4.metric("Busiest camera", f"{busiest['taxis_per_frame']:.2f} taxis/frame")
k4.caption(f"📷 {busiest['camera_id']} · {busiest['location']}")

tab_map, tab_time, tab_rel, tab_cam = st.tabs(["🗺️ Map", "⏱️ Time patterns", "📈 What relates to taxis", "📷 Camera explorer"])

# ================================================================== TAB 1: MAP
KEY_OF = {v[0]: k for k, v in PLACE_TYPES.items()}
LAYER_OPTS = ["Taxis (camera rate)"] + [PLACE_TYPES[k][0] for k in PLACE_TYPES]
AREAS = {  # "zoom to" presets, shared by both maps so they always show the same area
    "Whole city": (13.76, 100.54, 11.0),
    "Siam / Pratunam": (13.748, 100.537, 14.0),
    "Sukhumvit (Asok – Ekkamai)": (13.735, 100.572, 13.8),
    "Silom / Sathorn": (13.724, 100.530, 14.0),
    "Chatuchak / Mo Chit": (13.805, 100.556, 13.8),
    "Ratchada / Huai Khwang": (13.775, 100.574, 13.8),
}
TAXI_HUE = "#1757ac"


def heat_hue(choice: str) -> str:
    return TAXI_HUE if choice.startswith("Taxis") else PLACE_TYPES[KEY_OF[choice]][1]


def heat_layer(choice: str, opacity: float = 0.6) -> pdk.Layer:
    """Density surface of taxis (weighted by camera rate) or of one place type, in that layer's own hue."""
    ramp = [c[:3] for c in ramp_for(heat_hue(choice))]
    if choice.startswith("Taxis"):
        return pdk.Layer("HeatmapLayer", rates, get_position=["lon", "lat"], get_weight="taxis_per_frame",
                         radius_pixels=80, intensity=2.5, threshold=0.03, opacity=opacity, color_range=ramp,
                         aggregation="MEAN")
    return pdk.Layer("HeatmapLayer", places[KEY_OF[choice]], get_position=["lon", "lat"], radius_pixels=45,
                     intensity=1, threshold=0.05, opacity=opacity, color_range=ramp)


def dot_layers(dots: list[str], show_lines: bool, show_cams: bool, ring: bool) -> list[pdk.Layer]:
    layers = []
    if show_lines and not metro_paths.empty:
        layers.append(pdk.Layer("PathLayer", metro_paths, get_path="path", get_color="color", width_min_pixels=3,
                                pickable=True, auto_highlight=True))
    for label in dots:
        k = KEY_OF[label]
        big = k in ("station", "mall")
        layers.append(pdk.Layer("ScatterplotLayer", places[k], get_position=["lon", "lat"],
                                get_fill_color=hex_rgb(PLACE_TYPES[k][1], 210), get_line_color=[255, 255, 255, 230],
                                line_width_min_pixels=1, stroked=True, radius_min_pixels=6 if big else 3,
                                radius_max_pixels=10, get_radius=60 if big else 25, pickable=True, auto_highlight=True))
    if show_cams:
        r = rates.copy()
        q = np.clip(r["taxis_per_frame"] / max(r["taxis_per_frame"].quantile(0.95), 1e-9), 0, 1)
        idx = (q * (len(BLUE_RAMP) - 1)).round().astype(int)
        r["fill"] = [hex_rgb(BLUE_RAMP[i], 235) for i in idx]
        r["radius"] = 120 + 380 * np.sqrt(q)
        r["kind"], r["name"] = "CCTV camera", r["location"]
        r["detail"] = (r["taxis_per_frame"].round(2).astype(str) + " taxis/frame · "
                       + (r["pct_with_taxi"] * 100).round(0).astype(int).astype(str) + "% frames with taxi · "
                       + r["dist_station_m"].round(0).astype(int).astype(str) + " m to "
                       + r["nearest_station_name"].astype(str))
        if ring:
            layers.append(pdk.Layer("ScatterplotLayer", r, get_position=["lon", "lat"], get_radius=500, filled=False,
                                    stroked=True, get_line_color=[25, 25, 25, 90], line_width_min_pixels=1))
        layers.append(pdk.Layer("ScatterplotLayer", r, get_position=["lon", "lat"], get_fill_color="fill",
                                get_radius="radius", radius_min_pixels=5, stroked=True,
                                get_line_color=[255, 255, 255, 255], line_width_min_pixels=2,
                                pickable=True, auto_highlight=True))
    return layers


def deck(layers: list[pdk.Layer], area: str) -> pdk.Deck:
    lat, lon, zoom = AREAS[area]
    return pdk.Deck(layers=layers, initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom),
                    map_provider="carto", map_style="light",
                    tooltip={"html": "<b>{kind}</b><br/>{name}<br/><span style='color:#666'>{detail}</span>",
                             "style": {"backgroundColor": "white", "color": "#191919", "fontSize": "12px",
                                       "border": "1px solid #ddd"}})


def swatch(label: str, hue: str, shape: str = "■") -> str:
    return f"<span style='color:{hue};font-size:1.1em'>{shape}</span> {label}"


# ---- overlap score: how similar are two layers in space?
GRID = 0.009  # ~1 km cells


def cell_counts(df: pd.DataFrame) -> pd.Series:
    key = (np.floor(df["lat"] / GRID).astype(int).astype(str) + "_" + np.floor(df["lon"] / GRID).astype(int).astype(str))
    return key.value_counts()


def count_near_cameras(k: str, radius_m: float = 1000) -> pd.Series:
    df = places[k]
    lat1 = np.radians(rates["lat"].to_numpy())[:, None]
    lon1 = np.radians(rates["lon"].to_numpy())[:, None]
    lat2 = np.radians(df["lat"].to_numpy())[None, :]
    lon2 = np.radians(df["lon"].to_numpy())[None, :]
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    d = 6_371_000 * 2 * np.arcsin(np.sqrt(a))
    return pd.Series((d <= radius_m).sum(axis=1), index=rates.index)


def overlap_score(a: str, b: str) -> tuple[float, str]:
    """Spearman rank correlation between two layers.
    taxis vs place: camera taxis_per_frame vs number of those places within 1 km of each camera.
    place vs place: counts per ~1 km grid cell (cells where at least one of the two exists)."""
    if a == b:
        return 1.0, "same layer"
    if a.startswith("Taxis") or b.startswith("Taxis"):
        other = b if a.startswith("Taxis") else a
        n = count_near_cameras(KEY_OF[other])
        return rates["taxis_per_frame"].rank().corr(n.rank()), f"{len(rates)} cameras: taxis vs {other.lower()} within 1 km"
    ca, cb = cell_counts(places[KEY_OF[a]]), cell_counts(places[KEY_OF[b]])
    both = pd.concat([ca, cb], axis=1).fillna(0)
    return both.iloc[:, 0].rank().corr(both.iloc[:, 1].rank()), f"{len(both)} grid cells of ~1 km"


def overlap_text(rho: float) -> str:
    s = "strong" if abs(rho) >= 0.5 else "moderate" if abs(rho) >= 0.3 else "weak" if abs(rho) >= 0.1 else "no"
    return f"{s} overlap" if rho >= 0 else f"{s} opposite pattern"


with tab_map:
    top1, top2 = st.columns([1.4, 1])
    mode = top1.radio("View", ["Overlay — two layers on one map", "Side by side — two maps"], horizontal=True)
    area = top2.selectbox("Zoom to area", list(AREAS), help="Both maps jump to the same area, so you compare like with like.")

    if mode.startswith("Overlay"):
        c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.4, 0.9])
        heat_a = c1.selectbox("Heatmap A", LAYER_OPTS, 0)
        heat_b = c2.selectbox("Heatmap B (on top)", ["None"] + LAYER_OPTS, 3,
                              help="A second density in its own color. Where the two colors mix, both are dense.")
        show_places = c3.multiselect("Dots", [PLACE_TYPES[k][0] for k in PLACE_TYPES], [PLACE_TYPES["station"][0]])
        with c4:
            show_lines = st.toggle("Metro lines", True)
            show_cams = st.toggle("Cameras", True)
            ring = st.toggle("500 m rings", False)
        layers = [heat_layer(heat_a, 0.55)]
        if heat_b != "None":
            layers.append(heat_layer(heat_b, 0.45))
        layers += dot_layers(show_places, show_lines, show_cams, ring)
        st.pydeck_chart(deck(layers, area), width="stretch", height=620)

        legend = [swatch(f"Heatmap A: {heat_a}", heat_hue(heat_a))]
        if heat_b != "None":
            legend.append(swatch(f"Heatmap B: {heat_b}", heat_hue(heat_b)))
        legend += [swatch(l, PLACE_TYPES[KEY_OF[l]][1], "●") for l in show_places]
        if show_cams:
            legend.append(swatch("CCTV camera (bigger & darker = more taxis per frame)", TAXI_HUE, "●"))
        st.markdown("<div style='font-size:0.9rem;color:#444'>" + " &nbsp;&nbsp; ".join(legend) + "</div>",
                    unsafe_allow_html=True)
        pair = (heat_a, heat_b) if heat_b != "None" else None
    else:
        left, right = st.columns(2)
        cfg = {}
        for col, side, default in [(left, "Left", 0), (right, "Right", 2)]:
            with col:
                a, b = st.columns([1.2, 1])
                h = a.selectbox(f"{side} map — heatmap", LAYER_OPTS, default, key=f"heat_{side}")
                dots = b.multiselect("Dots", [PLACE_TYPES[k][0] for k in PLACE_TYPES], [], key=f"dots_{side}")
                cams = st.toggle("Cameras", h.startswith("Taxis"), key=f"cams_{side}")
                layers = [heat_layer(h, 0.65)] + dot_layers(dots, True, cams, False)
                st.pydeck_chart(deck(layers, area), width="stretch", height=520)
                st.markdown("<div style='font-size:0.9rem;color:#444'>" + swatch(h, heat_hue(h)) + " &nbsp; "
                            + " &nbsp; ".join(swatch(l, PLACE_TYPES[KEY_OF[l]][1], "●") for l in dots) + "</div>",
                            unsafe_allow_html=True)
                cfg[side] = h
        st.caption("Tip: pan/zoom each map freely, or use **Zoom to area** to put both on the same place again.")
        pair = (cfg["Left"], cfg["Right"])

    if pair:
        rho, basis = overlap_score(*pair)
        m1, m2 = st.columns([1, 3])
        m1.metric("Overlap score (Spearman ρ)", f"{rho:+.2f}")
        m2.markdown(f"**{pair[0]}** vs **{pair[1]}**: {overlap_text(rho)}.  \n"
                    f"<span style='color:#666;font-size:0.9rem'>Based on {basis}. 1 = the two are dense in exactly "
                    f"the same places, 0 = unrelated.</span>", unsafe_allow_html=True)

    with st.expander("How to read this map"):
        st.markdown(
            "- **Overlay:** heatmap A and B are drawn in their own colors; where the colors **mix**, both are dense "
            "in the same area. **Side by side:** compare the two shapes; use *Zoom to area* to look at one district "
            "on both maps.\n"
            "- **Taxis** heatmap spreads each camera's taxis-per-frame over the area around it, so it only covers "
            "places with cameras (central Bangkok). Place heatmaps cover all of Bangkok.\n"
            "- **Overlap score:** for taxis vs a place type it compares each camera's taxis per frame with how many "
            "of those places are within 1 km; for two place types it compares their counts on a ~1 km grid.\n"
            "- The sidebar filters (session, hours, days) change the taxi layer: try *evening* to see the whole map "
            "get lighter while the shape stays the same.")

# ================================================================== TAB 2: TIME
with tab_time:
    st.subheader("Taxi level through the day")
    st.caption("Each camera is compared with its own all-week average (1.0 = normal for that camera), so busy and "
               "quiet cameras can be combined fairly.")
    cam_mean = panel.groupby("camera_id")["taxi_count"].transform("mean")
    rel = panel.assign(relative=panel["taxi_count"] / cam_mean.replace(0, np.nan))
    relf = rel.loc[frames.index]

    hourly = relf.groupby(["day_type", "hour"])["relative"].mean().reset_index()
    color_dt = alt.Scale(domain=["weekday", "weekend"], range=["#257de0", "#f47230"])
    base = alt.Chart(hourly).encode(x=alt.X("hour:O", title="Hour of day"),
                                    y=alt.Y("relative:Q", title="Taxis vs camera's average",
                                            scale=alt.Scale(zero=False)),
                                    color=alt.Color("day_type:N", scale=color_dt, title=None,
                                                    legend=alt.Legend(orient="top")))
    nearest = alt.selection_point(fields=["hour"], nearest=True, on="pointerover", empty=False)
    line = base.mark_line(strokeWidth=2.5) + base.mark_point(size=60, filled=True)
    rule = alt.Chart(hourly).mark_rule(color="#999").encode(x="hour:O").add_params(nearest).transform_filter(nearest)
    tips = base.mark_point(size=120, filled=True).encode(
        opacity=alt.condition(nearest, alt.value(1), alt.value(0)),
        tooltip=[alt.Tooltip("day_type:N", title="Day type"), alt.Tooltip("hour:O", title="Hour"),
                 alt.Tooltip("relative:Q", title="vs average", format=".2f")])
    ref = alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(strokeDash=[4, 4], color="#666").encode(y="y:Q")
    st.altair_chart((line + rule + tips + ref).properties(height=330), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Hour × day** — average taxis per frame")
        hd = frames.groupby(["day_label", "hour"])["taxi_count"].mean().reset_index()
        st.altair_chart(alt.Chart(hd).mark_rect(stroke="white", strokeWidth=1.5).encode(
            x=alt.X("hour:O", title="Hour"), y=alt.Y("day_label:O", title=None, sort=DAYS),
            color=alt.Color("taxi_count:Q", title="taxis/frame", scale=alt.Scale(range=BLUE_RAMP[1:])),
            tooltip=[alt.Tooltip("day_label:O", title="Day"), alt.Tooltip("hour:O", title="Hour"),
                     alt.Tooltip("taxi_count:Q", title="taxis/frame", format=".2f")]).properties(height=260),
            width="stretch")
    with c2:
        st.markdown("**By session** — taxis vs camera's average")
        ses = relf.groupby("session")["relative"].mean().reindex(SESSIONS).dropna().reset_index()
        st.altair_chart(alt.Chart(ses).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color="#257de0",
                                                width=60).encode(
            x=alt.X("session:N", sort=SESSIONS, title=None), y=alt.Y("relative:Q", title="vs average"),
            tooltip=[alt.Tooltip("session:N"), alt.Tooltip("relative:Q", format=".2f")]).properties(height=260)
            + alt.Chart(pd.DataFrame({"y": [1]})).mark_rule(strokeDash=[4, 4], color="#666").encode(y="y:Q"),
            width="stretch")
    st.info("**Finding:** taxis peak at **11:00–13:00** (afternoon ≈ 1.23× a camera's average) and are lowest after "
            "**18:00** (evening ≈ 0.70×). **Weekday and weekend look the same.** Note: after sunset the model's "
            "confidence drops, so part of the evening dip may be taxis the model misses in the dark.")

# ================================================================== TAB 3: RELATIONSHIPS
FEATURE_OPTS = {
    "dist_station_m": ("Distance to nearest metro station (m)", "station", True),
    "n_mall_1000m": ("Malls within 1 km", "mall", False),
    "n_food_500m": ("Food places within 500 m", "food", False),
    "n_win_500m": ("Motorcycle-taxi stands within 500 m", "win", False),
    "n_bus_stop_500m": ("Bus stops within 500 m", "bus", False),
}
with tab_rel:
    st.subheader("Do cameras near these places see more taxis?")
    feat = st.radio("Place type", list(FEATURE_OPTS), format_func=lambda f: FEATURE_OPTS[f][0], horizontal=True)
    label, ptype, logx = FEATURE_OPTS[feat]
    d = rates.dropna(subset=[feat])
    rho = d[feat].rank().corr(d["taxis_per_frame"].rank())
    c1, c2 = st.columns([2, 1])
    with c1:
        pts = alt.Chart(d).mark_circle(size=70, opacity=0.8, color=PLACE_TYPES[ptype][1],
                                       stroke="white", strokeWidth=1).encode(
            x=alt.X(f"{feat}:Q", title=label, scale=alt.Scale(type="log") if logx else alt.Scale()),
            y=alt.Y("taxis_per_frame:Q", title="Taxis per frame"),
            tooltip=[alt.Tooltip("location:N", title="Camera"), alt.Tooltip(f"{feat}:Q", title=label, format=",.0f"),
                     alt.Tooltip("taxis_per_frame:Q", title="Taxis/frame", format=".2f")])
        if logx:  # smooth on log10(distance) so the trend follows the log axis
            trend = (alt.Chart(d).transform_calculate(lx=f"log(datum.{feat}) / LN10")
                     .transform_loess("lx", "taxis_per_frame", bandwidth=0.8)
                     .transform_calculate(xb="pow(10, datum.lx)")
                     .mark_line(color="#191919", strokeWidth=2)
                     .encode(x=alt.X("xb:Q", scale=alt.Scale(type="log")), y="taxis_per_frame:Q"))
        else:
            trend = pts.transform_loess(feat, "taxis_per_frame", bandwidth=0.8).mark_line(color="#191919",
                                                                                          strokeWidth=2)
        st.altair_chart((pts + trend).properties(height=380), width="stretch")
        st.caption("1 dot = 1 camera (current filters). Black line = smoothed trend.")
    with c2:
        st.metric("Spearman ρ (current filters)", f"{rho:+.2f}")
        st.caption("Strength: " + ("moderate" if abs(rho) >= 0.3 else "weak" if abs(rho) >= 0.2 else "≈ none")
                   + " · direction: " + ("more → more taxis" if rho > 0 else "farther → fewer taxis"
                                         if feat.startswith("dist") else "more → fewer taxis"))
        verdict = {
            "dist_station_m": "**Strongest relation.** Closer to a station → more taxis. The only feature that stays "
                              "significant when all are combined in the regression.",
            "n_mall_1000m": "**Weak–moderate.** More malls nearby → more taxis, a bit stronger in the afternoon/evening. "
                            "Not significant once station distance is included (malls cluster near stations).",
            "n_food_500m": "**Weak.** More food places → slightly more taxis. Not significant together with stations.",
            "n_win_500m": "**Weak–moderate.** Taxis and motorcycle taxis gather in the same places "
                          "(19+ stands within 500 m: 0.69 vs 0.40 taxis/frame).",
            "n_bus_stop_500m": "**No relation.** Bus stops are everywhere along main roads, so they do not single out "
                               "taxi spots.",
        }
        st.markdown(verdict[feat])

    if corr is not None:
        st.markdown("**Is the relation the same at every time?** Spearman ρ per time slice "
                    "(from `06_regression_model_and_analysis`)")
        show = ["dist_station_m", "n_station_1000m", "n_win_500m", "dist_mall_m", "n_mall_1000m",
                "mall_area_1000m_m2", "n_food_500m", "n_bus_stop_500m"]
        names = {"dist_station_m": "distance to station", "n_station_1000m": "stations within 1 km",
                 "n_win_500m": "moto-taxi stands 500 m", "dist_mall_m": "distance to mall",
                 "n_mall_1000m": "malls within 1 km", "mall_area_1000m_m2": "mall area 1 km",
                 "n_food_500m": "food places 500 m", "n_bus_stop_500m": "bus stops 500 m"}
        c = corr[corr["feature"].isin(show)].copy()
        c["feature"] = c["feature"].map(names)
        c["sig"] = np.where(c["spearman_p"] < 0.05, "p < 0.05", "not significant")
        order = list(dict.fromkeys(corr["slice"]))
        hm = alt.Chart(c).mark_rect(stroke="white", strokeWidth=1.5).encode(
            x=alt.X("slice:N", sort=order, title=None, axis=alt.Axis(labelAngle=-40)),
            y=alt.Y("feature:N", sort=[names[f] for f in show], title=None),
            color=alt.Color("spearman_rho:Q", title="ρ",
                            scale=alt.Scale(domain=[-0.5, 0, 0.5], range=["#1757ac", "#efefef", "#c92a2b"])),
            tooltip=["feature", "slice", alt.Tooltip("spearman_rho:Q", format="+.2f"), "sig"])
        txt = hm.mark_text(fontSize=10).encode(text=alt.Text("spearman_rho:Q", format=".2f"),
                                               color=alt.value("#191919"))
        st.altair_chart((hm + txt).properties(height=300), width="stretch")
        st.caption("Red = more of it → more taxis; blue = farther from it → fewer taxis. The pattern is almost the "
                   "same on every day and in every session.")

# ================================================================== TAB 4: CAMERA EXPLORER
with tab_cam:
    opts = rates.sort_values("taxis_per_frame", ascending=False)
    cam_id = st.selectbox("Camera (sorted by taxis per frame)", opts["camera_id"],
                          format_func=lambda c: f"{c} — {cam_info.loc[c, 'location']}  "
                                                f"({opts.set_index('camera_id').loc[c, 'taxis_per_frame']:.2f} taxis/frame)")
    info = cam_info.loc[cam_id]
    c1, c2 = st.columns([1.3, 1])
    with c1:
        lat, lon = info["lat"], info["lon"]
        near_layers = [pdk.Layer("ScatterplotLayer", pd.DataFrame({"lat": [lat], "lon": [lon]}),
                                 get_position=["lon", "lat"], get_radius=r, filled=False, stroked=True,
                                 get_line_color=[25, 25, 25, 110], line_width_min_pixels=1) for r in (500, 1000)]
        if not metro_paths.empty:
            near_layers.append(pdk.Layer("PathLayer", metro_paths, get_path="path", get_color="color",
                                         width_min_pixels=3, pickable=True))
        for k, (lbl, col) in PLACE_TYPES.items():
            df = places[k]
            dd = df[(df["lat"] - lat).abs().lt(0.012) & (df["lon"] - lon).abs().lt(0.012)]
            near_layers.append(pdk.Layer("ScatterplotLayer", dd, get_position=["lon", "lat"],
                                         get_fill_color=hex_rgb(col, 220), get_radius=18, radius_min_pixels=4,
                                         stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=1,
                                         pickable=True))
        near_layers.append(pdk.Layer("ScatterplotLayer", pd.DataFrame(
            {"lat": [lat], "lon": [lon], "kind": ["CCTV camera"], "name": [info["location"]], "detail": [""]}),
            get_position=["lon", "lat"], get_fill_color=hex_rgb("#1757ac"), get_radius=45, radius_min_pixels=9,
            stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=3, pickable=True))
        st.pydeck_chart(pdk.Deck(layers=near_layers, map_provider="carto", map_style="light",
                                 initial_view_state=pdk.ViewState(latitude=lat, longitude=lon, zoom=14.3),
                                 tooltip={"html": "<b>{kind}</b><br/>{name}<br/>{detail}"}),
                        width="stretch", height=430)
        st.markdown(" &nbsp; ".join(f"<span style='color:{c}'>●</span> {l}" for l, c in PLACE_TYPES.values())
                    + " &nbsp; rings = 500 m / 1 km", unsafe_allow_html=True)
    with c2:
        st.markdown(f"### {info['location']}")
        if isinstance(info.get("location_en"), str):
            st.caption(info["location_en"])
        r = opts.set_index("camera_id").loc[cam_id]
        m1, m2 = st.columns(2)
        m1.metric("Taxis per frame", f"{r['taxis_per_frame']:.2f}")
        m1.caption(f"{r['taxis_per_frame'] / rates['taxis_per_frame'].mean():.1f}× the average camera")
        m2.metric("Frames with taxi", f"{r['pct_with_taxi']:.0%}")
        st.markdown(
            f"- Nearest station: **{info['nearest_station_name']}** — {info['dist_station_m']:,.0f} m\n"
            f"- Malls within 1 km: **{int(info['n_mall_1000m'])}** · nearest: {info['nearest_mall_name']} "
            f"({info['dist_mall_m']:,.0f} m)\n"
            f"- Food places within 500 m: **{int(info['n_food_500m'])}**\n"
            f"- Motorcycle-taxi stands within 500 m: **{int(info['n_win_500m'])}**\n"
            f"- Bus stops within 500 m: **{int(info['n_bus_stop_500m'])}**")
        prof = frames[frames["camera_id"] == cam_id].groupby("hour")["taxi_count"].mean().reset_index()
        allp = frames.groupby("hour")["taxi_count"].mean().reset_index()
        prof["who"], allp["who"] = "this camera", "all cameras"
        pr = pd.concat([prof, allp])
        st.altair_chart(alt.Chart(pr).mark_line(strokeWidth=2.5, point=True).encode(
            x=alt.X("hour:O", title="Hour"), y=alt.Y("taxi_count:Q", title="Taxis per frame"),
            color=alt.Color("who:N", title=None, scale=alt.Scale(domain=["this camera", "all cameras"],
                                                                 range=["#1757ac", "#bbbbbb"]),
                            legend=alt.Legend(orient="top")),
            tooltip=["who", "hour", alt.Tooltip("taxi_count:Q", format=".2f")]).properties(height=230),
            width="stretch")
