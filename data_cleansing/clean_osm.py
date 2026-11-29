"""
Clean the OpenStreetMap data (malls, restaurants, bus stops, bus routes) — one function each.

Input : data/raw/osm/osm_*_raw.csv
Output: data/interim/osm/malls_clean.csv
        data/interim/osm/restaurants_clean.csv
        data/interim/osm/bus_stops_clean.csv
        data/interim/osm/bus_routes_clean.csv

The raw OSM files have one column per tag (tag:<key>, 50–360 columns). Only the few tags that the
analysis can use are kept and renamed (tag:name -> name, tag:name:en -> name_en, ...).
"""
import pandas as pd

from clean_utils import RAW, Steps, bbox_center, drop_near_duplicates, in_bangkok, norm_name, save

OSM = RAW / "osm"


def tag(df: pd.DataFrame, key: str) -> pd.Series:
    """Column tag:<key>, or an empty column if no element has that tag."""
    return df.get(f"tag:{key}", pd.Series(pd.NA, index=df.index))


def add_names(df: pd.DataFrame) -> pd.DataFrame:
    df["name"] = tag(df, "name").fillna(tag(df, "name:th")).str.strip()
    df["name_en"] = tag(df, "name:en").str.strip()
    return df


# ------------------------------------------------------------------ malls
# shop=department_store also returns places that are clearly not malls (checked by hand on OSM)
MALL_MISTAGGED = {
    ("node", 4494593389),  # บ. ออตโต้คิงส์กลาส จำกัด — a glass company
    ("node", 4505593689),  # ร้านซ่อมแหวนทองเพชร — ring repair shop
    ("node", 7577260667),  # Jing Shop — small shop
    ("node", 5978019794),  # chơ Cuo Tua — small shop
    ("way", 176298727),    # Office Depot — office supply store
}
MALL_KEEP = ["osm_type", "osm_id", "name", "name_en", "category", "approx_area_m2", "lat", "lon"]


def clean_malls() -> pd.DataFrame:
    print("\n=== malls")
    df = pd.read_csv(OSM / "osm_malls_raw.csv", low_memory=False)
    steps = Steps("malls", df)
    df = add_names(bbox_center(df))

    df = steps.add("drop duplicate osm element", df.drop_duplicates(["osm_type", "osm_id"]))
    df = steps.add("drop rows outside Bangkok", df[in_bangkok(df["lat"], df["lon"])])
    df = steps.add("drop unnamed (cannot verify they are malls)", df[df["name"].notna()])
    mistag = pd.Series(list(zip(df["osm_type"], df["osm_id"])), index=df.index).isin(MALL_MISTAGGED)
    df = steps.add("drop mis-tagged shops (manual list)", df[~mistag])

    # A point that falls inside another mall's outline is a shop/zone inside that mall
    # (Zen, MUJI, Groove inside centralwOrld; Tokyu inside MBK) or the same mall mapped twice.
    polys = df[df["bbox_minlat"].notna()]
    def inside_a_mall(r):
        return ((polys["bbox_minlat"] <= r.lat) & (r.lat <= polys["bbox_maxlat"]) &
                (polys["bbox_minlon"] <= r.lon) & (r.lon <= polys["bbox_maxlon"])).any()
    is_inner_point = (df["osm_type"] == "node") & df.apply(inside_a_mall, axis=1)
    df = steps.add("drop points inside another mall's outline", df[~is_inner_point])

    # Same name within 300 m = one mall split into several buildings (or mapped twice): keep the largest
    df["_key"] = norm_name(df["name"])
    df = steps.add("drop same-name malls within 300 m (keep largest)",
                   drop_near_duplicates(df, "_key", 300, priority=["approx_area_m2"], ascending=[False]))

    df = df[MALL_KEEP].sort_values("osm_id")
    save(df, "osm", "malls_clean")
    return df


# ------------------------------------------------------------------ restaurants
REST_KEEP = ["osm_type", "osm_id", "name", "name_en", "category", "cuisine", "brand", "lat", "lon"]
DUP_M = 30        # same-name places closer than this are one place
DUP_CHAIN_M = 15  # ... for chain brands
GENERIC_NAMES = {"street food", "street restaurants", "street restaurant", "food court", "canteen",
                 "ร้านอาหาร", "ร้านกาแฟ", "โรงอาหาร", "ศูนย์อาหาร", "ร้านก๋วยเตี๋ยว", "ก๋วยเตี๋ยว"}


def clean_restaurants() -> pd.DataFrame:
    print("\n=== restaurants")
    df = pd.read_csv(OSM / "osm_restaurants_raw.csv", low_memory=False)
    steps = Steps("restaurants", df)
    df = add_names(bbox_center(df))
    df["cuisine"] = tag(df, "cuisine")
    df["brand"] = tag(df, "brand")

    df = steps.add("drop duplicate osm element", df.drop_duplicates(["osm_type", "osm_id"]))
    df = steps.add("drop rows outside Bangkok", df[in_bangkok(df["lat"], df["lon"])])
    closed = pd.concat([tag(df, k).eq("yes") for k in ["abandoned", "disused", "demolished"]], axis=1).any(axis=1)
    df = steps.add("drop closed places (abandoned / disused / demolished)", df[~closed])

    # Same name close together = the same restaurant mapped as a point AND a building (or twice).
    # Keep the one with the most tags. Chains (brand set) use a smaller radius because two real
    # branches can be close (e.g. two Starbucks in one mall). Generic names ("Street food") and
    # unnamed places are never merged: they are different stalls.
    df["_key"] = norm_name(df["name"])
    df.loc[df["_key"].isin(GENERIC_NAMES), "_key"] = pd.NA
    chain = df["brand"].notna()
    df = steps.add(f"drop same-name places within {DUP_M} m / chains {DUP_CHAIN_M} m", pd.concat([
        drop_near_duplicates(df[~chain], "_key", DUP_M, priority=["n_tags"], ascending=[False]),
        drop_near_duplicates(df[chain], "_key", DUP_CHAIN_M, priority=["n_tags"], ascending=[False]),
    ]))

    df = df[REST_KEEP].sort_values("osm_id")
    save(df, "osm", "restaurants_clean")
    return df


# ------------------------------------------------------------------ bus stops
STOP_KEEP = ["osm_id", "name", "name_en", "shelter", "route_refs", "route_rel_ids", "n_routes", "lat", "lon"]


def _join_unique(values) -> str:
    parts = sorted({p for v in values.dropna() for p in str(v).split("|") if p})
    return "|".join(parts)


def clean_bus_stops() -> pd.DataFrame:
    print("\n=== bus_stops")
    df = pd.read_csv(OSM / "osm_bus_stops_raw.csv", low_memory=False)
    steps = Steps("bus_stops", df)
    df = add_names(df)
    df["shelter"] = tag(df, "shelter")

    df = steps.add("drop duplicate osm element", df.drop_duplicates(["osm_type", "osm_id"]))
    df = steps.add("drop rows outside Bangkok", df[in_bangkok(df["lat"], df["lon"])])

    # One physical stop is often mapped twice (stop pole + stop position on the road, < ~15 m apart,
    # grouped by the scraper in near_duplicate_group). Keep one row per group, preferring the one
    # with a name and the most routes, and combine the routes of all rows in the group.
    routes = df.groupby("near_duplicate_group").agg(route_refs=("route_refs", _join_unique),
                                                    route_rel_ids=("route_rel_ids", _join_unique))
    df = df.assign(_has_name=df["name"].notna()).sort_values(["_has_name", "n_routes"], ascending=False)
    df = df.drop_duplicates("near_duplicate_group").drop(columns=["route_refs", "route_rel_ids"])
    df = df.join(routes, on="near_duplicate_group")
    df["n_routes"] = df["route_rel_ids"].map(lambda s: len(s.split("|")) if s else 0)
    df = steps.add("merge duplicate points of the same stop (< ~15 m)", df)

    df = df[STOP_KEEP].sort_values("osm_id")
    save(df, "osm", "bus_stops_clean")
    return df


# ------------------------------------------------------------------ bus routes
ROUTE_KEEP = ["osm_id", "ref", "name", "network", "operator", "from", "to", "n_stop_members", "n_way_members"]


def clean_bus_routes() -> pd.DataFrame:
    print("\n=== bus_routes")
    df = pd.read_csv(OSM / "osm_bus_routes_raw.csv", low_memory=False)
    steps = Steps("bus_routes", df)
    for k in ["ref", "name", "network", "operator", "from", "to"]:
        df[k] = tag(df, k)

    df = steps.add("drop duplicate relation", df.drop_duplicates("osm_id"))
    # "Bus line XY: from => to" is the editor's template text that was never filled in
    df = steps.add("drop placeholder route (template name)",
                   df[~df["name"].fillna("").str.contains("Bus line XY", regex=False)])

    df = df[ROUTE_KEEP].sort_values("osm_id")
    save(df, "osm", "bus_routes_clean")
    return df


if __name__ == "__main__":
    clean_malls()
    clean_restaurants()
    clean_bus_stops()
    clean_bus_routes()
