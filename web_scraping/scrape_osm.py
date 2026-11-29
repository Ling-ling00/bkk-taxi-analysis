"""
[Source 3] OpenStreetMap (Overpass API) — malls, restaurants and bus stops in Bangkok.
Shared Overpass helpers live in osm_utils.py.

3 scrapers, one function each:

  scrape_malls()        shop = mall              shopping mall / community mall
                        shop = department_store  department store (named ones only — unnamed ones are usually junk)
                        Most malls are mapped as building outlines (way/relation) -> both the center point
                        (lat/lon) and bounding box (bbox_*) are kept, plus approx_area_m2 to estimate mall size.
                        Note: department_store results include some mis-tagged places (repair shops, logistics
                        companies) — the raw file keeps everything; filter during cleaning.
                        (https://wiki.openstreetmap.org/wiki/Tag:shop=mall)

  scrape_restaurants()  amenity = restaurant | fast_food | cafe | food_court | ice_cream
                        A place may be a point (node) or a building outline (way/relation) — for the latter
                        the center point is used.
                        (https://wiki.openstreetmap.org/wiki/Key:amenity)

  scrape_bus_stops()    1) Stops: highway=bus_stop  and  public_transport=platform + bus=yes
                        2) Bus routes (relation route=bus) that have these stops as members
                           -> which routes serve each stop (tag ref = route number)
                        Note: the same stop is sometimes mapped twice (stop pole + stop position on the road).
                        near_duplicate_group groups points less than ~15 m apart so they can be filtered later.
                        (https://wiki.openstreetmap.org/wiki/Tag:highway=bus_stop)

How to run:  pip install requests pandas
             python scrape_osm.py                                  # all 3, all of Bangkok
             python scrape_osm.py --only malls restaurants         # pick some
             python scrape_osm.py --bbox 13.68,100.38,13.84,100.65 # limit the area

Output (data/raw/osm/):
  osm_malls_raw.json/.csv          1 row per mall + all tags (tag:<key>) + category, approx_area_m2
  osm_restaurants_raw.json/.csv    1 row per place + all tags + category
  osm_bus_stops_raw.json/.csv      1 row per stop + all tags + route_refs, route_rel_ids, n_routes, near_duplicate_group
  osm_bus_routes_raw.csv           1 row per bus route (relation) + all tags + n_stop_members, n_way_members
"""
import argparse
import sys
from datetime import datetime, timezone

import pandas as pd

from osm_utils import OUT, area_filter, element_rows, run_overpass, save

AMENITIES = "restaurant|fast_food|cafe|food_court|ice_cream"


def scrape_malls(prefix: str, flt: str, scraped_at: str) -> None:
    body = (f'{prefix}('
            f'nwr["shop"="mall"]{flt};'
            f'nwr["shop"="department_store"]["name"]{flt};'
            f');out center bb meta;')
    data = run_overpass(body)
    df = pd.DataFrame(element_rows(data["elements"]))
    df["category"] = df.get("tag:shop")

    # Approximate bbox area (m^2) — at Bangkok's latitude, 1 degree lat ~ 110.6 km, lon ~ 108 km
    h = (df["bbox_maxlat"] - df["bbox_minlat"]) * 110_600
    w = (df["bbox_maxlon"] - df["bbox_minlon"]) * 108_000
    df["approx_area_m2"] = (h * w).round()
    print(df["category"].value_counts().to_string())
    save(data, df, "osm_malls", scraped_at)


def scrape_restaurants(prefix: str, flt: str, scraped_at: str) -> None:
    body = f'{prefix}nwr["amenity"~"^({AMENITIES})$"]{flt};out center bb meta;'
    data = run_overpass(body)
    df = pd.DataFrame(element_rows(data["elements"]))
    df["category"] = df.get("tag:amenity")
    print(df["category"].value_counts().to_string())
    save(data, df, "osm_restaurants", scraped_at)


def scrape_bus_stops(prefix: str, flt: str, scraped_at: str) -> None:
    body = (f'{prefix}('
            f'node["highway"="bus_stop"]{flt};'
            f'node["public_transport"="platform"]["bus"="yes"]{flt};'
            f')->.stops;'
            f'.stops out meta;'
            f'rel(bn.stops)["route"="bus"];out body;')
    data = run_overpass(body)

    nodes = [e for e in data["elements"] if e["type"] == "node"]
    rels = [e for e in data["elements"] if e["type"] == "relation"]

    # map: stop node id -> routes serving it
    stop_routes: dict[int, list[dict]] = {}
    for r in rels:
        t = r.get("tags", {})
        info = {"rel_id": r["id"], "ref": t.get("ref"), "name": t.get("name")}
        for m in r.get("members", []):
            if m.get("type") == "node":
                stop_routes.setdefault(m["ref"], []).append(info)

    stops = pd.DataFrame(element_rows(nodes)).drop_duplicates(["osm_type", "osm_id"])
    stops["route_refs"] = stops["osm_id"].map(
        lambda i: "|".join(sorted({x["ref"] or "?" for x in stop_routes.get(i, [])})))
    stops["route_rel_ids"] = stops["osm_id"].map(
        lambda i: "|".join(str(x["rel_id"]) for x in stop_routes.get(i, [])))
    stops["n_routes"] = stops["osm_id"].map(lambda i: len({x["rel_id"] for x in stop_routes.get(i, [])}))
    key = (stops["lat"] * 7000).round().astype(int).astype(str) + "_" + (stops["lon"] * 7000).round().astype(int).astype(str)
    stops["near_duplicate_group"] = key.factorize()[0]
    print(f"stops: {len(stops)} (unique locations ~{stops['near_duplicate_group'].nunique()}), "
          f"with route info: {(stops['n_routes'] > 0).sum()}")
    save(data, stops, "osm_bus_stops", scraped_at)

    routes = pd.DataFrame(element_rows(rels))
    if len(routes):
        routes["n_stop_members"] = [sum(1 for m in r.get("members", []) if m.get("type") == "node") for r in rels]
        routes["n_way_members"] = [sum(1 for m in r.get("members", []) if m.get("type") == "way") for r in rels]
        routes = routes.drop(columns=["lat", "lon", "bbox_minlat", "bbox_minlon", "bbox_maxlat", "bbox_maxlon"])
        routes["source"] = "openstreetmap_overpass"
        routes["scraped_at"] = scraped_at
        routes.to_csv(OUT / "osm_bus_routes_raw.csv", index=False, encoding="utf-8-sig")
        print(f"routes: {len(routes)} -> {OUT / 'osm_bus_routes_raw.csv'}")


SCRAPERS = {
    "malls": scrape_malls,
    "restaurants": scrape_restaurants,
    "bus_stops": scrape_bus_stops,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bbox", help="south,west,north,east (omit = all of Bangkok)")
    ap.add_argument("--only", nargs="+", choices=SCRAPERS, default=list(SCRAPERS),
                    help="run only these scrapers (default: all)")
    args = ap.parse_args()
    scraped_at = datetime.now(timezone.utc).isoformat()
    prefix, flt = area_filter(args.bbox)

    # If one scraper fails (e.g. Overpass is busy), still run the others
    failed = []
    for name in args.only:
        print(f"\n--- {name} ---", flush=True)
        try:
            SCRAPERS[name](prefix, flt, scraped_at)
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {name}: {e!r}")
            failed.append(name)

    if failed:
        print(f"\nFailed: {', '.join(failed)} — rerun later with: python scrape_osm.py --only {' '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
