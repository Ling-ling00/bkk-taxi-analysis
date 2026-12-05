"""
Shared helpers for the OpenStreetMap scraper (scrape_osm.py) — Overpass API.

  run_overpass(body)       send a query, retrying on several public servers
  area_filter(bbox)        search area: all of Bangkok, or a --bbox rectangle
  element_rows(elements)   OSM elements -> rows (id, lat/lon, bbox, every tag as tag:<key>)
  save(data, df, stem, t)  write <stem>_raw.json + <stem>_raw.csv into OUT

All OSM output goes to data/raw/osm/ (created automatically).
"""
import json
import time
from pathlib import Path

import pandas as pd
import requests

OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "osm"
HEADERS = {"User-Agent": "bkk-taxi-analysis-project/1.0 (contact: student)"}
# If the first server times out or returns 406 / 429 / 504, try the next one
ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass.private.coffee/api/interpreter",
]
# Search area: the whole Bangkok province (ISO 3166-2 = TH-10)
# To limit to a rectangle instead, use --bbox south,west,north,east
AREA = 'area["ISO3166-2"="TH-10"]->.a;'


def run_overpass(body: str, timeout: int = 300) -> dict:
    query = f"[out:json][timeout:{timeout}];{body}"
    last = None
    for url in ENDPOINTS:
        for attempt in range(2):
            try:
                print(f"  POST {url} (try {attempt + 1})")
                r = requests.post(url, data={"data": query}, headers=HEADERS, timeout=timeout + 30)
                if r.status_code == 200:
                    data = r.json()
                    data["_endpoint"] = url
                    data["_query"] = query
                    return data
                last = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as e:  # noqa: BLE001
                last = repr(e)
            print(f"    failed: {last}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"all Overpass endpoints failed, last error: {last}")


def area_filter(bbox: str | None) -> tuple[str, str]:
    """Return (prefix, filter) to insert into the Overpass query."""
    if bbox:
        return "", f"({bbox})"
    return AREA, "(area.a)"



def element_rows(elements: list[dict]) -> list[dict]:
    """Convert OSM elements to rows: id/coordinates + every tag as its own column (prefix tag:)."""
    rows = []
    for e in elements:
        lat = e.get("lat", (e.get("center") or {}).get("lat"))
        lon = e.get("lon", (e.get("center") or {}).get("lon"))
        b = e.get("bounds") or {}
        row = {
            "osm_type": e.get("type"), "osm_id": e.get("id"),
            "osm_url": f"https://www.openstreetmap.org/{e.get('type')}/{e.get('id')}",
            "lat": lat, "lon": lon,
            "bbox_minlat": b.get("minlat"), "bbox_minlon": b.get("minlon"),
            "bbox_maxlat": b.get("maxlat"), "bbox_maxlon": b.get("maxlon"),
            "osm_version": e.get("version"), "osm_timestamp": e.get("timestamp"),
            "n_tags": len(e.get("tags", {})),
        }
        for k, v in (e.get("tags") or {}).items():
            row[f"tag:{k}"] = v
        rows.append(row)
    return rows


def save(data: dict, df: pd.DataFrame, stem: str, scraped_at: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data["_scraped_at"] = scraped_at
    (OUT / f"{stem}_raw.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    df["source"] = "openstreetmap_overpass"
    df["scraped_at"] = scraped_at
    # Column order: core fields first, then tags sorted by how often they are filled
    tag_cols = sorted([c for c in df.columns if c.startswith("tag:")], key=lambda c: -df[c].notna().sum())
    base = [c for c in df.columns if not c.startswith("tag:")]
    df = df[base + tag_cols]
    df.to_csv(OUT / f"{stem}_raw.csv", index=False, encoding="utf-8-sig")
    print(f"saved {len(df)} rows, {len(tag_cols)} tag columns -> {OUT / (stem + '_raw.csv')}")
    print("top tags:", ", ".join(f"{c[4:]}({df[c].notna().sum()})" for c in tag_cols[:15]))
