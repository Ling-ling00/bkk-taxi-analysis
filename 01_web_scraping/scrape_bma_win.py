"""
[Source 1] Bangkok motorcycle taxi stands (win) — BMA GIS (ArcGIS REST API)

Web map: https://cpudgiportal.bangkok.go.th/portal/apps/webappviewer/index.html?id=daad2761800e469f89dcf91bea0faeac
API     : https://cpudgiapp.bangkok.go.th/arcgis/rest/services/KPI2567/KPI2567/FeatureServer/0

How to run:  pip install requests pandas
             python scrape_bma_win.py

Output (raw/ folder):
  bma_win_raw.json          raw response of every page (features as returned by the API)
  bma_win_layer_meta.json   layer metadata (field names, aliases, data types)
  bma_win_raw.csv           1 row per stand — all attributes + lat/lon from geometry
"""
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

LAYER = "https://cpudgiapp.bangkok.go.th/arcgis/rest/services/KPI2567/KPI2567/FeatureServer/0"
PAGE = 1000  # the layer's maxRecordCount
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "bma_win"
HEADERS = {"User-Agent": "bkk-taxi-analysis-project/1.0"}

session = requests.Session()
session.headers.update(HEADERS)


def get_json(url: str, params: dict, tries: int = 3) -> dict:
    for i in range(tries):
        try:
            r = session.get(url, params=params, timeout=60)
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise RuntimeError(data["error"])
            return data
        except Exception as e:  # noqa: BLE001
            print(f"  retry {i + 1}/{tries}: {e}")
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"failed: {url} {params}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scraped_at = datetime.now(timezone.utc).isoformat()

    meta = get_json(LAYER, {"f": "json"})
    (OUT / "bma_win_layer_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    alias = {f["name"]: f.get("alias", f["name"]) for f in meta.get("fields", [])}
    print("fields:", ", ".join(f"{k} ({v})" for k, v in alias.items()))

    total = get_json(f"{LAYER}/query", {"where": "1=1", "returnCountOnly": "true", "f": "json"})["count"]
    print(f"total features: {total}")

    pages, features = [], []
    for offset in range(0, total, PAGE):
        data = get_json(f"{LAYER}/query", {
            "where": "1=1", "outFields": "*", "returnGeometry": "true", "outSR": 4326,
            "orderByFields": "OBJECTID", "resultOffset": offset, "resultRecordCount": PAGE, "f": "json",
        })
        pages.append({"offset": offset, "response": data})
        features += data.get("features", [])
        print(f"  offset {offset:>5}: {len(data.get('features', []))}")
        time.sleep(0.5)

    (OUT / "bma_win_raw.json").write_text(
        json.dumps({"source": LAYER, "scraped_at": scraped_at, "pages": pages}, ensure_ascii=False),
        encoding="utf-8")

    rows = []
    for f in features:
        row = dict(f.get("attributes", {}))
        g = f.get("geometry") or {}
        row["geom_lon"], row["geom_lat"] = g.get("x"), g.get("y")
        rows.append(row)
    df = pd.DataFrame(rows).drop_duplicates(subset="OBJECTID")
    df["source"] = "bma_gis_kpi2567"
    df["scraped_at"] = scraped_at
    df.to_csv(OUT / "bma_win_raw.csv", index=False, encoding="utf-8-sig")
    print(f"saved {len(df)} rows -> {OUT / 'bma_win_raw.csv'}")
    print(df.head())


if __name__ == "__main__":
    main()
