"""
[Source 2] Bangkok rail transit stations — metro-map.net

Web page: https://metro-map.net/th/bangkok/
The page's Leaflet map loads everything from a single JSON file (found via the map div's data-conf attribute):
          https://metro-map.net/mapdata/th/bangkok.json   -> {"lines": [...], "stations": [...]}

Abbreviated JSON fields
  stations: id, n=name, k=search keys (Thai + romanized), d=detail, a=lat, o=lon, l=[line_id], u=station page URL
  lines   : id, s=line code, n=line name, c=color, tc=text color, t=type, u=URL, p=path [[[lat,lon],...], ...]

How to run:  pip install requests pandas
             python scrape_metro_map.py

Output (raw/ folder):
  metro_map_raw.json         raw JSON as returned by the site
  metro_stations_raw.csv     1 row per station (lines serving it are in line_ids, separated by |)
  metro_lines_raw.csv        1 row per line (route path stored as a JSON string)
"""
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

PAGE_URL = "https://metro-map.net/th/bangkok/"
DATA_URL = "https://metro-map.net/mapdata/th/bangkok.json"
OUT = OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "metro_map"
HEADERS = {"User-Agent": "bkk-taxi-analysis-project/1.0", "Referer": PAGE_URL}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    scraped_at = datetime.now(timezone.utc).isoformat()

    r = requests.get(DATA_URL, headers=HEADERS, timeout=60)
    r.raise_for_status()
    net = r.json()
    (OUT / "metro_map_raw.json").write_text(json.dumps(net, ensure_ascii=False), encoding="utf-8")

    lines = net["lines"]
    line_by_id = {l["id"]: l for l in lines}

    line_rows = [{
        "line_id": l.get("id"), "line_code": l.get("s"), "line_name": l.get("n"),
        "color": l.get("c"), "text_color": l.get("tc"), "type": l.get("t"), "url": l.get("u"),
        "n_segments": len(l.get("p", [])), "n_vertices": sum(len(seg) for seg in l.get("p", [])),
        "path_latlon_json": json.dumps(l.get("p", [])),
        **{f"extra_{k}": v for k, v in l.items() if k not in {"id", "s", "n", "c", "tc", "t", "u", "p"}},
    } for l in lines]

    st_rows = []
    for idx, s in enumerate(net["stations"]):
        lids = s.get("l", [])
        st_rows.append({
            "station_index": idx, "station_id": s.get("id"), "station_name": s.get("n"),
            "search_keys": s.get("k"), "detail": s.get("d"), "lat": s.get("a"), "lon": s.get("o"),
            "line_ids": "|".join(lids),
            "line_codes": "|".join(line_by_id.get(x, {}).get("s", "") for x in lids),
            "line_names": "|".join(line_by_id.get(x, {}).get("n", "") for x in lids),
            "n_lines": len(lids), "is_interchange": len(lids) > 1, "url": s.get("u"),
            **{f"extra_{k}": v for k, v in s.items() if k not in {"id", "n", "k", "d", "a", "o", "l", "u"}},
        })

    for name, rows in [("metro_lines_raw.csv", line_rows), ("metro_stations_raw.csv", st_rows)]:
        df = pd.DataFrame(rows)
        df["source"] = DATA_URL
        df["scraped_at"] = scraped_at
        df.to_csv(OUT / name, index=False, encoding="utf-8-sig")
        print(f"{name}: {len(df)} rows")
    print(pd.DataFrame(line_rows)[["line_code", "line_name", "type", "n_vertices"]].to_string(index=False))


if __name__ == "__main__":
    main()
