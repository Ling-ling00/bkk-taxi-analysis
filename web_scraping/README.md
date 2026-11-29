# Web scraping — data around the CCTV cameras

| Script | Source | Method | Output in `raw/` |
|---|---|---|---|
| `scrape_bma_win.py` | BMA GIS — motorcycle taxi stands ([map](https://cpudgiportal.bangkok.go.th/portal/apps/webappviewer/index.html?id=daad2761800e469f89dcf91bea0faeac)) | ArcGIS REST API (paged, 1,000 rows per request) | `bma_win_raw.csv/.json`, `bma_win_layer_meta.json` |
| `scrape_metro_map.py` | [metro-map.net](https://metro-map.net/th/bangkok/) — 9 rail lines, 179 stations | JSON loaded by the site's Leaflet map (`/mapdata/th/bangkok.json`) | `metro_stations_raw.csv`, `metro_lines_raw.csv`, `metro_map_raw.json` |
| `scrape_osm.py` | OpenStreetMap — malls, restaurants/cafes, bus stops + routes serving them | Overpass API: `shop=mall/department_store`, `amenity=restaurant/fast_food/cafe/food_court/ice_cream`, `highway=bus_stop` + relation `route=bus` (one function each) | `osm_malls_raw.csv/.json`, `osm_restaurants_raw.csv/.json`, `osm_bus_stops_raw.csv/.json`, `osm_bus_routes_raw.csv` (in `data/raw/osm/`) |

`osm_utils.py` holds the helpers used by `scrape_osm.py` (Overpass request with server fallback, Bangkok / bbox area filter, converting OSM elements to rows, saving). OSM output goes to `data/raw/osm/`.

## How to run
```
pip install requests pandas
python run_all.py                       # run all 3 scripts
python scrape_osm.py                    # or run one script
python scrape_osm.py --only malls       # only some OSM scrapers (malls / restaurants / bus_stops)
```
`scrape_osm.py` fetches all of Bangkok by default. Pass `--bbox south,west,north,east` to limit the area.

## Notes
- Files in `raw/` keep every field the source provides. Nothing is filtered or joined with the camera locations yet.
- CSVs are saved as `utf-8-sig` so Thai text displays correctly in Excel.
- OSM: every tag is in its own `tag:<key>` column, e.g. `tag:name`, `tag:cuisine`, `tag:opening_hours`.
- Overpass is a public server and sometimes returns 504/429 when busy. The scripts try several servers automatically; if all fail, wait a while and run again.
