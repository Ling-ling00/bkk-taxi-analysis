"""Run all 3 scraping scripts in order (if one fails, continue with the next and summarize at the end).

python run_all.py
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "scrape_bma_win.py",          # Source 1: BMA GIS (motorcycle taxi stands)
    "scrape_metro_map.py",        # Source 2: metro-map.net (rail transit)
    "scrape_osm.py",              # Source 3: OpenStreetMap (malls, restaurants, bus stops)
]

results = {}
for s in SCRIPTS:
    print(f"\n{'=' * 70}\n>>> {s}\n{'=' * 70}", flush=True)
    rc = subprocess.call([sys.executable, str(HERE / s)], cwd=HERE)
    results[s] = "OK" if rc == 0 else f"FAILED (exit {rc})"

print("\nSummary:")
for s, r in results.items():
    print(f"  {r:<18} {s}")
print(f"\nOutput files are in: {HERE.parent / 'data' / 'raw'}")
