"""Run every cleaning step: data/raw/ -> data/interim/

python run_all.py
"""
from clean_bma_win import clean_bma_win
from clean_cctv import clean_cctv
from clean_metro_map import clean_metro_lines, clean_metro_stations
from clean_osm import clean_bus_routes, clean_bus_stops, clean_malls, clean_restaurants

STEPS = [clean_cctv, clean_bma_win, clean_metro_stations, clean_metro_lines,
         clean_malls, clean_restaurants, clean_bus_stops, clean_bus_routes]

if __name__ == "__main__":
    for step in STEPS:
        step()
    print("\nDone. Cleaned files are in data/interim/")
