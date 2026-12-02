"""Run the whole analysis on data/processed/taxi_panel.csv -> outputs/tables + outputs/figures

python run_all.py
"""
import anova_chi2
import correlation
import regression
from analysis_utils import FIGURES, TABLES, load_panel

if __name__ == "__main__":
    panel = load_panel()
    print(f"panel: {len(panel)} frames, {panel['camera_id'].nunique()} cameras, "
          f"{panel['date'].min()} to {panel['date'].max()}")
    correlation.run(panel)
    anova_chi2.run(panel)
    regression.run(panel)
    print(f"\nDone. Tables in {TABLES}, figures in {FIGURES}")
