"""Regenerate only the M3-owned figures: Fig.2 (station clusters) and Fig.3 (forecast).

Kept separate from report.run_allplots() on purpose. run_allplots() also redraws
Fig.4-6, which belong to the optimisation layer (M4/M5) and are driven by their own
result files; refreshing them from a partial data set would silently overwrite
another layer's figures with stale inputs.

Inputs (all produced by run_m3_synthetic.py):
    data/stations.csv
    results/E1_k_selection.csv
    data/predictions.csv

Usage:
    python paper/make_figs_m3.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import report

if __name__ == "__main__":
    report.fig_clusters()
    report.fig_forecast()
    print("[ok] Fig.2 and Fig.3 regenerated from the current results/ and data/.")
