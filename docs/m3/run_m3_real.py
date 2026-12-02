# -*- coding: utf-8 -*-
"""Re-measure the prediction layer on the real UCI Bike Sharing panel.

This is the real-panel counterpart of `run_m3_synthetic.py`. It exists on the
`feature/m3-delivery` branch so that the comparison between the two panels can
be reproduced from a clean checkout; it is not part of `main`, because the
repository is on the synthetic panel.

It reads the official UCI hourly file from `data/raw/hour.csv` (SHA256
e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f) and writes
its results into `docs/m3/real_panel/`, so the repository's own `results/`
directory is left untouched.

Usage:
    python docs/m3/run_m3_real.py

Runtime: roughly 50 minutes on the reference machine (695,160 rows; the
feed-forward network is the bottleneck).
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

import config as C
import data_pipeline as DP
import forecast as FC

# Write the real-panel results next to this script instead of into results/.
OUT = ROOT / "docs" / "m3" / "real_panel"
OUT.mkdir(parents=True, exist_ok=True)
C.RES_DIR = OUT
C.TAB_DIR = OUT

HOUR = ROOT / "data" / "raw" / "hour.csv"
t_start = time.time()
print("=" * 78)
print(f"[env] BR_N_JOBS={os.environ.get('BR_N_JOBS')}  C.N_JOBS={C.N_JOBS}")
print("=" * 78)

# ---------------------------------------------------------------- L0
print("\n[L0] data layer: DP.run(raw_path=...) -- REAL UCI panel")
df, stations, ks = DP.run(n_stations=C.N_STATIONS, days=C.DAYS, seed=0, raw_path=str(HOUR))
print(f"[L0] clean.csv {len(df)} rows / {len(stations)} stations; best k="
      f"{int(ks.loc[ks['silhouette'].idxmax(), 'k'])}")

# Sanity check: roll_24 must be computed within a station, never across stations.
exp_roll = df.groupby("station_id", observed=True)["demand"].transform(
    lambda s: s.shift(1).rolling(24, min_periods=6).mean())
exp_roll = df.assign(_r=exp_roll).groupby("station_id", observed=True)["_r"].transform(
    lambda s: s.fillna(s.mean()))
ok_roll = bool(np.allclose(df["roll_24"], exp_roll))
print(f"[CHECK] roll_24 is computed within station: {ok_roll}")
assert ok_roll, "roll_24 still crosses station boundaries"

# ---------------------------------------------------------------- L1
print("\n[L1] forecast layer (full mode: seeds=%s, cv_splits=%d)" % (C.SEEDS, C.CV_SPLITS))
folds = FC.make_folds(df, n_splits=C.CV_SPLITS)
e2 = FC.run_e2_baseline(df, seeds=C.SEEDS, folds=folds)
e3, cfgs = FC.run_e3_main(df, seeds=C.SEEDS, folds=folds, fast=False)
e4 = FC.run_e4_ablation(df, cfgs["rf"], folds=folds)
FC.feature_importance(df, cfgs["rf"])
pred = FC.predict_all(df, {**cfgs, "linear": {}}, seed=0)
e4.to_csv(C.TAB_DIR / "tab2_ablation.csv", index=False)

# Table 1: aggregate E2 + E3 exactly the way report.py does it
both = pd.concat([e2, e3], ignore_index=True)
tab1 = (both.groupby("model", as_index=False)
        .agg(rmse=("rmse", "mean"), mae=("mae", "mean"), r2=("r2", "mean"))
        .round(4).sort_values("r2", ascending=False))
tab1.to_csv(C.TAB_DIR / "tab1_forecast.csv", index=False)

# ---------------------------------------------------------------- manifest
import sklearn
manifest = {
    "experiment": "M3 forecast layer -- real UCI panel, full mode, fold-aligned",
    "input": {
        "source": "real_uci",
        "raw_file": "data/raw/hour.csv",
        "raw_sha256": "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f",
        "generator": None,
        "n_stations": C.N_STATIONS,
        "seed": 0,
        "note": "UCI hour.csv is city-level and hourly; the station dimension is a "
                "documented synthetic split (data_pipeline.load_uci_hour).",
    },
    "dataset": {
        "rows": int(len(df)),
        "stations": int(len(stations)),
        "unique_timestamps": int(df["datetime"].nunique()),
        "date_range": [str(df["datetime"].min()), str(df["datetime"].max())],
    },
    "seeds": C.SEEDS,
    "cv_splits": C.CV_SPLITS,
    "test_size": C.TEST_SIZE,
    "predictions_rows": int(len(pred)),
    "best_model": str(e3.loc[e3["r2"].idxmax(), "model"]),
    "best_r2": float(e3["r2"].max()),
    "n_jobs": C.N_JOBS,
    "n_jobs_note": "train_time is not comparable across machines unless n_jobs is stated",
    "select_margin": FC.SELECT_MARGIN,
    "selected_configs": {k: str(v) for k, v in cfgs.items()},
    "config": {
        "lags": C.LAGS,
        "cv_splits": C.CV_SPLITS,
        "test_size": C.TEST_SIZE,
        "rf_grid": C.RF_GRID,
        "mlp_grid": C.MLP_GRID,
        "n_visit": C.N_VISIT,
        "fleet": C.FLEET,
        "vehicle_capacity": C.VEH_CAP,
        "opt_budget": C.OPT_BUDGET,
        "lambda_penalty": C.LAMBDA_PENALTY,
        "k_served": C.K_SERVED,
    },
    "environment": {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "cpu": platform.processor(),
    },
    "note": "Paper numbers must be read from results/*.csv. train_time is not comparable "
            "across machines unless n_jobs is stated.",
}
(C.RES_DIR / "run_manifest.json").write_text(
    json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

print("\n" + "=" * 78)
print(f"[done] {time.time()-t_start:.1f}s")
print("\n[E2]\n" + e2.to_string(index=False))
print("\n[E3]\n" + e3.to_string(index=False))
print("\n[E4]\n" + e4.to_string(index=False))
print("\n[Tab.1]\n" + tab1.to_string(index=False))
print("\n[E1_k_selection]\n" + ks.to_string(index=False))
print("\n[stations cluster]\n" + stations["cluster"].value_counts().sort_index().to_string())
print(f"\n[base_demand] mean={stations['base_demand'].mean():.4f} "
      f"min={stations['base_demand'].min():.3f} max={stations['base_demand'].max():.3f}")
print(f"[predictions] rows={len(pred)} NaN={int(pred.isna().sum().sum())}")
print(f"\n[manifest] {C.RES_DIR / 'run_manifest.json'}")
