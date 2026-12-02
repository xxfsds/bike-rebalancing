# -*- coding: utf-8 -*-
"""Demonstration: why a fold split must be carried as integer row indices.

The problem
-----------
`evaluate_cv` applies `canonical()` to the frame before it fits anything, so the
estimator always sees the rows in `(datetime, station_id)` order. A fold
definition that was computed on a *different* row order therefore no longer
points at the same records.

A boolean mask is **positional**: it selects whichever rows currently sit at
those positions. An integer index is not: it names a record. Once the frame is
re-sorted, the same mask selects a different set of rows -- the time window
still looks right, but the records inside it have changed, so the split
silently stops being the split that was intended.

This script reproduces both variants against the current code and reports the
difference in R2. It is the measurement quoted in Section 2.1 of
`paper/README_M3_HANDOFF.md`.

Usage
-----
    python probe_fold_alignment.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as C
import data_pipeline as DP
import forecast as FC
from sklearn.model_selection import TimeSeriesSplit

CFG = {"n_estimators": 120, "max_depth": 12, "min_samples_leaf": 2}


def legacy_make_folds(df, n_splits):
    """The pre-2026-12-01 fold construction: boolean masks over the caller's row order."""
    times = np.sort(df["datetime"].unique())
    tscv = TimeSeriesSplit(n_splits=n_splits)
    folds = []
    for tr_idx, te_idx in tscv.split(times):
        tr_mask = df["datetime"].isin(pd.Index(times[tr_idx])).to_numpy()
        te_mask = df["datetime"].isin(pd.Index(times[te_idx])).to_numpy()
        folds.append((tr_mask, te_mask))
    return folds


print("=" * 78)
print("Building the synthetic panel (station-major order, as data_pipeline returns it)")
print("=" * 78)
df, stations, ks = DP.run(n_stations=C.N_STATIONS, days=C.DAYS, seed=0)
can = FC.canonical(df)
print(f"rows={len(df)}  stations={df['station_id'].nunique()}")
print(f"row order changed by canonical(): {not df['datetime'].equals(can['datetime'])}")
print(f"first station_id  station-major={df['station_id'].iloc[0]}  "
      f"canonical={can['station_id'].iloc[0]}")

print()
print("=" * 78)
print("A) legacy folds: boolean masks computed on the station-major frame")
print("=" * 78)
legacy = legacy_make_folds(df, n_splits=C.CV_SPLITS)
t0 = time.time()
m_legacy, _, _ = FC.evaluate_cv(can, "rf", seed=0, folds=legacy, **CFG)
print(f"  RF seed 0  R2={m_legacy['r2']:.4f}  RMSE={m_legacy['rmse']:.4f}  "
      f"({time.time() - t0:.1f}s)")

print()
print("=" * 78)
print("B) current folds: integer row indices computed on the canonical frame")
print("=" * 78)
current = FC.make_folds(can, n_splits=C.CV_SPLITS)
t0 = time.time()
m_current, _, _ = FC.evaluate_cv(can, "rf", seed=0, folds=current, **CFG)
print(f"  RF seed 0  R2={m_current['r2']:.4f}  RMSE={m_current['rmse']:.4f}  "
      f"({time.time() - t0:.1f}s)")

print()
print("=" * 78)
print("Why the two differ")
print("=" * 78)
d_r2 = m_current["r2"] - m_legacy["r2"]
print(f"  dR2 (current - legacy) = {d_r2:+.4f}")

# How badly are the records scrambled? Compare the test rows of fold 0.
tr_legacy, te_legacy = legacy[0]
tr_current, te_current = current[0]
te_legacy_idx = np.flatnonzero(te_legacy)
te_current_idx = np.asarray(te_current)
overlap = len(np.intersect1d(te_legacy_idx, te_current_idx))
print(f"  fold 0 test rows: legacy={len(te_legacy_idx)}  current={len(te_current_idx)}  "
      f"shared={overlap}  ({100.0 * overlap / max(len(te_current_idx), 1):.1f}%)")
same_hours = can.loc[te_legacy_idx, "datetime"].isin(can.loc[te_current_idx, "datetime"]).mean()
print(f"  share of legacy test rows whose timestamp is also a current test timestamp: "
      f"{same_hours:.4f}")

# What the legacy split actually selects, expressed in timestamps.
leg_times = can.loc[te_legacy_idx, "datetime"]
cur_times = can.loc[te_current_idx, "datetime"]
print(f"  legacy test timestamps: {leg_times.min()} .. {leg_times.max()} "
      f"({leg_times.nunique()} distinct)")
print(f"  current test timestamps: {cur_times.min()} .. {cur_times.max()} "
      f"({cur_times.nunique()} distinct)")

print()
print("=" * 78)
print("Conclusion")
print("=" * 78)
print(f"  The two splits differ by {d_r2:+.4f} R2 on identical data, identical folds")
print("  boundaries and identical hyper-parameters. The only difference is whether the")
print("  split was carried as a positional mask or as an index that names a record.")
print("  `forecast.make_folds` now returns integer indices and every consumer calls")
print("  `canonical()` first, which removes the failure mode entirely.")
print("=" * 78)
