# -*- coding: utf-8 -*-
"""Separate the two effects on the forecast results.

  A) the roll_24 cross-station leakage  (fixed in data_pipeline on 2026-11-29)
  B) the fold-mask misalignment       (introduced by canonical(), fixed today)

Method: build the synthetic panel twice -- once with the current (within-station)
roll_24 and once with the old (cross-station) roll_24 -- and evaluate the same
model on the same integer-index folds for both. The folds are identical in both
runs, so any difference is attributable to the feature definition alone.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import config as C
import data_pipeline as DP
import forecast as FC

CFG = {"n_estimators": 120, "max_depth": 12, "min_samples_leaf": 2}


def leaky_roll_24(df: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the pre-2026-11-29 definition: a rolling window over the whole
    frame, which straddles station boundaries."""
    df = df.copy()
    g = df.groupby("station_id", observed=True)["demand"]
    df["roll_24"] = g.shift(1).rolling(24, min_periods=6).mean()
    for col in ["lag_1", "lag_24", "roll_24"]:
        df[col] = df.groupby("station_id", observed=True)[col].transform(
            lambda s: s.fillna(s.mean()))
    return df


df, stations, ks = DP.run(n_stations=40, days=60, seed=0)
df_leak = leaky_roll_24(df)

# how different are the two feature definitions?
a = df["roll_24"].to_numpy(dtype=float)
b = df_leak["roll_24"].to_numpy(dtype=float)
print(f"roll_24: current vs leaky -- max|diff| = {np.abs(a - b).max():.6f}, "
      f"mean|diff| = {np.abs(a - b).mean():.6f}")
print(f"         rows that differ at all: {int((np.abs(a - b) > 1e-9).sum())} / {len(a)}")

folds = FC.make_folds(df, n_splits=C.CV_SPLITS)
print(f"\nfolds: {len(folds)} splits, integer indices, canonical order")
for tag, frame in (("roll_24 WITHIN station (current)", df),
                   ("roll_24 ACROSS stations (leaky)", df_leak)):
    m, dt, _ = FC.evaluate_cv(frame, "rf", seed=0, folds=folds, **CFG)
    print(f"  {tag:34s} RF seed0  R2={m['r2']:.4f}  RMSE={m['rmse']:.4f}  ({dt:.1f}s)")

# same comparison with the lag block removed
no_lag = [f for f in FC.FEATURES if f not in ("lag_1", "lag_24", "roll_24")]
print()
for tag, frame in (("roll_24 WITHIN station (current)", df),
                   ("roll_24 ACROSS stations (leaky)", df_leak)):
    m, dt, _ = FC.evaluate_cv(frame, "rf", seed=0, folds=folds, **CFG)
    print(f"  [full feature set] {tag:34s} R2={m['r2']:.4f}")
