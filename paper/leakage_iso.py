"""Isolate the two leakage channels on the panel dataset.

Channel A (siblings): a held-out row (t,s) has its {N-1} sibling stations at the
        same hour t in the training set -> the model can reconstruct it.
Channel B (lag): with lag_1 / lag_24 / roll_24 present, the model largely
        ignores siblings, which MASKS channel A.

=> Compare RandomKFold vs TimeSeriesSplit with and without the lag block.
   The no-lag rows isolate channel A.

The primary panel is the one in data/clean.csv; its label is supplied by --label
so the same script can be pointed at either dataset without mislabelling rows.
The UCI Bike Sharing panel is evaluated as a secondary reference when
data/raw/hour.csv is available locally; it is not required for the primary result.

Usage
-----
    python paper/leakage_iso.py --label synthetic       # primary = data/clean.csv
    python paper/leakage_iso.py --label real_uci --no-secondary

Writes results/R3_leakage_check.csv.
"""
import argparse
import io
import sys
import time
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import data_pipeline as DP
import forecast as F
from sklearn.model_selection import KFold

CFG = {"n_estimators": 120, "max_depth": 12, "min_samples_leaf": 2}
LAGS = ["lag_1", "lag_24", "roll_24"]
OUT_CSV = ROOT / "results" / "R3_leakage_check.csv"
HOUR = ROOT / "data" / "raw" / "hour.csv"
ROWS = []

ap = argparse.ArgumentParser(description="Leakage isolation check (R3).")
ap.add_argument("--label", default="synthetic",
                help="label for the primary panel read from data/clean.csv")
ap.add_argument("--no-secondary", action="store_true",
                help="skip the secondary UCI reference panel")
ap.add_argument("--out", default=None, help="override the output CSV path")
ARGS = ap.parse_args()
if ARGS.out:
    OUT_CSV = Path(ARGS.out)
PRIMARY_LABEL = ARGS.label


def run(df, feats, dataset, feature_set, tag):
    X = df[feats].to_numpy(dtype=np.float32)
    y = df["demand"].to_numpy(dtype=np.float32)
    res = {}
    for kind in ("RandomKFold", "TimeSeriesSplit"):
        if kind == "RandomKFold":
            folds = list(KFold(n_splits=5, shuffle=True, random_state=0).split(X))
        else:
            folds = F.make_folds(df, n_splits=5)
        t0 = time.time()
        scores = []
        for tr, te in folds:
            est = F.build_model("rf", seed=0, **CFG)
            est.fit(X[tr], y[tr])
            scores.append(F._metrics(y[te], est.predict(X[te])))
        res[kind] = {k: float(np.mean([s[k] for s in scores])) for k in ("rmse", "r2")}
        res[kind]["t"] = time.time() - t0
    r, t = res["RandomKFold"], res["TimeSeriesSplit"]
    gap = r["r2"] - t["r2"]
    for split, res_ in (("RandomKFold", r), ("TimeSeriesSplit", t)):
        ROWS.append({"dataset": dataset, "feature_set": feature_set, "split": split,
                     "rmse": round(res_["rmse"], 4), "r2": round(res_["r2"], 6)})
    print(f"\n--- {tag} ---")
    print(f"  RandomKFold     R2={r['r2']:.6f}  RMSE={r['rmse']:.4f}")
    print(f"  TimeSeriesSplit R2={t['r2']:.6f}  RMSE={t['rmse']:.4f}")
    print(f"  >>> leakage inflation dR2 = {gap:+.4f} "
          f"({'material' if gap > 0.05 else 'masked by the lag features'})")
    return gap


print("=" * 78)
print(f"PRIMARY: {PRIMARY_LABEL} panel (data/clean.csv, last 120 days of the series)")
print("=" * 78)
panel_all = pd.read_csv(ROOT / "data" / "clean.csv", parse_dates=["datetime"])
panel = F.canonical(
    panel_all[panel_all["datetime"] >= panel_all["datetime"].max() - pd.Timedelta(days=120)])
g1 = run(panel, F.FEATURES, PRIMARY_LABEL, "with_lag(12)",
         f"{PRIMARY_LABEL} / with lag features (12)")
g2 = run(panel, [f for f in F.FEATURES if f not in LAGS], PRIMARY_LABEL, "no_lag(9)",
         f"{PRIMARY_LABEL} / without lag features (9) -- isolates the sibling-row channel")

if not ARGS.no_secondary and HOUR.exists():
    print("\n" + "=" * 78)
    print("SECONDARY: UCI Bike Sharing panel (reference only)")
    print("=" * 78)
    real = F.canonical(DP.build_clean(n_stations=40, days=60, seed=0, raw_path=str(HOUR)))
    real = real[real["datetime"] >= real["datetime"].max() - pd.Timedelta(days=120)]
    g3 = run(real, F.FEATURES, "real_uci", "with_lag(12)", "UCI / with lag features (12)")
    g4 = run(real, [f for f in F.FEATURES if f not in LAGS], "real_uci", "no_lag(9)",
             "UCI / without lag features (9)")
elif not ARGS.no_secondary:
    print("\n[skip] data/raw/hour.csv not present locally; secondary reference omitted.")

df_out = pd.DataFrame(ROWS)
df_out["delta_r2"] = df_out.groupby(["dataset", "feature_set"])["r2"].transform(
    lambda s: s.iloc[0] - s.iloc[1])
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df_out.to_csv(OUT_CSV, index=False)

print("\n" + "=" * 78)
print("Citable conclusion for Section 3.3.3")
print("=" * 78)
for ds in df_out["dataset"].unique():
    for fs in df_out["feature_set"].unique():
        sub = df_out[(df_out.dataset == ds) & (df_out.feature_set == fs)].reset_index(drop=True)
        if len(sub) < 2:
            continue
        rel = (sub.r2[0] / sub.r2[1] - 1) * 100 if sub.r2[1] else float("nan")
        print(f"  {ds:10s} {fs:12s} RandomKFold R2={sub.r2[0]:.4f}  TSS R2={sub.r2[1]:.4f}  "
              f"dR2={sub.r2[0]-sub.r2[1]:+.4f}  (relative inflation {rel:.1f}%)")
print(f"\n[write] {OUT_CSV}")
print(df_out.to_string(index=False))
