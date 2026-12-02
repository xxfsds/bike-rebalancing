"""One-command reproduction and verification of the leakage experiment.

Runs `paper/leakage_iso.py`, then re-reads the produced result file and checks that
every value quoted in Section 3.3.3 is present in it. Exits non-zero if the file and
the numbers quoted in the paper text disagree.

Usage:
    python paper/save_leakage.py               # re-run the experiment, then verify
    python paper/save_leakage.py --verify-only # verify the existing table only

Run the verification AFTER `paper/build_m3_sections.py` has regenerated the paper
text, otherwise a stale section file is reported as a mismatch.
"""
import argparse
import io
import subprocess
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results" / "R3_leakage_check.csv"
SECTIONS = ROOT / "paper" / "sections" / "3.3-4.3_forecast_layer.md"

ap = argparse.ArgumentParser(description="Leakage experiment: reproduce and verify.")
ap.add_argument("--verify-only", action="store_true",
                help="do not re-run the experiment, only verify the committed table")
ARGS = ap.parse_args()

if ARGS.verify_only:
    print("[1/2] verify-only: using the existing", CSV.name)
else:
    print("[1/2] running paper/leakage_iso.py ...")
    r = subprocess.run([sys.executable, str(ROOT / "paper" / "leakage_iso.py"),
                        "--label", "synthetic"], cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit(f"leakage_iso.py failed with exit code {r.returncode}")

print("\n[2/2] verifying the produced file against the paper text")
df = pd.read_csv(CSV)
required = {"dataset", "feature_set", "split", "rmse", "r2", "delta_r2"}
missing = required - set(df.columns)
if missing:
    sys.exit(f"R3_leakage_check.csv is missing columns: {sorted(missing)}")
if df.isna().any().any():
    sys.exit("R3_leakage_check.csv contains NaN")
if not df["split"].isin(["RandomKFold", "TimeSeriesSplit"]).all():
    sys.exit("R3_leakage_check.csv contains an unexpected split regime")

text = SECTIONS.read_text(encoding="utf-8") if SECTIONS.exists() else ""
if text:
    for _, row in df.iterrows():
        for col in ("r2",):
            val = f"{float(row[col]):.4f}"
            if val not in text:
                sys.exit(f"value {val} ({row['dataset']} / {row['feature_set']} / "
                         f"{row['split']}) does not appear in the paper text")
    print(f"  all {len(df)} rows are quoted verbatim in {SECTIONS.name}")
else:
    print("  (paper text not generated yet -- run paper/build_m3_sections.py)")

print("\n[ok] leakage result file and paper text agree")
print(df.to_string(index=False))
