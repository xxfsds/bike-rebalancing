# Reproducing the unified M5 experiments

Both batches used frozen code `29398f93dbe20e0b1e18cf8dd0e4b1d74d606561` and Windows Python 3.12.14 with `BR_N_JOBS=1`. The original Manifests record the actual package versions (NumPy 2.5.5, pandas 3.1.1, SciPy 1.18.1, scikit-learn 1.9.1 and Matplotlib 3.11.2), source checksums, and protocol.

Use a separate checkout of that commit with the recorded environment and choose two new, empty output directories outside the repository. From the repository root, run the commands below. Set `BR_N_JOBS=1` in the shell beforehand (`$env:BR_N_JOBS = "1"` in PowerShell).

```bash
python run_all.py --output-dir ../reproduced-synthetic
python run_real_uci.py --output-dir ../reproduced-uci
```

The UCI entry point reads the tracked `data/raw/hour.csv`. Use the file hash in the UCI Manifest to check the input. The CRLF bytes used in the recorded run and the LF Git blob differ only in line endings. The underlying data are citywide hourly counts apportioned across 40 synthetic stations. The synthetic panel provides the paper's primary results. E7 uses independently generated synthetic scaling instances in both batches. Timings are machine dependent.

## E6 statistics

The E6 input CSVs are in the [synthetic results](synthetic/results/) and [UCI results](uci/results/) directories. Each contains a station summary and round file, with the hourly counterparts under `e6_hourly/`. The paired change is `100 × (cost_true at the noise level − cost_true at 0%) / cost_true at 0%`, joining within each noise mode on the round identifier. Cost columns in the CSVs are rounded to three decimals. We recomputed the paired values from those columns and cross-checked the published summaries within their rounding precision.

Fig.5 uses the population SD of the 20 paired changes, with denominator 20 (`ddof=0`). For nonzero noise, the two-sided paired t test compares the mean change with zero. It uses sample SD (`ddof=1`), standard error `s / sqrt(20)`, and 19 degrees of freedom. The test uses the recomputed percentages before display rounding. Holm correction uses one family of six comparisons per batch (two modes × three nonzero levels) with alpha 0.05. A constant vector has no t statistic. Its raw and adjusted p values are blank, and its Holm input is 1 to retain all six comparisons. The 0% reference has no test and is outside the family. A zero cost denominator would make the percentage undefined. Both batches had positive 0% costs.

The [prospective analysis protocol](e6-analysis-protocol.txt) records the assumptions and limitations. The tests concern the fixed fitted models and dispatch instances, with 20 round randomizations supplying the differences. Ties, non-normality and the small number of rounds limit inference. The figure bars describe round-to-round variation.

## Published files and omissions

Each batch directory contains the E1–E7 results, supporting R1/R2 tables, E5 cost and count traces, both E6 summary and round files, the p-value audit, six PDF and PNG figure pairs, Tab.1–Tab.3, the original Manifest, and numeric and figure acceptance reports. Paths listed by the Manifest and acceptance report are relative to the batch directory.

The original Manifest and acceptance report retain the run's full inventory. For each batch, `data/clean.csv`, `data/predictions.csv`, `data/cost_matrix.npy` and `data/grid_meta.npz` are omitted. The commands above regenerate them. Fig.3's published PDF and PNG are included, and replotting Fig.3 requires the regenerated predictions. The Tab.4 literature template, local process logs and exit markers, caches, and temporary tests are also omitted. Original run files stay in local storage.

Verify the archived files with [SHA256SUMS](SHA256SUMS). From this directory, run `sha256sum -c SHA256SUMS` or compare the listed values with PowerShell `Get-FileHash -Algorithm SHA256`.
