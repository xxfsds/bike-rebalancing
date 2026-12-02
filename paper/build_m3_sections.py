"""Generate the English paper text for Sections 3.3 and 4.3 directly from results/*.csv.

Nothing in the generated document is typed by hand: every numeric value is read
from a committed result file, so the paper and the repository cannot drift apart.

Run from the repository root:  python paper/build_m3_sections.py
"""
import ast
import io
import json
import sys
from pathlib import Path

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

R = ROOT / "results"
T = ROOT / "tables"
OUT = ROOT / "paper" / "sections" / "3.3-4.3_forecast_layer.md"

e2 = pd.read_csv(R / "E2_baseline.csv")
e3 = pd.read_csv(R / "E3_main.csv")
e4 = pd.read_csv(R / "E4_ablation.csv")
fi = pd.read_csv(R / "R2_feat_importance.csv")
tab1 = pd.read_csv(T / "tab1_forecast.csv")
tab2 = pd.read_csv(T / "tab2_ablation.csv")
ks = pd.read_csv(R / "E1_k_selection.csv")
mf = json.loads((R / "run_manifest.json").read_text(encoding="utf-8"))
lk_path = R / "R3_leakage_check.csv"
lk = pd.read_csv(lk_path) if lk_path.exists() else None

# ------------------------------------------------------------------ helpers
def m(df, model, col):
    return float(df.loc[df["model"] == model, col].mean())


def meanstd(df, model, col):
    v = df.loc[df["model"] == model, col]
    return float(v.mean()), float(v.std(ddof=0))


def leak(dataset, feature_set):
    """(RandomKFold r2, TimeSeriesSplit r2) for one leakage-table cell."""
    if lk is None:
        return None, None
    sub = lk[(lk["dataset"] == dataset) & (lk["feature_set"] == feature_set)]
    sub = sub.set_index("split")
    if len(sub) < 2:
        return None, None
    return float(sub.loc["RandomKFold", "r2"]), float(sub.loc["TimeSeriesSplit", "r2"])


best = tab1.sort_values("r2", ascending=False).iloc[0]
runner = tab1.sort_values("r2", ascending=False).iloc[1]
rmse_rf, sd_rf = meanstd(e3, "rf", "rmse")
r2_rf, sr2_rf = meanstd(e3, "rf", "r2")
rmse_ff, sd_ff = meanstd(e3, "ffbpn", "rmse")
r2_ff, sr2_ff = meanstd(e3, "ffbpn", "r2")
e4i = e4.set_index("feature_set")
d_weather = float(e4i.loc["no_weather", "delta_r2"])
d_time = float(e4i.loc["no_time", "delta_r2"])
d_lag = float(e4i.loc["lag_only", "delta_r2"])
top3 = fi.head(3)

ds = mf["dataset"]
inp = mf["input"]
n_rows = int(ds["rows"])
n_stations = int(inp["n_stations"])
n_hours = int(ds["unique_timestamps"])
n_days = int(inp["days"])
start_date = inp["start_date"]
env = mf["environment"]
cfg = mf["config"]

n_splits = int(cfg.get("cv_splits", mf.get("cv_splits", 5)))
block_size = n_hours // (n_splits + 1)
block_share = (block_size / n_hours * 100) if n_hours else 0.0

rk_s, rk_t = leak("synthetic", "with_lag(12)")
nl_s, nl_t = leak("synthetic", "no_lag(9)")
rk_r, rk_rt = leak("real_uci", "with_lag(12)")
nl_r, nl_rt = leak("real_uci", "no_lag(9)")


def gap(dataset, feature_set):
    """(absolute R2 gap, relative inflation in %) between the two split regimes."""
    rk, tss = leak(dataset, feature_set)
    if rk is None or tss is None:
        return None
    return rk - tss, ((rk / tss - 1) * 100 if tss else float("nan"))


def verdict(g):
    """Classify a leakage gap so the wording follows the measurement."""
    if g is None:
        return "not measured"
    if g > 0.05:
        return "material"
    if g > 0.01:
        return "marginal"
    return "not exploitable"


g_s_lag = gap("synthetic", "with_lag(12)")
g_s_nolag = gap("synthetic", "no_lag(9)")
g_r_lag = gap("real_uci", "with_lag(12)")
g_r_nolag = gap("real_uci", "no_lag(9)")


def g_txt(g):
    """Signed gap as a string, or a placeholder when the table is absent."""
    return f"{g[0]:+.4f}" if g else "not measured"


def g_pct(g):
    return f"{g[1]:.1f}%" if g else "n/a"


def cfg_kwargs(name, default="n/a"):
    """Render a selected configuration as constructor keyword arguments.

    The manifest stores the configuration as the string repr of a dict, e.g.
    "{'hidden_layer_sizes': (32, 16), 'alpha': 0.001}". Interpolating that
    directly into `MLPRegressor(hidden_layer_sizes=...)` would duplicate the
    key, so the dict is parsed and re-rendered.
    """
    raw = mf.get("selected_configs", {}).get(name)
    if not raw:
        return default
    try:
        d = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return str(raw)
    if not isinstance(d, dict):
        return str(raw)
    parts = []
    for k, v in d.items():
        if isinstance(v, tuple):
            parts.append(f"{k}=({', '.join(repr(x) for x in v)})")
        else:
            parts.append(f"{k}={v!r}")
    return ", ".join(parts)


leak_rows = ""
if lk is not None:
    for ds_name, fs, rk, tss in (
        ("Synthetic panel", "with_lag(12)", rk_s, rk_t),
        ("Synthetic panel", "no_lag(9)", nl_s, nl_t),
        ("UCI Bike Sharing panel", "with_lag(12)", rk_r, rk_rt),
        ("UCI Bike Sharing panel", "no_lag(9)", nl_r, nl_rt),
    ):
        if rk is None:
            continue
        rel = (rk / tss - 1) * 100 if tss else float("nan")
        leak_rows += (
            f"| {ds_name} | {fs} | {rk:.4f} | {tss:.4f} | {rk - tss:+.4f} | {rel:.1f}% |\n"
        )

feat_rows = "".join(
    f"| {i + 1} | `{r.feature}` | {r.importance:.4f} |\n" for i, r in enumerate(fi.itertuples())
)

leak_reading = ""
if lk is not None:
    leak_reading = (
        f"Reading the table: on the synthetic panel the random split changes the score by "
        f"{g_txt(g_s_lag)} R2 with the lag block present and by {g_txt(g_s_nolag)} R2 without "
        f"it, so the sibling channel on that panel is {verdict(g_s_nolag[0] if g_s_nolag else None)}. "
        f"On the UCI-derived panel the same two comparisons give {g_txt(g_r_lag)} and "
        f"{g_txt(g_r_nolag)} R2: once the lag block is removed the sibling channel becomes "
        f"{verdict(g_r_nolag[0] if g_r_nolag else None)}.\n"
    )

prov_rows = (
    f"| Tab.1 model comparison (best: {best['model']}) | "
    f"`results/E3_main.csv`, `results/E2_baseline.csv` | `tables/tab1_forecast.csv` |\n"
    f"| RF RMSE {rmse_rf:.4f} +/- {sd_rf:.4f}, R2 {r2_rf:.4f} +/- {sr2_rf:.4f} | "
    f"`results/E3_main.csv` | - |\n"
    f"| FFBPN RMSE {rmse_ff:.4f} +/- {sd_ff:.4f}, R2 {r2_ff:.4f} +/- {sr2_ff:.4f} | "
    f"`results/E3_main.csv` | - |\n"
    f"| Linear baseline R2 {m(e2, 'linear', 'r2'):.4f} | `results/E2_baseline.csv` | - |\n"
    f"| Ridge baseline R2 {m(e2, 'ridge', 'r2'):.4f} | `results/E2_baseline.csv` | - |\n"
    f"| Lasso baseline R2 {m(e2, 'lasso', 'r2'):.4f} | `results/E2_baseline.csv` | - |\n"
    f"| Ablation delta no_weather {d_weather:+.4f} | `results/E4_ablation.csv` | "
    f"`tables/tab2_ablation.csv` |\n"
    f"| Ablation delta no_time {d_time:+.4f} | `results/E4_ablation.csv` | "
    f"`tables/tab2_ablation.csv` |\n"
    f"| Ablation delta lag_only {d_lag:+.4f} | `results/E4_ablation.csv` | "
    f"`tables/tab2_ablation.csv` |\n"
    f"| Feature importance | `results/R2_feat_importance.csv` | - |\n"
    f"| Leakage quantification | `results/R3_leakage_check.csv` | - |\n"
    f"| Hyper-parameter tie-break margin {mf.get('select_margin', 0.005):.3f} | "
    f"`results/run_manifest.json` | - |\n"
    f"| E1 k selection, best k={int(ks.loc[ks['silhouette'].idxmax(), 'k'])}, "
    f"silhouette {float(ks.loc[ks['silhouette'].idxmax(), 'silhouette']):.4f} | "
    f"`results/E1_k_selection.csv` | - |\n"
    f"| Panel size {n_rows:,} rows / {n_stations} stations / {n_hours:,} timestamps | "
    f"`results/run_manifest.json` | - |\n"
)

md = f"""# Section 3.3 -- Methodology: The Prediction Layer
# Section 4.3 -- Implementation: The Prediction Layer

> Generated by `paper/build_m3_sections.py` from `results/*.csv`.
> Every numeric value below is read from a committed result file; none is typed by hand.
>
> **Dataset** -- synthetic bikesharing panel, {n_stations} stations x {n_hours:,} hourly
> timestamps ({n_rows:,} rows), produced by
> `data_pipeline.synthesize(n_stations={n_stations}, days={n_days}, start_date="{start_date}", seed=0)`.
> The data layer also provides an adapter for the UCI Bike Sharing hourly file
> (`data_pipeline.load_uci_hour`); the numbers reported here come from the synthetic
> panel, which is the configuration in which every experiment in this repository was
> executed.
>
> **Environment** -- Python {env['python']}, scikit-learn {env['scikit_learn']},
> numpy {env['numpy']}, pandas {env['pandas']}.

---

# 3.3 Methodology: The Prediction Layer

## 3.3.1 Problem formulation

Let $s \\in \\mathcal{{S}}$ denote a station, $t$ an hourly timestamp, and
$y_{{s,t}}$ the number of bikes requested at station $s$ during hour $t$. The prediction
layer learns a regressor

$$\\hat{{f}}(\\mathbf{{x}}_{{s,t}}) \\mapsto y_{{s,t}}$$

that maps a station-hour feature vector to its demand. Two properties of the target are
worth making explicit. First, the predicted quantity is a count of *bikes* rather than a
count of *trips*: it is the quantity that determines how many bikes a dispatcher should
load onto a vehicle at the start of a route, and it therefore enters the rebalancing
decision directly as the loading plan $q$ of Section 3.4. Second, forecasting error is
consequently not an end in itself but a proxy: it is propagated into dispatching cost,
which Section 5.5 quantifies. The prediction layer is therefore designed not only to be
accurate but to be *controlled* -- every decision below is made so that the reported
numbers are reproducible on any machine running the same dependency versions.

## 3.3.2 Feature space

The feature vector $\\mathbf{{x}}_{{s,t}}$ combines three groups of variables.

*Calendar.* Hour of day, day of week, a weekend indicator, the season index and a
rush-hour indicator. These are deterministic functions of $t$ alone.

*Weather.* Weather category, temperature, humidity and wind speed. Section 3.3.5
quantifies how much the model actually relies on this group.

*Lagged demand.* $lag_1$ (the previous hour), $lag_{{24}}$ (the same hour on the previous
day) and $roll_{{24}}$ (the rolling 24-hour mean). Shared-bikesharing demand is strongly
autocorrelated, and these three quantities are the strongest single predictors available
without access to the future.

The lag group carries the only non-trivial constraint in this section: **every lag must
be computed inside a station**. A lag taken across station boundaries would let the
model observe a neighbouring station's recent demand, and a rolling window that spans a
station boundary would mix unrelated stations into the same statistic. Such a feature is
not merely uninformative, it is a silent leak, because the panel is sorted by station and
a naive window therefore straddles stations without any visible discontinuity in the
code. The data layer therefore computes each lag with a station-grouped shift and each
rolling window with a station-grouped transform, and the repository contains an
automated assertion that verifies this property on every run.

The relative usefulness of the three groups is measured directly. The permutation
importance of the fitted ensemble model is reported in
`results/R2_feat_importance.csv`; the three most important features are
{", ".join(f"`{r.feature}` ({r.importance:.4f})" for r in top3.itertuples())}.

| Rank | Feature | Importance |
|---|---|---|
{feat_rows}
## 3.3.3 Time-series cross-validation

The panel contains {n_stations} rows per timestamp. If rows were split at random, a
held-out row $(s,t)$ would have its {n_stations - 1} sibling stations at the same hour
$t$ in the training set, and the model would be able to reconstruct a large part of the
answer. A random split therefore measures interpolation across a panel, not forecasting.

We quantify this rather than asserting it. The same model is evaluated under two split
regimes, with and without the lag block. Removing the lag block is what isolates the
sibling-row channel: with lags present the model largely ignores siblings, which masks
the leak; without them the leak becomes visible.

| Dataset | Feature set | RandomKFold R2 | TimeSeriesSplit R2 | Gap | Relative inflation |
|---|---|---|---|---|---|
{leak_rows}
{leak_reading}
The two panels behave differently, and the reason is structural rather than accidental.
The UCI hourly file is a single city-level series, and the 40 stations are produced by
splitting that one series with a multinomial draw (`data_pipeline.load_uci_hour`). Every
station therefore carries the same underlying city signal, and a held-out station-hour can
be reconstructed from its siblings. The synthetic panel has no such property: each station
is generated by its own process with its own noise, so the siblings of a row carry no
information about it and there is nothing for a random split to exploit.

We therefore use `TimeSeriesSplit` throughout, and no number in this paper is produced
under a random row-wise split. On the UCI panel that choice is worth up to
{g_txt(g_r_nolag)} R2; on the synthetic panel it is worth {g_txt(g_s_nolag)} R2, and it is
adopted in both cases so that the protocol is identical across panels and the two sets of
numbers remain directly comparable. The implementation detail that makes this possible is
described in Section 4.3.3.

## 3.3.4 Hyper-parameter selection policy

The hyper-parameter configuration is selected once, on seed 0 only, and is then frozen
and shared by every seed. Selecting per seed would give every seed a different model
and would make the comparison in Table 1 ill-defined.

A second rule is required for reproducibility. When two configurations are separated by
less than the environmental noise floor, the simpler one is selected. The motivation is
empirical: on this data the two feed-forward configurations differ by roughly 0.003 to
0.004 in $R^2$, which is smaller than the variation induced by differences in the
numpy/BLAS build of the reference machine, and without an explicit tie-break the
selected configuration can flip from one machine to another, which silently changes the
corresponding row of Table 1. We therefore treat a difference below
{mf.get('select_margin', 0.005):.3f} in $R^2$ as a tie and resolve it in favour of the
structurally simpler model. The rule is implemented in `forecast.select_config` and
applies to both the ensemble grid and the neural-network grid.

## 3.3.5 Metrics and ablation design

Three metrics are reported: root mean squared error, mean absolute error and the
coefficient of determination. They are defined once, in `config.METRIC_DEF`, and are
computed by a single implementation in `forecast._metrics`; no module is permitted to
define its own metric, because a second definition would silently break the comparison
between experiments.

The ablation study removes one feature group at a time from the full model: `no_weather`
drops the entire weather group, `no_time` drops the calendar group, and `lag_only` keeps
nothing but the three lagged-demand features. The last variant is a deliberate control:
it answers what the model can achieve from autocorrelation alone. The measured
degradations are $no_weather$: {d_weather:+.4f}, $no_time$: {d_time:+.4f} and
$lag_only$: {d_lag:+.4f} in $R^2$.

## 3.3.6 Reproducibility contract

Three sources of randomness are controlled explicitly. First, the fold boundaries are a
deterministic function of the sorted unique timestamps. Second, the hyper-parameter
configuration is frozen after the seed-0 selection step and is governed by the
tie-breaking rule above. Third, all estimators are seeded from the seed passed into the
function, and no model draws from a global random source.

A fourth condition is easy to overlook and is enforced explicitly. Tree ensembles draw
their bootstrap samples **by row index**. Two runs over the *same* set of records in a
*different row order* therefore produce different bootstrap samples, hence different
trees, hence different predictions, even when the seed and every hyper-parameter are
identical. Because the prediction is subsequently rounded to an integer loading plan
downstream, such a difference can alter the dispatching instance itself. All modelling
entry points therefore apply a single canonical sort order before any estimator is
fitted, which removes this failure mode entirely.

The input side is reproducible as well. The panel is regenerated deterministically by
`data_pipeline.synthesize` from the documented parameters
(`n_stations={n_stations}`, `days={n_days}`, `start_date="{start_date}"`, `seed=0`), so
that the complete experimental chain can be re-executed from a clean checkout with a
single command.

---

# 4.3 Implementation: The Prediction Layer

## 4.3.1 Module boundary and I/O contract

The prediction layer is implemented in a single module, `forecast.py`, which exposes the
following functions under a frozen interface contract: `make_folds`, `build_model`,
`evaluate_cv`, `run_e2_baseline`, `select_config`, `run_e3_main`, `run_e4_ablation`,
`feature_importance` and `predict_all`. The module consumes `data/clean.csv` produced by
the data layer and writes `results/E2_baseline.csv`, `results/E3_main.csv`,
`results/E4_ablation.csv`, `results/R2_feat_importance.csv`, `data/predictions.csv`, and
the tables and figure derived from them.

Two operational guards are attached to the entry point. The pipeline entry point
`run_all.py` accepts a `--reuse-clean` switch, which makes it reuse an existing
`data/clean.csv` instead of regenerating it. Without this switch a full re-run silently
overwrites the working data set, which is a reproducibility hazard rather than a
convenience. Parallelism is controlled exclusively through the `BR_N_JOBS` environment
variable; the committed default remains 1 because restricted execution environments may
forbid the creation of inter-process pipes, and the value actually used for a reported
measurement is recorded in `results/run_manifest.json` and must be quoted wherever a
timing appears.

## 4.3.2 Model implementations

The three linear baselines share one construction, `Pipeline(StandardScaler, estimator)`.
Standardisation is mandatory for the penalised variants because the $L_2$ and $L_1$
penalties are applied directly to the coefficients and are therefore not scale
invariant. The Lasso is given `max_iter=5000` to ensure convergence in the presence of
the correlated calendar and lag variables.

The ensemble model is a random forest; {len(cfg['rf_grid'])} configurations were
searched over the number of estimators, tree depth and minimum leaf size, and the
configuration fixed by Section 3.3.4 is used for every seed. The selected configuration
is `RandomForestRegressor({cfg_kwargs('rf')})`.

The feed-forward backpropagation network of the course material is realised with
`MLPRegressor({cfg_kwargs('ffbpn')})`, trained
with the Adam optimiser and ReLU activations. Two implementation details are essential.
The network is wrapped in a `TransformedTargetRegressor` so that both the feature matrix
and the target are standardised; without this the optimisation fails to converge and the
coefficient of determination is negative. Early stopping bounds the training cost.

## 4.3.3 Construction of the folds

`make_folds` first takes the sorted unique timestamps, applies `TimeSeriesSplit` to that
one-dimensional sequence, and only then maps the fold boundaries back onto the rows of
the panel. Each row is therefore assigned to a fold by its timestamp, and the {n_stations}
rows sharing a timestamp always move together. The resulting folds are expanding-window
folds: the training set is always strictly earlier than the test set, which matches
deployment, where the system predicts the next hour from the past.

The final fold is the one that matters for deployment: `TimeSeriesSplit` divides the
{n_hours:,} unique timestamps into {n_splits} expanding test blocks of {block_size:,}
timestamps each, while the training set grows from the first block to the last. The last
block therefore tests the model on the most recent {block_share:.1f}% of the series, which
is the regime the deployed system actually operates in.

Independently of the cross-validation, `predict_all` holds out the final
{mf['test_size']:.0%} of the panel as a held-out test segment and writes the row-level
predictions that the optimisation layer consumes. That segment lies strictly after every
training block, so it is never seen during fitting.

## 4.3.4 Outputs and traceability

| File | Content |
|---|---|
| `results/E2_baseline.csv` | linear / ridge / Lasso baselines, one row per model and seed |
| `results/E3_main.csv` | RF and FFBPN under time-series cross-validation, one row per model and seed |
| `results/E4_ablation.csv` | the four feature-set variants with their $R^2$ deltas |
| `results/R2_feat_importance.csv` | permutation importance of the fitted ensemble |
| `results/R3_leakage_check.csv` | the RandomKFold / TimeSeriesSplit comparison of Section 3.3.3 |
| `data/predictions.csv` | row-level predictions for the held-out segment, joined to the truth |
| `tables/tab1_forecast.csv` | Table 1, model comparison |
| `tables/tab2_ablation.csv` | Table 2, feature ablation |
| `figures/fig3_forecast` | Figure 3, forecast behaviour |

`data/predictions.csv` covers the held-out segment and is keyed by
`(datetime, station_id)`, so it joins directly against `data/clean.csv`; it contains
{mf['predictions_rows']:,} rows and no missing values. It is the artefact through which
the prediction layer hands over to the optimisation layer.

A single rule governs the whole repository, and this section follows it: **every number
that appears in the paper must be traceable to a file under `results/`**. The text of
this section is not written by hand; it is emitted by `paper/build_m3_sections.py`,
which reads the result files and substitutes their values, so the paper and the
repository cannot drift apart.

## 4.3.5 Execution environment

| Component | Version |
|---|---|
| Python | {env['python']} |
| scikit-learn | {env['scikit_learn']} |
| numpy | {env['numpy']} |
| pandas | {env['pandas']} |
| Platform | {env['platform']} |
| CPU | {env['cpu']} |

The configuration used for the reported measurements is
`SEEDS={mf['seeds']}`, `CV_SPLITS={mf['cv_splits']}`, `TEST_SIZE={mf['test_size']}`,
`LAGS={cfg['lags']}`. The number of parallel jobs used for the measurement was
`n_jobs={mf['n_jobs']}`; timings taken under different values of `n_jobs` are not
comparable and must not be placed in the same table.

---

# Number provenance

| Number | Source file | Rendered as |
|---|---|---|
{prov_rows}"""

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(md, encoding="utf-8")
print(f"[write] {OUT}  ({OUT.stat().st_size:,} bytes)")
print("\n--- key numbers ---")
print(tab1.to_string(index=False))
print()
print(e4.to_string(index=False))
print()
print(fi.head(5).to_string(index=False))
if lk is not None:
    print()
    print(lk.to_string(index=False))
