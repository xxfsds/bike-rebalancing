# M3 prediction-layer section -- IEEE format

This directory holds **one section of the group paper**, not a paper. The
section has no title block, no abstract, no keywords, no introduction, no
related work, no conclusion and no bibliography, because the host paper owns
all of those. What is here is the technical content of the M3 contribution,
with the headings demoted one level so that it nests under a single section
heading.

| File | What it is |
|---|---|
| `M3_forecast_layer_section.tex` | The LaTeX fragment to `\input` into the group paper. No preamble, no end-of-document marker. |
| `M3_forecast_layer_section_preview.tex` | A standalone wrapper, for previewing the fragment locally. |
| `M3_forecast_layer_section_refs.bib` | The bibliography of this contribution, for the group paper to merge into its own. |
| `figures/` | The six figures, as vector PDF and as 300 dpi PNG. |

The two generators live in `paper/ieee/`: `make_ieee_figs.py` draws the
figures and writes the metadata sidecar that the captions quote, and
`build_ieee_doc.py` turns the result files into this section.

## Using it in the group paper

```latex
\input{docs/m3/ieee/M3_forecast_layer_section}
```

The figures are referenced as `figures/<name>.pdf`, relative to this
directory, so the section compiles in place. Copy the `figures/` directory
alongside the `.tex`.

Two things to be aware of when merging:

1. **Cross references are descriptive, not numbered.** The text says "the
   leakage table", "the cross-validation subsection" and "the discussion
   below" rather than "Table III" and "Section IV-C". The numbering of the
   host paper is not known when this file is generated, and a wrong number is
   worse than a description. Replace them with `\ref{}` if the group paper
   prefers numbers.
2. **The section carries no citation markers.** The three works that are
   named in the text are named by author. Merge
   `M3_forecast_layer_section_refs.bib` into the group bibliography and
   restore the markers if the group paper cites numerically.

## Structure

| Subsection | Content |
|---|---|
| System architecture | The four layers and the artefacts that cross a layer boundary |
| The Prediction Layer: Methodology | Problem formulation, feature space, the sibling-row channel, the selection policy, the metrics |
| The Prediction Layer: Implementation | Canonical row order and fold-index semantics, the estimators, the reproducibility contract |
| The Optimization Layer | Routing, the metaheuristics, and the design of the coupling experiment |
| Experiments | Setup, forecast accuracy, feature ablation, leakage quantification, forecast error and dispatching cost |
| Discussion | Why the two panels score differently, why the coupling changes sign, threats to validity |
| Reproduction | The commands that regenerate everything |

Five tables and six figures carry the numbers; every one of them is read from
a result file at build time.

The subsection that reports the optimisation layer's own comparison and
scalability results is deliberately **not** included: those numbers belong to
another member of the group and are being re-run against the synthetic panel.
What is kept of the optimisation layer is the part the coupling argument
needs.

## Regenerating

```bash
# the figures of this section, both panels
python paper/ieee/make_ieee_figs.py \
    --unified <workspace>/unified \
    --panel synthetic=<workspace>/m3syn/data \
    --panel uci=<workspace>/m3real/data \
    --out paper/ieee/build/figures

# the section itself
python paper/ieee/build_ieee_doc.py \
    --data-root <workspace>/unified \
    --out-dir docs/m3/ieee \
    --fig-dir paper/ieee/build/figures \
    --mode section
```

`build_ieee_doc.py --mode paper` restores the standalone-paper framing, which
is kept for the case in which the section has to stand alone.

No numeric literal is hard-coded in either script: the model table, the
ablation table, the leakage table, the coupling tables with their statistics
and the prose that quotes them are all derived from the CSV files. The figure
script writes `figures/figure_meta.json`, and the document generator reads
that sidecar, so a caption and the figure it describes cannot drift apart.

The Word version exists because the reference machine has no LaTeX toolchain;
it follows the IEEE layout conventions (two columns, Times New Roman, table
captions above the table, figure captions below the figure) and can be
converted to PDF with any office suite.

## The figures

Six figures, drawn to one contract so that they read as a set: one font
family at IEEE sizes, the Okabe-Ito colour-blind-safe palette, no in-figure
title, panel labels in one position, every error bar labelled with what it is
and every panel labelled with its sample size, a unit on every axis, and the
grid drawn under the data.

Three points where the figures are deliberately more careful than the
layer-level ones:

- The station shown in the trace panel is selected by a rule fixed on the
  covariates alone -- the median base demand of the panel -- and never by its
  outcome. The rule is stated in the caption.
- Every error bar states whether it is one standard deviation or a 95 per
  cent confidence interval, and the coupling figure gives the Holm-adjusted
  p-value of each point.
- The calibration panel bins the data instead of plotting eleven thousand
  overlapping points, and the per-station panel shows the distribution behind
  a single pooled score.

## The numbers it quotes

| Quantity | Value | Source |
|---|---|---|
| Random forest, primary panel | R2 0.8557 | `results/E3_main.csv`, `results/E2_baseline.csv` |
| Feed-forward network, primary panel | R2 0.8374 | `results/E3_main.csv` |
| Random forest, secondary panel | R2 0.7854 | `experiments/.../uci/results/E3_main.csv` |
| Leakage gap, secondary panel, no lag block | +0.1397 | `results/R3_leakage_check.csv` |
| Leakage gap, primary panel, no lag block | -0.0107 | `results/R3_leakage_check.csv` |
| Fold alignment, masked versus indexed | 0.7625 versus 0.8554 | `probe_fold_alignment.py` |
| Coupling at the 20 percent level, primary panel | +16.02%, adjusted p 6.52e-05 | `experiments/.../synthetic/results/E6_statistical_tests.csv` |
| Coupling at the 20 percent level, secondary panel | -2.37%, adjusted p 4.06e-03 | `experiments/.../uci/results/E6_statistical_tests.csv` |
| A* detour ratio | 1.281 | `experiments/.../results/R1_astar_stats.csv` |
