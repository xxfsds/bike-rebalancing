# M3 technical document -- IEEE format

`M3_technical_doc_ieee.tex` is the IEEEtran conference source of the technical
document for the rebalancing pipeline. Compile it with any IEEEtran
installation:

```bash
cd docs/m3/ieee
pdflatex M3_technical_doc_ieee.tex
pdflatex M3_technical_doc_ieee.tex
```

The figures are in `figures/` and are referenced with a path relative to this
directory, so the document compiles in place.

## Content

| Section | Content |
|---|---|
| I | Introduction and the four contributions |
| II | Related work |
| III | System architecture, the four layers |
| IV | Prediction layer: methodology, including the sibling-row leakage measurement |
| V | Prediction layer: implementation, including the fold-alignment problem |
| VI | Optimization layer: routing, metaheuristics, the coupling design |
| VII | Experiments on both panels |
| VIII | Discussion: why the scores differ, why the coupling changes sign, threats to validity |
| IX | Conclusion |
| Appendix | The reproduction commands |

Six tables and five figures carry the numbers; every one of them is read from a
result file at build time.

## Regenerating the document

The document is generated, not typed. `build_ieee_doc.py` reads the result
files and emits both the LaTeX source and a Word version laid out to the same
conventions:

```bash
python docs/m3/ieee/build_ieee_doc.py --data-root . --fig-dir docs/m3/ieee/figures
```

It writes `M3_technical_doc_ieee.tex` and `M3_technical_doc_ieee.docx` into the
`build/` directory next to the script. No numeric literal is hard-coded in the
script: the model table, the ablation table, the leakage table, the coupling
tables with their statistics, the optimisation table and the scalability table
are all derived from the CSV files, and the prose quotes the same values.

The Word version exists because the reference machine has no LaTeX toolchain;
it follows the IEEE layout conventions (two columns, Times New Roman, table
captions above the table, figure captions below the figure) and can be
converted to PDF with any office suite.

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
