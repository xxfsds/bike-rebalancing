# Reproducing the M5 final experiment batch

The results in this directory come from the final M5 run at commit `6ef5d6a8a51ad306c39ac9354a6eea58df826650`. `results/run_manifest.json` is the original manifest. It records the input, settings, seeds, software versions, and source checksums. The inherited repository-level results, figures, and tables are from the earlier M4 reference batch.

Use a separate checkout of that commit with Python 3.12.14 and the package versions listed in the manifest. From the repository root in that checkout, run the command below, replacing the placeholder with a new empty directory outside the repository.

```sh
python run_all.py --output-dir "<new-empty-directory-outside-the-repository>"
```

The command uses the frozen synthetic-input defaults and runs E1–E7. It regenerates the four intermediate files listed in the original manifest and omitted from this release.

- `data/clean.csv`
- `data/cost_matrix.npy`
- `data/grid_meta.npz`
- `data/predictions.csv`

The published Fig. 3 PDF and PNG are included. Replotting Fig. 3 requires `data/predictions.csv` from the reproduced run.

Station-mode E6 summaries and per-round data are in `results/`. Their hourly counterparts are in `results/e6_hourly/`. For E5, `results/E5_traces.npz` stores cost traces and `results/E5_traces_x.npz` stores the corresponding evaluation counts.
