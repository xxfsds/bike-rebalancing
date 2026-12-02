# Synthetic panel versus real UCI panel

All three columns were measured under the same protocol: 3 seeds, 5 expanding
`TimeSeriesSplit` folds, integer row indices on the canonical frame.

| Metric | Synthetic panel (reported branch) | UCI panel, fold-aligned code | UCI panel, as in PR #2 |
|---|---|---|---|
| RF R2 | 0.8557 | 0.7854 | 0.7853 |
| FFBPN R2 | 0.8376 | 0.7780 | 0.7744 |
| Linear R2 | 0.8104 | 0.6730 | 0.6730 |
| Ridge R2 | 0.8104 | 0.6730 | 0.6730 |
| Lasso R2 | 0.8022 | 0.6348 | 0.6349 |
| E4 dR2 no_weather | -0.0253 | -0.0021 | -0.0021 |
| E4 dR2 no_time | -0.0403 | -0.1129 | -0.1129 |
| E4 dR2 lag_only | -0.0785 | -0.1180 | -0.1180 |
| E1 silhouette at k=2 | 0.5162 | 0.1813 | 0.1813 |
| panel rows | 57600 | 695160 | 695160 |
| unique timestamps | 1440 | 17379 | 17379 |
| stations | 40 | 40 | 40 |
| date range | 2026-09-01 00:00:00 -> 2026-10-30 23:00:00 | 2011-01-01 00:00:00 -> 2012-12-31 23:00:00 | 2011-01-01 00:00:00 -> 2012-12-31 23:00:00 |
| top-3 features | lag_24 0.795, lag_1 0.049, weather 0.039 | lag_1 0.624, lag_24 0.196, hour 0.079 | lag_1 0.625, lag_24 0.196, hour 0.079 |
| best k | 2 | 2 | 2 |
