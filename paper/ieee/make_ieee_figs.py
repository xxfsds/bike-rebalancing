# -*- coding: utf-8 -*-
"""Regenerate the figures of the M3 prediction-layer section to publication grade.

The figures are redrawn here rather than taken from ``report.py`` for two reasons.
First, ``report.py`` belongs to the evaluation layer and draws the optimisation
figures as well, so refreshing it from a forecast-only data set would overwrite
another layer's artefacts. Second, the figures below are drawn to a stricter
contract than the layer-level ones, and the contract is enforced in one place so
that every figure obeys it:

  * one font family (Times New Roman) at IEEE sizes, never a mixed default;
  * the Okabe-Ito colour-blind-safe palette, never a generic ``tab10`` cycle;
  * no in-figure title -- the caption carries the meaning, so the figure is
    not read twice;
  * panel labels ``(a)``, ``(b)``, ``(c)`` in one consistent position;
  * every error bar states what it is (one standard deviation, or a 95 per cent
    confidence interval on the mean) and every panel states its sample size;
  * every axis carries a unit;
  * the grid is drawn under the data, not over it;
  * no representative observation is selected by looking at the outcome: the
    station used in the trace panel is chosen by a rule fixed on the
    covariates alone (the median base demand of the panel);
  * PDF (vector) and PNG (300 dpi) are both written, because Word cannot embed
    a PDF and LaTeX prefers the vector form.

No numeric literal is typed by hand: every value is read from a committed CSV.

Usage:
    python paper/ieee/make_ieee_figs.py \
        --unified <workspace>/unified \
        --panel synthetic=<workspace>/m3syn/data \
        --panel uci=<workspace>/m3real/data \
        --out <workspace>/m3syn/paper/ieee/build/figures
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# ---------------------------------------------------------------------------
# publication style contract
# ---------------------------------------------------------------------------
FIG_DOUBLE = (7.16, 2.30)
FIG_SINGLE = (3.50, 2.30)

# Okabe and Ito, "Color Universal Design" palette: distinguishable under
# deuteranopia, protanopia and tritanopia, and in greyscale print.
OI = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#767676",
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 8,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "grid.color": "#DCDCDC",
    "grid.linewidth": 0.4,
    "legend.frameon": False,
    "lines.linewidth": 1.1,
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "mathtext.fontset": "stix",
})

MODEL_COLOR = {"rf": OI["vermillion"], "ffbpn": OI["blue"], "linear": OI["green"]}
MODEL_LABEL = {"rf": "Random forest", "ffbpn": "Feed-forward net",
               "linear": "Linear baseline"}


def panel_label(ax, text: str) -> None:
    """Place the panel marker above the top-left corner of an axes."""
    ax.text(-0.015, 1.045, text, transform=ax.transAxes, fontsize=9,
            fontweight="bold", ha="left", va="bottom")


def save(fig, out_dir: Path, name: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    print(f"[fig] {name}.pdf / .png")


def ygrid(ax, axis: str = "y") -> None:
    ax.grid(True, axis=axis, color="#DCDCDC", linewidth=0.4)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Fig. 1 -- architecture
# ---------------------------------------------------------------------------
def fig_architecture(out_dir: Path) -> None:
    """Four-layer schematic.

    The forecast layer is marked as the layer this section is about; the
    original layer-level figure carried an in-figure title and a footer that
    referred to figure and table numbers of a paper that no longer exists in
    this form.
    """
    fig, ax = plt.subplots(figsize=FIG_DOUBLE)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.8)
    ax.axis("off")

    layers = [
        ("L0  Data layer",
         "panel generation  ·  feature set  ·  station table", 4.70, "#DCE6F1"),
        ("L1  Forecast layer",
         "random forest  ·  feed-forward net  ·  linear baselines  ·  "
         "time-series CV", 3.40, "#E2EFD9"),
        ("L2  Optimization layer",
         "A* cost matrix  ·  constraints  ·  GA / SA / tabu", 2.10, "#FFF2CC"),
        ("L3  Evaluation layer",
         "accuracy  ·  cost  ·  sensitivity  ·  scalability", 0.80, "#F2DCDB"),
    ]
    for title, sub, y, col in layers:
        is_ours = title.startswith("L1")
        box = FancyBboxPatch(
            (0.4, y), 9.2, 0.80,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.4 if is_ours else 0.8,
            edgecolor=OI["green"] if is_ours else "#404040",
            facecolor=col,
            zorder=2)
        ax.add_patch(box)
        ax.text(0.62, y + 0.56, title, fontsize=8.5,
                fontweight="bold", va="center", zorder=3)
        ax.text(2.95, y + 0.56, sub, fontsize=7.5, va="center",
                color="#303030", zorder=3)

    # The arrow spans the whole gap between two boxes and the label of the
    # artefact that crosses it sits beside the arrow, inside that gap.
    flows = [
        (4.70, 4.20, "panel + station table"),
        (3.40, 2.90, "predictions + station table"),
        (2.10, 1.60, "cost matrix + dispatch"),
    ]
    for y0, y1, lab in flows:
        ax.add_patch(FancyArrowPatch((5.0, y0), (5.0, y1), arrowstyle="-|>",
                                     mutation_scale=10, linewidth=0.9,
                                     color="#404040", zorder=3))
        ax.text(5.18, (y0 + y1) / 2, lab, fontsize=6.8, va="center",
                ha="left", color="#404040", zorder=4)

    ax.text(0.4, 0.45, "Layer boundaries are file interfaces: each layer is "
            "re-runnable in isolation, and the forecast layer writes the "
            "artefacts that the optimization layer consumes.",
            fontsize=6.8, color="#505050", va="center")
    ax.text(0.4, 0.15, "The forecast layer (L1) is the subject of this "
            "section; the other three layers are summarised only where the "
            "forecast layer interacts with them.",
            fontsize=6.8, color="#505050", va="center", style="italic")
    save(fig, out_dir, "fig1_architecture")


# ---------------------------------------------------------------------------
# Fig. 2 -- station clusters and the choice of k
# ---------------------------------------------------------------------------
def fig_clusters(st: pd.DataFrame, ks: pd.DataFrame, out_dir: Path) -> None:
    """Cluster map, silhouette criterion and elbow criterion.

    The bubble size encodes the base demand of a station, which the layer-level
    version encoded without a size legend; the legend is therefore added here,
    in a gutter to the right of the map so that it covers no station. The
    cluster centroids are marked so that the geometry can be read without
    inferring it from the point cloud.

    The axes limits are taken from the data rather than hard-coded: the station
    grid is 12 by 10, and a fixed range would have left two thirds of the panel
    empty. The clusters themselves are k-means over the hourly demand profiles,
    not over the coordinates, which is why the two clusters interleave on the
    map; the caption says so.
    """
    fig, axes = plt.subplots(1, 4, figsize=FIG_DOUBLE,
                             gridspec_kw={"width_ratios": [1.0, 0.44, 1, 1]})
    ax = axes[0]
    clusters = sorted(st["cluster"].unique())
    colors = [OI["blue"], OI["vermillion"], OI["green"], OI["purple"]]

    x0, x1 = float(st["x"].min()), float(st["x"].max())
    y0, y1 = float(st["y"].min()), float(st["y"].max())
    pad = 0.7
    ax.set_xlim(x0 - pad, x1 + pad)
    ax.set_ylim(y0 - pad, y1 + pad + 1.0)

    for i, k in enumerate(clusters):
        g = st[st["cluster"] == k]
        ax.scatter(g["x"], g["y"],
                   s=18 + 110 * (g["base_demand"] / st["base_demand"].max()),
                   color=colors[i % len(colors)], alpha=0.80,
                   edgecolor="white", linewidth=0.4, zorder=2)
        ax.plot([g["x"].mean()], [g["y"].mean()], marker="x", markersize=6,
                markeredgewidth=1.2, color=OI["black"], zorder=4)

    ax.set_xlabel("routing grid x (grid units)")
    ax.set_ylabel("routing grid y (grid units)")
    ax.set_aspect("equal", adjustable="box")
    panel_label(ax, "(a)")

    # The legend lives in its own column: drawn inside the map it either
    # covered stations or overflowed into the neighbouring panel.
    lax = axes[1]
    lax.set_xlim(0, 1)
    lax.set_ylim(0, 1)
    lax.axis("off")
    lax.text(0.0, 1.00, f"n = {len(st)} stations", fontsize=6.8, va="top")
    for i, k in enumerate(clusters):
        g = st[st["cluster"] == k]
        lax.scatter([0.08], [0.86 - 0.11 * i], s=16, color=colors[i % len(colors)],
                    edgecolor="none", zorder=3, clip_on=False)
        lax.text(0.20, 0.86 - 0.11 * i, f"cluster {k}\n(n={len(g)})",
                 fontsize=6.4, va="center")
    ref = [5.0, 12.0, 20.0]
    top = 0.50
    lax.text(0.0, top + 0.10, "base demand", fontsize=6.4, color=OI["grey"])
    for i, r in enumerate(ref):
        lax.scatter([0.08], [top - 0.10 * i], s=18 + 110 * (r / st["base_demand"].max()),
                    facecolor="none", edgecolor=OI["grey"], linewidth=0.6,
                    zorder=3, clip_on=False)
        lax.text(0.22, top - 0.10 * i, f"{r:.0f}", fontsize=6.4,
                 va="center", color=OI["grey"])
    lax.text(0.0, 0.04, "cross marks\n= centroid", fontsize=6.0,
             color=OI["grey"], va="bottom")

    best_k = int(ks.loc[ks["silhouette"].idxmax(), "k"])
    best_s = float(ks.loc[ks["silhouette"].idxmax(), "silhouette"])
    ax = axes[2]
    ax.plot(ks["k"], ks["silhouette"], marker="o", markersize=3.4,
            color=OI["blue"], linewidth=1.0, zorder=2)
    sel = ks[ks["k"] == best_k]
    ax.plot(sel["k"], sel["silhouette"], marker="o", markersize=5.5,
            markerfacecolor="none", markeredgecolor=OI["orange"],
            markeredgewidth=1.1, zorder=3)
    ax.text(0.97, 0.95, f"$k^*$ = {best_k}\ns = {best_s:.3f}",
            transform=ax.transAxes, fontsize=6.8, color=OI["orange"],
            ha="right", va="top")
    ax.set_xlabel("number of clusters $k$")
    ax.set_ylabel("mean silhouette score")
    ax.set_xticks(list(ks["k"]))
    ax.set_ylim(0, max(0.6, float(ks["silhouette"].max()) * 1.30))
    ygrid(ax)
    panel_label(ax, "(b)")

    ax = axes[3]
    ax.plot(ks["k"], ks["sse"], marker="s", markersize=3.4,
            color=OI["sky"], linewidth=1.0, zorder=2)
    ax.plot(sel["k"], sel["sse"], marker="s", markersize=5.5,
            markerfacecolor="none", markeredgecolor=OI["orange"],
            markeredgewidth=1.1, zorder=3)
    ax.text(0.97, 0.95, f"$k^*$ = {best_k}", transform=ax.transAxes,
            fontsize=6.8, color=OI["orange"], ha="right", va="top")
    ax.set_xlabel("number of clusters $k$")
    ax.set_ylabel("within-cluster sum of squares")
    ax.set_xticks(list(ks["k"]))
    ax.set_ylim(0, float(ks["sse"].max()) * 1.20)
    ygrid(ax)
    panel_label(ax, "(c)")
    save(fig, out_dir, "fig2_clusters_synthetic")


# ---------------------------------------------------------------------------
# Fig. 3 -- forecast quality on one panel
# ---------------------------------------------------------------------------
def _representative_station(st: pd.DataFrame) -> int:
    """Station whose base demand is the median of the panel.

    The rule uses the covariates only. Choosing the station with the largest
    mean demand -- as the layer-level figure did -- selects on the outcome and
    flatters the model.
    """
    med = float(st["base_demand"].median())
    order = st.assign(_d=(st["base_demand"] - med).abs()).sort_values(
        ["_d", "station_id"])
    return int(order.iloc[0]["station_id"])


def _station_r2(pr: pd.DataFrame, model: str) -> pd.Series:
    col = f"y_pred_{model}"
    out = {}
    for sid, g in pr.groupby("station_id"):
        y = g["y_true"].to_numpy()
        p = g[col].to_numpy()
        den = ((y - y.mean()) ** 2).sum()
        out[sid] = 1.0 - ((y - p) ** 2).sum() / den if den > 0 else np.nan
    return pd.Series(out)


def _pooled_r2(pr: pd.DataFrame, model: str) -> float:
    y = pr["y_true"].to_numpy()
    p = pr[f"y_pred_{model}"].to_numpy()
    return float(1.0 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def fig_forecast(pr: pd.DataFrame, st: pd.DataFrame, out_dir: Path,
                 name: str, panel_label_txt: str) -> dict:
    """Trace, calibration and per-station skill for one panel.

    Returns the metadata the caption needs, so that the document generator
    never has to re-derive the selection rule.
    """
    fig, axes = plt.subplots(1, 3, figsize=FIG_DOUBLE,
                             gridspec_kw={"width_ratios": [1.35, 1, 1]})

    sid = _representative_station(st)
    one = pr[pr["station_id"] == sid].sort_values("datetime")
    window = one.head(24 * 7)
    t0 = window["datetime"].iloc[0]

    ax = axes[0]
    hours = np.arange(len(window))
    ax.plot(hours, window["y_true"], color=OI["black"], linewidth=1.0,
            label="actual", zorder=3)
    for model in ("rf", "ffbpn", "linear"):
        ax.plot(hours, window[f"y_pred_{model}"], color=MODEL_COLOR[model],
                linewidth=0.9, linestyle="--", label=MODEL_LABEL[model],
                zorder=2)
    ticks = np.arange(0, len(window), 24)
    ax.set_xticks(ticks)
    ax.set_xticklabels([(t0 + pd.Timedelta(hours=int(h))).strftime("%b %d")
                        for h in ticks], fontsize=6.5)
    ax.set_xlim(0, len(window) - 1)
    ymax = float(max(window["y_true"].max(),
                     window[["y_pred_rf", "y_pred_ffbpn",
                             "y_pred_linear"]].max().max()))
    ax.set_ylim(-0.04 * ymax, 1.42 * ymax)   # headroom for the legend
    ax.set_xlabel("day of the test segment")
    ax.set_ylabel("demand (bikes per hour)")
    ax.legend(loc="upper right", ncol=2, handlelength=1.6,
              columnspacing=0.9, handletextpad=0.4, labelspacing=0.25)
    ygrid(ax)
    panel_label(ax, "(a)")

    ax = axes[1]
    for model in ("rf", "ffbpn", "linear"):
        x = pr[f"y_pred_{model}"].to_numpy()
        y = pr["y_true"].to_numpy()
        edges = np.quantile(x, np.linspace(0, 1, 21))
        edges = np.unique(edges)
        idx = np.clip(np.digitize(x, edges[1:-1]), 0, len(edges) - 2)
        xs, ys, errs = [], [], []
        for b in range(len(edges) - 1):
            m = idx == b
            if m.sum() < 5:
                continue
            xs.append(float(x[m].mean()))
            ys.append(float(y[m].mean()))
            errs.append(1.96 * float(y[m].std(ddof=1)) / math.sqrt(int(m.sum())))
        xs, ys, errs = np.array(xs), np.array(ys), np.array(errs)
        ax.errorbar(xs, ys, yerr=errs, fmt="o", markersize=2.6, capsize=1.6,
                    elinewidth=0.7, linewidth=0.9, color=MODEL_COLOR[model],
                    label=MODEL_LABEL[model], zorder=3)
    # The frame is set from the binned means, not from the raw maximum: a few
    # station-hours reach a demand of several times the typical one, and letting
    # them set the scale would compress the whole calibration curve.
    hi = float(max(xs.max(), ys.max()) * 1.06)
    lim = [0, hi]
    ax.plot(lim, lim, color=OI["grey"], linestyle="--", linewidth=0.7,
            zorder=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("predicted demand (bikes per hour)")
    ax.set_ylabel("mean actual demand in bin")
    r2 = _pooled_r2(pr, "rf")
    ax.text(0.04, 0.94, f"pooled $R^2$ (RF) = {r2:.4f}\nbins of equal count, "
            "95% CI",
            transform=ax.transAxes, fontsize=6.8, va="top")
    ax.legend(loc="lower right", handlelength=1.6, labelspacing=0.25)
    panel_label(ax, "(b)")

    ax = axes[2]
    rng = np.random.default_rng(0)
    for i, model in enumerate(("rf", "ffbpn", "linear")):
        s = _station_r2(pr, model)
        vals = s.to_numpy()
        jitter = rng.uniform(-0.12, 0.12, len(vals))
        ax.plot(i + jitter, vals, marker="o", markersize=2.0, linestyle="none",
                color=MODEL_COLOR[model], alpha=0.55, zorder=2)
        ax.plot([i - 0.26, i + 0.26], [np.median(vals)] * 2,
                color=OI["black"], linewidth=1.0, zorder=4)
        ax.plot([i, i], [np.quantile(vals, 0.25), np.quantile(vals, 0.75)],
                color=OI["black"], linewidth=4.0, solid_capstyle="butt",
                zorder=3, alpha=0.22)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["RF", "FFBPN", "linear"])
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylabel(f"station-level $R^2$\n(n = {pr['station_id'].nunique()} "
                  "stations)")
    ygrid(ax)
    panel_label(ax, "(c)")
    save(fig, out_dir, name)

    base = float(st.loc[st["station_id"] == sid, "base_demand"].iloc[0])
    return {
        "representative_station": int(sid),
        "representative_base_demand": round(base, 4),
        "pooled_r2": {m: round(_pooled_r2(pr, m), 4)
                      for m in ("rf", "ffbpn", "linear")},
        "test_start": str(one["datetime"].iloc[0]),
        "test_end": str(one["datetime"].iloc[-1]),
        "n_stations": int(pr["station_id"].nunique()),
        "n_test_rows": int(len(pr)),
        "panel": panel_label_txt,
    }


# ---------------------------------------------------------------------------
# Fig. 4 -- the sibling-row leakage channel
# ---------------------------------------------------------------------------
def fig_leakage(r3: pd.DataFrame, out_dir: Path) -> None:
    """Leakage gain of a random split, and the two scores it is measured from.

    The layer-level pipeline reported this quantity only in a table. It is the
    central methodological claim of the section, so it is drawn here as well:
    the gain a random split buys over an ordered split, per panel and per
    feature set, together with the two scores the gain is computed from.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE,
                             gridspec_kw={"width_ratios": [1.1, 1]})

    combos = []
    for ds in ("synthetic", "real_uci"):
        for fs in ("with_lag(12)", "no_lag(9)"):
            sub = r3[(r3["dataset"] == ds) & (r3["feature_set"] == fs)]
            rk = float(sub[sub["split"] == "RandomKFold"]["r2"].iloc[0])
            ts = float(sub[sub["split"] == "TimeSeriesSplit"]["r2"].iloc[0])
            combos.append((ds, fs, rk, ts))
    labels = [("synthetic" if ds == "synthetic" else "UCI panel") + "\n" +
              ("with lag" if "with_lag" in fs else "no lag")
              for ds, fs, _, _ in combos]

    ax = axes[0]
    gains = [rk - ts for _, _, rk, ts in combos]
    colors = [OI["blue"] if ds == "synthetic" else OI["orange"]
              for ds, _, _, _ in combos]
    bars = ax.bar(range(len(combos)), gains, width=0.6, color=colors,
                  edgecolor="none", zorder=2)
    for b, g in zip(bars, gains):
        ax.text(b.get_x() + b.get_width() / 2,
                g + (0.004 if g >= 0 else -0.004),
                f"{g:+.4f}", ha="center",
                va="bottom" if g >= 0 else "top", fontsize=6.8)
    ax.axhline(0, color=OI["black"], linewidth=0.7, zorder=3)
    ax.set_xticks(range(len(combos)))
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel(r"leakage gain $\Delta R^2$")
    ax.set_ylim(min(gains) - 0.025, max(gains) + 0.030)
    ax.text(0.02, 0.97, r"gain = $R^2$(RandomKFold) $-$ $R^2$(TimeSeriesSplit)",
            transform=ax.transAxes, fontsize=6.8, va="top")
    ygrid(ax)
    panel_label(ax, "(a)")

    ax = axes[1]
    w = 0.36
    xs = np.arange(len(combos))
    ax.bar(xs - w / 2, [rk for _, _, rk, _ in combos], width=w,
           color=OI["sky"], edgecolor="none", label="RandomKFold", zorder=2)
    ax.bar(xs + w / 2, [ts for _, _, _, ts in combos], width=w,
           color=OI["blue"], edgecolor="none", label="TimeSeriesSplit", zorder=2)
    for i, (rk, ts) in enumerate([(rk, ts) for _, _, rk, ts in combos]):
        ax.text(i - w / 2, rk + 0.006, f"{rk:.3f}", ha="center", fontsize=6.2)
        ax.text(i + w / 2, ts + 0.006, f"{ts:.3f}", ha="center", fontsize=6.2)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=6.8)
    ax.set_ylabel(r"$R^2$ under the two split schemes")
    ax.set_ylim(0.30, 1.00)
    ax.legend(loc="upper right", ncol=1, handlelength=1.4, labelspacing=0.25)
    ygrid(ax)
    panel_label(ax, "(b)")
    save(fig, out_dir, "fig4_leakage")


# ---------------------------------------------------------------------------
# Fig. 5 -- forecast error into dispatching cost
# ---------------------------------------------------------------------------
def fig_sensitivity(tests: dict, out_dir: Path) -> None:
    """Coupling on both panels, on a shared axis.

    The two panels are drawn together on a common vertical scale, because the
    interesting fact about them is the opposite sign of the coupling; two
    separate figures with independent scales would hide exactly that.
    """
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE, sharey=True)

    order = ["synthetic", "uci"]
    titles = {"synthetic": "(a) synthetic panel", "uci": "(b) UCI panel"}
    for ax, panel in zip(axes, order):
        rows = [r for r in tests[panel] if r["status"] == "tested"]
        rows = sorted(rows, key=lambda r: r["level"])
        x = [r["level"] * 100 for r in rows]
        y = [r["mean"] for r in rows]
        e = [r["sd"] for r in rows]
        ax.errorbar(x, y, yerr=e, fmt="o-", markersize=3.8, capsize=2.0,
                    elinewidth=0.8, linewidth=1.1, color=OI["vermillion"],
                    zorder=3)
        ax.axhline(0, color=OI["black"], linewidth=0.7, zorder=2)
        ax.set_xlabel("forecast error injected (%)")
        ax.set_xticks(x)
        ax.set_xlim(min(x) - 2.2, max(x) + 2.2)
        # The adjusted p-values are printed in a strip above the axes. Printed
        # next to the markers they collide with the error bars, which at the
        # largest noise level reach more than the marker itself.
        for xi, r in zip(x, rows):
            p = r["p_holm"]
            if p is None or not np.isfinite(p):
                ptxt = "n.s."
            elif p < 1e-3:
                ptxt = f"p={p:.1e}"
            else:
                ptxt = f"p={p:.3f}"
            ax.text(xi, 1.015, ptxt, transform=ax.get_xaxis_transform(),
                    fontsize=6.2, color=OI["grey"], ha="center", va="bottom")
        ygrid(ax)
        panel_label(ax, titles[panel])

    axes[0].set_ylabel(r"change in dispatching cost (%)")
    fig.subplots_adjust(wspace=0.08)
    save(fig, out_dir, "fig5_sensitivity")


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--unified", required=True,
                    help="directory holding results/ and experiments/")
    ap.add_argument("--panel", action="append", default=[],
                    help="panel data directory, as name=path "
                         "(name: synthetic, uci)")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args()

    unified = Path(args.unified)
    out_dir = Path(args.out)

    panels = {}
    for spec in args.panel:
        name, _, path = spec.partition("=")
        panels[name] = Path(path)

    uni = unified / "experiments" / "m5-unified-2026-12-02"

    fig_architecture(out_dir)

    st_syn = pd.read_csv(panels["synthetic"] / "stations.csv")
    ks = pd.read_csv(unified / "results" / "E1_k_selection.csv")
    fig_clusters(st_syn, ks, out_dir)

    pr_syn = pd.read_csv(panels["synthetic"] / "predictions.csv",
                         parse_dates=["datetime"])
    meta = {"synthetic": fig_forecast(pr_syn, st_syn, out_dir,
                                      "fig3_forecast_synthetic", "synthetic")}

    if "uci" in panels:
        st_uci = pd.read_csv(panels["uci"] / "stations.csv")
        pr_uci = pd.read_csv(panels["uci"] / "predictions.csv",
                             parse_dates=["datetime"])
        meta["uci"] = fig_forecast(pr_uci, st_uci, out_dir,
                                   "fig3_forecast_uci", "UCI panel")
    else:
        print("[warn] no uci panel given; fig3_forecast_uci not drawn")

    r3 = pd.read_csv(unified / "results" / "R3_leakage_check.csv")
    fig_leakage(r3, out_dir)

    tests = {}
    for panel in ("synthetic", "uci"):
        t = pd.read_csv(uni / panel / "results" / "E6_statistical_tests.csv")
        rows = []
        for r in t[t["noise_mode"] == "station"].itertuples():
            rows.append({
                "level": float(r.noise_level),
                "mean": float(r.delta_mean_pct),
                "sd": float(r.delta_sd_population_pct),
                "p_holm": (None if pd.isna(r.p_holm_adjusted)
                           else float(r.p_holm_adjusted)),
                "rounds": int(r.rounds),
                "status": r.status,
            })
        tests[panel] = rows
    fig_sensitivity(tests, out_dir)

    # Sidecar for the document generator: the captions quote the selection
    # rule and the pooled scores of these figures, and both must come from the
    # same run that drew them.
    (out_dir / "figure_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    print(f"[ok] figures written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
