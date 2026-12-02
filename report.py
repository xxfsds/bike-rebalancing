# -*- coding: utf-8 -*-
"""report.py —— L3 评估层与出图（M5 负责，对应课程 W9 可视化 + IEEE 制图规范）

约定
----
1. 实验图表从本批次 CSV 和轨迹读取，**禁止手抄数字**（R3 可复现铁律）。
2. 尺寸按 IEEE：单栏 3.5 in、双栏 7.16 in，DPI=300，同时导出 PDF 与 PNG。
3. 图内一律用英文标注（论文正文是英文，避免中文字体缺失导致方块）。

产出
----
figures/fig1_architecture.(pdf|png)   Fig.1 系统架构（M1 主责，这里给可用初稿）
figures/fig2_clusters.(pdf|png)       Fig.2 站点分群 + k 选择
figures/fig3_forecast.(pdf|png)       Fig.3 预测效果
figures/fig4_convergence.(pdf|png)    Fig.4 GA/SA/Tabu 收敛曲线
figures/fig5_sensitivity.(pdf|png)    Fig.5 预测误差 → 调度成本
figures/fig6_scalability.(pdf|png)    Fig.6 规模可扩展性
tables/tab1_forecast.csv              Tab.1 预测模型对比
tables/tab2_ablation.csv              Tab.2 特征消融
tables/tab3_optimize.csv              Tab.3 优化算法对比
tables/tab4_literature_TEMPLATE.csv   Tab.4 文献对比表（M6 填写）
"""
from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config as C

E6_SUMMARIES = {
    "hourly": Path("e6_hourly") / "E6_sensitivity.csv",
    "station": Path("E6_sensitivity.csv"),
}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.titlesize": 9,
    "legend.fontsize": 7,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.grid": True,
    "grid.alpha": 0.3,
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 120,
    "savefig.dpi": C.DPI,
    "savefig.bbox": None,
    "pdf.fonttype": 42,
})


@contextmanager
def use_run_directory(run_dir: Path | None):
    """在本次运行内将现有模块的输出路径指向批次目录。"""
    if run_dir is None:
        yield
        return

    original = C.DATA_DIR, C.RAW_DIR, C.RES_DIR, C.FIG_DIR, C.TAB_DIR
    C.DATA_DIR = run_dir / "data"
    C.RAW_DIR = C.DATA_DIR / "raw"
    C.RES_DIR = run_dir / "results"
    C.FIG_DIR = run_dir / "figures"
    C.TAB_DIR = run_dir / "tables"
    try:
        yield
    finally:
        C.DATA_DIR, C.RAW_DIR, C.RES_DIR, C.FIG_DIR, C.TAB_DIR = original


def _save(fig, name: str):
    C.ensure_dirs()
    for ext in ("pdf", "png"):
        fig.savefig(C.FIG_DIR / f"{name}.{ext}")
    plt.close(fig)
    print(f"[fig] {name}.pdf / .png")


def _read(path, **kw):
    p = C.RES_DIR / path
    if not p.exists():
        print(f"[warn] 缺少 {p}，跳过该图")
        return None
    return pd.read_csv(p, **kw)


# --------------------------------------------------------------------------
# Fig.1 架构图
# --------------------------------------------------------------------------
def fig_architecture():
    fig, ax = plt.subplots(figsize=C.FIG_DOUBLE, layout="constrained")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    layers = [
        ("L0  Data layer", "clean / features / normalization   (W9 data preprocessing)", 4.15),
        ("L1  Forecast layer", "Linear  ·  Random Forest  ·  FFBPN   (W5b, W7)", 3.05),
        ("L2  Optimization layer", "A* cost matrix (W2-3)  ·  CSP constraints (W4)  ·  GA/SA/Tabu (W5a)", 1.95),
        ("L3  Evaluation layer", "RMSE / R2  ·  cost  ·  sensitivity  ·  scalability", 0.85),
    ]
    colors = ["#DCE6F1", "#E2EFD9", "#FFF2CC", "#F2DCDB"]
    for (title, sub, y), col in zip(layers, colors):
        box = FancyBboxPatch((0.4, y), 9.2, 0.8, boxstyle="round,pad=0.02,rounding_size=0.08",
                             linewidth=1.0, edgecolor="#404040", facecolor=col)
        ax.add_patch(box)
        ax.text(0.6, y + 0.55, title, fontsize=9, fontweight="bold", va="center")
        ax.text(2.9, y + 0.55, sub, fontsize=7.5, va="center", color="#303030")

    for y0, y1 in [(4.15, 3.85), (3.05, 2.75), (1.95, 1.65)]:
        ax.add_patch(FancyArrowPatch((5.0, y0), (5.0, y1), arrowstyle="-|>",
                                     mutation_scale=12, linewidth=1.0, color="#404040"))
    ax.text(0.6, 0.30, "final deliverable:  Fig. 2-6 + Tab. 1-4  (paper Sec. 5)",
            fontsize=7, color="#606060")
    ax.set_title("Fig. 1  Prediction-Optimization framework for bike rebalancing", fontsize=9, pad=8)
    _save(fig, "fig1_architecture")


# --------------------------------------------------------------------------
# Fig.2 聚类
# --------------------------------------------------------------------------
def fig_clusters():
    st_path = C.DATA_DIR / "stations.csv"
    if not st_path.exists():
        print("[warn] 缺少 stations.csv，跳过 Fig.2")
        return
    st = pd.read_csv(st_path)
    ks = _read("E1_k_selection.csv")

    fig, axes = plt.subplots(1, 2, figsize=C.FIG_DOUBLE, layout="constrained",
                             gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    cmap = plt.get_cmap("tab10")
    for k, g in st.groupby("cluster", observed=True):
        ax.scatter(g["x"], g["y"], s=28 + 90 * (g["base_demand"] / st["base_demand"].max()),
                   color=cmap(int(k) % 10), label=f"cluster {k}", alpha=0.85,
                   edgecolor="white", linewidth=0.5)
    ax.set_xlabel("grid x (routing units)")
    ax.set_ylabel("grid y (routing units)")
    ax.set_title("(a) Station clusters on the routing grid", fontsize=8.5)
    ax.legend(loc="best", frameon=False)
    ax.set_aspect("equal", adjustable="datalim")

    ax2 = axes[1]
    if ks is not None:
        ax2.plot(ks["k"], ks["silhouette"], marker="o", markersize=4, linewidth=1.2)
        best = ks.loc[ks["silhouette"].idxmax()]
        ax2.scatter([best["k"]], [best["silhouette"]], s=60, facecolor="none",
                    edgecolor="red", linewidth=1.2, zorder=5)
        ax2.annotate(f"k*={int(best['k'])}", (best["k"], best["silhouette"]),
                     textcoords="offset points", xytext=(6, 6), fontsize=7, color="red")
        ax2.set_xlabel("number of clusters k")
        ax2.set_ylabel("silhouette score")
        ax2.set_title("(b) k selection", fontsize=8.5)
    _save(fig, "fig2_clusters")


# --------------------------------------------------------------------------
# Fig.3 预测效果
# --------------------------------------------------------------------------
def fig_forecast():
    p = C.DATA_DIR / "predictions.csv"
    if not p.exists():
        print("[warn] 缺少 predictions.csv，跳过 Fig.3")
        return
    pr = pd.read_csv(p, parse_dates=["datetime"])

    fig, axes = plt.subplots(1, 2, figsize=C.FIG_DOUBLE, layout="constrained")
    ax = axes[0]
    sid = int(pr.groupby("station_id")["y_true"].mean().idxmax())
    one = pr[pr["station_id"] == sid].sort_values("datetime").head(24 * 7)
    ax.plot(one["datetime"], one["y_true"], label="actual", linewidth=1.1, color="black")
    if "y_pred_rf" in one:
        ax.plot(one["datetime"], one["y_pred_rf"], label="RF", linewidth=1.1,
                linestyle="--", color="#C00000")
    if "y_pred_ffbpn" in one:
        ax.plot(one["datetime"], one["y_pred_ffbpn"], label="FFBPN", linewidth=1.0,
                linestyle=":", color="#2E75B6")
    ax.set_xlabel("time (one week window)")
    ax.set_ylabel("demand (bikes/hour)")
    ax.set_title(f"(a) Station {sid}: prediction vs actual", fontsize=8.5)
    ax.legend(frameon=False, ncol=3, loc="upper left")
    ax.tick_params(axis="x", rotation=20)

    ax2 = axes[1]
    if "y_pred_rf" in pr:
        ax2.scatter(pr["y_true"], pr["y_pred_rf"], s=4, alpha=0.25, color="#2E75B6",
                    edgecolors="none")
        lim = [0, max(pr["y_true"].max(), pr["y_pred_rf"].max()) * 1.05]
        ax2.plot(lim, lim, "k--", linewidth=0.8, label="y = x")
        ax2.set_xlim(lim)
        ax2.set_ylim(lim)
        ax2.set_xlabel("actual demand")
        ax2.set_ylabel("predicted demand (RF)")
        ax2.set_title("(b) Test-segment accuracy", fontsize=8.5)
        ax2.legend(frameon=False, loc="upper left")
    _save(fig, "fig3_forecast")


# --------------------------------------------------------------------------
# Fig.4 收敛曲线
# --------------------------------------------------------------------------
def convergence_summary(algo, histories, counts):
    """在各次运行共有的计数区间，用前一观测点的最优成本对齐。"""
    if len(histories) != len(counts):
        raise ValueError(f"{algo}: 成本轨迹与评估计数的运行次数不同")
    ys = [np.asarray(history, dtype=float) for history in histories]
    xs = [np.asarray(count, dtype=float) for count in counts]
    for y, x in zip(ys, xs):
        if (not len(x) or x.shape != y.shape or x.ndim != 1
                or not np.isfinite(x).all() or not np.isfinite(y).all()
                or x[0] < 1 or np.any(x != np.floor(x)) or np.any(np.diff(x) <= 0)):
            raise ValueError(f"{algo}: 成本轨迹和实际评估计数无效或长度不一致")

    first = max(x[0] for x in xs)
    last = min(x[-1] for x in xs)
    grid = np.unique(np.concatenate(xs))
    grid = grid[(grid >= first) & (grid <= last)]
    if not len(grid):
        raise ValueError(f"{algo}: 多次运行没有共有的实际评估区间")
    aligned = np.vstack([y[np.searchsorted(x, grid, side="right") - 1]
                         for y, x in zip(ys, xs)])
    return grid, aligned.mean(axis=0), aligned.std(axis=0)


def fig_convergence(traces: dict | None = None, from_csv: bool = False,
                    *, traces_x: dict | None = None):
    """读取配对的成本轨迹和真实评估计数。旧批次缺计数时跳过 Fig.4。"""
    if traces is None:
        cost_file = C.RES_DIR / "E5_traces.npz"
        count_file = C.RES_DIR / "E5_traces_x.npz"
        if not cost_file.is_file() or not count_file.is_file():
            print("[warn] 缺少 E5 成本轨迹或实际评估计数，跳过 Fig.4")
            return
        with np.load(cost_file, allow_pickle=True) as costs:
            traces = {algo: costs[algo] for algo in costs.files}
        with np.load(count_file, allow_pickle=True) as counts:
            traces_x = {algo: counts[algo] for algo in counts.files}
    elif traces_x is None:
        print("[warn] 未传入 E5 实际评估计数，跳过 Fig.4")
        return

    fig, ax = plt.subplots(figsize=C.FIG_SINGLE, layout="constrained")
    fig.get_layout_engine().set(rect=(0, 0.09, 1, 0.91))
    styles = {"ga": ("#C00000", "-", "GA"), "sa": ("#2E75B6", "--", "SA"),
              "tabu": ("#548235", "-.", "Tabu")}
    for algo, hists in traces.items():
        if algo == "greedy" or not len(hists):
            continue
        x, mean, std = convergence_summary(algo, hists, traces_x.get(algo, ()))
        col, ls, lab = styles.get(algo, ("gray", "-", algo))
        ax.step(x, mean, where="post", color=col, linestyle=ls, linewidth=1.2,
                marker="o" if len(x) == 1 else None, label=lab)
        ax.fill_between(x, mean - std, mean + std, step="post",
                        color=col, alpha=0.15, linewidth=0)
    ax.set_xlabel("Objective evaluations")
    ax.set_ylabel("best feasible cost")
    ax.set_title("Convergence of metaheuristics", fontsize=9)
    ax.legend(frameon=False)
    fig.text(0.5, 0.035, "Mean ±1 SD within each algorithm's shared range.",
             ha="center", va="bottom", fontsize=7)
    _save(fig, "fig4_convergence")


# --------------------------------------------------------------------------
# Fig.5 敏感性
# --------------------------------------------------------------------------
def fig_sensitivity(*, require_paired=False):
    primary = _read(E6_SUMMARIES["station"])
    if primary is None or primary.empty:
        return
    paired = "delta_pct" in primary
    primary_mode = primary.get("noise_mode", pd.Series(["hourly"])).iloc[0]
    datasets = {primary_mode: primary}
    if paired:
        hourly_path = E6_SUMMARIES["hourly"]
        if primary_mode == "station" and (C.RES_DIR / hourly_path).is_file():
            datasets = {"hourly": _read(hourly_path), **datasets}
        y_col, sd_col = "delta_pct", "delta_std"
        ylab = "Paired cost change vs. 0% (%)"
    elif "regret_pct" in primary:
        y_col, sd_col = "regret_pct", "regret_std"
        ylab = "Cost difference vs.\nperfect-information GA (%)"
    else:
        y_col, sd_col = "cost_increase_pct", None
        ylab = "Rebalancing cost increase (%)"

    if require_paired:
        if not paired or set(datasets) != set(E6_SUMMARIES):
            raise ValueError("Fig.5 requires paired E6 data from both noise modes")
        for mode, data in datasets.items():
            required = {"noise_level", "noise_mode", "delta_pct", "delta_std", "rounds"}
            if (data is None or data.empty or not required.issubset(data.columns)
                    or set(data["noise_mode"]) != {mode}
                    or not np.isfinite(data[["delta_pct", "delta_std"]]).all().all()):
                raise ValueError(f"Fig.5 has invalid paired data for {mode}")

    fig, ax = plt.subplots(figsize=C.FIG_SINGLE, layout="constrained")
    bottom = 0.16 if paired else 0.09
    fig.get_layout_engine().set(rect=(0, bottom, 1, 1 - bottom))
    styles = {"hourly": ("#2E75B6", "--", "s", "Hourly independent"),
              "station": ("#C00000", "-", "o", "Station persistent")}
    ticks = set()
    for mode, data in datasets.items():
        table = data.sort_values("noise_level")
        x = table["noise_level"] * 100
        ticks.update(x)
        color, line, marker, label = styles.get(mode, styles["hourly"])
        ax.errorbar(x, table[y_col], yerr=table.get(sd_col), color=color,
                    linestyle=line, marker=marker, markersize=4, linewidth=1.3,
                    capsize=3, label=label)

    caption = "0%: original RF forecast."
    if all(sd_col in data for data in datasets.values()):
        caption += " Bars: ±1 SD"
        if all("rounds" in data for data in datasets.values()):
            rounds = pd.concat([d["rounds"] for d in datasets.values()])
            if rounds.nunique(dropna=False) == 1 and pd.notna(rounds.iloc[0]):
                caption += f" ({int(rounds.iloc[0])} rounds)"
        caption += "."
    if paired:
        ax.legend(frameon=False)
        caption += "\nPerfect-information GA comparison: see E6 summaries."

    ax.axhline(0, color="gray", linewidth=0.6, linestyle=":")
    ticks = sorted(ticks)
    ax.set_xticks(ticks, labels=[f"{level:g}" for level in ticks])
    ax.set_xlabel("Injected noise SD (%)" if paired else "Injected row-level noise SD (%)")
    ax.set_ylabel(ylab)
    ax.set_title("Dispatch cost sensitivity", fontsize=9)
    fig.text(0.5, 0.035, caption, ha="center", va="bottom", fontsize=7)
    _save(fig, "fig5_sensitivity")


# --------------------------------------------------------------------------
# Fig.6 可扩展性
# --------------------------------------------------------------------------
def fig_scalability():
    e7 = _read("E7_scale.csv")
    if e7 is None:
        return
    fig, ax = plt.subplots(figsize=C.FIG_SINGLE, layout="constrained")
    x = np.arange(len(e7))
    w = 0.36
    ax.bar(x - w / 2, e7["astar_time"], width=w, label="A* cost matrix", color="#8FAADC")
    ax.bar(x + w / 2, e7["opt_time"], width=w, label="GA optimization", color="#F4B183")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(n)}" for n in e7["n_stations"]])
    ax.set_xlabel("number of stations")
    ax.set_ylabel("runtime (s)")
    ax.set_title("Synthetic scalability benchmark", fontsize=9)
    ax.legend(frameon=False)
    _save(fig, "fig6_scalability")


# --------------------------------------------------------------------------
# 表格
# --------------------------------------------------------------------------
def write_tables():
    C.ensure_dirs()
    e2, e3 = _read("E2_baseline.csv"), _read("E3_main.csv")
    if e2 is not None:
        both = pd.concat([x for x in (e2, e3) if x is not None], ignore_index=True)
        tab1 = (both.groupby("model", as_index=False)
                .agg(rmse=("rmse", "mean"), mae=("mae", "mean"), r2=("r2", "mean"))
                .round(4).sort_values("r2", ascending=False))
        tab1.to_csv(C.TAB_DIR / "tab1_forecast.csv", index=False)
        print("\n[Tab.1]\n", tab1.to_string(index=False))

    e4 = _read("E4_ablation.csv")
    if e4 is not None:
        e4.to_csv(C.TAB_DIR / "tab2_ablation.csv", index=False)
        print("\n[Tab.2]\n", e4.to_string(index=False))

    e5 = _read("E5_compare.csv")
    if e5 is not None:
        tab3 = (e5.groupby("algo", as_index=False)
                .agg(cost_mean=("final_cost", "mean"), cost_std=("final_cost", "std"),
                     travel_mean=("travel", "mean"), unmet_mean=("unmet", "mean"),
                     time_mean=("time", "mean")).round(3))
        tab3.to_csv(C.TAB_DIR / "tab3_optimize.csv", index=False)
        print("\n[Tab.3]\n", tab3.to_string(index=False))

    tpl = C.TAB_DIR / "tab4_literature_TEMPLATE.csv"
    if not tpl.exists():
        pd.DataFrame([
            {"ref": "[1]", "method": "Random Forest", "data": "UCI Bike Sharing",
             "metric": "RMSE 42.3", "limitation": "no rebalancing stage"},
            {"ref": "[2]", "method": "GA for VRP", "data": "synthetic 50 nodes",
             "metric": "cost -12%", "limitation": "static demand"},
        ]).to_csv(tpl, index=False)
    print("\n[Tab.4] 模板已就绪（M6 按文献填写）:", tpl.name)


def run_allplots(traces: dict | None = None, *, traces_x: dict | None = None,
                 include_e7: bool | None = None, require_paired_e6: bool = False):
    if include_e7 is None:
        manifest_path = C.RES_DIR / "run_manifest.json"
        manifest = (json.loads(manifest_path.read_text(encoding="utf-8"))
                    if manifest_path.exists() else {})
        if manifest.get("status", "complete") != "complete":
            raise RuntimeError(f"运行尚未完成，无法重建图表: {manifest_path}")
        include_e7 = not manifest.get("skip_e7", False)
        require_paired_e6 = (set(manifest.get("e6", {}).get("modes", {}))
                             == set(E6_SUMMARIES))

    fig_architecture()
    fig_clusters()
    fig_forecast()
    fig_convergence(traces, traces_x=traces_x)
    fig_sensitivity(require_paired=require_paired_e6)
    if include_e7:
        fig_scalability()
    write_tables()


def main():
    ap = argparse.ArgumentParser(description="从指定实验批次重建图表")
    ap.add_argument("--run-dir", type=Path, help="包含 data/ 和 results/ 的实验批次目录")
    args = ap.parse_args()
    if args.run_dir is not None and not (args.run_dir / "results").is_dir():
        ap.error("--run-dir 必须包含 results/ 目录")
    with use_run_directory(args.run_dir):
        run_allplots()


if __name__ == "__main__":
    main()
