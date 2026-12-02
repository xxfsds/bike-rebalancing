# -*- coding: utf-8 -*-
"""run_all.py —— 一键复现入口（M5 负责）

    python run_all.py --output-dir ../synthetic-batch  # 合成面板正式实验
    python run_all.py --raw-path data/raw/hour.csv --output-dir ../uci-batch
    python run_all.py --fast          # 快速冒烟（1 个种子、2 折、小预算，约 1 分钟）
    python run_all.py --skip-e7       # 跳过可扩展性实验
    python run_all.py --seed 0        # 单个实验种子，路网布局和 E3 选参保持固定
    python run_all.py --fast --output-dir ../smoke  # 写到独立批次目录

流程（对应论文的实验编号）
--------------------------
L0  data_pipeline.run      -> clean.csv, stations.csv, E1 聚类
L1  forecast.run_e2_baseline / run_e3_main / run_e4_ablation / predict_all
L2  routing.build_cost_matrix -> cost_matrix.npy, R1 A* 统计
    optimize.run_e5        -> E5 三算法对比 + 收敛轨迹
L3  optimize.run_e6        -> E6 耦合敏感性
    optimize.run_e7        -> E7 可扩展性
    report.run_allplots    -> Fig.1–Fig.6 + Tab.1–Tab.4
"""
from __future__ import annotations

import argparse
import json
import platform
import subprocess
import time
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from shutil import copyfile

import numpy as np
import pandas as pd

import config as C
import data_pipeline as DP
import forecast as FC
import optimize as OP
import report as RP
import routing as RT


E6_ROUND_DETAILS = {
    mode: path.with_name("E6_sensitivity_rounds.csv")
    for mode, path in RP.E6_SUMMARIES.items()
}


def banner(msg: str):
    print("\n" + "=" * 72)
    print(msg)
    print("=" * 72)


def parse_args(argv=None, *, default_raw_path=None):
    ap = argparse.ArgumentParser(description="T1 bike rebalancing pipeline")
    ap.add_argument("--seed", type=int, help="单个实验种子，路网布局和 E3 选参保持固定")
    ap.add_argument("--stations", type=int, default=C.N_STATIONS)
    ap.add_argument("--days", type=int, default=C.DAYS)
    ap.add_argument("--budget", type=int,
                    help=f"E5/E6 名义预算（默认 {C.OPT_BUDGET}，--fast 默认 600）")
    ap.add_argument("--fast", action="store_true", help="快速冒烟模式")
    ap.add_argument("--skip-e7", action="store_true", help="跳过本次 E7 和 Fig.6")
    ap.add_argument("--output-dir", type=Path, help="新的或空的实验批次目录")
    inputs = ap.add_mutually_exclusive_group()
    inputs.add_argument("--raw-path", type=Path, help="运行 UCI hour.csv 补充实验")
    inputs.add_argument("--reuse-clean", nargs="?", type=Path,
                        const=C.DATA_DIR / "clean.csv",
                        help="只读复用已有 clean.csv（可指定路径）")
    args = ap.parse_args(argv)

    if args.seed is not None and not 0 <= args.seed < 2**32:
        ap.error("--seed 必须在 0 到 2^32-1 之间")
    if args.stations < 11:
        ap.error("--stations 至少为 11（E1 比较 k=2 到 10）")
    if args.days < 2:
        ap.error("--days 至少为 2（需要 24 小时滞后特征）")
    if args.budget is None:
        args.budget = 600 if args.fast else C.OPT_BUDGET
    if args.budget < C.GA_POP:
        ap.error(f"--budget 至少为 {C.GA_POP}（GA 初始种群大小）")
    if default_raw_path is not None:
        if args.reuse_clean is not None:
            ap.error("UCI 入口使用原始 hour.csv；复用面板请用 run_all.py")
        if args.output_dir is None:
            ap.error("UCI 入口必须指定 --output-dir")
        args.raw_path = args.raw_path or default_raw_path

    if args.raw_path is not None:
        args.raw_path = args.raw_path.resolve()
        if not args.raw_path.is_file():
            ap.error(f"找不到 UCI 原始文件: {args.raw_path}")
    if args.reuse_clean is not None:
        args.reuse_clean = args.reuse_clean.resolve()
        if not args.reuse_clean.is_file():
            ap.error(f"找不到待复用的 clean.csv: {args.reuse_clean}")

    if args.output_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output_dir = C.ROOT.parent / "experiment-outputs" / stamp
    args.output_dir = args.output_dir.resolve()
    if args.output_dir.exists() and (
        not args.output_dir.is_dir() or any(args.output_dir.iterdir())
    ):
        ap.error("--output-dir 必须是新目录或空目录")
    return args


def source_metadata():
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=C.ROOT, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        head = None
    source_files = sorted(C.ROOT.glob("*.py")) + [C.ROOT / "requirements.txt"]
    packages = {name: version(name) for name in
                ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib")}
    return {
        "git_head": head,
        "source_sha256": {p.name: sha256(p.read_bytes()).hexdigest()
                          for p in source_files},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "packages": packages,
        "numpy": packages["numpy"], "pandas": packages["pandas"],
        "scikit_learn": packages["scikit-learn"],
    }


def artifact_paths(run_dir: Path, include_e7: bool):
    files = {
        C.DATA_DIR: ("clean.csv", "stations.csv", "predictions.csv",
                     "cost_matrix.npy", "grid_meta.npz"),
        C.RES_DIR: ("E1_cluster.csv", "E1_k_selection.csv", "E2_baseline.csv",
                    "E3_main.csv", "E4_ablation.csv", "E5_compare.csv",
                    "E5_traces.npz", "E5_traces_x.npz", "R1_astar_stats.csv",
                    "R2_feat_importance.csv", *RP.E6_SUMMARIES.values(),
                    *E6_ROUND_DETAILS.values()),
        C.TAB_DIR: ("tab1_forecast.csv", "tab2_ablation.csv", "tab3_optimize.csv"),
    }
    figures = ("fig1_architecture", "fig2_clusters", "fig3_forecast",
               "fig4_convergence", "fig5_sensitivity")
    if include_e7:
        files[C.RES_DIR] += ("E7_scale.csv",)
        figures += ("fig6_scalability",)
    files[C.FIG_DIR] = tuple(f"{name}.{ext}" for name in figures for ext in ("pdf", "png"))

    paths = [directory / name for directory, names in files.items() for name in names]
    missing = [str(p) for p in paths if not p.is_file()]
    if missing:
        raise RuntimeError(f"本批次缺少产物: {', '.join(missing)}")
    return sorted(p.relative_to(run_dir).as_posix() for p in paths)


def run_e6_modes(pred, stations, cost, *, levels, seed, budget, rounds):
    """两种模式各在自己的目录保存 M4 生成的汇总和逐轮明细。"""
    results_dir = C.RES_DIR
    summaries = {}
    try:
        for mode, path in RP.E6_SUMMARIES.items():
            banner(f"E6 forecast error ({mode})")
            C.RES_DIR = results_dir / path.parent
            C.RES_DIR.mkdir(parents=True, exist_ok=True)
            summaries[mode] = OP.run_e6(
                pred, stations, cost, levels=levels, seed=seed, budget=budget,
                rounds=rounds, noise_mode=mode,
            )
    finally:
        C.RES_DIR = results_dir
    return summaries


def input_metadata(args, seed):
    if args.raw_path is not None:
        raw = args.raw_path.read_bytes()
        return {
            "source": "real_uci", "raw_file": args.raw_path.name,
            "raw_sha256": sha256(raw).hexdigest(),
            "line_endings": "CRLF" if b"\r\n" in raw else "LF",
            "n_stations": args.stations, "seed": seed,
            "note": "Citywide hourly UCI counts; station demand is a synthetic split.",
        }
    if args.reuse_clean is not None:
        with args.reuse_clean.open("rb") as f:
            digest = sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        return {"source": "reused_clean", "clean_file": args.reuse_clean.name,
                "clean_sha256": digest.hexdigest()}
    return {"source": "synthetic", "generator": "data_pipeline.synthesize",
            "n_stations": args.stations, "days": args.days,
            "start_date": C.START_DATE, "seed": seed}


def load_panel(args, seed):
    if args.reuse_clean is None:
        return DP.run(n_stations=args.stations, days=args.days, seed=seed,
                      raw_path=args.raw_path)

    clean_copy = C.DATA_DIR / "clean.csv"
    copyfile(args.reuse_clean, clean_copy)
    df = pd.read_csv(clean_copy, parse_dates=["datetime"])
    stations = DP.station_table(df)
    _, labels, ks = DP.cluster_stations(DP.station_profiles(df), seed=0)
    stations["cluster"] = labels
    stations.round(4).to_csv(C.DATA_DIR / "stations.csv", index=False)
    stations[["station_id", "cluster"]].to_csv(C.RES_DIR / "E1_cluster.csv", index=False)
    ks.to_csv(C.RES_DIR / "E1_k_selection.csv", index=False)
    return df, stations, ks


def run_pipeline(args):
    C.ensure_dirs()
    seeds = [args.seed] if args.seed is not None else (C.SEEDS[:1] if args.fast else C.SEEDS)
    primary_seed = seeds[0]
    cv_splits = 2 if args.fast else C.CV_SPLITS
    e5_runs = 2 if args.fast else 5
    e6_levels = (0.0, 0.05, 0.10, 0.20)
    e6_rounds = 8 if args.fast else 20
    e7_sizes = (10, 30, 50)
    e7_budget = 600 if args.fast else 1000
    routing_seed = 7  # 与 data_pipeline.station_table() 的固定布局一致
    t_start = time.perf_counter()
    run_dir = args.output_dir
    manifest_path = C.RES_DIR / "run_manifest.json"
    panel_input = input_metadata(args, primary_seed)
    dispatch = {
        "n_visit": C.N_VISIT, "fleet": C.FLEET, "vehicle_capacity": C.VEH_CAP,
        "quota": C.K_SERVED, "unmet_penalty": C.LAMBDA_PENALTY,
    }
    manifest = {
        "status": "running",
        "seeds": seeds, "days": panel_input.get("days"),
        "budget": args.budget, "fast": args.fast, "skip_e7": args.skip_e7,
        "input": panel_input,
        "environment": source_metadata(),
        "n_jobs": C.N_JOBS,
        "cv_splits": cv_splits,
        "test_fraction": C.TEST_SIZE,
        "test_size": C.TEST_SIZE,
        "select_margin": FC.SELECT_MARGIN,
        "config": {
            "lags": C.LAGS, "cv_splits": cv_splits, "test_size": C.TEST_SIZE,
            "rf_grid": C.RF_GRID, "mlp_grid": C.MLP_GRID, "n_visit": C.N_VISIT,
            "fleet": C.FLEET, "vehicle_capacity": C.VEH_CAP,
            "opt_budget": args.budget, "lambda_penalty": C.LAMBDA_PENALTY,
            "k_served": C.K_SERVED,
        },
        "stage_seeds": {
            "e1": 0 if args.reuse_clean is not None else primary_seed,
            "e2": seeds, "e3_eval": seeds, "e3_config": 0,
            "e4": primary_seed, "r2": primary_seed, "predict_all": primary_seed,
            "routing": routing_seed, "e5_context": primary_seed, "e5": seeds,
            "e6": primary_seed, "e7": None if args.skip_e7 else primary_seed,
        },
        "dispatch": dispatch,
        "e5_runs_per_seed": e5_runs,
        "e6": {
            "levels": e6_levels, "rounds": e6_rounds, "seed": primary_seed,
            "budget": args.budget,
            "modes": {mode: (C.RES_DIR / path).relative_to(run_dir).as_posix()
                      for mode, path in RP.E6_SUMMARIES.items()},
            "round_details": {mode: (C.RES_DIR / path).relative_to(run_dir).as_posix()
                              for mode, path in E6_ROUND_DETAILS.items()},
        },
        "e7": None if args.skip_e7 else {"sizes": e7_sizes, "budget": e7_budget,
                                         "routing_seed": routing_seed,
                                         "input": "independent_synthetic_instances"},
    }
    with manifest_path.open("x", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # ---------------- L0 ----------------
    banner("L0  data layer  (E1 clustering)")
    df, stations, ks = load_panel(args, primary_seed)
    best_k = int(ks.loc[ks["silhouette"].idxmax(), "k"])
    print(f"[L0] 数据 {len(df)} 行 / {len(stations)} 站点；最优簇数 k={best_k}")

    # ---------------- L1 ----------------
    banner("L1  forecast layer  (E2 / E3 / E4)")
    folds = FC.make_folds(df, n_splits=cv_splits)
    FC.run_e2_baseline(df, seeds=seeds, folds=folds)
    _, cfgs = FC.run_e3_main(df, seeds=seeds, folds=folds, fast=args.fast)
    FC.run_e4_ablation(df, cfgs["rf"], seed=primary_seed, folds=folds)
    FC.feature_importance(df, cfgs["rf"], seed=primary_seed)
    pred = FC.predict_all(df, {**cfgs, "linear": {}}, seed=primary_seed)

    # ---------------- L2 ----------------
    banner("L2  optimization layer  (A* -> E5)")
    cost, _, _, _ = RT.build_cost_matrix(stations, seed=routing_seed)
    ctx = OP.build_context(pred, stations, cost, seed=primary_seed)
    _, traces, traces_x = OP.run_e5(ctx, seeds=seeds, runs=e5_runs, budget=args.budget)
    for filename, series in (("E5_traces.npz", traces), ("E5_traces_x.npz", traces_x)):
        np.savez(C.RES_DIR / filename,
                 **{algo: np.array(runs, dtype=object) for algo, runs in series.items()})

    # ---------------- L3 ----------------
    banner("L3  evaluation layer  (E6 / E7 / figures)")
    e6 = run_e6_modes(pred, stations, cost, levels=e6_levels, seed=primary_seed,
                      budget=args.budget, rounds=e6_rounds)
    e7 = None
    if not args.skip_e7:
        e7 = OP.run_e7(sizes=e7_sizes, budget=e7_budget, seed=primary_seed)

    banner("figures and tables")
    RP.run_allplots(traces, traces_x=traces_x, include_e7=not args.skip_e7,
                    require_paired_e6=True)

    # ---------------- 摘要 ----------------
    tab1 = pd.read_csv(C.TAB_DIR / "tab1_forecast.csv")
    tab3 = pd.read_csv(C.TAB_DIR / "tab3_optimize.csv")
    best = tab1.sort_values("r2", ascending=False).iloc[0]
    banner(f"done in {time.perf_counter() - t_start:.1f} s")
    print("[摘要] 预测最佳:", best.to_dict())
    print("[摘要] 优化 Tab.3:\n", tab3.to_string(index=False))
    for mode, summary in e6.items():
        print(f"[摘要] 敏感性 ({mode}):\n", summary.to_string(index=False))
    if e7 is not None:
        print("[摘要] 可扩展性:\n", e7.to_string(index=False))

    manifest.update({
        "status": "complete",
        "stations": int(len(stations)),
        "dataset": {
            "rows": int(len(df)), "stations": int(len(stations)),
            "unique_timestamps": int(df["datetime"].nunique()),
            "date_range": [str(df["datetime"].min()), str(df["datetime"].max())],
        },
        "predictions_rows": int(len(pred)),
        "best_model": str(best["model"]),
        "best_r2": float(best["r2"]),
        "elapsed_s": round(time.perf_counter() - t_start, 1),
        "forecast_configs": cfgs,
        "selected_configs": {name: str(cfg) for name, cfg in cfgs.items()},
        "artifacts": artifact_paths(run_dir, include_e7=not args.skip_e7),
    })
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[manifest] {manifest_path}")


def main(argv=None, *, default_raw_path=None):
    args = parse_args(argv, default_raw_path=default_raw_path)
    with RP.use_run_directory(args.output_dir):
        run_pipeline(args)


if __name__ == "__main__":
    main()
