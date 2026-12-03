# T1 · Bike-Sharing 「Demand Forecasting → Dispatch Optimization」闭环系统

> AI2013 Introduction to AI — Group AI Survey Paper 的可运行代码骨架
> 对应论文：Methodology（第 3 节）+ Implementation（第 4 节）+ Results and Analysis（第 5 节）

这套代码把课程里的 **6 个模块**串成一条可复现的流水线：

| 层 | 作用 | 课程出处 | 负责人 |
|---|---|---|---|
| L0 数据层 | 清洗 / 特征 / 归一化 / 离散化 / 站点聚类（E1） | W9 数据挖掘 | M2 |
| L1 预测层 | 线性基线、随机森林、FFBPN（E2 / E3 / E4） | W5b 回归、W7 机器学习 | M3 |
| L2 优化层 | A\* 代价矩阵（W2–3）+ CSP 约束（W4）+ GA/SA/Tabu（E5 / E7） | W2–3、W4、W5a | M4 |
| L3 评估层 | 耦合敏感性 E6、全部图表、一键复现 | W9 可视化 | M5 |
| 全局 | 架构图、接口契约、论文整合 | — | M1 |
| 写作 | 文献综述、格式、查重 | W11 / 学术写作 | M6 |

---

## 1. 快速开始

```bash
python -m pip install -r requirements.txt

python run_all.py --output-dir ../runs/synthetic  # 论文主实验
python run_real_uci.py --output-dir ../runs/uci    # UCI 补充验证
python run_all.py --fast --output-dir ../runs/smoke
```

每次运行使用一个新目录或空目录。两种面板各自保存中间数据、实验结果、图表和 `results/run_manifest.json`。

```
figures/fig1_architecture.pdf|png   系统架构图（M1 可直接改）
figures/fig2_clusters.pdf|png       站点分群 + k 选择（E1）
figures/fig3_forecast.pdf|png       预测效果：时序 + 散点（E3）
figures/fig4_convergence.pdf|png    GA/SA/Tabu 收敛曲线（E5）
figures/fig5_sensitivity.pdf|png    预测误差 → 调度成本（E6）★论文亮点
figures/fig6_scalability.pdf|png    A* 与 GA 的运行时间随规模变化（E7）
tables/tab1_forecast.csv            预测模型对比
tables/tab2_ablation.csv            特征消融
tables/tab3_optimize.csv            优化算法对比（均值±标准差）
tables/tab4_literature_TEMPLATE.csv 文献对比表模板（M6 填）
results/*.csv                       全部原始实验数字（写论文只从这里读数）
```

**一条铁律**：论文里的每个数字都必须能在 `results/*.csv` 里找到。禁止手抄、禁止改数。

顶层 `results/E5_compare.csv`、`results/E6_sensitivity.csv`、`results/E7_scale.csv`、`tables/tab3_optimize.csv` 和 Fig.4–Fig.6 与 [`experiments/m5-unified-2026-12-02/synthetic`](experiments/m5-unified-2026-12-02/synthetic) 是同一次不带 `--fast` 的合成运行（代码 `29398f93dbe20e0b1e18cf8dd0e4b1d74d606561`，预算 3000，3 个种子各 5 次，E6 20 轮）。UCI 补充的图和表只在 [`experiments/m5-unified-2026-12-02/uci`](experiments/m5-unified-2026-12-02/uci)，不覆盖这三张图。`python run_all.py` 不带 `--output-dir` 时写到仓库外的 `../experiment-outputs/<时间戳>/`，不会改写这里的文件。开发手册第 11.2 节里 E6 的平线，是修复前逐小时噪声被均值吃掉之后的读法；当前主指标是站点级 `delta_pct`。

---

## 2. 目录与模块

```
bike_rebalancing/
├── config.py          全局常量：种子 SEEDS=[0,1,2]、预算、路径、IEEE 图尺寸
├── data_pipeline.py   L0：synthesize / load_uci_hour / clean / 特征 / E1 聚类
├── forecast.py        L1：make_folds / build_model / E2 / E3 / E4 / predict_all
├── routing.py         L2-a：带障碍网格 + A* + 站点代价矩阵
├── optimize.py        L2-b：Ctx / evaluate（唯一目标函数）/ greedy / ga / sa / tabu / E5 / E6 / E7
├── report.py          L3：Fig.1–Fig.6、Tab.1–Tab.4
├── run_all.py         实验入口（默认合成面板，支持 --raw-path、--reuse-clean、--output-dir）
├── run_real_uci.py    UCI 补充验证入口，复用 run_all.py 的实验流程
├── data/raw/          放真实数据（hour.csv）
├── data/              中间产物：clean.csv / stations.csv / predictions.csv / cost_matrix.npy
├── results/           实验原始数字
├── figures/           论文图（PDF + PNG，300 dpi）
└── tables/            论文表
```

---

## 3. 主实验与 UCI 补充验证

论文主实验使用默认合成面板。补充实验读取仓库中的 `data/raw/hour.csv`，也可以显式指定 UCI 输入路径。

```bash
python run_all.py --raw-path data/raw/hour.csv --output-dir ../runs/uci
python run_all.py --reuse-clean ../runs/synthetic/data/clean.csv --output-dir ../runs/reused
```

`--reuse-clean` 只读复用已有面板，省略路径时读取仓库的 `data/clean.csv`。新输出目录保存该文件的副本，以及重新生成的站点表、E1 和下游产物。

UCI 原始数据是城市级真实逐小时计数。`load_uci_hour()` 将计数按多项式分摊到 40 个合成站点，站点需求用于补充验证。两个批次的 E7 均独立生成 10、30、50 站的合成规模实例，Fig.6 和 Manifest 均标明这一点。

---

## 4. 接口契约（改之前先问 M1）

### 文件

| 路径 | 字段 | 生产者 → 消费者 |
|---|---|---|
| `data/clean.csv` | datetime, station_id, hour, dow, is_weekend, season, weather, temp, hum, windspeed, is_rush, lag_1, lag_24, roll_24, demand, demand_level, *_n | M2 → M3/M4/M5 |
| `data/stations.csv` | station_id, x, y, base_demand, cluster | M2 → M4/M5 |
| `data/predictions.csv` | datetime, station_id, y_true, y_pred_linear, y_pred_rf, y_pred_ffbpn | M3 → M4/M5 |
| `data/cost_matrix.npy` | N×N 对称矩阵（A\* 最短路代价） | M4 → M5 |
| `results/E1..E7_*.csv` | 见 `report.py` 顶部注释 | M2–M5 → M5 |

### 函数

```python
data_pipeline.build_clean(n_stations, days, seed, raw_path) -> DataFrame
data_pipeline.station_table(df) -> DataFrame
data_pipeline.cluster_stations(profiles, k_range, seed) -> (k, labels, ks_df)

forecast.make_folds(df, n_splits) -> [(train_mask, test_mask), ...]
forecast.build_model(name, seed, **cfg) -> sklearn estimator
forecast.evaluate_cv(df, name, seed, folds, **cfg) -> (metrics, seconds, per_fold)

routing.build_cost_matrix(stations, seed, obstacle_p, save) -> (matrix, stats, blocked, cells)
routing.astar(blocked, start, goal) -> (path, cost, expansions)

optimize.build_context(pred_df, stations, cost, n_visit, seed, select_ids) -> Ctx
optimize.Ctx.evaluate(perm) -> {"cost", "travel", "unmet", "perm"}   # 唯一目标函数
optimize.ga / sa / tabu (ctx, budget, seed, trace) -> (solution, history)
optimize.run_e5 / run_e6 / run_e7
```

> **三算法必须共用 `Ctx.evaluate`**。谁另写一个 cost 函数，E5 的对比就作废。

---

## 5. 实验编号 ↔ 论文位置

| 编号 | 内容 | 产出 | 论文位置 |
|---|---|---|---|
| E1 | K-means 站点分群 + k 选择（肘部法 + 轮廓系数） | Fig.2 | 4.2 / 5.1 |
| E2 | 线性 / Ridge / Lasso 基线 | Tab.1 | 5.2 |
| E3 | 随机森林 vs FFBPN（时序交叉验证） | Tab.1、Fig.3 | 5.2 |
| E4 | 特征消融（去天气 / 去时间 / 仅滞后） | Tab.2 | 5.3 |
| R1 | A\* 绕行系数与扩展节点数 | `R1_astar_stats.csv` | 3.4 |
| E5 | GA vs SA vs Tabu vs 贪心（同预算） | Fig.4、Tab.3 | 5.4 ★ |
| E6 | 预测误差 → 调度成本（决策用带噪预测，评估用真值） | Fig.5 | 5.5 ★ |
| E7 | 站点数 10/30/50 的运行时间 | Fig.6 | 5.6 |

---

## 6. 方法学上的三个决定（审稿会问，先写进 3.3 / 3.4）

1. **时序交叉验证**：`make_folds` 先对**唯一时间戳**做 `TimeSeriesSplit`，再映射回行。
   若直接对行切分，同一小时的不同站点会同时出现在训练与测试集 —— 数据泄漏，R² 会虚高。
2. **GA 用 OX 交叉**：排列编码下，单点交叉会产生重复/缺失站点的**非法子代**
   （课件 Week5a "Problems with Crossover" 讲的就是这个）。OX 保证子代仍是合法排列。
3. **公平对比**：三算法同一初始解（最近邻暖启动）、同一 `evaluate`、同一评估次数预算
   `C.OPT_BUDGET`。Tabu 禁忌长度按课件公式 `L = a×Nc + Random(g)`。

---

## 7. 已知限制（写进 Limitations，别装作没有）

- 调度模型是**简化 VRP**：车辆按排列顺序连续访问，不做多趟往返、不含时间窗的实际时间推演。
- 本次两批均使用 `BR_N_JOBS=1`。报告 `train_time` 时应注明并行设置。
- Lasso 在高相关特征下解不稳定，仅作基线。

## 8. 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `PermissionError: [WinError 5]` 建进程池 | 沙箱/安全软件禁止命名管道 | 运行前设置 `BR_N_JOBS=1` |
| 中文图例变方框 | 缺中文字体 | 图内**一律用英文**（已经是这么做的） |
| `matplotlib` 首次运行慢 | 建字体缓存 | 正常，第二次即快 |
| `run_all.py --fast` 与完整结果不一致 | fast 改了种子数/折数/预算 | 论文数字**只能**用不带 `--fast` 的结果。顶层 E5–E7 与 Fig.4–Fig.6 已是第 1 节那次合成全量跑；默认 `run_all.py` 写到仓库外的新目录，不会覆盖它们 |

---

## 9. E6 预测误差与调度成本

两批使用冻结代码 `29398f93dbe20e0b1e18cf8dd0e4b1d74d606561`。合成面板是论文主实验，同一批的 E5–E7、Tab.3 和 Fig.4–Fig.6 也在仓库顶层；UCI 面板用于补充验证，图留在归档目录。Fig.5 显示 `delta_pct`，即每轮相对 0% 原始 RF 预测的调度成本变化百分比。逐小时误差独立注入，站点持续误差在同一站点的各小时共享。表中为 20 轮的均值 ±1 总体标准差（`ddof=0`），单位为百分比。完美信息 GA 对照保留在 E6 汇总里。

| 批次 | 模式 | 0% 噪声 | 5% 噪声 | 10% 噪声 | 20% 噪声 |
|---|---|---:|---:|---:|---:|
| 合成主实验 | `hourly` | 0.00 ± 0.00 | +0.79 ± 2.58 | +1.87 ± 2.86 | +2.35 ± 5.23 |
| 合成主实验 | `station` | 0.00 ± 0.00 | +3.22 ± 5.37 | +7.28 ± 6.95 | +16.02 ± 11.81 |
| UCI 补充 | `hourly` | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| UCI 补充 | `station` | 0.00 ± 0.00 | -0.11 ± 1.49 | -0.68 ± 1.28 | -2.37 ± 2.54 |

预先指定每个面板为一个比较族，对两种模式的三个非零档分别进行双侧配对 t 检验。检验使用样本标准差（`ddof=1`），在各面板内用 Holm 方法校正六项比较（α = 0.05）。结果针对固定预测模型、调度实例和 20 轮随机扰动，依赖逐轮随机化及配对差均值的近似正态性。恒定配对差的原始及校正 p 值留空，校正输入用 p = 1 占位，仍计入六项。

- 合成主实验中，逐小时 10% 档（校正 p = 0.0405）及站点 10%、20% 档（0.00107、0.0000652）达到阈值。逐小时 5%、20% 档和站点 5% 档未达到阈值。
- UCI 补充批次中，逐小时模式的所有配对差为零，未执行 t 检验。站点 20% 档平均成本降低 2.37%（校正 p = 0.00406），站点 5%、10% 档未达到阈值。该结果限于当前合成站点化的 UCI 验证实例。

| 归档 | Fig.5 | E6 统计复核 | 验收 |
|---|---|---|---|
| [合成主实验](experiments/m5-unified-2026-12-02/synthetic/) | [PDF](experiments/m5-unified-2026-12-02/synthetic/figures/fig5_sensitivity.pdf) | [统计检验 CSV](experiments/m5-unified-2026-12-02/synthetic/results/E6_statistical_tests.csv) | [验收报告](experiments/m5-unified-2026-12-02/synthetic/acceptance.json) |
| [UCI 补充验证](experiments/m5-unified-2026-12-02/uci/) | [PDF](experiments/m5-unified-2026-12-02/uci/figures/fig5_sensitivity.pdf) | [统计检验 CSV](experiments/m5-unified-2026-12-02/uci/results/E6_statistical_tests.csv) | [验收报告](experiments/m5-unified-2026-12-02/uci/acceptance.json) |

每个批次目录同时包含原始 Manifest、逐轮记录和图表。[复现说明](experiments/m5-unified-2026-12-02/REPRODUCING.md) · [SHA-256 校验清单](experiments/m5-unified-2026-12-02/SHA256SUMS)

