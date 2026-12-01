# A 股全市场 1 分钟高频量价信号研究（`cn-intraday-signals`）

本项目研究沪深主板 A 股（当日适用上下各 10% 涨跌幅限制，约 3,100 只股票、2023–2026 年共 925 个交易日）的 **1 分钟超短周期收益预测**。在每个满足连续竞价与可成交性筛选的分钟收盘时点 `t`，模型仅读取该股票过去 30 根已结束的 1 分钟 K 线与日内时钟位置，预测下一根分钟线从开盘到收盘的对数收益率 $\ln(\text{close}_{t+1} / \text{open}_{t+1})$。

项目围绕三个核心问题展开系统实证：

1. **特征表示 vs. 模型范式（Exp 1）**：将原始 6 维相对量价（`raw6`）按非重叠时间区间重构为 10 维因果微观结构特征（`derived10_v2`），在 6 类模型家族（`ShallowMLP`、`ResMLP`、`TCN-16`、`TCN-32`、`GRU-48`、`LightGBM`）与 7 类规则基线间做对称超参校准与双方向对照。
2. **「以空间换时间」跨股泛化机制（Exp 2）**：通过 7 臂对照实验与 19 只自然冷启动次新股检验——当单股历史受市场状态漂移制约时，利用同价位档近 1 季度他股样本是否显著优于单股自身 3 年历史。
3. **长周期分布漂移与一次性封存盲测（Exp 3D & Sealed Test）**：追踪 2023 Q1 至 2026 Q2 共 14 个季度的协变量漂移与反转状态切换，并通过 SHA-256 协议冻结全部模型权重与标准化表，在从未触碰的 **`2026 H2`（82 个交易日，42,977,495 条合格候选）** 上完成一次性样本外盲测。

---

## 核心实证摘要（`2026 H2` 一次性封存盲测）

区间 `2026-07-01 .. 2026-10-30`（82 交易日，有效标签覆盖率 `99.35%`，全局统一 Huber 标尺固定为训练集总体标准差 $\sigma_{\text{eval}} = 16.3853\text{ bp}$，因果同股时序 `TS P5-P1` 切点严格在 `2026 H1` 拟合）。完整数据见 [sealed_test_report.md](reports/benchmark_v1/sealed_test_report.md) 与 [FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md)。

| 冻结模型 | 统一 Huber↓ | OOS $R^2$ | 截面 CS IC (`日 ICIR`) | `D10-D1` / `Top-1%` (bp) | 同股 TS IC (`日 ICIR`) | 因果 `TS P5-P1` (bp) | 延迟 1 分钟 `t+2` CS IC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base__zero` | 0.38935 | `0.000%` | — | -0.10 / 0.09 | — | — | — |
| `base__rev_3m` | 0.38925 | `-0.017%` | 0.0283 (`2.86`) | 1.20 / 2.36 | 0.0275 (`1.70`) | +1.02 | 0.0120 |
| `base__rev_30m` | 0.38940 | `-0.040%` | 0.0110 (`0.90`) | 0.11 / 0.90 | **0.0384** (`2.41`) | **+2.06** | 0.0030 |
| `ref__tcn16_raw6`（初始锚点） | 0.38785 | `+0.161%` | 0.0625 (`5.56`) | 3.69 / 6.05 | 0.0267 (`2.29`) | +1.22 | **0.0521** |
| **`exp1__tcn32_derived10_v2`** | 0.38740 | `+0.287%` | **0.0654 (`6.20`)** | **4.14 / 7.18** | **0.0323 (`3.62`)** | +1.35 | 0.0477 |
| **`exp1__gru48_derived10_v2`** | **0.38738** | `+0.223%` | 0.0653 (`5.89`) | 4.08 / **7.19** | 0.0289 (`2.88`) | +1.25 | **0.0521** |
| **`exp1__lgbm_derived10_v2`** | 0.38753 | **`+0.359%`** | 0.0649 (`6.03`) | 3.88 / 6.29 | 0.0320 (`3.09`) | **+1.48** | 0.0504 |
| **`exp1__res_mlp_derived10_v2`** | 0.38752 | `+0.307%` | 0.0649 (`5.92`) | 3.93 / 6.71 | 0.0315 (`3.04`) | +1.40 | 0.0507 |

> 相对初始锚点 `ref__tcn16_raw6`，全部 4 个 `derived10_v2` 模型在 5 日循环区块自助法与 Newey-West HAC 检验下均在截面 CS IC、同股 TS IC 与统一 Huber 损失三项主指标上极显著提升（如 `TCN-32`：CS `p = 4.5e-13`，TS `p = 6.0e-19`，Huber `p = 8.0e-06`；相对 `Rev-3m` 截面胜日率 100%）。

---

## 主要研究发现

### 1. 特征表示是跨范式第一驱动力，且显著增强抗延迟能力

![Feature Upgrade and Sealed Blind Test](figures/exp1_cross_family.png)

- **6/6 全家族一致提升**：在 `2026 H1`（116 交易日）验证集上，将 `raw6` 替换为按非重叠时间区间构造的 10 维因果特征 `derived10_v2` 后，6 个模型家族在统一 Huber 与截面排序指标上一致优于 `raw6`、旧版 `derived8_legacy` 及 16 通道拼接 `union16`。
- **执行延迟 1 分钟（`t+2`）的韧性差异**：在 `2026 H2` 封存期下，短反转基线 `Rev-3m` 在延迟 1 分钟后截面 IC 衰减 58%（`0.0283 → 0.0120`）；而基于 30 分钟窗口的序列模型依然保持 `0.0477 – 0.0521` 的截面 IC 与 `2.85 – 3.02 bp` 的多空收益差，其中 `GRU-48` 具有全场最低 D10 换手（`0.366`）与最强抗延迟表现。

### 2. 价位分层与滑点压力测试：区分盘口噪音与可落地时序信号

![Price Tiers and LightGBM Attribution](figures/price_tiers_and_friction.png)

- **低价股表观高 CS IC 不可直接 Taker 兑现**：`2026 H1` 与 `2026 H2` 两期独立数据均显示，`<5 元` 档虽拥有最高表观截面 IC（`TCN-32` 达 `0.0864`），但受 0.01 元最小报价单位（相对 tick 超过 `20 bp`）带来的盘口跳动主导；一旦计入 1-tick 主动滑点，全市场多头组合净收益立转为 **`-16.92 bp` 至 `-20.58 bp`**。
- **高价股兼具低摩擦与更强同股时序信号**：在 `>=50 元` 档（相对 tick 低于 `2 bp`），机器学习模型的同股日内时序排序反而达到全市场峰值（`2026 Q2` `LightGBM TS IC = 0.0501`，`2026 H2` `0.0427`）。这表明 1 分钟信号的合理定位是**被动限价挂单定价微调、算法拆单择时与高价底仓日内做 T**，而非主动市价扫单。
- **可解释增益归因**：`LightGBM + derived10_v2` 的分裂增益中，前四项特征 `bar_jump_1 (29.3%)`、`candle_body_1 (15.3%)`、`ret_3 (9.8%)`、`c_minus_vwc_10 (9.0%)` 合计贡献 `63.4%`；按时间滞后分解，`lag0` 占 `21.4%`、`lag1–4` 占 `21.8%`、`lag5–29` 仍贡献 `53.8%`，解释了 30 分钟窗口相对短反转基线的持续增益来源。

### 3. 「以空间换时间」跨股泛化与自然冷启动外推（Exp 2）

![Space-for-Time Generalization](figures/exp2_space_vs_time.png)

- **零样本同档他股大幅击败单股 3 年自身模型**：基于 `TCN-32 + derived10_v2`，在 4 价位档 × 4 股 = 16 只分层目标股上，仅用同价位档近 1 季度他股训练（不含目标股任何历史）的 `arm1c_recent_peer_1q`，在 `2026 Q2` 取得 **`TS IC = 0.0383 / 因果 TS P5-P1 = +1.48 bp`**，较目标股自身 3 年历史模型 `arm2_own_only_3y`（`0.0164 / +0.71 bp`）提升 **+134%（`p = 2.28e-21`）**。
- **冷启动次新股验证与机理测距**：全市场联合模型 `arm3_pooled_all_3y` 在训练期完全未上市的 **19 只自然冷启动新股** 上，零样本达成 **`2026 Q2 TS IC = 0.0773 / +2.65 bp`**；同档错配单股探针 `arm5_own_mismatch` 与 `arm2` 无统计差异（`p = 0.59`）。特征空间测距显示同股跨年漂移 `D_time(W1) = 0.1081` 大于同季同档跨股差异 `D_space(W1) = 0.0997`，从分布几何角度支持截面共享训练。

### 4. 14 季度长周期市场状态与协变量漂移（Exp 3D）

![14-Quarter Regime and Distribution Drift](figures/exp3d_quarterly_drift.png)

- 连续追踪 `2023 Q1 – 2026 Q2` 共 14 个季度的 1 分钟收益波动率、相对首季特征 PSI/W1 漂移及基准因子 IC，准确刻画出两次结构性冲击：**`2024 Q1` 微盘流动性冲击**（波动率升至 `18.9 bp`，`PSI = 0.098`）与 **`2024 Q4` 单边趋势行情**（波动率峰值 `19.7 bp`，`Rev-30m` 同股时序 IC 由 `+0.0365` 反号至 `-0.0524`、`Rev-3m` TS IC 跌至 `-0.1147`）。

---

## 严格防泄露口径与范围披露

完整的数据来源、交易所时段口径、停牌与涨跌停处理、特征定义与检验公式见 [docs/methodology.md](docs/methodology.md)。

- **预测时点信息边界**：所有窗口在午休（`11:30 → 13:01`）、跨日及盘中停牌复牌处强制清零并重新累计满 30 根分钟线；预测时点 `t` 仅使用截至 `t` 已结束的分钟线，严格剔除 `t` 时刻无成交或收盘触及当日取整涨跌停价的候选；入场/目标分钟缺失或预测后停牌时保留合格候选并标记 `label_valid=False`，绝不事后删样本。
- **训练期专属缩放与严格因果评估**：逐位置去均值表、分时价格倍率表、分时标签标准差与全局评估标尺 $\sigma_{\text{eval}}$ 均仅从训练集估计并固化进检查点；`TS P5-P1` 的分位阈值仅用上一期（`val_q1` / `val_h1`）历史分数拟合；测试集评估通过 [frozen_test_protocol.json](reports/benchmark_v1/frozen_test_protocol.json) 锁定文件哈希后一次性运行。
- **实验预算与代码演进透明说明**：
  - 本仓库归档的 `reports/benchmark_v1/` 结果对应已完成的全流程单种子（`seed=202601`）基准实验：`Exp 1` 第 1 组 12 个模型运行 `12,000` 步、第 2 组 11 个模型运行 `6,000` 步、LightGBM 抽样 `2,000,000` 行；`Exp 2` 共享/同伴臂运行 `2,500` 步，覆盖 16 只分层目标股与 19 只自然冷启动次新股。
  - 主干代码 `src/models/` 已前向兼容扩展了线性模型家族（`linear`）与两条单因子规则基线（`rev_vwc10`、`rev_jump1`），供后续多种子与滚动再训练迭代使用；相关单元测试已随主干一并验证。

---

## 仓库结构与依赖分层

源码遵循单向分层依赖 `scripts → models → features → data`，核心模块均支持无私有行情依赖的合成数据单元测试：

```text
cn-intraday-signals/
├── src/
│   ├── data/                  # Qlib 分钟库读取、日线元数据对齐、股票日二进制缓存
│   ├── features/              # 30 分钟因果窗口构造、raw6 / derived10_v2 特征、分时缩放与审计
│   └── models/
│       ├── architectures.py   # Linear / ShallowMLP / ResMLP / TCN-16 / TCN-32 / GRU-48
│       ├── baselines.py       # 规则基线因子与训练期 OLS 校准
│       ├── lgbm.py            # LightGBM 封装与通道/滞后增益归因
│       ├── evaluation.py      # 双方向 CS/TS 指标、价位分层、t+2 延迟、区块自助法与 HAC 检验
│       ├── trainer.py         # 统一训练循环、逐分钟尺度恢复与早停
│       └── suite/             # Stage 0 / Exp 1 / Exp 2 / Exp 3D / SHA-256 封存盲测编排
├── scripts/
│   ├── build_stock_day_cache.py    # 按切分构建连续分钟行情缓存
│   ├── build_samples.py            # 小规模验收样本与审计日志导出
│   ├── train_tcn.py                # 单模型训练与试跑入口
│   ├── run_benchmark_suite.py      # 完整基准研究套件（Stage 0 → Sealed Test）
│   └── plot_benchmark_results.py   # 从归档 JSON 一键复现 README 全部 4 张图表
├── tests/                     # 覆盖窗口、防泄露、特征、模型、缓存与评估的单元测试套件
├── docs/
│   ├── FINAL_RESEARCH_REPORT.md    # 完整中文实证研究总报告
│   └── methodology.md              # 数据口径、特征构造与评估协议规范
├── reports/benchmark_v1/      # 精简版实验摘要 JSON、Markdown 报告与 SHA-256 冻结协议
└── figures/                   # 300 DPI 静态实证图表
```

---

## 快速验证与复现

### 1. 环境准备

需要 Python 3.12+：

```sh
pip install -r requirements.txt
```

### 2. 无需私有行情数据即可一键运行测试、静态检查与图表复现

仓库内全部单元测试均基于临时合成 Qlib 数据构造，可在本地直接验证代码正确性与图表复现能力：

```sh
python -m pytest -q
ruff check src tests scripts
python scripts/plot_benchmark_results.py
```

### 3. 完整实证套件运行方式（需本地 Qlib 分钟库与日线元数据）

准备好与 [docs/methodology.md](docs/methodology.md) 一致的 Qlib 分钟库（默认 `../data/qlib_cn_1min`）及股票日元数据后，可按顺序构建缓存并执行完整实验套件：

```sh
# 1) 构建 train / validation / test 股票日行情缓存
python scripts/build_stock_day_cache.py --split train
python scripts/build_stock_day_cache.py --split validation
python scripts/build_stock_day_cache.py --split test

# 2) 运行单模型快速冒烟验证
python scripts/train_tcn.py --smoke --output outputs/smoke_run

# 3) 分阶段执行完整基准套件（Stage 0 -> Exp 1 -> Exp 2 -> Exp 3D -> Freeze -> Sealed Test）
python scripts/run_benchmark_suite.py --stage all --output-dir outputs/benchmark_run --device cuda
```

---

## 归档报告索引

- 完整研究总报告：[docs/FINAL_RESEARCH_REPORT.md](docs/FINAL_RESEARCH_REPORT.md)
- 数据与方法论规范：[docs/methodology.md](docs/methodology.md)
- Stage 0 超参校准表：[reports/benchmark_v1/stage0_calibrated_hparams.json](reports/benchmark_v1/stage0_calibrated_hparams.json)
- Exp 1 报告与摘要数据：[reports/benchmark_v1/exp1_report.md](reports/benchmark_v1/exp1_report.md) · [exp1_summary.json](reports/benchmark_v1/exp1_summary.json)
- Exp 2 报告与摘要数据：[reports/benchmark_v1/exp2_report.md](reports/benchmark_v1/exp2_report.md) · [exp2_summary.json](reports/benchmark_v1/exp2_summary.json)
- Exp 3D 14 季度漂移数据：[reports/benchmark_v1/exp3d_quarterly_drift.json](reports/benchmark_v1/exp3d_quarterly_drift.json)
- 封存盲测协议与结果：[reports/benchmark_v1/frozen_test_protocol.json](reports/benchmark_v1/frozen_test_protocol.json) · [sealed_test_report.md](reports/benchmark_v1/sealed_test_report.md) · [sealed_test_summary.json](reports/benchmark_v1/sealed_test_summary.json)
