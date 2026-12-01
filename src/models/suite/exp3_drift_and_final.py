"""实验三（历史分布漂移、窗口 U 型曲线、无泄露滚动复训、14 季度诊断）、全量确认与双轨封存测试模块。

严格遵循审核后的无泄露规范：
- Exp 3A：2023 / 2024 / 2025 等样本年份衰减与跨年泛化矩阵；
- Exp 3B：1M / 1Q / 6M / 1Y / 2Y / 3Y / 3Y-ExpDecay 统一 12,000 步早停 U 型曲线，按零污染 val_q2 选最优窗口 W*；
- Exp 3C：2026 Q1 → Q2 滚动复训使用锁定步数与树数（禁用 val_tune 早停），且含 Q1 模型改用逐日在线严格因果 TS 切点；
- Exp 3D：2023 Q1–2026 Q2 共 14 季度 PSI / Wasserstein-1 与基线双方向 IC 漂移诊断；
- Full Confirm：轨道 A（<=2025-12-31 全量确认冻结锚点）+ 轨道 B（整合 2026 H1 按锁定步数/树数重训刷新冠军），一并写 SHA-256 锁；
- Sealed Test：校验全部 SHA-256 后，单遍一次性盲测 2026 H2（82 日），轨道 A 用 H1 先验切点、轨道 B 用逐日在线严格因果切点。
"""

from __future__ import annotations  # 启用现代类型注解。

from dataclasses import dataclass  # 封装窗口训练共享上下文以保持函数签名精简。
from datetime import date  # 计算相对窗口末日的自然日衰减指数权重。
from pathlib import Path  # 管理检查点、协议与报告路径。

import numpy as np  # 执行季度抽样、漂移计算与多种子均值聚合。

from src.data.metadata import Metadata  # 打开主线程只读元数据。
from src.data.minutes import MinuteLibrary  # 打开分集缓存行情库。
from src.features.derived import (  # 特征集类型与前向变换。
    FeatureSetName,
    apply_feature_transform,
)
from src.features.samples import split_for  # 核对日期分集边界。
from src.models.architectures import ArchName  # 架构类型声明。
from src.models.baselines import (  # 复用基线对象与原始信号。
    ALL_BASELINES,
    CalibratedBaseline,
    raw_baseline_signal,
)
from src.models.lgbm import LGBMTrainConfig, load_lgbm_bundle  # 树模型配置与安全重载。
from src.models.metrics import (  # 复用评测选项、规格、配对检验与分布漂移函数。
    EvalOptions,  # 批量、摩擦与并行配置。
    PredictorSpec,  # 推理规格。
    paired_bootstrap_test,  # 5 日区块自助法与 Newey-West HAC 检验。
    psi_and_wasserstein,  # PSI 与 Wasserstein-1 漂移度量。
)  # 完成评测接口导入。
from src.models.suite.common import (  # 复用套件共享工具与断点续跑封装。
    LGBMRunTask,  # 树训练任务。
    SuiteContext,  # 全局上下文。
    cached_or_fit_lgbm,  # 断点续跑树训练。
    cached_or_fit_scales,  # 断点续跑尺度拟合。
    evaluate_h1_q2,  # 单遍同步产出 H1 与含因果切点的 Q2。
    evaluate_with_causal_ts,  # 含先验因果切点的单遍评测。
    filter_stock_days_by_date,  # 按闭区间过滤股票日。
    format_dual_metric_table,  # 生成双方向 Markdown 对比表。
    load_json,  # 读取 JSON 摘要。
    load_neural_spec,  # 安全重载神经模型。
    make_ensemble_spec,  # 零额外推理开销多种子等权集成规格。
    make_lgbm_predictor,  # 封装树模型评测规格。
    save_json_atomic,  # 原子落盘 JSON。
    save_text_atomic,  # 原子落盘 Markdown。
    sha256_file,  # 文件流式 SHA-256 摘要。
    val_date_partitions,  # 确定性构造 2026 H1 验证切分。
)  # 完成公共套件导入。
from src.models.suite.stage0_and_exp1 import (  # 继承 Stage 0 分特征超参与 Exp 1 优胜组合。
    _NONLINEAR_ARCHS,  # 五类非线性神经架构枚举。
    EXP1_SEEDS,  # 固定多种子序列。
    _run_missing_broadcast,  # 复用断点续跑 GPU 广播训练器。
    lookup_lgbm_hparams,  # 按特征集查询锁定树超参。
    lookup_neural_lr,  # 按架构与特征集查询锁定学习率。
    run_exp1,  # 确保实验一已完成。
    run_stage0,  # 确保 Stage 0 已完成。
)  # 完成前序阶段导入。
from src.models.trainer import (  # 复用统一标尺、安全路由、广播训练与批量抽取。
    CANONICAL_EVAL_SCALE,  # 全实验固定验证标尺。
    NeuralRunSpec,  # 单模型运行规格。
    ScaleBundle,  # 冻结标准化表与分时尺度。
    ScaleFitOptions,  # 尺度拟合选项。
    SplitLibraryRouter,  # 跨 train/validation Q1 的安全只读路由器（严格封锁 test）。
    TrainConfig,  # 广播训练循环配置。
    TrainEnvironment,  # 训练环境封装。
    _extract_labeled_group,  # 批量样本抽取。
)  # 完成训练器接口导入。

_QUARTERS: tuple[tuple[str, str, str], ...] = (  # 2023 Q1 至 2026 Q2 共 14 个季度闭区间定义。
    ("2023Q1", "2023-01-01", "2023-03-31"), ("2023Q2", "2023-04-01", "2023-06-30"),
    ("2023Q3", "2023-07-01", "2023-09-30"), ("2023Q4", "2023-10-01", "2023-12-31"),
    ("2024Q1", "2024-01-01", "2024-03-31"), ("2024Q2", "2024-04-01", "2024-06-30"),
    ("2024Q3", "2024-07-01", "2024-09-30"), ("2024Q4", "2024-10-01", "2024-12-31"),
    ("2025Q1", "2025-01-01", "2025-03-31"), ("2025Q2", "2025-04-01", "2025-06-30"),
    ("2025Q3", "2025-07-01", "2025-09-30"), ("2025Q4", "2025-10-01", "2025-12-31"),
    ("2026Q1", "2026-01-01", "2026-03-31"), ("2026Q2", "2026-04-01", "2026-06-30"),
)  # 完成 14 季度列表。

_EXP3B_WINDOWS: tuple[tuple[str, str, str, bool], ...] = (  # (窗口代号, 起始日, 结束日, 是否指数衰减加权)。
    ("W_1M", "2025-12-01", "2025-12-31", False),  # 最近 1 个月。
    ("W_1Q", "2025-10-01", "2025-12-31", False),  # 最近 1 个季度。
    ("W_6M", "2025-07-01", "2025-12-31", False),  # 最近半年。
    ("W_1Y", "2025-01-01", "2025-12-31", False),  # 最近 1 年。
    ("W_2Y", "2024-01-01", "2025-12-31", False),  # 最近 2 年。
    ("W_3Y", "2023-01-01", "2025-12-31", False),  # 全部 3 年等权。
    ("W_3Y_ExpDecay", "2023-01-01", "2025-12-31", True),  # 全部 3 年指数衰减（半衰期 180 自然日）。
)  # 完成 7 档窗口定义。


def _exp_decay_weights(stock_days: list[tuple[str, str]], *, end_day: str = "2025-12-31", half_life_days: float = 180.0) -> dict[str, float]:  # 按自然日距窗口末日计算指数衰减正权重。
    """遵循审定公式 w(d) = 2^(-Δ_d / 180)，专供无放回加权抽样使用。"""
    anchor = date.fromisoformat(end_day)  # 窗口截止日期对象。
    days = sorted({d for _, d in stock_days})  # 去重排序全部交易日。
    return {d: float(2.0 ** (-max((anchor - date.fromisoformat(d)).days, 0) / half_life_days)) for d in days}  # 计算每日正权重。


def _run_exp3d_quarterly_drift(  # 执行 Exp 3D：14 季度特征 PSI / Wasserstein-1、目标波动率与基线双方向 IC 漂移诊断。
    ctx: SuiteContext,  # 全局上下文。
    router: SplitLibraryRouter,  # 覆盖 2023–2026 Q2 的只读安全路由库。
    meta: Metadata,  # 主线程元数据。
    all_reqs: list[tuple[str, str]],  # 2023–2026 Q2 全部股票日。
    full_scales: ScaleBundle,  # 统一参照标准化表。
    fset: FeatureSetName,  # 目标特征集。
) -> list[dict]:  # 返回按季度升序排列的 14 条诊断记录。
    """纯 CPU 统计，支持单独缓存断点续跑；每个季度抽样固定股票日数控制耗时与方差。"""
    cache_path = ctx.output_root / "exp3" / "exp3d_quarterly_drift.json"  # 独立断点缓存路径。
    if cache_path.is_file():  # 已运行直接复用。
        return load_json(cache_path)["quarters"]  # 返回 14 季度诊断列表。
    rng = np.random.default_rng(20260304)  # 固定抽样种子。
    q_list = _QUARTERS[-4:] if ctx.smoke else _QUARTERS  # 冒烟跑近 4 季度，正式跑全部 14 季度。
    baseline_specs = {  # 在每个季度抽样日上观测两条标杆反转信号的截面与时序 IC。
        "rev_3m": PredictorSpec(predict_fn=lambda r, m: raw_baseline_signal(r, "rev_3m")),  # 截面反转标杆。
        "rev_30m": PredictorSpec(predict_fn=lambda r, m: raw_baseline_signal(r, "rev_30m")),  # 时序反转标杆。
    }  # 完成基线规格。

    records: list[dict] = []  # 收集每季度统计。
    ref_first: np.ndarray | None = None  # 首季末根特征分布（全局基准）。
    ref_prev: np.ndarray | None = None  # 上一季末根特征分布（滚动环比基准）。
    for q_name, q_start, q_end in q_list:  # 按时间顺序遍历季度。
        q_reqs = filter_stock_days_by_date(all_reqs, start=q_start, end=q_end)  # 筛选本季股票日。
        if not q_reqs:  # 跳过无数据季度。
            continue  # 下一季度。
        k = min(len(q_reqs), 40 if ctx.smoke else 1_200)  # 正式每季均匀抽 1,200 股票日（约 18 万窗口）。
        pick = [q_reqs[int(i)] for i in rng.choice(len(q_reqs), size=k, replace=False)]  # 无放回抽样。
        raw6, mins, ys = _extract_labeled_group(router, meta, pick, workers=ctx.extract_workers)  # 抽取特征与标签。
        feat_end = apply_feature_transform(raw6, mins, feature_set=fset, tables=full_scales.tables)[:, :, -1]  # 末根特征 [N, C]。
        if ref_first is None:  # 锁定首季作为全局漂移锚点。
            ref_first = feat_end  # 保存锚点。
        psi_first = float(np.mean([psi_and_wasserstein(ref_first[:, c], feat_end[:, c])["psi"] for c in range(feat_end.shape[1])]))  # 相对首季平均 PSI。
        w1_first = float(np.mean([psi_and_wasserstein(ref_first[:, c], feat_end[:, c])["wasserstein1"] for c in range(feat_end.shape[1])]))  # 相对首季平均 W1。
        psi_prev = float(np.mean([psi_and_wasserstein(ref_prev[:, c], feat_end[:, c])["psi"] for c in range(feat_end.shape[1])])) if ref_prev is not None else 0.0  # 环比上季 PSI。
        w1_prev = float(np.mean([psi_and_wasserstein(ref_prev[:, c], feat_end[:, c])["wasserstein1"] for c in range(feat_end.shape[1])])) if ref_prev is not None else 0.0  # 环比上季 W1。
        ref_prev = feat_end  # 推进滚动环比锚点。

        q_days = sorted({d for _, d in q_reqs})  # 本季全部交易日。
        eval_days = tuple(q_days[:: max(1, len(q_days) // (2 if ctx.smoke else 6))][: (2 if ctx.smoke else 6)])  # 每季等距抽 6 日测基线 IC。
        src_lib = router._lib_for(eval_days[0])  # 本季全落在同一分集缓存库内。
        ic_rep = evaluate_with_causal_ts(baseline_specs, src_lib, meta, eval_days, options=EvalOptions(workers=ctx.extract_workers))  # 测双方向 IC。
        records.append({  # 写入本季度漂移诊断记录。
            "quarter": q_name, "start": q_start, "end": q_end, "samples": int(len(ys)),  # 区间与样本量。
            "target_std_bp": float(np.std(ys) * 1e4), "psi_vs_first": psi_first, "w1_vs_first": w1_first,  # 波动率与累积漂移。
            "psi_vs_prev": psi_prev, "w1_vs_prev": w1_prev,  # 季度环比漂移。
            "rev_3m_cs_ic": ic_rep["rev_3m"]["summary"]["cs_rank_ic"], "rev_3m_ts_ic": ic_rep["rev_3m"]["summary"]["ts_rank_ic"],  # 截面标杆双方向 IC。
            "rev_30m_cs_ic": ic_rep["rev_30m"]["summary"]["cs_rank_ic"], "rev_30m_ts_ic": ic_rep["rev_30m"]["summary"]["ts_rank_ic"],  # 时序标杆双方向 IC。
        })  # 追加完成。
    save_json_atomic(cache_path, {"feature_set": fset, "quarters": records})  # 原子保存 14 季度诊断。
    return records  # 返回全部季度记录。


@dataclass(frozen=True)  # 集中收束 Exp 3A/3B/3C 各窗口共用的训练上下文。
class _WindowTrainCtx:
    """保持 _train_window_models 接口简洁且与实验三全部子任务解耦。"""

    ctx: SuiteContext  # 全局上下文。
    out_dir: Path  # 阶段输出根目录。
    router: SplitLibraryRouter  # 训练期只读安全路由器。
    val_lib: MinuteLibrary  # 验证期缓存行情库。
    meta: Metadata  # 主线程元数据。
    arch: ArchName  # 冠军神经架构。
    fset: FeatureSetName  # 冠军特征集。
    lr: float  # 锁定学习率。
    lgb_best: dict  # 锁定树超参。
    seeds: tuple[int, ...]  # 神经多种子列表。
    val_buf_cache: dict[str, tuple]  # 跨所有 3A/3B 窗口复用的 12 日早停验证缓冲。


def _train_window_models(  # 辅助函数：为一个训练窗口拟合尺度并训练冠军神经（多种子广播）与多种子 LightGBM。
    wctx: _WindowTrainCtx,  # 窗口训练共享上下文。
    win_tag: str,  # 窗口唯一标签（如 V_2023、W_1Q、R_3Y）。
    win_reqs: list[tuple[str, str]],  # 本窗口股票日清单。
    *,  # 早停、步数与权重选项通过关键字传入。
    val_tune_days: tuple[str, ...],  # 非空时启用早停；空时用于 Exp 3C 锁定步数与树数。
    max_steps: int,  # 神经更新步数（Exp 3C 为锁定步数）。
    frozen_lgb_rounds: int | None = None,  # Exp 3C 锁定树数（None 时启用早停）。
    day_weights: dict[str, float] | None = None,  # 可选日期指数衰减权重。
) -> tuple[ScaleBundle, list[Path], list[Path]]:  # 返回 (尺度包, 多种子神经检查点列表, 多种子树模型目录列表)。
    """完整支持断点续跑，神经与树均在全部随机种子上独立训练以支持零开销等权集成。"""
    ctx = wctx.ctx  # 取出全局上下文。
    s_opts = ScaleFitOptions(  # 本窗口严格内部拟合标准化与收益尺度。
        max_stock_days=128 if ctx.smoke else 12_288, seed=20261127, include_derived_v2=True,  # 固定抽样种子。
        day_weights=day_weights, workers=ctx.extract_workers,  # 可选加权无放回抽样。
    )  # 完成选项。
    scales = cached_or_fit_scales(wctx.out_dir / "scales" / f"{win_tag}.npz", wctx.router, wctx.meta, win_reqs, options=s_opts)  # 拟合或复用尺度。
    env = TrainEnvironment(wctx.router, wctx.val_lib, wctx.meta, win_reqs, metadata_path=ctx.metadata_path)  # 构造异步训练环境。
    nn_specs = [  # 为每个种子构建规格。
        NeuralRunSpec(name=f"{win_tag}__nn__s{sd}", arch=wctx.arch, feature_set=wctx.fset, lr=wctx.lr, seed=sd, save_path=wctx.out_dir / "ckpt" / f"{win_tag}__nn__s{sd}.pt")  # 神经规格。
        for sd in wctx.seeds  # 多种子循环。
    ]  # 完成神经规格列表。
    nn_cfg = TrainConfig(  # 统一训练步数、预热与早停配置。
        max_steps=max_steps, warmup_steps=min(2 if ctx.smoke else 500, max(1, max_steps // 4)),  # 步数与预热。
        batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 批与组大小。
        eval_every=max(1, max_steps // 2) if ctx.smoke else 2_000, extract_workers=ctx.extract_workers,  # 早停频率。
        prefetch_batches=2 if ctx.smoke else 4, device=ctx.device, day_weights=day_weights,  # 预取与加权。
    )  # 完成神经配置。
    _run_missing_broadcast(nn_specs, scales, env, val_tune_days, nn_cfg, val_buf_cache=wctx.val_buf_cache if val_tune_days else None)  # 执行或复用广播训练。

    lgb_dirs: list[Path] = []  # 收集全部随机种子对应的 LightGBM 目录。
    for sd in wctx.seeds:  # 逐种子独立抽样并训练 LightGBM，与神经网络多种子严格对称。
        lgb_dir = wctx.out_dir / "lgbm" / f"{win_tag}__lgb__s{sd}"  # 单种子树模型输出目录。
        lcfg = LGBMTrainConfig(  # 按模式设置早停或锁定树数。
            feature_set=wctx.fset, learning_rate=float(wctx.lgb_best["learning_rate"]), num_leaves=int(wctx.lgb_best["num_leaves"]),  # 特征与树形。
            min_child_samples=int(wctx.lgb_best["min_child_samples"]),  # 最小叶样本。
            num_boost_round=frozen_lgb_rounds if frozen_lgb_rounds is not None else (40 if ctx.smoke else 1_200),  # 树数上限。
            early_stopping_rounds=0 if frozen_lgb_rounds is not None else (10 if ctx.smoke else 50),  # 锁定模式禁用早停。
            num_threads=ctx.lgbm_threads, seed=sd,  # 线程与独立随机种子。
        )  # 完成树配置。
        task = LGBMRunTask(  # 组装断点续跑树任务。
            save_dir=lgb_dir, config=lcfg, train_stock_days=win_reqs, scales=scales,  # 路径与窗口数据。
            max_train_rows=4_000 if ctx.smoke else 5_000_000, day_weights=day_weights,  # 5M 样本上限与可选加权。
            val_tune_days=() if frozen_lgb_rounds is not None else val_tune_days, max_val_rows=1_500 if ctx.smoke else 800_000,  # 锁定模式不传验证集。
        )  # 完成任务。
        cached_or_fit_lgbm(task, wctx.router, wctx.val_lib, wctx.meta, workers=ctx.extract_workers)  # 执行或复用树模型。
        lgb_dirs.append(lgb_dir)  # 记录树模型目录。
    return scales, [s.save_path for s in nn_specs], lgb_dirs  # 返回尺度、多种子神经路径与多种子树目录。


def _register_window_eval_specs(  # 将单个窗口的多种子神经、多种子树及零开销等权集成统一注册进评测字典。
    target: dict[str, PredictorSpec],  # 目标评测规格字典（就地写入）。
    prefix: str,  # 窗口评测前缀（如 3A_V2025、3B_W_1Q、3C_Roll_3Y）。
    wctx: _WindowTrainCtx,  # 窗口共享上下文（含特征集、设备、线程与种子序列）。
    scales: ScaleBundle,  # 本窗口冻结标准化表。
    nn_paths: list[Path],  # 本窗口多种子神经检查点路径列表。
    lgb_dirs: list[Path],  # 本窗口多种子树模型目录列表。
    *,  # 在线因果切点预热天数通过关键字传入。
    online_ts_warmup_days: int = 0,  # 大于 0 时对成员与集成同步启用逐日在线严格因果 TS 切点。
) -> None:  # 就地向 target 注册单种子与集成规格。
    """当 seeds 不少于 2 个时，自动附带 {prefix}__nn__ens 与 {prefix}__lgb__ens 零额外前向集成项。"""
    nn_names: list[str] = []  # 收集神经成员名。
    for sd, p in zip(wctx.seeds, nn_paths, strict=True):  # 注册所有神经种子。
        name = f"{prefix}__nn__s{sd}"  # 规范单种子键名。
        target[name] = load_neural_spec(p, feature_set=wctx.fset, tables=scales.tables, device=wctx.ctx.device, online_ts_warmup_days=online_ts_warmup_days)  # 重载神经权重。
        nn_names.append(name)  # 记录成员。
    if len(nn_names) >= 2:  # 多种子模式自动注册零开销神经等权集成。
        target[f"{prefix}__nn__ens"] = make_ensemble_spec(nn_names, online_ts_warmup_days=online_ts_warmup_days)  # 零额外推理集成。
    lgb_names: list[str] = []  # 收集树成员名。
    for sd, d in zip(wctx.seeds, lgb_dirs, strict=True):  # 注册所有树种子。
        lgb_m, lgb_t, _ = load_lgbm_bundle(d)  # 校验指纹并安全重载树模型与表。
        name = f"{prefix}__lgb__s{sd}"  # 规范单种子键名。
        target[name] = make_lgbm_predictor(lgb_m, lgb_t, num_threads=wctx.ctx.lgbm_threads, online_ts_warmup_days=online_ts_warmup_days)  # 注册树推理规格。
        lgb_names.append(name)  # 记录成员。
    if len(lgb_names) >= 2:  # 多种子模式自动注册零开销树等权集成。
        target[f"{prefix}__lgb__ens"] = make_ensemble_spec(lgb_names, online_ts_warmup_days=online_ts_warmup_days)  # 零额外推理集成。


def _eval_exp3a_cross_year(  # 执行 Exp 3A 跨年严格前向泛化矩阵（V2023→2024/2025，V2024→2025），覆盖多种子与集成。
    ctx: SuiteContext,  # 全局上下文。
    train_lib: MinuteLibrary,  # 三年训练缓存行情库。
    meta: Metadata,  # 主线程元数据。
    train_reqs: list[tuple[str, str]],  # 全部三年股票日清单。
    vintage_models: dict[str, tuple[ScaleBundle, list[Path]]],  # 各年份模型 (尺度包, 多种子路径列表)。
    fset: FeatureSetName,  # 目标特征集。
    seeds: tuple[int, ...],  # 随机种子序列。
) -> dict[str, dict]:  # 返回 {目标年份: {跨年模型键: 汇总指标}}。
    """仅允许严格过去年份模型预测未来年份等距 12 个交易日，杜绝逆向时间外推。"""
    cross_year: dict[str, dict] = {}  # 保存目标年份外推结果。
    for tgt_yr in ("2024", "2025"):  # 目标历史年份。
        tgt_days = sorted({d for _, d in filter_stock_days_by_date(train_reqs, start=f"{tgt_yr}-01-01", end=f"{tgt_yr}-12-31")})  # 目标年全部交易日。
        k_d = 2 if ctx.smoke else min(12, len(tgt_days))  # 正式每目标年抽 12 个等距日。
        probe_days = tuple(tgt_days[int(i)] for i in np.linspace(0, len(tgt_days) - 1, num=k_d, dtype=int))  # 等距日期。
        c_specs: dict[str, PredictorSpec] = {}  # 组装本目标年的前向跨年规格。
        for src in ("2023", "2024"):  # 仅取严格早于目标年的历史模型。
            if src >= tgt_yr:  # 跳过同年与未来模型。
                continue  # 下一源年份。
            sc, paths = vintage_models[src]  # 取出源年尺度与多种子检查点。
            members: list[str] = []  # 收集源年多种子键名。
            for sd, p in zip(seeds, paths, strict=True):  # 注册所有种子。
                key = f"V{src}_on_{tgt_yr}__s{sd}"  # 单种子键。
                c_specs[key] = load_neural_spec(p, feature_set=fset, tables=sc.tables, device=ctx.device)  # 加载检查点。
                members.append(key)  # 记录成员。
            if len(members) >= 2:  # 多种子模式自动附带等权集成。
                c_specs[f"V{src}_on_{tgt_yr}__ens"] = make_ensemble_spec(members)  # 注册跨年集成。
        if c_specs:  # 单遍评测所有跨年预测器。
            rep = evaluate_with_causal_ts(c_specs, train_lib, meta, probe_days, options=EvalOptions(workers=ctx.extract_workers))  # 历史外推评测。
            cross_year[tgt_yr] = {k: v["summary"] for k, v in rep.items()}  # 保存汇总指标。
    return cross_year  # 返回跨年泛化矩阵。


def run_exp3(ctx: SuiteContext) -> dict:  # 执行完整实验三（3D 漂移 + 3A 年份衰减 + 3B U 型曲线 + 3C 无泄露滚动复训）。
    """全部子实验支持全三种子神经+树、零开销等权集成与断点续跑，并自动输出双方向 Markdown 报告与结构化 JSON。"""
    out_dir = ctx.output_root / "exp3"  # 实验三目录。
    summary_path = out_dir / "summary.json"  # 总摘要路径。
    if summary_path.is_file():  # 已完成直接返回。
        return load_json(summary_path)  # 断点复用。

    hparams = run_stage0(ctx)  # 读取分特征校准超参。
    exp1 = run_exp1(ctx)  # 读取实验一优胜神经组合与树最优迭代数。
    arch: ArchName = exp1["winner_neural"]["arch"]  # 冠军神经架构。
    fset: FeatureSetName = exp1["winner_neural"]["feature_set"]  # 冠军特征集。
    lr = lookup_neural_lr(hparams, arch, fset)  # 查询该架构与特征集锁定学习率。
    lgb_best = lookup_lgbm_hparams(hparams, fset)  # 查询该特征集锁定树超参。
    seeds = (EXP1_SEEDS[0],) if ctx.smoke else EXP1_SEEDS  # 冒烟 1 种子，正式 3 种子。

    # 读取 Exp 1 锁定的中位最优步数与树数，供 Exp 3C 无 val_tune 泄露滚动复训严格沿用。
    exp1_nn_steps = [exp1["neural_train_logs"].get(f"{arch}__{fset}__s{sd}", {}).get("best_step") for sd in seeds]  # 收集最优步数。
    valid_steps = [int(s) for s in exp1_nn_steps if isinstance(s, (int, float)) and s > 0]  # 过滤有效记录。
    frozen_steps = int(np.median(valid_steps)) if valid_steps else (10 if ctx.smoke else 10_000)  # 锁定 Exp 3C 神经步数。
    exp1_lgb_iters = [int(exp1["lgbm_info"][f"lgbm__{fset}__s{sd}"]["best_iteration"]) for sd in seeds if f"lgbm__{fset}__s{sd}" in exp1["lgbm_info"]]  # 收集树最优迭代。
    frozen_trees = max(10, int(np.median(exp1_lgb_iters))) if exp1_lgb_iters else (25 if ctx.smoke else 600)  # 锁定 Exp 3C 树数。

    train_lib = ctx.open_library("train")  # 打开三年训练缓存。
    val_lib = ctx.open_library("validation")  # 打开 2026 H1 验证缓存。
    router = SplitLibraryRouter(train_lib, val_lib)  # 跨 2023–2026 Q1 路由器（架构级封锁 test）。
    parts = val_date_partitions(val_lib, smoke=ctx.smoke)  # 切分 2026 H1 / Q1 / Q2 / tune。
    train_reqs = list(train_lib.cached_stock_days())  # 2023–2025 股票日。
    val_q1_set = set(parts.val_q1)  # 2026 Q1 交易日集合。
    q1_reqs = [(c, d) for c, d in val_lib.cached_stock_days() if d in val_q1_set]  # 2026 Q1 股票日（供 Exp 3C 滚动窗口）。
    all_pre_h2_reqs = train_reqs + list(val_lib.cached_stock_days())  # 全部 2023–2026 Q2 股票日（仅 3D 统计用）。

    with ctx.open_metadata() as meta:  # 主线程独占元数据句柄。
        full_scales_path = ctx.output_root / "scales" / "train_3y_scales.npz"  # Exp 1 三年标准化表路径。
        full_scales = ScaleBundle.load_npz(full_scales_path)  # 复用全期标准化表。
        drift_3d = _run_exp3d_quarterly_drift(ctx, router, meta, all_pre_h2_reqs, full_scales, fset)  # Exp 3D：14 季度漂移诊断。
        exp3_val_cache: dict[str, tuple] = {}  # 跨 3A/3B 窗口共享 12 日早停缓冲，仅抽取一次。
        wctx = _WindowTrainCtx(ctx=ctx, out_dir=out_dir, router=router, val_lib=val_lib, meta=meta, arch=arch, fset=fset, lr=lr, lgb_best=lgb_best, seeds=seeds, val_buf_cache=exp3_val_cache)  # 窗口训练共享上下文。

        step_budget = 10 if ctx.smoke else 12_000  # Exp 3A / 3B 统一最大步数预算。
        eval_specs_ab: dict[str, PredictorSpec] = {}  # 汇集 3A 与 3B 全部待评测模型。
        vintage_models: dict[str, tuple[ScaleBundle, list[Path]]] = {}  # 保存 3A 三年份全种子模型用于跨年矩阵。
        reusable_win: dict[str, tuple[ScaleBundle, Path, list[Path], list[Path]]] = {  # 严格同口径零重复复用映射：W_3Y 与 Exp 1 冠军完全等价。
            "W_3Y": (  # 2023–2025 等权三年窗口直接复用 Exp 1 同架构/特征/全种子产物与尺度表。
                full_scales, full_scales_path,  # 冻结三年标准化表。
                [ctx.output_root / "exp1" / "ckpt" / f"{arch}__{fset}__s{sd}.pt" for sd in seeds],  # 多种子神经检查点。
                [ctx.output_root / "exp1" / "lgbm" / f"lgbm__{fset}__s{sd}" for sd in seeds],  # 多种子树模型目录。
            ),  # 完成 W_3Y 等价映射。
        }  # 初始化窗口复用字典。

        # Exp 3A：等量单年衰减（2023、2024、2025，全多种子神经与树 + 等权集成）。
        for yr in ("2023", "2024", "2025"):  # 逐单年训练。
            y_reqs = filter_stock_days_by_date(train_reqs, start=f"{yr}-01-01", end=f"{yr}-12-31")  # 当年全部股票日。
            sc, nn_paths, lgb_dirs = _train_window_models(wctx, f"V_{yr}", y_reqs, val_tune_days=parts.val_tune, max_steps=step_budget)  # 训练单年模型。
            vintage_models[yr] = (sc, nn_paths)  # 记录跨年矩阵全种子模型。
            if yr == "2025":  # W_1Y（2025-01-01..2025-12-31 等权）与 V_2025 严格同数据同超参，零重复复用。
                reusable_win["W_1Y"] = (sc, out_dir / "scales" / "V_2025.npz", nn_paths, lgb_dirs)  # 登记 W_1Y 复用条目。
            _register_window_eval_specs(eval_specs_ab, f"3A_V{yr}", wctx, sc, nn_paths, lgb_dirs)  # 注册单年神经/树及集成。

        cross_year = _eval_exp3a_cross_year(ctx, train_lib, meta, train_reqs, vintage_models, fset, seeds)  # Exp 3A 严格前向跨年泛化矩阵。

        # Exp 3B：窗口长度 U 型曲线（7 档：1M / 1Q / 6M / 1Y / 2Y / 3Y / 3Y-ExpDecay）。
        win_list = (_EXP3B_WINDOWS[1], _EXP3B_WINDOWS[3], _EXP3B_WINDOWS[5], _EXP3B_WINDOWS[6]) if ctx.smoke else _EXP3B_WINDOWS  # 冒烟测 4 关键档，正式全 7 档。
        window_artifacts: dict[str, dict] = {}  # 保存每档检查点路径供 full_confirm 选用最优窗口。
        for w_tag, w_start, w_end, use_decay in win_list:  # 逐档窗口训练或复用等价窗口。
            if w_tag in reusable_win:  # W_1Y 复用 V_2025，W_3Y 复用 Exp 1 冠军，严格同口径零浪费。
                sc, sc_path, nn_paths, lgb_dirs = reusable_win[w_tag]  # 直接解包复用产物。
            else:  # 训练新窗口。
                w_reqs = filter_stock_days_by_date(train_reqs, start=w_start, end=w_end)  # 筛选窗口股票日。
                dw = _exp_decay_weights(w_reqs, end_day=w_end) if use_decay else None  # 按需计算半衰期 180 天权重。
                sc, nn_paths, lgb_dirs = _train_window_models(wctx, w_tag, w_reqs, val_tune_days=parts.val_tune, max_steps=step_budget, day_weights=dw)  # 统一预算。
                sc_path = out_dir / "scales" / f"{w_tag}.npz"  # 本窗口尺度表路径。
            window_artifacts[w_tag] = {"start": w_start, "end": w_end, "decay": use_decay, "scales": str(sc_path), "nn_ckpts": [str(p) for p in nn_paths], "lgb_dir": str(lgb_dirs[0]), "lgb_dirs": [str(d) for d in lgb_dirs]}  # 记录产物。
            _register_window_eval_specs(eval_specs_ab, f"3B_{w_tag}", wctx, sc, nn_paths, lgb_dirs)  # 注册窗口神经/树及集成。
        exp3_val_cache.clear()  # 3A/3B 早停训练全部完成，立即释放早停内存缓冲。

        eval_ab_h1, eval_ab_q2 = evaluate_h1_q2(eval_specs_ab, val_lib, meta, parts, options=EvalOptions(workers=ctx.extract_workers))  # 单遍产出 3A/3B 的 H1 与 Q2。

        # Exp 3C：季度滚动复训（2026 Q1 → Q2，完全使用锁定步数与树数；含 Q1 刷新模型启用逐日在线严格因果 TS 切点！）。
        rolling_defs = (  # (标签, 股票日清单, 是否包含 2026 Q1)。
            ("Static_3Y", train_reqs, False),  # 截止 2025-12-31 静态三年（对 Q1 严格样本外）。
            ("Roll_3Y", filter_stock_days_by_date(train_reqs, start="2023-04-01", end="2025-12-31") + q1_reqs, True),  # 滚动三年含 2026 Q1。
            ("Roll_1Y", filter_stock_days_by_date(train_reqs, start="2025-04-01", end="2025-12-31") + q1_reqs, True),  # 滚动一年含 2026 Q1。
            ("Roll_1Q", q1_reqs, True),  # 仅最近一季 2026 Q1。
        )  # 完成滚动窗口定义。
        online_warmup = 1 if ctx.smoke else 5  # 含 Q1 模型前 5 个 Q2 日作样本外预热，之后逐日在线扩张切点。
        specs_3c: dict[str, PredictorSpec] = {}  # 收集 3C 模型用于纯 Q2 评测。
        for r_tag, r_reqs, uses_q1 in rolling_defs:  # 逐滚动窗口按锁定步数与树数训练（val_tune_days=()）。
            sc, nn_paths, lgb_dirs = _train_window_models(wctx, f"3C_{r_tag}", r_reqs, val_tune_days=(), max_steps=frozen_steps, frozen_lgb_rounds=frozen_trees)  # 零验证泄露。
            warm = online_warmup if uses_q1 else 0  # 仅含 Q1 模型启用在线切点，Static_3Y 沿用纯净 Q1 先验切点。
            _register_window_eval_specs(specs_3c, f"3C_{r_tag}", wctx, sc, nn_paths, lgb_dirs, online_ts_warmup_days=warm)  # 注册滚动神经/树及集成。
        eval_3c_q2 = evaluate_with_causal_ts(specs_3c, val_lib, meta, parts.val_q2, prior_days=parts.val_q1, options=EvalOptions(workers=ctx.extract_workers))  # 纯 Q2 评测（静态/在线混合单遍）。

    # 选出 Exp 3B 在零早停污染 val_q2 上多种子平均 Huber_uni 最优的历史窗口供全量确认与双轨刷新使用。
    best_win = "W_3Y"  # 默认全三年。
    best_win_huber = float("inf")  # 最小损失追踪。
    for w_tag, _, _, _ in win_list:  # 遍历全部候选窗口。
        hs = [eval_ab_q2[f"3B_{w_tag}__nn__s{sd}"]["summary"]["huber_uni"] for sd in seeds]  # 零污染 Q2 多种子统一 Huber。
        hm = float(np.mean([h for h in hs if h is not None]))  # 计算均值。
        if hm < best_win_huber:  # 刷新最优窗口。
            best_win_huber = hm  # 更新损失。
            best_win = w_tag  # 更新窗口名。

    ref_3b = "3B_W_3Y__nn__ens" if "3B_W_3Y__nn__ens" in eval_ab_q2 else f"3B_W_3Y__nn__s{seeds[0]}"  # 3A/3B 参照优先使用多种子集成。
    ref_3c = "3C_Static_3Y__nn__ens" if "3C_Static_3Y__nn__ens" in eval_3c_q2 else f"3C_Static_3Y__nn__s{seeds[0]}"  # 3C 参照优先使用静态集成。
    paired_3c = {  # 滚动复训相对静态基准的双方向区块自助法检验。
        n: paired_bootstrap_test(eval_3c_q2[n]["daily"], eval_3c_q2[ref_3c]["daily"], n_resamples=1_000 if ctx.smoke else 10_000)  # 配对检验。
        for n in eval_3c_q2 if n != ref_3c  # 排除自身。
    }  # 完成 3C 检验。

    report_md = "\n".join([  # 生成实验三可读 Markdown 报告。
        "# 实验三：分布漂移、最优历史窗口 U 型曲线与季度滚动复训报告", "",  # 标题。
        f"- 基础架构与特征：`{arch}` + `{fset}`；Exp 3C 锁定步数 `{frozen_steps}`、锁定树数 `{frozen_trees}`（零 `val_tune` 泄露；含 Q1 滚动臂采用前 `{online_warmup}` 日预热逐日在线严格因果 TS 切点）",  # 锁定参数。
        f"- Exp 3B 零污染 `val_q2` 最优历史窗口：`{best_win}`（平均 `Huber_uni={best_win_huber:.5f}`）", "",  # 最优窗口。
        format_dual_metric_table("Exp 3A/3B — 2026 Q2 纯净验证期（主选窗口径，含因果 TS P5-P1）", eval_ab_q2, ref_name=ref_3b),  # 3A/3B Q2 主表。
        format_dual_metric_table("Exp 3A/3B — 2026 H1 全期参考（年份衰减与窗口长度 U 型曲线）", eval_ab_h1, ref_name=ref_3b),  # 3A/3B H1 参考表。
        format_dual_metric_table("Exp 3C — 2026 Q2 季度滚动复训（锁定步数/树数，静态先验 vs 在线严格因果 TS 切点）", eval_3c_q2, ref_name=ref_3c),  # 3C 表。
    ])  # 完成报告文本。
    save_text_atomic(out_dir / "report.md", report_md)  # 落盘报告。

    best_win_ens_key = f"3B_{best_win}__nn__ens"  # 最优窗口对应多种子集成键。
    payload = {  # 汇总结构化实验三产物。
        "arch": arch, "feature_set": fset, "seeds": list(seeds), "frozen_steps_3c": frozen_steps, "frozen_trees_3c": frozen_trees,  # 继承与锁定参数。
        "best_window_3b": best_win, "best_window_selection_split": "val_q2", "best_window_huber": best_win_huber,  # 最优窗口摘要。
        "best_window_ens_huber": eval_ab_q2[best_win_ens_key]["summary"]["huber_uni"] if best_win_ens_key in eval_ab_q2 else None,  # 最优窗口集成损失。
        "window_artifacts": window_artifacts, "exp3d_quarterly_drift": drift_3d, "exp3a_cross_year": cross_year,  # 产物、漂移与跨年矩阵。
        "exp3ab_val_h1": eval_ab_h1, "exp3ab_val_q2": eval_ab_q2, "exp3c_val_q2": eval_3c_q2, "paired_3c_vs_static": paired_3c,  # 评测与显著性检验。
    }  # 完成输出字典。
    save_json_atomic(summary_path, payload)  # 原子保存。
    return payload  # 返回实验三结果。


def _select_top2_neural_from_exp1(exp1: dict) -> list[tuple[ArchName, FeatureSetName]]:  # 从 Exp 1 全正式特征组合中按零污染 val_q2 挑出前两名神经组合。
    """完整覆盖 raw6、derived10_v2 与 union16，按 val_q2 多种子平均 Huber_uni 升序返回前两名。"""
    ranked: list[tuple[float, ArchName, FeatureSetName]] = []  # 收集候选组合。
    for arch in _NONLINEAR_ARCHS:  # 遍历五类非线性神经架构。
        for fset in ("raw6", "derived10_v2", "union16"):  # 完整覆盖三套正式特征集。
            key = f"{arch}__{fset}"  # 组合键。
            if key in exp1["seed_groups"]:  # 取出零污染 Q2 多种子均值。
                h = exp1["seed_groups"][key]["val_q2"]["huber_uni"]["mean"]  # 平均 Q2 统一 Huber。
                if h is not None:  # 仅纳入有效项。
                    ranked.append((float(h), arch, fset))  # 加入排序列表。
    ranked.sort(key=lambda t: t[0])  # 按最小损失升序排列。
    return [(a, f) for _, a, f in ranked[:2]]  # 返回前两名神经组合。


def _shifted_h1_window_reqs(  # 将 Exp 3B 选定的最优窗口右端点顺延至 2026-06-30（完整整合 2026 H1，绝不含 test 日期）。
    win_tag: str,  # 最优窗口代号（W_1M / W_1Q / W_6M / W_1Y / W_2Y / W_3Y / W_3Y_ExpDecay）。
    all_pre_h2: list[tuple[str, str]],  # 2023-01-03 至 2026-06-30 全部 train + validation 股票日。
) -> tuple[list[tuple[str, str]], str, str, bool]:  # 返回 (顺延后股票日, 起始日, 截止日, 是否指数衰减)。
    """保持滑动窗口时长一致（1M/1Q/6M/1Y/2Y），扩张三年窗口顺延至 2026-06-30。"""
    spans: dict[str, tuple[str, str, bool]] = {  # 严格映射到截止 2026-06-30 的闭区间。
        "W_1M": ("2026-06-01", "2026-06-30", False),  # 最近 1 个月。
        "W_1Q": ("2026-04-01", "2026-06-30", False),  # 最近 1 个季度（2026 Q2）。
        "W_6M": ("2026-01-01", "2026-06-30", False),  # 最近半年（完整 2026 H1）。
        "W_1Y": ("2025-07-01", "2026-06-30", False),  # 最近 1 年（2025 H2 + 2026 H1）。
        "W_2Y": ("2024-07-01", "2026-06-30", False),  # 最近 2 年。
        "W_3Y": ("2023-01-01", "2026-06-30", False),  # 扩张 3.5 年全历史。
        "W_3Y_ExpDecay": ("2023-01-01", "2026-06-30", True),  # 扩张 3.5 年指数衰减（锚点顺延至 2026-06-30）。
    }  # 完成顺延表定义。
    start, end, use_decay = spans.get(win_tag, ("2023-01-01", "2026-06-30", False))  # 查出目标起止日。
    reqs = filter_stock_days_by_date(all_pre_h2, start=start, end=end)  # 筛选窗口股票日。
    if not reqs:  # 冒烟模式极短验证日下若 6 月为空，回退至最近全部验证日。
        reqs = filter_stock_days_by_date(all_pre_h2, start="2026-01-01", end="2026-06-30") or list(all_pre_h2)  # 安全兜底。
    return reqs, start, end, use_decay  # 返回顺延窗口清单与区间元数据。


def _train_track_b_h1_refresh(  # 训练并锁定轨道 B（整合 2026 H1，按固定步数与树数重训，禁用早停防泄露）。
    ctx: SuiteContext,  # 全局上下文。
    out_dir: Path,  # full_confirm 输出目录。
    router: SplitLibraryRouter,  # 仅覆盖 train + validation 的只读路由器（硬封锁 test）。
    val_lib: MinuteLibrary,  # 验证库（仅用于枚举 H1 股票日，绝不用于早停）。
    meta: Metadata,  # 主线程元数据。
    *,  # 窗口、冠军与锁定步数配置通过关键字传入。
    cfg_bundle: dict,  # 收束 win_tag、top1、best_lgb_fset、hparams、seeds、locked_nn_steps、locked_lgb_trees、all_pre_h2。
) -> tuple[list[dict], dict]:  # 返回 (轨道 B 封存条目列表, 轨道 B 训练元数据摘要)。
    """绝不触碰 2026 H2；神经与树均锁定前序阶段测得的固定训练步数与树棵数，直接吃满至 2026-06-30。"""
    win_tag: str = cfg_bundle["win_tag"]  # 最优历史窗口代号。
    arch1: ArchName = cfg_bundle["top1_arch"]  # 冠军神经架构。
    fset1: FeatureSetName = cfg_bundle["top1_fset"]  # 冠军神经特征集。
    lgb_fset: FeatureSetName = cfg_bundle["best_lgb_fset"]  # 最佳树特征集。
    hparams: dict = cfg_bundle["hparams"]  # 分特征校准超参。
    seeds: tuple[int, ...] = cfg_bundle["seeds"]  # 随机种子序列。
    h1_reqs, h1_start, h1_end, h1_decay = _shifted_h1_window_reqs(win_tag, cfg_bundle["all_pre_h2"])  # 构造顺延至 2026-06-30 的训练窗口。
    dw = _exp_decay_weights(h1_reqs, end_day=h1_end) if h1_decay else None  # 若最优窗口带衰减则将半衰期锚点顺延至 2026-06-30。

    sc_path = out_dir / "scales" / f"refresh_h1_{win_tag}.npz"  # 轨道 B 独立尺度包路径。
    s_opts = ScaleFitOptions(max_stock_days=128 if ctx.smoke else 12_288, seed=20261127, include_derived_v2=True, day_weights=dw, workers=ctx.extract_workers)  # 仅在 <= 2026-06-30 拟合。
    h1_scales = cached_or_fit_scales(sc_path, router, meta, h1_reqs, options=s_opts)  # 拟合或复用轨道 B 尺度包。

    # 锁定轨道 B 神经步数：按窗口股票日比例微调轨道 A 中位最优步数（滑动窗口比例≈1，扩张窗口同比补齐）。
    ratio = len(h1_reqs) / max(1, int(cfg_bundle["track_a_stock_days"]))  # 数据量比例。
    locked_steps = max(4 if ctx.smoke else 2_000, int(round(int(cfg_bundle["track_a_median_steps"]) * ratio)))  # 零泄露锁定固定步数。
    lr1 = lookup_neural_lr(hparams, arch1, fset1)  # 查询冠军组合锁定学习率。
    ref_specs = [  # 冠军神经 × 全部随机种子。
        NeuralRunSpec(name=f"refresh_h1__{arch1}__{fset1}__s{sd}", arch=arch1, feature_set=fset1, lr=lr1, seed=sd, save_path=out_dir / "ckpt_refresh_h1" / f"refresh_h1__{arch1}__{fset1}__s{sd}.pt")  # 刷新规格。
        for sd in seeds  # 多种子循环。
    ]  # 完成轨道 B 神经规格列表。
    ref_cfg = TrainConfig(  # 禁用早停（val_tune_days=()），严格运行锁定步数。
        max_steps=locked_steps, warmup_steps=min(2 if ctx.smoke else 1_000, max(1, locked_steps // 4)),  # 固定步数与预热。
        batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 批与组大小。
        eval_every=locked_steps, extract_workers=ctx.extract_workers, prefetch_batches=2 if ctx.smoke else 4,  # 禁早停。
        device=ctx.device, day_weights=dw,  # 设备与可选衰减权重。
    )  # 完成神经刷新配置。
    ref_nn_logs = _run_missing_broadcast(ref_specs, h1_scales, TrainEnvironment(router, val_lib, meta, h1_reqs, metadata_path=ctx.metadata_path), (), ref_cfg)  # 零泄露固定步数重训。

    # 轨道 B 最佳 LightGBM（全多种子）：按 Exp 1 中位最优树数锁定训练（禁用早停）。
    lgb_hp = lookup_lgbm_hparams(hparams, lgb_fset)  # 查询树超参。
    locked_trees = max(10, int(cfg_bundle["locked_lgb_trees"]))  # 锁定固定树棵数。
    online_warmup = 1 if ctx.smoke else 5  # 轨道 B 在封存 2026 H2 上采用前 5 日预热逐日在线严格因果 TS 切点。
    entries: list[dict] = []  # 组装轨道 B SHA-256 锁定条目清单（含全多种子神经与全多种子树）。
    for sd in seeds:  # 逐种子按锁定树数训练轨道 B LightGBM，与神经多种子完全对称。
        ref_lgb_dir = out_dir / "lgbm_refresh_h1" / f"refresh_h1__lgbm_{lgb_fset}__s{sd}"  # 单种子轨道 B 树目录。
        lcfg = LGBMTrainConfig(  # 固定树数无早停配置。
            feature_set=lgb_fset, learning_rate=float(lgb_hp["learning_rate"]), num_leaves=int(lgb_hp["num_leaves"]),  # 特征与树形。
            min_child_samples=int(lgb_hp["min_child_samples"]), num_boost_round=locked_trees, early_stopping_rounds=0,  # 锁死树数禁用早停。
            num_threads=ctx.lgbm_threads, seed=sd,  # 线程与独立随机种子。
        )  # 完成配置。
        lgb_task = LGBMRunTask(  # 构造轨道 B 树训练任务。
            save_dir=ref_lgb_dir, config=lcfg, train_stock_days=h1_reqs, scales=h1_scales,  # 使用 <= 2026-06-30 数据与尺度。
            max_train_rows=4_000 if ctx.smoke else 5_000_000, day_weights=dw, val_tune_days=(),  # 禁早停。
        )  # 完成任务。
        cached_or_fit_lgbm(lgb_task, router, val_lib, meta, workers=ctx.extract_workers)  # 执行或复用。
        entries.append({  # 锁定单种子轨道 B LightGBM 指纹。
            "name": f"refresh_h1__lgbm_{lgb_fset}__s{sd}", "track": "B_refreshed_h1", "kind": "lgbm",  # 标识轨道 B。
            "bundle_dir": str(ref_lgb_dir), "model_sha256": sha256_file(ref_lgb_dir / "booster.txt"),  # 树模型指纹。
            "ts_cutoff_mode": "online_causal", "online_ts_warmup_days": online_warmup,  # 严格在线样本外切点。
        })  # 树条目结束。
    for s in ref_specs:  # 逐种子锁定轨道 B 神经冠军。
        entries.append({  # 登记神经检查点与轨道 B 尺度表 SHA-256 锁。
            "name": s.name, "track": "B_refreshed_h1", "kind": "neural", "feature_set": s.feature_set,  # 身份与特征。
            "checkpoint": str(s.save_path), "checkpoint_sha256": sha256_file(s.save_path),  # 权重指纹。
            "scales": str(sc_path), "scales_sha256": sha256_file(sc_path),  # 尺度表指纹。
            "ts_cutoff_mode": "online_causal", "online_ts_warmup_days": online_warmup,  # 严格在线样本外切点。
        })  # 追加完毕。
    meta_out = {  # 汇总轨道 B 审计元数据。
        "window_tag": win_tag, "start": h1_start, "end": h1_end, "decay": h1_decay, "stock_days": len(h1_reqs),  # 顺延窗口口径。
        "locked_neural_steps": locked_steps, "locked_lgbm_trees": locked_trees, "online_ts_warmup_days": online_warmup,  # 锁定预算与切点模式。
        "seeds": list(seeds), "neural_train_logs": ref_nn_logs,  # 种子与训练日志。
    }  # 完成摘要。
    return entries, meta_out  # 返回轨道 B 条目与元数据。


def _build_track_a_frozen_entries(  # 组装轨道 A（<=2025-12-31 冻结锚点）全多种子 SHA-256 锁定条目。
    ctx: SuiteContext,  # 全局上下文。
    exp1: dict,  # 实验一摘要（用于取最佳线性特征集）。
    best_lgb_fset: FeatureSetName,  # 轨道 A 最佳树特征集。
    full_specs: list[NeuralRunSpec],  # 轨道 A 满轮确认的 Top-2 神经规格列表。
    win_scales_path: Path,  # 轨道 A 最优窗口标准化表路径。
    seeds: tuple[int, ...],  # 随机种子序列。
) -> list[dict]:  # 返回轨道 A 全部受锁模型条目列表。
    """轨道 A 所有对照组（原生 TCN、线性、LightGBM）与 Top-2 冠军全部锁齐同多种子，确保盲测等权集成严格同口径。"""
    full_3y_scales = ctx.output_root / "scales" / "train_3y_scales.npz"  # Exp 1 三年尺度包路径。
    full_3y_sha = sha256_file(full_3y_scales)  # 一次性计算三年尺度指纹。
    win_sha = sha256_file(win_scales_path)  # 一次性计算最优窗口尺度指纹。
    entries: list[dict] = []  # 轨道 A 清单。
    for sd in seeds:  # 锁定全部种子的原生 TCN-16 raw6 与最佳 LightGBM。
        ref_tcn_ckpt = ctx.output_root / "exp1" / "ckpt" / f"tcn16__raw6__s{sd}.pt"  # 原生 TCN 检查点。
        entries.append({  # 登记原生 TCN 锚点。
            "name": f"ref__tcn16_raw6__s{sd}", "track": "A_frozen_2025", "kind": "neural", "feature_set": "raw6",  # 身份。
            "checkpoint": str(ref_tcn_ckpt), "checkpoint_sha256": sha256_file(ref_tcn_ckpt),  # 权重锁。
            "scales": str(full_3y_scales), "scales_sha256": full_3y_sha, "ts_cutoff_mode": "prior_h1",  # 尺度锁与先验切点。
        })  # 登记完毕。
        lgb_dir = ctx.output_root / "exp1" / "lgbm" / f"lgbm__{best_lgb_fset}__s{sd}"  # 轨道 A 最佳树目录。
        entries.append({  # 登记轨道 A 最佳树模型。
            "name": f"exp1__lgbm_{best_lgb_fset}__s{sd}", "track": "A_frozen_2025", "kind": "lgbm",  # 身份。
            "bundle_dir": str(lgb_dir), "model_sha256": sha256_file(lgb_dir / "booster.txt"), "ts_cutoff_mode": "prior_h1",  # 树锁与先验切点。
        })  # 登记完毕。
    lin_info = exp1.get("winner_linear")  # 最佳全特征线性基线信息。
    if isinstance(lin_info, dict):  # 锁定全部种子的最佳全特征线性基线进入盲测。
        lin_fset = lin_info["feature_set"]  # 最佳线性特征集。
        for sd in seeds:  # 逐种子检查并锁定线性检查点。
            lin_ckpt = ctx.output_root / "exp1" / "ckpt" / f"linear__{lin_fset}__s{sd}.pt"  # 线性检查点路径。
            if lin_ckpt.is_file():  # 文件存在即纳入协议锁。
                entries.append({  # 登记线性锚点。
                    "name": f"ref__linear_{lin_fset}__s{sd}", "track": "A_frozen_2025", "kind": "neural", "feature_set": lin_fset,  # 身份。
                    "checkpoint": str(lin_ckpt), "checkpoint_sha256": sha256_file(lin_ckpt),  # 权重锁。
                    "scales": str(full_3y_scales), "scales_sha256": full_3y_sha, "ts_cutoff_mode": "prior_h1",  # 尺度锁。
                })  # 登记完毕。
    for s in full_specs:  # 将全部轨道 A 满轮确认的 Top-2 神经模型逐一写入 SHA-256 锁。
        entries.append({  # 登记轨道 A 满轮神经检查点。
            "name": s.name, "track": "A_frozen_2025", "kind": "neural", "feature_set": s.feature_set,  # 身份与特征。
            "checkpoint": str(s.save_path), "checkpoint_sha256": sha256_file(s.save_path),  # 权重 SHA-256 锁。
            "scales": str(win_scales_path), "scales_sha256": win_sha, "ts_cutoff_mode": "prior_h1",  # 标准化表锁与先验切点。
        })  # 追加完毕。
    return entries  # 返回轨道 A 完整冻结列表。


def run_full_confirm(ctx: SuiteContext) -> dict:  # 执行 100% 全量一轮确认（轨道 A）与整合 2026 H1 刷新重训（轨道 B），冻结双轨 SHA-256 协议。
    """轨道 A（<=2025-12-31 冻结锚点）与轨道 B（<=2026-06-30 固定步数刷新）全部在开箱 2026 H2 前锁定全多种子 SHA-256。"""
    out_dir = ctx.output_root / "full_confirm"  # 全量确认目录。
    summary_path = out_dir / "summary.json"  # 汇总文件。
    protocol_path = ctx.output_root / "frozen_test_protocol.json"  # 冻结封存协议路径。
    if summary_path.is_file() and protocol_path.is_file():  # 已完整冻结则直接复用。
        return load_json(summary_path)  # 返回已冻结摘要。

    hparams = run_stage0(ctx)  # 取得分特征锁定超参。
    exp1 = run_exp1(ctx)  # 取得实验一全表与前两名神经组合。
    exp3 = run_exp3(ctx)  # 取得实验三零污染 val_q2 最优窗口结论。
    top2 = _select_top2_neural_from_exp1(exp1)  # 从含 union16 全池按零污染 val_q2 选出 Top-2 神经组合。
    seeds = (EXP1_SEEDS[0],) if ctx.smoke else EXP1_SEEDS  # 冒烟 1 种子，正式 3 种子。

    win_tag = exp3["best_window_3b"]  # 继承实验三零污染 val_q2 最优窗口标签。
    w_info = exp3["window_artifacts"][win_tag]  # 取出该窗口起止日与衰减配置。
    train_lib = ctx.open_library("train")  # 打开训练缓存。
    val_lib = ctx.open_library("validation")  # 打开验证缓存。
    router = SplitLibraryRouter(train_lib, val_lib)  # 仅覆盖 train + validation 的安全路由器（硬封锁 test）。
    parts = val_date_partitions(val_lib, smoke=ctx.smoke)  # 验证日期切分。
    all_train = list(train_lib.cached_stock_days())  # 全部三年股票日。
    all_pre_h2 = all_train + list(val_lib.cached_stock_days())  # 2023-01-03 至 2026-06-30 全部股票日（严禁含 test）。
    win_reqs = filter_stock_days_by_date(all_train, start=w_info["start"], end=w_info["end"])  # 轨道 A 目标窗口股票日。
    dw = _exp_decay_weights(win_reqs, end_day=w_info["end"]) if w_info["decay"] else None  # 可选衰减权重。
    full_epoch_steps = 12 if ctx.smoke else max(12_000, int(round(len(win_reqs) * 150 / 2_048)))  # 轨道 A 精确满轮步数。

    best_lgb_fset = min(("raw6", "derived10_v2", "union16"), key=lambda f: exp1["seed_groups"][f"lgbm__{f}"]["val_q2"]["huber_uni"]["mean"])  # 按零污染 val_q2 选最佳树特征集。
    lgb_iters = [int(exp1["lgbm_info"][f"lgbm__{best_lgb_fset}__s{sd}"]["best_iteration"]) for sd in seeds if f"lgbm__{best_lgb_fset}__s{sd}" in exp1["lgbm_info"]]  # 提取最佳树中位迭代数。
    locked_lgb_trees = int(np.median(lgb_iters)) if lgb_iters else (25 if ctx.smoke else 600)  # 轨道 B 锁定树棵数。

    with ctx.open_metadata() as meta:  # 主线程独占元数据句柄。
        win_scales = ScaleBundle.load_npz(Path(w_info["scales"]))  # 复用轨道 A 窗口冻结标准化表。
        env = TrainEnvironment(train_lib, val_lib, meta, win_reqs, metadata_path=ctx.metadata_path)  # 构造轨道 A 训练环境。
        specs = [  # 为 Top-2 神经组合 × 多种子构造轨道 A 满轮训练规格。
            NeuralRunSpec(name=f"full__{arch}__{fset}__s{sd}", arch=arch, feature_set=fset, lr=lookup_neural_lr(hparams, arch, fset), seed=sd, save_path=out_dir / "ckpt" / f"full__{arch}__{fset}__s{sd}.pt")  # 满轮规格。
            for arch, fset in top2 for sd in seeds  # 前两名 × 多种子。
        ]  # 完成满轮规格列表。
        full_cfg = TrainConfig(  # 轨道 A 满一轮训练配置。
            max_steps=full_epoch_steps, warmup_steps=2 if ctx.smoke else 1_000,  # 满轮步数与预热。
            batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 批与组大小。
            eval_every=6 if ctx.smoke else max(4_000, full_epoch_steps // 6), extract_workers=ctx.extract_workers,  # 约评估 6 次早停。
            prefetch_batches=2 if ctx.smoke else 4, device=ctx.device, day_weights=dw,  # 预取与可选衰减。
        )  # 完成配置。
        nn_logs = _run_missing_broadcast(specs, win_scales, env, parts.val_tune, full_cfg)  # 执行或复用轨道 A 广播训练。

        eval_specs = {s.name: load_neural_spec(s.save_path, feature_set=s.feature_set, tables=win_scales.tables, device=ctx.device) for s in specs}  # 重载轨道 A 满轮检查点。
        if len(seeds) >= 2:  # 多种子模式为 Top-2 满轮确认模型零开销注册等权集成。
            for arch, fset in top2:  # 遍历 Top-2。
                eval_specs[f"full__{arch}__{fset}__ens"] = make_ensemble_spec([f"full__{arch}__{fset}__s{sd}" for sd in seeds])  # 零额外推理集成。
        eval_h1, eval_q2 = evaluate_h1_q2(eval_specs, val_lib, meta, parts, options=EvalOptions(workers=ctx.extract_workers, compute_friction=True))  # 单遍产出轨道 A 的 H1 与 Q2。

        top1_arch, top1_fset = top2[0]  # 冠军神经组合。
        top1_steps = [nn_logs.get(f"full__{top1_arch}__{top1_fset}__s{sd}", {}).get("best_step") for sd in seeds]  # 收集轨道 A 冠军各随机种子最优步数。
        valid_top1_steps = [int(st) for st in top1_steps if isinstance(st, (int, float)) and st > 0]  # 过滤有效记录。
        median_top1_steps = int(np.median(valid_top1_steps)) if valid_top1_steps else full_epoch_steps  # 锁定轨道 B 基准步数。
        track_b_entries, track_b_meta = _train_track_b_h1_refresh(  # 训练并锁定整合 2026 H1 的轨道 B 刷新模型。
            ctx, out_dir, router, val_lib, meta,
            cfg_bundle={
                "win_tag": win_tag, "top1_arch": top1_arch, "top1_fset": top1_fset, "best_lgb_fset": best_lgb_fset,  # 冠军信息。
                "hparams": hparams, "seeds": seeds, "all_pre_h2": all_pre_h2,  # 超参与数据。
                "track_a_stock_days": len(win_reqs), "track_a_median_steps": median_top1_steps, "locked_lgb_trees": locked_lgb_trees,  # 锁定步数与树数。
            },
        )  # 轨道 B 刷新训练与指纹锁定完成。

    frozen_entries = _build_track_a_frozen_entries(ctx, exp1, best_lgb_fset, specs, Path(w_info["scales"]), seeds)  # 组装轨道 A 全多种子锁。
    frozen_entries.extend(track_b_entries)  # 并入轨道 B（整合 2026 H1 全多种子刷新冠军）SHA-256 锁。

    baselines_path = ctx.output_root / "exp1" / "baselines_slopes.npz"  # 锁定九项基线斜率表。
    protocol = {  # 组装完整双轨封存测试冻结协议。
        "eval_scale": CANONICAL_EVAL_SCALE, "optimal_window": win_tag, "full_epoch_steps": full_epoch_steps,  # 标尺与轨道 A 窗口。
        "track_b_h1_refresh": track_b_meta,  # 轨道 B 刷新窗口与锁定步数/树数元数据。
        "baselines_slopes": str(baselines_path), "baselines_sha256": sha256_file(baselines_path),  # 基线斜率锁。
        "models": frozen_entries,  # 全部受锁双轨模型条目。
    }  # 完成协议字典。
    save_json_atomic(protocol_path, protocol)  # 原子落盘冻结协议。

    report_md = "\n".join([  # 生成全量确认与双轨冻结报告。
        "# 全量一轮确认（Full-Data Confirmation）与双轨封存协议摘要", "",  # 标题。
        f"- **轨道 A（<= 2025-12-31 冻结锚点）**：窗口 `{win_tag}`（{len(win_reqs)} 股票日，满轮步数 `{full_epoch_steps}`）；Top-2 神经组合：`{top2}`",  # 轨道 A 摘要。
        f"- **轨道 B（整合 2026 H1 刷新冠军，<= 2026-06-30）**：顺延窗口 `{track_b_meta['start']}..{track_b_meta['end']}`（{track_b_meta['stock_days']} 股票日），锁定步数 `{track_b_meta['locked_neural_steps']}` / 树数 `{track_b_meta['locked_lgbm_trees']}`（零早停泄露，盲测启用逐日在线严格因果 TS 切点）",  # 轨道 B 摘要。
        f"- 冻结封存协议路径：`{protocol_path}`（共锁定 {len(frozen_entries)} 个双轨全多种子模型检查点与 SHA-256）", "",  # 锁定信息。
        format_dual_metric_table("轨道 A 全量确认 — 2026 Q2 纯净验证期（含因果 TS P5-P1 与多种子集成）", eval_q2),  # Q2 表。
        format_dual_metric_table("轨道 A 全量确认 — 2026 H1 全期参考", eval_h1),  # H1 表。
    ])  # 完成文本。
    save_text_atomic(out_dir / "report.md", report_md)  # 落盘报告。

    payload = {  # 汇总结构化确认结果。
        "optimal_window": win_tag, "full_epoch_steps": full_epoch_steps, "top2": top2, "best_lgb_fset": best_lgb_fset,  # 选型摘要。
        "seeds": list(seeds), "neural_train_logs": nn_logs, "track_b_h1_refresh": track_b_meta,  # 双轨训练信息。
        "val_h1": eval_h1, "val_q2": eval_q2, "protocol_path": str(protocol_path),  # 评测与协议路径。
    }  # 完成输出字典。
    save_json_atomic(summary_path, payload)  # 原子保存。
    return payload  # 返回确认结果。


def _verify_frozen_protocol(protocol: dict) -> None:  # 开启封存测试集前严格校验每一项 SHA-256 锁。
    """任一文件缺失或摘要变化立即抛出 ValueError，阻断任何事后调参或篡改。"""
    if sha256_file(Path(protocol["baselines_slopes"])) != protocol["baselines_sha256"]:  # 核对基线斜率文件。
        raise ValueError("冻结协议校验失败：baselines_slopes SHA-256 不匹配")  # 立刻阻断。
    for entry in protocol["models"]:  # 逐模型核对检查点与标准化表摘要。
        if entry["kind"] == "neural":  # 校验神经检查点与尺度包。
            if sha256_file(Path(entry["checkpoint"])) != entry["checkpoint_sha256"]:  # 权重锁检查。
                raise ValueError(f"冻结协议校验失败：{entry['name']} 检查点 SHA-256 不匹配")  # 阻断。
            if sha256_file(Path(entry["scales"])) != entry["scales_sha256"]:  # 标准化表锁检查。
                raise ValueError(f"冻结协议校验失败：{entry['name']} 尺度表 SHA-256 不匹配")  # 阻断。
        elif entry["kind"] == "lgbm":  # 校验树模型文本锁。
            if sha256_file(Path(entry["bundle_dir"]) / "booster.txt") != entry["model_sha256"]:  # 树模型锁检查。
                raise ValueError(f"冻结协议校验失败：{entry['name']} LightGBM SHA-256 不匹配")  # 阻断。


def _register_protocol_ensembles(  # 从冻结协议的模型条目中自动识别多种子组并注册零开销等权集成规格。
    specs: dict[str, PredictorSpec],  # 已注册单种子模型的评测规格字典（就地追加集成项）。
    protocol_models: list[dict],  # frozen_test_protocol.json 中的 models 列表。
) -> list[dict]:  # 返回新建集成组的元数据列表（含 name、track、kind、members）。
    """严格保留每组原有的 ts_cutoff_mode 与 online_ts_warmup_days，轨道 A 用先验切点、轨道 B 用逐日在线因果切点。"""
    groups: dict[tuple[str, str, str, int], list[str]] = {}  # 按 (前缀, 轨道, 类别, 在线预热天数) 分组。
    for entry in protocol_models:  # 扫描全部受锁模型条目。
        name = str(entry["name"])  # 读取模型名。
        if "__s" not in name:  # 忽略无多种子后缀的独立模型。
            continue  # 下一条目。
        prefix, suffix = name.rsplit("__s", 1)  # 拆分前缀与随机种子数字后缀。
        if not suffix.isdigit():  # 仅聚合标准 __s<数字> 多种子成员。
            continue  # 跳过非种子后缀。
        warm = int(entry.get("online_ts_warmup_days", 0)) if entry.get("ts_cutoff_mode") == "online_causal" else 0  # 解析因果切点模式。
        key = (prefix, str(entry.get("track", "A_frozen_2025")), str(entry["kind"]), warm)  # 唯一组键。
        groups.setdefault(key, []).append(name)  # 归入对应多种子组。
    created: list[dict] = []  # 记录注册成功的集成组元信息。
    for (prefix, track, kind, warm), members in groups.items():  # 仅对含至少 2 个成员的组注册集成。
        if len(members) < 2:  # 单种子组不生成冗余集成。
            continue  # 下一组。
        ordered = sorted(members)  # 确定性成员排序。
        ens_name = f"{prefix}__ens"  # 规范集成键名。
        specs[ens_name] = make_ensemble_spec(ordered, online_ts_warmup_days=warm)  # 注册零额外前向等权集成。
        created.append({"name": ens_name, "track": track, "kind": kind, "members": ordered, "online_ts_warmup_days": warm})  # 保存元信息。
    return created  # 返回所有自动生成的集成组列表。


def run_sealed_test(ctx: SuiteContext, protocol_path: Path) -> dict:  # 一次性开启封存 2026 H2 测试集并输出终极研究总报告。
    """严防重复偷看：若 sealed_test/summary.json 已存在立即报错拒绝重跑；先验因果 TS 切点严格在 2026 H1 拟合。"""
    out_dir = ctx.output_root / "sealed_test"  # 封存测试目录。
    summary_path = out_dir / "summary.json"  # 封存测试终态摘要。
    if summary_path.is_file():  # 一旦开启过封存测试绝不允许二次调优覆盖。
        raise FileExistsError(f"封存测试结果已存在，禁止重复开启封存集：{summary_path}")  # 严格执行一次性铁律。
    protocol = load_json(protocol_path)  # 读取冻结协议。
    _verify_frozen_protocol(protocol)  # 逐项核对 SHA-256 锁。

    val_lib = ctx.open_library("validation")  # 仅作为严格先验期（2026 H1）拟合因果 TS P20/P80 切点。
    test_lib = ctx.open_library("test")  # 唯一允许打开封存 2026 H2 缓存的入口！
    parts = val_date_partitions(val_lib, smoke=ctx.smoke)  # 取得 2026 H1 先验日期。
    test_days_all = sorted({d for _, d in test_lib.cached_stock_days() if split_for(d) == "test"})  # 枚举全部 82 个封存测试日。
    test_days = tuple(test_days_all[:3]) if ctx.smoke else tuple(test_days_all)  # 正式跑全 82 日。

    # 加载受锁九项基线与全部双轨冻结模型，并零额外前向自动注册多种子等权集成。
    specs: dict[str, PredictorSpec] = {}  # 组装一次性封存测试待测清单。
    with np.load(Path(protocol["baselines_slopes"]), allow_pickle=False) as bdata:  # 加载已锁定基线斜率。
        for kind in ALL_BASELINES:  # 注册全部九项基线。
            b_obj = CalibratedBaseline(kind=kind, slopes=bdata[f"{kind}_slopes"].astype(np.float32), global_slope=float(bdata[f"{kind}_global"]))  # 重建。
            specs[f"base__{kind}"] = PredictorSpec(predict_fn=b_obj.predict_return, rank_fn=lambda r, m, o=b_obj: o.predict_rank_score(r))  # 注册双回调。
    for entry in protocol["models"]:  # 加载所有通过 SHA-256 核验的双轨冻结模型（轨道 A 用先验 H1 切点，轨道 B 用逐日在线严格因果切点）。
        warm = int(entry.get("online_ts_warmup_days", 0)) if entry.get("ts_cutoff_mode") == "online_causal" else 0  # 解析该模型因果切点模式。
        if entry["kind"] == "neural":  # 加载神经检查点。
            sc = ScaleBundle.load_npz(Path(entry["scales"]))  # 载入配套标准化表。
            specs[entry["name"]] = load_neural_spec(Path(entry["checkpoint"]), feature_set=entry["feature_set"], tables=sc.tables, device=ctx.device, online_ts_warmup_days=warm)  # 注册神经。
        elif entry["kind"] == "lgbm":  # 加载树模型包（自带内部 SHA-256 校验）。
            lgb_m, lgb_t, _ = load_lgbm_bundle(Path(entry["bundle_dir"]))  # 重载树模型与表。
            specs[entry["name"]] = make_lgbm_predictor(lgb_m, lgb_t, num_threads=ctx.lgbm_threads, online_ts_warmup_days=warm)  # 注册树模型。
    ens_groups = _register_protocol_ensembles(specs, protocol["models"])  # 自动注册全部双轨多种子等权集成（零额外推理）。

    with ctx.open_metadata() as meta:  # 主线程独占元数据句柄。
        sealed_eval = evaluate_with_causal_ts(  # 单遍一次性评测全部双轨模型（轨道 A 静态 H1 切点 + 轨道 B 在线严格因果切点 + 延迟/滑点摩擦）。
            specs, test_lib, meta, test_days, prior_library=val_lib, prior_days=parts.val_h1,  # 先验期仅作用于轨道 A 静态模型。
            options=EvalOptions(workers=ctx.extract_workers, compute_friction=True),  # 开启完整延迟与滑点压力测试。
        )  # 封存评测完成。

    ref_rev_key = "base__rev_vwc10" if "base__rev_vwc10" in sealed_eval else "base__rev_3m"  # 最强单因子基线参照。
    ref_tcn_key = "ref__tcn16_raw6__ens" if "ref__tcn16_raw6__ens" in sealed_eval else next((k for k in sealed_eval if k.startswith("ref__tcn16_raw6")), ref_rev_key)  # 原始 TCN 参照（优先 3 种子集成）。
    ref_rev = sealed_eval[ref_rev_key]["daily"]  # 基线参照。
    ref_tcn = sealed_eval[ref_tcn_key]["daily"]  # 原始 TCN 参照。
    n_boot = 1_000 if ctx.smoke else 10_000  # 自助法重抽样次数。
    paired_vs_rev = {n: paired_bootstrap_test(sealed_eval[n]["daily"], ref_rev, n_resamples=n_boot) for n in specs if n != ref_rev_key}  # 相对最强单因子检验。
    paired_vs_tcn = {n: paired_bootstrap_test(sealed_eval[n]["daily"], ref_tcn, n_resamples=n_boot) for n in specs if n != ref_tcn_key}  # 相对原 TCN 检验。
    # 直接配对检验轨道 B（整合 2026 H1 刷新冠军，含单种子与多种子集成）相对轨道 A（停在 2025-12-31 冻结同架构）的净增益。
    paired_refresh_vs_frozen: dict[str, dict] = {}  # 保存同架构刷新 vs 冻结配对检验结果。
    for entry in [*protocol["models"], *ens_groups]:  # 同时覆盖单种子与多种子等权集成对。
        if entry.get("track") != "B_refreshed_h1":  # 仅针对轨道 B。
            continue  # 跳过轨道 A。
        b_name = entry["name"]  # 轨道 B 模型或集成名。
        a_name = b_name.replace("refresh_h1__lgbm_", "exp1__lgbm_") if entry["kind"] == "lgbm" else b_name.replace("refresh_h1__", "full__")  # 对应轨道 A 锚点名。
        if a_name in sealed_eval:  # 双方均在盲测结果中时执行 5 日区块自助法检验。
            paired_refresh_vs_frozen[f"{b_name}__vs__{a_name}"] = paired_bootstrap_test(sealed_eval[b_name]["daily"], sealed_eval[a_name]["daily"], n_resamples=n_boot)  # 配对检验。

    report_md = "\n".join([  # 输出封存测试终态双轨报告。
        "# 封存测试集（2026 H2，82 交易日）一次性双轨盲测最终报告", "",  # 标题。
        f"- 冻结协议：`{protocol_path}`（双轨全部 SHA-256 锁核验通过，共自动汇总 `{len(ens_groups)}` 组多种子等权集成）",  # 校验声明。
        f"- 封存测试区间：`{test_days[0]} .. {test_days[-1]}`（共 `{len(test_days)}` 交易日）",  # 区间声明。
        "- 因果 `TS P5-P1` 口径：轨道 A（`<= 2025-12-31` 冻结模型）严格用 `2026 H1` 先验拟合切点；轨道 B（整合 `2026 H1` 刷新模型）采用前 5 个测试日样本外预热 + 逐日在线严格因果切点（零样本内偏差、零前视泄露）", "",  # 双轨切点说明。
        format_dual_metric_table("封存 2026 H2 双轨全模型双方向盲测结果", sealed_eval, ref_name=ref_rev_key),  # 双方向总表。
    ])  # 完成报告文本。
    save_text_atomic(out_dir / "report.md", report_md)  # 落盘封存测试报告。

    payload = {  # 汇总终态结构化结果。
        "protocol_path": str(protocol_path), "test_days": list(test_days), "ensemble_models": [g["name"] for g in ens_groups],  # 范围、协议与集成列表。
        "sealed_eval": sealed_eval, "paired_vs_best_single_factor": paired_vs_rev,  # 完整指标与相对单因子冠军检验。
        "paired_vs_tcn16_raw6": paired_vs_tcn, "paired_track_b_vs_track_a": paired_refresh_vs_frozen,  # 相对原 TCN 与双轨刷新净增益检验。
    }  # 完成输出负载。
    save_json_atomic(summary_path, payload)  # 原子落盘，从此不可覆盖。
    return payload  # 返回封存测试结果。
