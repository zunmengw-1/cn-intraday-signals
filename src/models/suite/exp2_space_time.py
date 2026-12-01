"""实验二：空间-时间权衡（以空间换时间）与个股特质性实证检验模块（神经 + LightGBM 双范式）。

核心检验：当单只股票历史有限且存在时序分布漂移时，用同一近期截面（2025 Q4）的他股或同价位同伴股
拟合模型，能否优于目标股自身三年历史？同时严格保证：
- 零 2026 幸存者偏差：全部 200 目标股与四档股价分层均仅依据 2023–2025 历史确定；
- 纯本股 Arm 2（神经与 LightGBM）均仅用目标股自身 3 年数据独立拟合专属标准化表与标签尺度；
- 神经与 LightGBM 双范式均完整覆盖 7 组实验臂及 19 只自然冷启动新股零样本评测。
"""

from __future__ import annotations  # 启用现代类型注解。

from collections import defaultdict  # 按股票收集历史交易日与窗口样本。
from collections.abc import Callable  # 声明按股路由推理回调类型。
from dataclasses import dataclass  # 封装路由评测、漂移测量与单股拟合共享参数。
from pathlib import Path  # 管理检查点、树模型与尺度缓存路径。

import numpy as np  # 执行分层抽样、价格中位数、PSI/Wasserstein 漂移统计。

from src.data.metadata import Metadata  # 打开主线程只读元数据。
from src.data.minutes import (  # 还原未复权收盘价以做因果股价分层。
    CLOSE,
    FACTOR,
    MinuteLibrary,
)
from src.features.derived import (  # 复用特征集类型与前向变换。
    FeatureSetName,
    apply_feature_transform,
)
from src.features.samples import TRADING_MINUTES  # 复用每日连续竞价网格读取收盘价。
from src.models.architectures import (  # 重载单股检查点做多股路由推理。
    ArchName,
    load_neural_checkpoint,
)
from src.models.lgbm import (  # 复用树模型配置、拟合、保存、重载与表格展平接口。
    LGBMReturnModel,  # 树模型对象类型。
    LGBMTrainConfig,  # 树训练超参配置。
    fit_lgbm_model,  # 内存单股训练与 init_model 微调。
    load_lgbm_bundle,  # 校验 SHA-256 并安全重载树模型。
    save_lgbm_bundle,  # 原子落盘单股树模型与校验清单。
    tabularize_windows,  # 将标准化特征展平为树训练矩阵。
)  # 完成树模型接口导入。
from src.models.metrics import (  # 复用评测选项、规格、配对检验与分布距离计算。
    EvalOptions,  # 指定 allowed_codes 与并行线程。
    paired_bootstrap_test,  # 双方向区块自助法检验。
    psi_and_wasserstein,  # 直接度量 D_space 与 D_time 特征分布距离。
)  # 完成评测接口导入。
from src.models.suite.common import (  # 复用共享上下文、日期切分、尺度缓存、树训练与报表工具。
    LGBMRunTask,  # 树模型断点续跑任务。
    SuiteContext,  # 全局运行上下文。
    cached_or_fit_lgbm,  # 共享/同伴树臂断点续跑训练。
    cached_or_fit_scales,  # 断点续跑尺度拟合。
    evaluate_h1_q2,  # 单遍同步产出 H1 与含因果切点的 Q2。
    filter_stock_days_by_date,  # 按日期闭区间过滤股票日。
    format_dual_metric_table,  # 格式化双方向 Markdown 对比表。
    load_json,  # 读取已缓存结果。
    load_neural_spec,  # 加载共享神经模型评测规格。
    make_ensemble_spec,  # 构造零重复前向多种子集成规格。
    make_lgbm_predictor,  # 封装共享树模型评测规格。
    save_json_atomic,  # 原子保存 JSON。
    save_text_atomic,  # 原子保存 Markdown 报告。
    val_date_partitions,  # 切分 2026 H1 / Q1 / Q2 / tune 日期。
)  # 完成公共套件导入。
from src.models.suite.stage0_and_exp1 import (  # 继承最佳架构、特征与分特征锁定超参。
    EXP1_SEEDS,  # 读取 Exp 1 主随机种子定位复用树模型。
    lookup_lgbm_hparams,  # 按特征集查询树超参。
    lookup_neural_lr,  # 按特征集查询神经学习率。
    run_exp1,  # 确保实验一已完成。
    run_stage0,  # 确保 Stage 0 已完成。
)  # 完成前序阶段导入。
from src.models.trainer import (  # 复用广播训练、单股内存多轮微调、单股独立尺度拟合与批量样本抽取。
    CANONICAL_EVAL_SCALE,  # 固定评估标尺。
    InMemoryTrainConfig,  # 单股内存早停配置。
    NeuralRunSpec,  # 神经训练规格。
    ScaleBundle,  # 冻结标准化表与分时尺度。
    ScaleFitOptions,  # 尺度拟合选项。
    TrainConfig,  # 广播训练配置。
    TrainEnvironment,  # 训练只读环境。
    _extract_labeled_group,  # 抽取单股或区间样本窗口。
    _split_chronological_days,  # 复用单股 90/10 严格时序切分供树与神经对齐早停。
    fit_in_memory_neural,  # 单股内存多轮早停与 L2 锚定微调。
    fit_neural_group,  # 共享模型广播训练。
    fit_scales_from_arrays,  # 纯内存独立拟合单股专属标准化表与分时尺度。
    make_neural_predictor,  # 构造推理回调。
    select_device,  # 设备解析。
)  # 完成训练接口导入。

_TIER_BOUNDS: tuple[tuple[str, float, float], ...] = (  # 与实验设计完全一致的四档未复权股价分层。
    ("lt5", 0.0, 5.0),  # 低价股：< 5 元。
    ("p5_15", 5.0, 15.0),  # 中低价股：5–15 元。
    ("p15_50", 15.0, 50.0),  # 中高价股：15–50 元。
    ("ge50", 50.0, float("inf")),  # 高价股：>= 50 元。
)  # 完成分层边界定义。


def _tier_of(price: float) -> str:  # 将单个未复权参考价映射到四档标签。
    """price 为正浮点数，返回 lt5、p5_15、p15_50 或 ge50。"""
    for name, lo, hi in _TIER_BOUNDS:  # 顺序检查左闭右开区间。
        if lo <= price < hi:  # 命中对应价格档。
            return name  # 返回档位名。
    return "ge50"  # 兜底归入最高档。


def _select_causal_targets_and_tiers(  # 严格仅用 2023–2025 历史确定 200 目标股、全市场 2025 Q4 价位分层与自然冷启动股。
    train_lib: MinuteLibrary,  # 2023–2025 训练缓存库。
    val_lib: MinuteLibrary,  # 仅用于识别 2026 H1 中 0 历史自然冷启动新股。
    train_reqs: list[tuple[str, str]],  # 全部三年训练股票日。
    *,  # 冒烟开关通过关键字传入。
    smoke: bool,  # 冒烟模式每档取 2 只（共 8 只目标股）；正式每档取 50 只（共 200 只）。
) -> tuple[list[str], dict[str, str], dict[str, str], list[str]]:  # 返回 (目标股列表, 目标股档位, 全市场 2025Q4 档位, 冷启动新股列表)。
    """目标股选取绝不读取 2026 验证集，彻底消除幸存者偏差。"""
    day_counts: dict[str, int] = defaultdict(int)  # 统计每只股票在 2023–2025 活跃合格天数。
    q4_days_by_code: dict[str, list[str]] = defaultdict(list)  # 收集每只股票在 2025 Q4 的交易日。
    for code, day in train_reqs:  # 单遍扫描三年股票日索引。
        day_counts[code] += 1  # 累计三年活跃天数。
        if day >= "2025-10-01":  # 仅在 2025 Q4 末期计算因果价位分层。
            q4_days_by_code[code].append(day)  # 归档该股 2025 Q4 交易日。

    all_q4_tiers: dict[str, str] = {}  # 全市场有 2025 Q4 行情股票的因果价位档。
    for code, days in sorted(q4_days_by_code.items()):  # 确定性按代码升序遍历。
        sample_days = days[:: max(1, len(days) // 5)][:5]  # 每股均匀抽最多 5 天求未复权收盘中位数，极速且稳健。
        prices = []  # 收集有效未复权收盘价。
        for day in sample_days:  # 读取只读缓存计算当日收盘价。
            bars = train_lib.session_bars(code, day, TRADING_MINUTES)  # 命中缓存零磁盘开销。
            valid = np.isfinite(bars[:, CLOSE]) & np.isfinite(bars[:, FACTOR]) & (bars[:, FACTOR] > 0.0)  # 过滤有效分钟。
            if np.any(valid):  # 取当日有效分钟收盘价中位数。
                prices.append(float(np.median(bars[valid, CLOSE] / bars[valid, FACTOR])))  # 还原元/股。
        if prices:  # 至少有一天有效股价则归档。
            all_q4_tiers[code] = _tier_of(float(np.median(prices)))  # 按 2025 Q4 中位数归入四档。

    min_active = 200 if smoke else 650  # 正式要求近三年至少 650 个合格交易日以保证 Own-Only 有充足样本。
    per_tier = 2 if smoke else 50  # 正式每档 50 只 = 200 只目标股。
    by_tier: dict[str, list[str]] = defaultdict(list)  # 按档位汇集候选目标股。
    for code, tier in sorted(all_q4_tiers.items()):  # 按代码有序归档。
        if day_counts[code] >= min_active:  # 仅依据 2023–2025 历史活跃度筛选。
            by_tier[tier].append(code)  # 纳入对应价位候选池。

    rng = np.random.default_rng(20260202)  # 固定目标股抽样种子。
    targets: list[str] = []  # 最终入选目标股。
    target_tiers: dict[str, str] = {}  # 目标股因果价位映射。
    for tier_name, _, _ in _TIER_BOUNDS:  # 逐档等额抽取。
        pool = by_tier[tier_name]  # 该档候选列表。
        k = min(per_tier, len(pool))  # 若极端情况某档不足则全取。
        chosen = sorted(pool[int(i)] for i in rng.choice(len(pool), size=k, replace=False)) if k else []  # 确定性无放回抽取。
        targets.extend(chosen)  # 汇入总目标池。
        for c in chosen:  # 记录对应档位。
            target_tiers[c] = tier_name  # 绑定因果档位。

    train_codes = set(day_counts.keys())  # 2023–2025 出现过的全部股票。
    cold_start = sorted({c for c, _ in val_lib.cached_stock_days() if c not in train_codes})  # 识别 2026 H1 零历史自然新股。
    return sorted(targets), target_tiers, all_q4_tiers, cold_start  # 返回四项核心股票清单。


def _load_single_stock_history(  # 一次性加载单只目标股在 2023–2025 的全部有效训练样本到内存。
    train_lib: MinuteLibrary,  # 训练行情库。
    meta: Metadata,  # 主线程元数据。
    code: str,  # 目标规范股票代码。
    days: list[str],  # 该股在 2023–2025 的全部缓存交易日。
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # 返回 (raw6 [N,6,30], mins [N], y [N], day_strs [N])。
    """单股三年约十万窗口（约 70 MB），一次加载供 Own-Only 与 Fine-Tune 共用。"""
    xs, ms, ys, ds = [], [], [], []  # 按日收集样本及对应日期标签。
    for day in sorted(days):  # 保持严格时间先后顺序以供 90/10 时序早停切分。
        raw6, mins, y = _extract_labeled_group(train_lib, meta, [(code, day)], workers=1)  # 抽取单日有效样本。
        if len(mins):  # 非空日写入列表。
            xs.append(raw6)  # 特征。
            ms.append(mins)  # 分钟。
            ys.append(y)  # 标签。
            ds.append(np.full(len(mins), day, dtype="U10"))  # 对齐交易日字符串。
    if not xs:  # 兜底返回空数组。
        return np.empty((0, 6, 30), dtype=np.float32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64), np.empty(0, dtype="U10")  # 空四元组。
    return np.concatenate(xs, axis=0), np.concatenate(ms, axis=0), np.concatenate(ys, axis=0), np.concatenate(ds, axis=0)  # 拼接返回。


@dataclass(frozen=True)  # 收束路由臂评测所需的环境参数。
class _RoutedEvalCtx:
    """避免向 _evaluate_routed_models 传递超过七个零散参数。"""

    feature_set: FeatureSetName  # 特征集名。
    val_lib: MinuteLibrary  # 验证期行情库。
    meta: Metadata  # 主线程元数据。
    device: str  # 计算设备。
    workers: int  # 并行抽取线程数。


def _build_neural_routed_fns(  # 为神经按股路由臂去重加载检查点并生成 (raw6, mins) -> pred 回调映射。
    routed_arms: dict[str, tuple[dict[str, Path], dict[str, ScaleBundle]]],  # {臂名: (每股检查点映射, 每股尺度表映射)}。
    rctx: _RoutedEvalCtx,  # 路由评测共享环境。
) -> dict[str, dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]]:  # 返回 {臂名: {股票代码: 推理函数}}。
    """跨所有神经路由臂去重加载检查点（Arm 2 与 Arm 5 共享权重），节省显存与加载开销。"""
    dev = select_device(rctx.device)  # 解析设备。
    ckpt_cache: dict[Path, object] = {}  # 去重缓存已加载神经权重。
    for cmap, _ in routed_arms.values():  # 遍历收集唯一检查点路径。
        for path in set(cmap.values()):  # 仅加载未缓存路径。
            if path not in ckpt_cache:  # 避免重复占显存。
                model, _ = load_neural_checkpoint(path, device=dev)  # 重载权重。
                ckpt_cache[path] = model  # 写入缓存。
    return {  # 为每组神经路由臂按股绑定专属推理函数。
        arm: {c: make_neural_predictor(ckpt_cache[p], feature_set=rctx.feature_set, tables=smap[c].tables, device=dev) for c, p in cmap.items()}  # 逐股绑定。
        for arm, (cmap, smap) in routed_arms.items()  # 逐臂构造。
    }  # 返回神经路由推理映射。


def _build_lgbm_routed_fns(  # 为 LightGBM 按股路由臂去重加载树包并生成 (raw6, mins) -> pred 回调映射。
    routed_lgb: dict[str, tuple[dict[str, Path], dict[str, ScaleBundle]]],  # {臂名: (每股树目录映射, 每股尺度表映射)}。
    *,  # 线程数通过关键字传入。
    num_threads: int,  # 推理线程数。
) -> dict[str, dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]]:  # 返回 {臂名: {股票代码: 推理函数}}。
    """跨树路由臂去重加载 booster（LGB Arm 2 与 Arm 5 共享 200 个轻量树模型），严格匹配对应标准化表。"""
    bundle_cache: dict[Path, LGBMReturnModel] = {}  # 去重缓存已加载树模型。
    for dmap, _ in routed_lgb.values():  # 枚举全部唯一树包目录。
        for path in set(dmap.values()):  # 仅首次加载。
            if path not in bundle_cache:  # 避免重复读盘与 SHA-256 校验。
                model, _, _ = load_lgbm_bundle(path)  # 安全重载树模型。
                bundle_cache[path] = model  # 缓存模型对象。

    def _wrap(model: LGBMReturnModel, scales: ScaleBundle) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:  # 闭包绑定单股树与专属表。
        tabs = scales.tables  # 取出冻结标准化表。
        fset = model.feature_set  # 取出特征集名。

        def _pred(raw6: np.ndarray, mins: np.ndarray) -> np.ndarray:  # 先按专属表标准化再做树推理。
            feat = apply_feature_transform(raw6, mins, feature_set=fset, tables=tabs)  # 执行特征变换。
            return model.predict_from_standardized(feat, mins, num_threads=num_threads)  # 还原物理收益预测。

        return _pred  # 返回推理回调。

    return {  # 构造全部树路由臂的逐股推理映射。
        arm: {c: _wrap(bundle_cache[p], smap[c]) for c, p in dmap.items()}  # 逐股绑定模型与专属尺度。
        for arm, (dmap, smap) in routed_lgb.items()  # 逐臂构造。
    }  # 返回树路由推理映射。


def _evaluate_routed_h1_q2(  # 单遍扫描 Q1 + Q2（共 116 日），零重复读取同时评测全部按股路由臂（神经 + LightGBM 及零开销集成）的 H1 与含因果切点 Q2。
    arm_pred_fns: dict[str, dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]]],  # {臂名: {股票代码: 推理回调}}。
    rctx: _RoutedEvalCtx,  # 路由评测共享环境。
    q1_days: tuple[str, ...],  # 2026 Q1 交易日（兼作 Q2 严格先验切点期）。
    q2_days: tuple[str, ...],  # 2026 Q2 交易日。
    *,  # 可选零开销路由集成映射通过关键字传入。
    routed_ensembles: dict[str, tuple[str, ...]] | None = None,  # {集成臂名: (成员臂名, ...)}，复用已算矩阵零额外推理。
) -> tuple[dict[str, dict], dict[str, dict]]:  # 返回 (h1_by_arm, q2_by_arm)，口径与 evaluate_h1_q2 完全同构。
    """同时兼容神经与树路由臂，一次 116 日读盘产出全部按股路由臂与路由集成的 H1 与 Q2 双方向全维指标。"""
    from src.models.metrics import (  # 复用底层当日缓冲、先验分池累计与单日全维指标计算。
        _PRED_MINUTES,  # 177 个合法预测分钟数组。
        DayPanel,  # 单日矩阵面板。
        _accumulate_prior_scores,  # 严格一致的 Q1 先验分值收集器。
        _build_day_shared_buffer,  # 单遍抽取当日全部目标股缓冲。
        _freeze_cutoffs_from_pools,  # 严格一致的四分位因果切点冻结函数。
        aggregate_evaluation,  # 跨日汇总函数。
        compute_day_metrics,  # 单日双方向全维指标。
    )  # 完成底层工具导入。

    allowed = set().union(*(by_code.keys() for by_code in arm_pred_fns.values()))  # 限定仅评估目标股池。
    ens_map = routed_ensembles or {}  # 规范化可选集成映射。

    def _score_all_arms_on_day(day: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, tuple[np.ndarray, None]]]:  # 一次抽窗推理全部路由臂并零开销聚合集成。
        codes, y_mat, px_mat, cand_mask, flat_raw, flat_rows, flat_cols, _, _, _ = _build_day_shared_buffer(  # 单遍抽取当日目标股。
            rctx.val_lib, rctx.meta, day, allowed_codes=allowed, compute_friction=False, workers=rctx.workers,  # 仅抽目标池。
        )  # 取得共享缓冲。
        flat_mins = _PRED_MINUTES[flat_cols]  # 还原预测分钟。
        row_masks = [flat_rows == idx for idx in range(len(codes))]  # 预切每只股票在扁平数组中的布尔掩码。
        scored: dict[str, tuple[np.ndarray, None]] = {}  # 保存当日各路由臂预测矩阵。
        for arm, by_code in arm_pred_fns.items():  # 逐臂按股路由填充当日矩阵。
            p_mat = np.full(y_mat.shape, np.nan, dtype=np.float64)  # 初始化预测矩阵。
            for row_idx, code in enumerate(codes):  # 按股票行调用对应模型。
                mask = row_masks[row_idx]  # 取出该股候选掩码。
                if np.any(mask) and str(code) in by_code:  # 跳过无候选或不在本臂池中的股票。
                    p_mat[row_idx, flat_cols[mask]] = by_code[str(code)](flat_raw[mask], flat_mins[mask])  # 写入预测值。
            scored[arm] = (p_mat, None)  # 对齐 _accumulate_prior_scores 接口格式。
        for ens_arm, members in ens_map.items():  # 直接对已算好的同池成员预测矩阵求均值，零额外推理。
            scored[ens_arm] = (np.mean(np.stack([scored[m][0] for m in members], axis=0), axis=0), None)  # 写入等权集成矩阵。
        return codes, y_mat, px_mat, cand_mask, scored  # 返回当日共享真值与全部臂预测。

    arm_names = list(arm_pred_fns.keys()) + list(ens_map.keys())  # 固定臂与集成遍历顺序。
    q1_daily: dict[str, list[dict]] = {n: [] for n in arm_names}  # Q1 逐日记录（无切点）。
    q2_daily: dict[str, list[dict]] = {n: [] for n in arm_names}  # Q2 逐日记录（含 Q1 因果切点）。
    all_scores: dict[str, list[np.ndarray]] = {n: [] for n in arm_names}  # Q1 先验全局分池。
    stock_scores: dict[str, dict[str, list[np.ndarray]]] = {n: defaultdict(list) for n in arm_names}  # Q1 先验分股分池。
    stock_days: dict[str, dict[str, int]] = {n: defaultdict(int) for n in arm_names}  # Q1 先验分股天数。

    for day in sorted(q1_days):  # 第一段：单遍扫描 Q1，同时收集先验切点与计算 Q1 指标。
        codes, y_mat, px_mat, cand_mask, scored = _score_all_arms_on_day(day)  # 一次性推理 4 臂。
        _accumulate_prior_scores(scored, codes, cand_mask, all_scores, stock_scores, stock_days)  # 汇入先验分池。
        for arm in arm_names:  # 逐臂计算 Q1 单日全维指标。
            panel = DayPanel(day=day, codes=codes, pred=scored[arm][0], y_log=y_mat, cand_mask=cand_mask, price_unadj=px_mat)  # 封装面板。
            q1_daily[arm].append(compute_day_metrics(panel, eval_scale=CANONICAL_EVAL_SCALE, ts_cutoffs=None))  # 归档 Q1。

    q1_cutoffs = _freeze_cutoffs_from_pools(all_scores, stock_scores, stock_days)  # 严格由 Q1 冻结 Q2 因果切点。
    del all_scores, stock_scores, stock_days  # 立即释放 Q1 分值池内存。

    for day in sorted(q2_days):  # 第二段：单遍扫描 Q2，应用 Q1 因果切点计算全维指标。
        codes, y_mat, px_mat, cand_mask, scored = _score_all_arms_on_day(day)  # 一次性推理 4 臂。
        for arm in arm_names:  # 逐臂计算 Q2 单日全维指标。
            panel = DayPanel(day=day, codes=codes, pred=scored[arm][0], y_log=y_mat, cand_mask=cand_mask, price_unadj=px_mat)  # 封装面板。
            q2_daily[arm].append(compute_day_metrics(panel, eval_scale=CANONICAL_EVAL_SCALE, ts_cutoffs=q1_cutoffs[arm]))  # 归档 Q2。

    h1_out, q2_out = {}, {}  # 分别汇总 H1（去半期切点）与 Q2（保留因果 TS P5-P1）。
    for arm in arm_names:  # 逐臂聚合。
        h1_rows = q1_daily[arm] + [{**r, "ts_quintiles": None} for r in q2_daily[arm]]  # H1 与 evaluate_h1_q2 口径严格对齐。
        h1_out[arm] = {"summary": aggregate_evaluation(h1_rows, eval_scale=CANONICAL_EVAL_SCALE), "daily": h1_rows}  # H1 汇总。
        q2_out[arm] = {"summary": aggregate_evaluation(q2_daily[arm], eval_scale=CANONICAL_EVAL_SCALE), "daily": q2_daily[arm]}  # Q2 汇总。
    return h1_out, q2_out  # 返回全部路由臂的 H1 与 Q2 报告。


@dataclass(frozen=True)  # 收束空间-时间分布测距所需的共享上下文。
class _DriftProbeCtx:
    """集中管理测距用到的只读缓存、三年清单、标准化表与目标特征集。"""

    train_lib: MinuteLibrary  # 训练缓存。
    meta: Metadata  # 主线程元数据。
    train_reqs: list[tuple[str, str]]  # 全部三年股票日。
    scales: ScaleBundle  # 统一标准化表。
    feature_set: FeatureSetName  # 目标特征集。


def _measure_space_vs_time_drift(  # 直接量化 D_space（同季度跨股差异）与 D_time（同股跨年漂移）。
    dctx: _DriftProbeCtx,  # 测距只读上下文。
    targets: list[str],  # 目标股列表。
    target_tiers: dict[str, str],  # 目标股因果价位档。
    all_q4_tiers: dict[str, str],  # 全市场 2025 Q4 价位档。
) -> dict:  # 返回平均 PSI 与 Wasserstein-1 对比字典。
    """在同一标准化特征空间下比较 D_time(同股 2023Q1–2024Q4 vs 2025Q4) 与 D_space(2025Q4 目标股 vs 同档他股)。"""
    train_lib, meta, train_reqs, scales, feature_set = dctx.train_lib, dctx.meta, dctx.train_reqs, dctx.scales, dctx.feature_set  # 解包上下文。
    sample_targets = targets[: min(20, len(targets))]  # 抽 20 只跨四档代表目标股测距。
    by_code_days: dict[str, list[str]] = defaultdict(list)  # 索引每股全部交易日。
    q4_by_tier: dict[str, list[tuple[str, str]]] = defaultdict(list)  # 按档位索引 2025 Q4 他股股票日。
    target_set = set(targets)  # 用于排除目标股自身。
    for c, d in train_reqs:  # 分类汇总股票日。
        if c in sample_targets:  # 记录代表目标股交易日。
            by_code_days[c].append(d)  # 归档日期。
        elif d >= "2025-10-01" and c in all_q4_tiers and c not in target_set:  # 同季度他股池。
            q4_by_tier[all_q4_tiers[c]].append((c, d))  # 归入对应价位档。

    rng = np.random.default_rng(20260209)  # 固定抽样种子。
    peer_feats: dict[str, np.ndarray] = {}  # 为四档各抽一份 2025 Q4 同伴末根特征分布。
    for tier_name, reqs in q4_by_tier.items():  # 逐档抽样。
        if not reqs:  # 防空。
            continue  # 跳过空档。
        pick = [reqs[int(i)] for i in rng.choice(len(reqs), size=min(80, len(reqs)), replace=False)]  # 抽 80 个股票日。
        raw6, mins, _ = _extract_labeled_group(train_lib, meta, pick, workers=2)  # 抽取特征。
        if len(mins):  # 取末根特征 [N, C]。
            peer_feats[tier_name] = apply_feature_transform(raw6, mins, feature_set=feature_set, tables=scales.tables)[:, :, -1]  # 保存末根截面。

    d_time_psi, d_time_w1, d_space_psi, d_space_w1 = [], [], [], []  # 收集逐股平均通道距离。
    for c in sample_targets:  # 逐目标股测量时间漂移与空间差异。
        days = sorted(by_code_days[c])  # 按日排序。
        old_d = [d for d in days if d <= "2024-06-30"][:: max(1, len(days) // 25)][:20]  # 早期历史抽样。
        new_d = [d for d in days if d >= "2025-10-01"][:20]  # 近期 2025 Q4 抽样。
        if not old_d or not new_d or target_tiers[c] not in peer_feats:  # 样本不足跳过。
            continue  # 下一只。
        r_old, m_old, _ = _extract_labeled_group(train_lib, meta, [(c, d) for d in old_d], workers=1)  # 早期窗口。
        r_new, m_new, _ = _extract_labeled_group(train_lib, meta, [(c, d) for d in new_d], workers=1)  # 近期窗口。
        if len(m_old) < 30 or len(m_new) < 30:  # 过滤样本过少情况。
            continue  # 下一只。
        f_old = apply_feature_transform(r_old, m_old, feature_set=feature_set, tables=scales.tables)[:, :, -1]  # 早期末根特征。
        f_new = apply_feature_transform(r_new, m_new, feature_set=feature_set, tables=scales.tables)[:, :, -1]  # 近期末根特征。
        f_peer = peer_feats[target_tiers[c]]  # 同季度同价位他股分布。
        t_res = [psi_and_wasserstein(f_old[:, ch], f_new[:, ch]) for ch in range(f_new.shape[1])]  # 同股跨年距离。
        s_res = [psi_and_wasserstein(f_peer[:, ch], f_new[:, ch]) for ch in range(f_new.shape[1])]  # 同季度跨股距离。
        d_time_psi.append(float(np.mean([r["psi"] for r in t_res])))  # 该股时间 PSI。
        d_time_w1.append(float(np.mean([r["wasserstein1"] for r in t_res])))  # 该股时间 W1。
        d_space_psi.append(float(np.mean([r["psi"] for r in s_res])))  # 该股空间 PSI。
        d_space_w1.append(float(np.mean([r["wasserstein1"] for r in s_res])))  # 该股空间 W1。
    return {  # 输出直观的空间 vs 时间分布距离对比。
        "stocks_measured": len(d_time_psi),  # 实测目标股数量。
        "d_time_psi_mean": float(np.mean(d_time_psi)) if d_time_psi else None,  # 同股跨年平均 PSI。
        "d_space_psi_mean": float(np.mean(d_space_psi)) if d_space_psi else None,  # 同季度同档跨股平均 PSI。
        "d_time_w1_mean": float(np.mean(d_time_w1)) if d_time_w1 else None,  # 同股跨年平均 W1。
        "d_space_w1_mean": float(np.mean(d_space_w1)) if d_space_w1 else None,  # 同季度同档跨股平均 W1。
    }  # 完成距离汇总。


@dataclass(frozen=True)  # 收束单股 Own-Only 与 Fine-Tune（神经 + LightGBM 双范式）训练所需共同配置。
class _PerStockFitCtx:
    """集中管理单股独立尺度拟合、神经与树单股训练及微调所需的只读共享路径与超参。"""

    out_dir: Path  # 实验二输出目录。
    arch: ArchName  # 冠军神经架构。
    fset: FeatureSetName  # 冠军特征集。
    lr: float  # 锁定神经学习率。
    pooled_ckpt: Path  # 全池三年神经起点检查点。
    lgb_pooled_dir: Path  # 全池三年树起点目录（供 Arm 4 init_model 微调）。
    full_scales: ScaleBundle  # 全池标准化表（供 Arm 4 迁移微调沿用）。
    im_cfg: InMemoryTrainConfig  # 单股内存多轮早停配置。
    lgbm_threads: int  # 树训练线程数。
    smoke: bool  # 冒烟模式标记。


def _fit_single_stock_lgbm(  # 用单只股票内存历史训练 Arm 2（纯本股从零）或 Arm 4（从全池树继续小步提升）。
    save_dir: Path,  # 树包落盘目录。
    ds: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],  # (raw6, mins, y, days)。
    scales: ScaleBundle,  # Arm 2 用本股专属尺度，Arm 4 用全池尺度。
    pctx: _PerStockFitCtx,  # 共享配置。
    *,  # 种子与微调起点通过关键字传入。
    seed: int,  # 随机种子。
    init_booster: Path | None = None,  # 非空时启用 Arm 4 小步继续提升。
) -> None:  # 训练并原子落盘至 save_dir。
    """严格按单股 90/10 交易日时序切分做内部早停，防单股树过拟合。"""
    raw6, mins, y_all, days = ds  # 解包单股三年数据。
    tr_mask, va_mask = _split_chronological_days(days, pctx.im_cfg.val_day_fraction)  # 与神经共用严格时序切分。
    feat = apply_feature_transform(raw6, mins, feature_set=pctx.fset, tables=scales.tables)  # 执行对应标准化。
    x_all = tabularize_windows(feat, mins)  # 展平为树训练矩阵 [N, 30C+2]。
    y_norm = (y_all / scales.minute_return_scales[mins]).astype(np.float32)  # 分时标准化标签。
    n_tr = int(np.count_nonzero(tr_mask))  # 内部训练行数。
    min_child = min(100, max(5, n_tr // 10))  # 冒烟极小数据时自适应最小叶样本，正式保持 100。
    if init_booster is None:  # Arm 2：纯本股从零轻量正则树。
        cfg = LGBMTrainConfig(feature_set=pctx.fset, learning_rate=0.03, num_leaves=31, min_child_samples=min_child, lambda_l2=10.0, num_boost_round=25 if pctx.smoke else 400, early_stopping_rounds=8 if pctx.smoke else 25, num_threads=pctx.lgbm_threads, seed=seed)  # Arm 2 树配置。
    else:  # Arm 4：从全池预训练树追加最多 100 棵小步强正则树。
        cfg = LGBMTrainConfig(feature_set=pctx.fset, learning_rate=0.01, num_leaves=15, min_child_samples=min_child, lambda_l2=50.0, num_boost_round=15 if pctx.smoke else 100, early_stopping_rounds=5 if pctx.smoke else 20, num_threads=pctx.lgbm_threads, seed=seed)  # Arm 4 树微调配置。
    model = fit_lgbm_model(  # 执行单股内存树训练。
        x_all[tr_mask], y_norm[tr_mask], config=cfg, return_scale=CANONICAL_EVAL_SCALE,  # 内部训练集。
        minute_return_scales=scales.minute_return_scales, val_data=(x_all[va_mask], y_norm[va_mask]),  # 内部末尾 10% 早停集。
        init_model=init_booster,  # 可选全池起点。
    )  # 训练完毕。
    save_lgbm_bundle(model, save_dir, tables=scales.tables, config=cfg)  # 原子落盘并写 SHA-256。


def _fit_per_stock_own_and_ft(  # 逐只目标股驻留内存：独立拟合专属 ScaleBundle 并完成神经与树双范式的 Arm 2 与 Arm 4。
    train_lib: MinuteLibrary,  # 训练缓存库。
    meta: Metadata,  # 主线程元数据。
    targets: list[str],  # 200 目标股列表。
    days_by_target: dict[str, list[str]],  # 每股在 2023–2025 的交易日。
    pctx: _PerStockFitCtx,  # 单股训练共享配置。
) -> tuple[dict[str, ScaleBundle], dict[str, Path], dict[str, Path], dict[str, Path], dict[str, Path]]:  # 返回 (own_scales, nn_own, nn_ft, lgb_own, lgb_ft)。
    """Arm 2 严格仅使用目标股自身历史拟合标准化表与模型，彻底消除借用全市场尺子的不纯净。"""
    own_scales: dict[str, ScaleBundle] = {}  # 每只目标股专属标准化表与分时标签尺度。
    own_ckpts, ft_ckpts = {}, {}  # 神经 Arm 2 与 Arm 4 检查点映射。
    lgb_own_dirs, lgb_ft_dirs = {}, {}  # LightGBM Arm 2 与 Arm 4 目录映射。
    init_booster = pctx.lgb_pooled_dir / "booster.txt"  # 全池预训练树文本路径。
    for idx_c, code in enumerate(targets):  # 逐股在内存驻留完成双范式训练。
        p_sc = pctx.out_dir / "own_scales" / f"{code}.npz"  # 该股专属尺度缓存路径。
        p_own = pctx.out_dir / "own_ckpt" / f"{code}.pt"  # 神经 Arm 2 路径。
        p_ft = pctx.out_dir / "ft_ckpt" / f"{code}.pt"  # 神经 Arm 4 路径。
        d_lgb_own = pctx.out_dir / "lgb_own" / code  # 树 Arm 2 目录。
        d_lgb_ft = pctx.out_dir / "lgb_ft" / code  # 树 Arm 4 目录。
        need_any = not (p_sc.is_file() and p_own.is_file() and p_ft.is_file() and (d_lgb_own / "booster.txt").is_file() and (d_lgb_ft / "booster.txt").is_file())  # 断点检查。
        ds = _load_single_stock_history(train_lib, meta, code, days_by_target[code]) if need_any else None  # 仅缺失时加载内存历史。
        if p_sc.is_file():  # 命中专属尺度缓存直接重载。
            stock_sc = ScaleBundle.load_npz(p_sc)  # 恢复单股专属尺度。
        elif ds is not None and len(ds[1]) >= 30:  # 仅用该股自身历史拟合专属标准化表与分时标签尺度。
            stock_sc = fit_scales_from_arrays(ds[0], ds[1], ds[2], include_derived_v2=True, stock_days_used=len(days_by_target[code]))  # 零全市场信息拟合。
            stock_sc.save_npz(p_sc)  # 原子落盘供断点复用。
        else:  # 极端退化样本兜底回退。
            stock_sc = pctx.full_scales  # 安全兜底。
        own_scales[code] = stock_sc  # 登记该股专属尺度。

        if ds is not None and len(np.unique(ds[3])) >= 3:  # 满足至少三日时序切分才训练单股模型。
            if not p_own.is_file():  # 训练神经 Arm 2（使用纯净单股专属尺度 stock_sc）。
                fit_in_memory_neural(NeuralRunSpec(f"own_{code}", pctx.arch, pctx.fset, pctx.lr, 202610 + idx_c, p_own), stock_sc, ds, config=pctx.im_cfg)  # 纯本股从零训练。
            if not p_ft.is_file():  # 训练神经 Arm 4（沿用预训练全池尺度 full_scales，比较 λ=0 与 λ=0.01）。
                cand_a, cand_b = pctx.out_dir / "ft_ckpt" / f"{code}_lam0.pt", pctx.out_dir / "ft_ckpt" / f"{code}_lam1e2.pt"  # 两档锚定正则。
                r_a = fit_in_memory_neural(NeuralRunSpec(f"ft0_{code}", pctx.arch, pctx.fset, pctx.lr * 0.25, 202620 + idx_c, cand_a, init_checkpoint=pctx.pooled_ckpt, l2_anchor_lambda=0.0), pctx.full_scales, ds, config=pctx.im_cfg)  # λ=0。
                r_b = fit_in_memory_neural(NeuralRunSpec(f"ft1_{code}", pctx.arch, pctx.fset, pctx.lr * 0.25, 202620 + idx_c, cand_b, init_checkpoint=pctx.pooled_ckpt, l2_anchor_lambda=0.01), pctx.full_scales, ds, config=pctx.im_cfg)  # λ=0.01。
                winner_ft = cand_a if (r_a.best_val_huber or float("inf")) <= (r_b.best_val_huber or float("inf")) else cand_b  # 内部验证择优。
                winner_ft.replace(p_ft)  # 原子保留优胜权重。
                for leftover in (cand_a, cand_b):  # 清理淘汰临时文件。
                    if leftover.is_file() and leftover != p_ft:  # 保留胜出者。
                        leftover.unlink()  # 删除临时权重。
            if not (d_lgb_own / "booster.txt").is_file():  # 训练 LightGBM Arm 2（纯本股专属尺度 stock_sc）。
                _fit_single_stock_lgbm(d_lgb_own, ds, stock_sc, pctx, seed=202630 + idx_c, init_booster=None)  # 树 Arm 2。
            if not (d_lgb_ft / "booster.txt").is_file():  # 训练 LightGBM Arm 4（从全池树继续小步提升）。
                _fit_single_stock_lgbm(d_lgb_ft, ds, pctx.full_scales, pctx, seed=202640 + idx_c, init_booster=init_booster)  # 树 Arm 4。

        own_ckpts[code] = p_own if p_own.is_file() else pctx.pooled_ckpt  # 神经 Arm 2 兜底。
        ft_ckpts[code] = p_ft if p_ft.is_file() else pctx.pooled_ckpt  # 神经 Arm 4 兜底。
        lgb_own_dirs[code] = d_lgb_own if (d_lgb_own / "booster.txt").is_file() else pctx.lgb_pooled_dir  # 树 Arm 2 兜底。
        lgb_ft_dirs[code] = d_lgb_ft if (d_lgb_ft / "booster.txt").is_file() else pctx.lgb_pooled_dir  # 树 Arm 4 兜底。
    return own_scales, own_ckpts, ft_ckpts, lgb_own_dirs, lgb_ft_dirs  # 返回专属尺度与双范式单股映射。


@dataclass(frozen=True)  # 收束 Exp 2 LightGBM 共享与同伴臂训练上下文以保持函数签名精简。
class _Exp2LgbSharedCtx:
    """集中管理树模型 1a/1b/1c 共享的环境、特征集、锁定超参与早停日期。"""

    ctx: SuiteContext  # 全局上下文。
    out_dir: Path  # Exp 2 输出目录。
    train_lib: MinuteLibrary  # 训练缓存。
    val_lib: MinuteLibrary  # 验证缓存。
    meta: Metadata  # 主线程元数据。
    fset: FeatureSetName  # 目标特征集。
    lgb_hp: dict  # Stage 0 锁定的树超参。
    val_tune_days: tuple[str, ...]  # 早停日期。


def _fit_exp2_lgbm_shared_and_peers(  # 训练或复用 Exp 2 LightGBM 共享臂（1a、1b）与四档同伴臂（1c，全多种子）。
    lctx: _Exp2LgbSharedCtx,  # 共享树训练上下文。
    reqs_by_arm: dict[str, list[tuple[str, str]]],  # 键为 1a/1b/四档名。
    scales_by_arm: dict[str, ScaleBundle],  # 对应冻结尺度包。
    seeds: tuple[int, ...],  # 随机种子序列（正式三随机种子，冒烟一种子）。
) -> dict[str, dict[int, Path]]:  # 返回 {臂键: {seed: 树包目录}}。
    """与神经 Arm 1a/1b/1c 严格共享完全相同的他股/同伴股票日清单、标准化表与多种子序列。"""
    ctx, lgb_hp = lctx.ctx, lctx.lgb_hp  # 解包上下文与树超参。
    dirs: dict[str, dict[int, Path]] = {}  # 保存全部训练好的多种子树目录。
    for tag, reqs in reqs_by_arm.items():  # 逐共享与同伴臂执行多种子训练或复用。
        if not reqs:  # 极端空档回退 1b。
            dirs[tag] = dict(dirs["arm1b"])  # 安全回退。
            continue  # 下一臂。
        max_rows = 4_000 if ctx.smoke else (3_000_000 if tag.startswith("peer_") else 5_000_000)  # 同伴层上限 3M，全局他股 5M。
        by_seed: dict[int, Path] = {}  # 收集本臂全部种子目录。
        for sd in seeds:  # 逐随机种子训练。
            save_dir = lctx.out_dir / "lgbm" / f"lgb_{tag}__s{sd}"  # 目标树目录。
            lcfg = LGBMTrainConfig(  # 应用 Stage 0 分特征校准树超参。
                feature_set=lctx.fset, learning_rate=float(lgb_hp["learning_rate"]), num_leaves=int(lgb_hp["num_leaves"]),  # 特征与树形。
                min_child_samples=int(lgb_hp["min_child_samples"]), num_boost_round=40 if ctx.smoke else 1_200,  # 最大迭代数。
                early_stopping_rounds=10 if ctx.smoke else 50, num_threads=ctx.lgbm_threads, seed=sd,  # 早停与种子。
            )  # 完成树配置。
            task = LGBMRunTask(  # 组装断点续跑树任务。
                save_dir=save_dir, config=lcfg, train_stock_days=reqs, scales=scales_by_arm[tag],  # 路径、数据与尺度。
                max_train_rows=max_rows, val_tune_days=lctx.val_tune_days, max_val_rows=1_500 if ctx.smoke else 800_000,  # 行上限与早停。
            )  # 完成任务。
            cached_or_fit_lgbm(task, lctx.train_lib, lctx.val_lib, lctx.meta, workers=ctx.extract_workers)  # 执行或复用。
            by_seed[sd] = save_dir  # 记录种子目录。
        dirs[tag] = by_seed  # 记录本臂全部种子映射。
    return dirs  # 返回全部树目录映射。


def _fit_exp2_neural_shared_and_peers(  # 广播训练或复用 Exp 2 神经共享臂（1a、1b）与四档同伴臂（1c，全多种子）。
    lctx: _Exp2LgbSharedCtx,  # 共享环境上下文（复用 train_lib、val_lib、meta、out_dir、fset 与 val_tune_days）。
    arch: ArchName,  # 冠军神经架构。
    lr: float,  # 锁定学习率。
    reqs_by_arm: dict[str, list[tuple[str, str]]],  # 键为 arm1a/arm1b/peer_<tier>。
    scales_by_arm: dict[str, ScaleBundle],  # 对应冻结尺度包。
    seeds: tuple[int, ...],  # 随机种子序列。
) -> dict[str, dict[int, Path]]:  # 返回 {臂键: {seed: 检查点路径}}。
    """同臂多种子一起 GPU 广播训练，共享 12 日早停原始缓冲，几乎不增加额外耗时。"""
    ctx = lctx.ctx  # 取出全局上下文。
    shared_cfg = TrainConfig(  # 共享神经臂统一 12,000 步配置（冒烟 10 步）。
        max_steps=10 if ctx.smoke else 12_000, warmup_steps=2 if ctx.smoke else 500,  # 步数与预热。
        batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 批与组大小。
        eval_every=5 if ctx.smoke else 2_000, extract_workers=ctx.extract_workers,  # 早停与并行。
        prefetch_batches=2 if ctx.smoke else 4, device=ctx.device,  # 预取与设备。
    )  # 完成配置。
    val_cache: dict[str, tuple] = {}  # 跨 6 个共享/同伴臂共享 12 日早停缓冲。
    ckpts: dict[str, dict[int, Path]] = {}  # 保存全部臂多种子检查点。
    for tag, reqs in reqs_by_arm.items():  # 逐臂广播训练缺失种子。
        if not reqs:  # 极端空档回退 arm1b。
            ckpts[tag] = dict(ckpts["arm1b"])  # 安全回退。
            continue  # 下一臂。
        specs = [NeuralRunSpec(f"{tag}__s{sd}", arch, lctx.fset, lr, sd, lctx.out_dir / "ckpt" / f"{tag}__s{sd}.pt") for sd in seeds]  # 构造多种子规格。
        pending = [s for s in specs if not s.save_path.is_file()]  # 仅训练尚未落盘的种子。
        if pending:  # 存在缺失种子时同组广播训练。
            env = TrainEnvironment(lctx.train_lib, lctx.val_lib, lctx.meta, reqs, metadata_path=ctx.metadata_path)  # 构造本臂环境。
            fit_neural_group(pending, scales_by_arm[tag], env, val_tune_days=lctx.val_tune_days, config=shared_cfg, val_buf_cache=val_cache)  # 多种子广播。
        ckpts[tag] = {s.seed: s.save_path for s in specs}  # 记录全种子检查点路径。
    val_cache.clear()  # 立即释放早停缓存。
    return ckpts  # 返回全部检查点映射。


def run_exp2(ctx: SuiteContext) -> dict:  # 执行完整实验二（神经 + LightGBM 双范式 7 组空间-时间权衡臂，共享/同伴臂全 3 种子 + 集成 + 19 新股）。
    """断点续跑：所有共享/同伴 3 种子臂、200 只纯本股专属尺度与双范式单股模型均可中断无缝恢复。"""
    out_dir = ctx.output_root / "exp2"  # 实验二产物目录。
    summary_path = out_dir / "summary.json"  # 汇总文件路径。
    if summary_path.is_file():  # 已完成直接返回。
        return load_json(summary_path)  # 断点复用。

    hparams = run_stage0(ctx)  # 取得分特征锁定超参。
    exp1 = run_exp1(ctx)  # 取得实验一冠军神经组合与三年全池检查点。
    seeds = (EXP1_SEEDS[0],) if ctx.smoke else EXP1_SEEDS  # 冒烟 1 种子，正式全 3 种子。
    arch: ArchName = exp1["winner_neural"]["arch"]  # 沿用最佳神经架构。
    fset: FeatureSetName = exp1["winner_neural"]["feature_set"]  # 沿用最佳特征集。
    lr = lookup_neural_lr(hparams, arch, fset)  # 查询该架构与特征集专属学习率。
    lgb_hp = lookup_lgbm_hparams(hparams, fset)  # 查询该特征集专属树超参。
    pooled_ckpts = {sd: ctx.output_root / "exp1" / "ckpt" / f"{arch}__{fset}__s{sd}.pt" for sd in seeds}  # 复用神经 Arm 3 全多种子。
    lgb_pooled_dirs = {sd: ctx.output_root / "exp1" / "lgbm" / f"lgbm__{fset}__s{sd}" for sd in seeds}  # 复用树 Arm 3 全多种子。

    train_lib = ctx.open_library("train")  # 打开三年训练缓存。
    val_lib = ctx.open_library("validation")  # 打开 2026 H1 验证缓存。
    parts = val_date_partitions(val_lib, smoke=ctx.smoke)  # 切分验证日期。
    train_reqs = list(train_lib.cached_stock_days())  # 枚举三年训练股票日。
    targets, target_tiers, all_q4_tiers, cold_start = _select_causal_targets_and_tiers(train_lib, val_lib, train_reqs, smoke=ctx.smoke)  # 因果选股与分层。
    target_set = set(targets)  # 目标股快速查询集。

    others_3y_reqs = [(c, d) for c, d in train_reqs if c not in target_set]  # Arm 1a：全市场剔除 200 目标股。
    others_1q_reqs = filter_stock_days_by_date(others_3y_reqs, start="2025-10-01", end="2025-12-31")  # Arm 1b：2025 Q4 他股。
    peer_1q_reqs = {t: [(c, d) for c, d in others_1q_reqs if all_q4_tiers.get(c) == t] for t, _, _ in _TIER_BOUNDS}  # Arm 1c：四档同价位 2025 Q4 他股。

    with ctx.open_metadata() as meta:  # 主线程独占元数据句柄。
        full_scales = ScaleBundle.load_npz(ctx.output_root / "scales" / "train_3y_scales.npz")  # 复用全池三年尺度表。
        s_opts = ScaleFitOptions(max_stock_days=128 if ctx.smoke else 12_288, seed=20261127, include_derived_v2=True, workers=ctx.extract_workers)  # 统一拟合选项。
        sc_others_3y = cached_or_fit_scales(out_dir / "scales" / "others_3y.npz", train_lib, meta, others_3y_reqs, options=s_opts)  # Arm 1a 尺度表。
        sc_others_1q = cached_or_fit_scales(out_dir / "scales" / "others_1q.npz", train_lib, meta, others_1q_reqs, options=s_opts)  # Arm 1b 尺度表。
        sc_peers = {  # Arm 1c 各价位档独立尺度表（空档安全回退至 sc_others_1q）。
            t: cached_or_fit_scales(out_dir / "scales" / f"peer_1q_{t}.npz", train_lib, meta, reqs, options=s_opts) if reqs else sc_others_1q  # 按档拟合。
            for t, reqs in peer_1q_reqs.items()  # 四档逐一拟合。
        }  # 完成同伴尺度表。

        reqs_map = {"arm1a": others_3y_reqs, "arm1b": others_1q_reqs, **{f"peer_{t}": peer_1q_reqs[t] for t, _, _ in _TIER_BOUNDS}}  # 清单映射。
        sc_map = {"arm1a": sc_others_3y, "arm1b": sc_others_1q, **{f"peer_{t}": sc_peers[t] for t, _, _ in _TIER_BOUNDS}}  # 尺度映射。
        lctx = _Exp2LgbSharedCtx(ctx=ctx, out_dir=out_dir, train_lib=train_lib, val_lib=val_lib, meta=meta, fset=fset, lgb_hp=lgb_hp, val_tune_days=parts.val_tune)  # 双范式共享上下文。
        nn_shared_ckpts = _fit_exp2_neural_shared_and_peers(lctx, arch, lr, reqs_map, sc_map, seeds)  # 神经 1a/1b/1c（全多种子广播）。
        lgb_shared_dirs = _fit_exp2_lgbm_shared_and_peers(lctx, reqs_map, sc_map, seeds)  # 树 1a/1b/1c（全多种子）。

        # 单股内存驻留：拟合 200 只纯本股专属尺度并完成神经 + LightGBM 的 Arm 2 与 Arm 4。
        days_by_target: dict[str, list[str]] = defaultdict(list)  # 收集每只目标股在 2023–2025 的交易日。
        for c, d in train_reqs:  # 单遍建立索引。
            if c in target_set:  # 仅保留目标股。
                days_by_target[c].append(d)  # 归档该股交易日。
        im_cfg = InMemoryTrainConfig(max_epochs=4 if ctx.smoke else 30, patience=2 if ctx.smoke else 5, batch_size=256 if ctx.smoke else 512, device=ctx.device)  # 单股早停配置。
        pctx = _PerStockFitCtx(out_dir=out_dir, arch=arch, fset=fset, lr=lr, pooled_ckpt=pooled_ckpts[seeds[0]], lgb_pooled_dir=lgb_pooled_dirs[seeds[0]], full_scales=full_scales, im_cfg=im_cfg, lgbm_threads=ctx.lgbm_threads, smoke=ctx.smoke)  # 单股上下文。
        own_scales, own_ckpts, ft_ckpts, lgb_own_dirs, lgb_ft_dirs = _fit_per_stock_own_and_ft(train_lib, meta, targets, days_by_target, pctx)  # 批量完成双范式单股训练。

        # 构造双范式 Arm 5（同价位档内循环错位一对一替换他股专属模型及配套专属尺度表）。
        mismatch_nn, mismatch_lgb, mismatch_scales = {}, {}, {}  # 错配检查点、树目录与专属尺度映射。
        for tier_name, _, _ in _TIER_BOUNDS:  # 档内循环移位确保不跨价位结构混杂。
            members = [c for c in targets if target_tiers[c] == tier_name]  # 该档目标股有序列表。
            for i, c in enumerate(members):  # 股票 i 使用同档下一只股票的 Own-Only 模型与尺度。
                other = members[(i + 1) % len(members)]  # 循环移位保证无自映射。
                mismatch_nn[c], mismatch_lgb[c], mismatch_scales[c] = own_ckpts[other], lgb_own_dirs[other], own_scales[other]  # 同步错配模型与尺子。

        # 组装双范式 6 组共享臂（全部单种子 + 3 种子等权集成作为规范主臂名）。
        shared_specs: dict[str, object] = {}  # 保存全部共享臂评测规格。
        nn_shared_src = (("arm1a_others_3y", nn_shared_ckpts["arm1a"], sc_others_3y), ("arm1b_recent_others_1q", nn_shared_ckpts["arm1b"], sc_others_1q), ("arm3_pooled_all_3y", pooled_ckpts, full_scales))  # 神经三共享臂。
        for arm_name, by_sd, sc in nn_shared_src:  # 注册单种子与集成。
            if len(seeds) == 1:  # 单种子冒烟直接使用规范名。
                shared_specs[arm_name] = load_neural_spec(by_sd[seeds[0]], feature_set=fset, tables=sc.tables, device=ctx.device)  # 注册单种子。
            else:  # 正式三随机种子：同时输出单种子与零开销三随机种子集成（以规范臂名展示集成）。
                for sd in seeds:  # 注册每个种子。
                    shared_specs[f"{arm_name}__s{sd}"] = load_neural_spec(by_sd[sd], feature_set=fset, tables=sc.tables, device=ctx.device)  # 单种子。
                shared_specs[arm_name] = make_ensemble_spec([f"{arm_name}__s{sd}" for sd in seeds])  # 规范臂名为 3 种子集成。
        lgb_shared_src = (("lgb_arm1a_others_3y", lgb_shared_dirs["arm1a"]), ("lgb_arm1b_recent_others_1q", lgb_shared_dirs["arm1b"]), ("lgb_arm3_pooled_all_3y", lgb_pooled_dirs))  # 树三共享臂。
        for arm_name, by_sd in lgb_shared_src:  # 注册树单种子与集成。
            if len(seeds) == 1:  # 单种子冒烟。
                m, t, _ = load_lgbm_bundle(by_sd[seeds[0]])  # 加载树包。
                shared_specs[arm_name] = make_lgbm_predictor(m, t, num_threads=ctx.lgbm_threads)  # 注册单种子。
            else:  # 正式三随机种子。
                for sd in seeds:  # 注册每个种子。
                    m, t, _ = load_lgbm_bundle(by_sd[sd])  # 加载树包。
                    shared_specs[f"{arm_name}__s{sd}"] = make_lgbm_predictor(m, t, num_threads=ctx.lgbm_threads)  # 单种子。
                shared_specs[arm_name] = make_ensemble_spec([f"{arm_name}__s{sd}" for sd in seeds])  # 规范臂名为 3 种子集成。

        opts_200 = EvalOptions(allowed_codes=target_set, workers=ctx.extract_workers)  # 锁定 200 目标股池。
        res_h1, res_q2 = evaluate_h1_q2(shared_specs, val_lib, meta, parts, options=opts_200)  # type: ignore[arg-type]  # 单遍产出共享臂 H1 与 Q2。

        rctx = _RoutedEvalCtx(feature_set=fset, val_lib=val_lib, meta=meta, device=ctx.device, workers=ctx.extract_workers)  # 路由评测上下文。
        peer_sc_map = {c: sc_peers[target_tiers[c]] for c in targets}  # 目标股对应价位档尺度映射。
        nn_routed_raw: dict[str, tuple[dict[str, Path], dict[str, ScaleBundle]]] = {  # 组装神经路由臂（含 Arm 1c 全多种子）。
            "arm2_own_only_3y": (own_ckpts, own_scales),  # 神经纯本股三年（纯本股专属尺度）。
            "arm4_pooled_own_ft": (ft_ckpts, {c: full_scales for c in targets}),  # 神经全池+自身微调。
            "arm5_own_mismatch": (mismatch_nn, mismatch_scales),  # 神经同档错配探针（连同专属尺度）。
        }  # 初始化神经路由。
        lgb_routed_raw: dict[str, tuple[dict[str, Path], dict[str, ScaleBundle]]] = {  # 组装树路由臂（含 Arm 1c 全多种子）。
            "lgb_arm2_own_only_3y": (lgb_own_dirs, own_scales),  # 树纯本股三年（纯本股专属尺度）。
            "lgb_arm4_pooled_own_ft": (lgb_ft_dirs, {c: full_scales for c in targets}),  # 树全池+自身小步提升。
            "lgb_arm5_own_mismatch": (mismatch_lgb, mismatch_scales),  # 树同档错配探针。
        }  # 初始化树路由。
        for sd in seeds:  # 注册 Arm 1c 多种子。
            nn_k = "arm1c_recent_peer_1q" if len(seeds) == 1 else f"arm1c_recent_peer_1q__s{sd}"  # 神经 1c 键名。
            lgb_k = "lgb_arm1c_recent_peer_1q" if len(seeds) == 1 else f"lgb_arm1c_recent_peer_1q__s{sd}"  # 树 1c 键名。
            nn_routed_raw[nn_k] = ({c: nn_shared_ckpts[f"peer_{target_tiers[c]}"][sd] for c in targets}, peer_sc_map)  # 神经 1c 种子。
            lgb_routed_raw[lgb_k] = ({c: lgb_shared_dirs[f"peer_{target_tiers[c]}"][sd] for c in targets}, peer_sc_map)  # 树 1c 种子。
        nn_routed = _build_neural_routed_fns(nn_routed_raw, rctx)  # 构造神经路由回调。
        lgb_routed = _build_lgbm_routed_fns(lgb_routed_raw, num_threads=ctx.lgbm_threads)  # 构造树路由回调。
        routed_ens: dict[str, tuple[str, ...]] = {}  # 正式 3 种子模式用零额外推理集成聚合 Arm 1c 主臂。
        if len(seeds) >= 2:  # 仅在多种子模式下登记 Arm 1c 集成成员。
            routed_ens["arm1c_recent_peer_1q"] = tuple(f"arm1c_recent_peer_1q__s{sd}" for sd in seeds)  # 神经 1c 集成。
            routed_ens["lgb_arm1c_recent_peer_1q"] = tuple(f"lgb_arm1c_recent_peer_1q__s{sd}" for sd in seeds)  # 树 1c 集成。
        routed_h1, routed_q2 = _evaluate_routed_h1_q2({**nn_routed, **lgb_routed}, rctx, parts.val_q1, parts.val_q2, routed_ensembles=routed_ens)  # 单遍零重复同步产出全部路由臂与集成。
        res_h1.update(routed_h1)  # 并入 H1 结果。
        res_q2.update(routed_q2)  # 并入 Q2 结果。

        # 额外评测 19 只自然冷启动新股在双范式零样本共享臂（神经 + LightGBM Arm 1a / 1b / 3 全种子与集成）上的表现。
        cold_eval = {}  # 保存冷启动池评测结果。
        if cold_start:  # 存在自然冷启动股票时执行评测。
            cold_opts = EvalOptions(allowed_codes=set(cold_start), workers=ctx.extract_workers)  # 限定 19 新股。
            cold_eval["val_h1"], cold_eval["val_q2"] = evaluate_h1_q2(shared_specs, val_lib, meta, parts, options=cold_opts)  # type: ignore[arg-type]  # 单遍冷启动。

        dctx = _DriftProbeCtx(train_lib=train_lib, meta=meta, train_reqs=train_reqs, scales=full_scales, feature_set=fset)  # 测距上下文。
        drift_probe = _measure_space_vs_time_drift(dctx, targets, target_tiers, all_q4_tiers)  # 量化 D_space vs D_time。

    # 分别针对神经与 LightGBM 执行相对各自 Arm 2（纯本股三年）的双方向配对显著性检验。
    ref_own_q2 = res_q2["arm2_own_only_3y"]["daily"]  # 神经参照臂：纯本股三年。
    ref_lgb_own_q2 = res_q2["lgb_arm2_own_only_3y"]["daily"]  # 树参照臂：纯本股三年。
    paired_vs_own = {n: paired_bootstrap_test(res_q2[n]["daily"], ref_own_q2, n_resamples=1_000 if ctx.smoke else 10_000) for n in res_q2 if not n.startswith("lgb_") and n != "arm2_own_only_3y"}  # 神经检验。
    paired_lgb_vs_own = {n: paired_bootstrap_test(res_q2[n]["daily"], ref_lgb_own_q2, n_resamples=1_000 if ctx.smoke else 10_000) for n in res_q2 if n.startswith("lgb_") and n != "lgb_arm2_own_only_3y"}  # 树检验。

    report_md = "\n".join([  # 自动生成实验二双范式双方向 Markdown 报告。
        "# 实验二：空间-时间权衡（以空间换时间）与个股特质性实证报告（神经 + LightGBM 双范式）", "",  # 标题。
        f"- 基础架构与特征：`{arch}` + `LightGBM` @ `{fset}`；因果目标股数：{len(targets)}；2026 H1 自然冷启动新股数：{len(cold_start)}；共享/同伴臂随机种子数：{len(seeds)}",  # 实验规模。
        "- 纯净度保证：神经与 LightGBM 的 `Arm 2 (Own-Only-3Y)` 均独立使用目标股自身 3 年历史拟合专属标准化表与分时尺度",  # 纯净声明。
        f"- 特征空间分布距离实测：`D_time(PSI)={drift_probe['d_time_psi_mean']}` vs `D_space(PSI)={drift_probe['d_space_psi_mean']}`；`D_time(W1)={drift_probe['d_time_w1_mean']}` vs `D_space(W1)={drift_probe['d_space_w1_mean']}`", "",  # 漂移对比。
        format_dual_metric_table("200 目标股 — 2026 Q2 纯净验证期（含因果 TS P5-P1，双范式 14 臂与单种子）", res_q2, ref_name="arm2_own_only_3y"),  # Q2 主表。
        format_dual_metric_table("200 目标股 — 2026 H1 全期参考（双范式 14 臂与单种子）", res_h1, ref_name="arm2_own_only_3y"),  # H1 参考表。
    ])  # 完成报告文本。
    save_text_atomic(out_dir / "report.md", report_md)  # 原子保存报告。

    payload = {  # 汇总实验二完整 JSON 数据。
        "arch": arch, "feature_set": fset, "seeds": list(seeds), "target_count": len(targets), "target_codes": targets, "target_tiers": target_tiers,  # 因果样本定义。
        "cold_start_count": len(cold_start), "cold_start_codes": cold_start, "space_vs_time_drift": drift_probe,  # 冷启动与距离测量。
        "val_h1": res_h1, "val_q2": res_q2, "cold_start_eval": cold_eval,  # 评测结果。
        "paired_q2_vs_own_only": paired_vs_own, "paired_q2_lgb_vs_own_only": paired_lgb_vs_own,  # 双范式显著性检验。
    }  # 完成输出字典。
    save_json_atomic(summary_path, payload)  # 原子落盘。
    return payload  # 返回实验二结果。
