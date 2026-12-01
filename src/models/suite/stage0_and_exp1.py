"""Stage 0 按特征集对称超参校准与实验一（特征表示 × 模型家族全面对照）执行模块。

覆盖：
- Stage 0：六类参数化架构（含全特征线性基线 linear）与 LightGBM 在 raw6、derived10_v2 上分别对称校准（基于 val_tune）；
- Exp 1A：九项训练集数据驱动价格动量/反转基线（含 rev_vwc10 与 rev_jump1）校准与双方向评测；
- Exp 1B：7 架构（6 神经/线性 + LightGBM）× 2 主特征 × 3 种子广播训练与树训练；
- Exp 1C：derived8_legacy 桥接、5M 等样本神经对照、union16 并集（含 linear）与四组原生通道消融；
- Exp 1D：单遍全维双方向评测（val_h1 + 因果 TS P5-P1 val_q2 + 摩擦 + 区块自助法），按零污染 val_q2 在含 union16 全池中选冠军。
"""

from __future__ import annotations  # 启用现代类型注解。

from pathlib import Path  # 管理阶段目录与检查点路径。

import numpy as np  # 执行基线抽样与多种子指标均值聚合。

from src.data.metadata import Metadata  # 打开主线程只读元数据。
from src.features.derived import FeatureSetName  # 声明特征集字面量类型。
from src.models.architectures import (  # 复用五类规范神经架构列表。
    ALL_NEURAL_ARCHS,
    ArchName,
)
from src.models.baselines import (  # 复用七项价格基线与非负 Huber 斜率校准。
    ALL_BASELINES,  # 全部七项基线枚举。
    CalibratedBaseline,  # 校准后基线封装对象。
    fit_price_baseline,  # 在训练抽样上拟合分时非负斜率。
)  # 完成基线接口导入。
from src.models.lgbm import LGBMTrainConfig  # 树模型训练配置。
from src.models.metrics import (  # 复用评测选项、规格与配对显著性检验。
    EvalOptions,  # 单遍批量、摩擦与并发配置。
    PredictorSpec,  # 预测与纯排序回调规格。
    paired_bootstrap_test,  # 五日循环区块自助法与 Newey-West HAC 检验。
)  # 完成评测接口导入。
from src.models.suite.common import (  # 复用共享上下文、日期切分、缓存与报表工具。
    LGBMRunTask,  # 树模型断点续跑任务。
    SuiteContext,  # 全局运行上下文。
    cached_or_fit_lgbm,  # 断点续跑树训练入口。
    cached_or_fit_scales,  # 断点续跑尺度拟合入口。
    evaluate_h1_q2,  # 单遍同步产出 H1 与含因果切点的 Q2 评测。
    evaluate_with_causal_ts,  # 含先验因果切点的单遍双方向评测。
    format_dual_metric_table,  # 生成双方向 Markdown 对比表。
    load_json,  # 读取已缓存阶段结果。
    load_neural_spec,  # 安全重载神经模型评测规格。
    make_ensemble_spec,  # 构造零重复前向的多种子等权集成规格。
    make_lgbm_predictor,  # 封装树模型评测规格。
    save_json_atomic,  # 原子保存 JSON 摘要。
    save_text_atomic,  # 原子保存 Markdown 报告。
    val_date_partitions,  # 确定性构造 val_h1 / val_q1 / val_q2 / val_tune。
)  # 完成公共套件导入。
from src.models.trainer import (  # 复用统一标尺、广播训练与尺度拟合接口。
    CANONICAL_EVAL_SCALE,  # 跨窗口固定评估标尺（16.3853 bp）。
    NeuralRunSpec,  # 单模型运行规格。
    ScaleBundle,  # 冻结标准化表与分时收益尺度。
    ScaleFitOptions,  # 尺度拟合抽样选项。
    TrainConfig,  # 广播训练循环配置。
    TrainEnvironment,  # 训练与验证数据环境。
    _extract_labeled_group,  # 复用安全批量抽取用于基线斜率校准。
    fit_neural_group,  # 多模型 GPU 广播训练主入口。
)  # 完成训练器接口导入。

EXP1_SEEDS: tuple[int, ...] = (202601, 202602, 202603)  # 正式实验三随机种子。
_STAGE0_FSETS: tuple[FeatureSetName, ...] = ("raw6", "derived10_v2")  # Stage 0 分别对称校准的两套主特征集。
_NONLINEAR_ARCHS: tuple[ArchName, ...] = ("shallow_mlp", "res_mlp", "tcn16", "tcn32", "gru48")  # 五类非线性神经网络架构。
_LR_GRID: tuple[float, ...] = (3e-4, 1e-3, 3e-3)  # 六类参数化架构对称学习率扫描网格。
_LGB_GRID: tuple[tuple[int, int, float], ...] = (  # LightGBM 对称超参网格：(num_leaves, min_child_samples, lr)。
    (31, 1000, 0.03), (63, 500, 0.03), (127, 200, 0.03),  # 低步长三档树复杂度。
    (31, 1000, 0.05), (63, 500, 0.05), (127, 200, 0.05),  # 较快步长三档树复杂度。
)  # 完成树模型网格定义。

_V2_ABLATION_GROUPS: dict[str, tuple[int, ...]] = {  # derived10_v2 四组原生通道消融（不补零，直接缩减输入维）。
    "drop_price_mom": (5, 6, 7, 8, 9),  # 剔除价格形态与动量/反转组（通道 0..4）。
    "drop_volatility": (0, 1, 2, 3, 4, 7, 8, 9),  # 剔除波动率组（通道 5..6）。
    "drop_vol_price": (0, 1, 2, 3, 4, 5, 6),  # 剔除量价交互组（通道 7..9）。
    "only_price_mom": (0, 1, 2, 3, 4),  # 仅保留价格形态与动量/反转组（检验纯价极限）。
}  # 完成消融组索引定义。


def _calib_bucket(feature_set: FeatureSetName) -> str:  # 将特征集映射到 Stage 0 校准桶名。
    """raw6 使用自身校准桶，其余高维衍生与并集特征统一使用 derived10_v2 校准桶。"""
    return "raw6" if feature_set == "raw6" else "derived10_v2"  # 按维度与分布归类校准桶。


def lookup_neural_lr(hparams: dict, arch: ArchName, feature_set: FeatureSetName) -> float:  # 按架构与特征集查询锁定学习率。
    """优先从分特征集校准表 neural_best_lr_by_feature 读取，旧版摘要自动回退 neural_best_lr。"""
    by_fset = hparams.get("neural_best_lr_by_feature")  # 尝试读取新版分特征学习率表。
    bucket = _calib_bucket(feature_set)  # 定位对应校准桶。
    if isinstance(by_fset, dict) and bucket in by_fset and arch in by_fset[bucket]:  # 命中分特征学习率。
        return float(by_fset[bucket][arch])  # 返回该特征集专属学习率。
    return float(hparams["neural_best_lr"][arch])  # 兼容旧版单一学习率表。


def lookup_lgbm_hparams(hparams: dict, feature_set: FeatureSetName) -> dict:  # 按特征集查询锁定 LightGBM 超参。
    """优先从分特征集校准表 lgbm_best_by_feature 读取，旧版摘要自动回退 lgbm_best。"""
    by_fset = hparams.get("lgbm_best_by_feature")  # 尝试读取新版分特征树超参表。
    bucket = _calib_bucket(feature_set)  # 定位对应校准桶。
    if isinstance(by_fset, dict) and bucket in by_fset:  # 命中分特征树超参。
        return dict(by_fset[bucket])  # 返回副本防止调用方改写。
    return dict(hparams["lgbm_best"])  # 兼容旧版单一树超参。


def _fit_or_load_full_scales(ctx: SuiteContext, train_lib, metadata: Metadata, train_reqs: list[tuple[str, str]]) -> ScaleBundle:  # 拟合或重载 2023–2025 全期三套标准化表。
    """同时包含 raw6、derived10_v2 与 derived8_legacy，供 Stage 0 与 Exp 1 全程复用。"""
    scale_path = ctx.output_root / "scales" / "train_3y_scales.npz"  # 固定尺度归档路径。
    opts = ScaleFitOptions(  # 冒烟与正式模式仅抽样股票日上限不同。
        max_stock_days=128 if ctx.smoke else 12_288,  # 正式抽样 12,288 个股票日。
        seed=20261127, include_derived_v2=True, include_derived_legacy=True, workers=ctx.extract_workers,  # 固定种子与三套表。
    )  # 完成拟合选项。
    return cached_or_fit_scales(scale_path, train_lib, metadata, train_reqs, options=opts)  # 缓存复用或新建。


def _run_missing_broadcast(  # 过滤掉已存在检查点的规格，仅对未完成任务运行 GPU 广播训练。
    specs: list[NeuralRunSpec],  # 本组候选训练规格。
    scales: ScaleBundle,  # 冻结标准化表与分时尺度。
    env: TrainEnvironment,  # 训练与验证只读环境。
    val_tune_days: tuple[str, ...],  # 早停验证日期。
    config: TrainConfig,  # 训练步数、批量与并行配置。
    *,  # 跨组早停缓冲通过关键字传入。
    val_buf_cache: dict[str, tuple] | None = None,  # 可选共享 12 日早停缓冲，避免重复抽取。
) -> dict[str, dict]:  # 返回新训练结果的序列化字典（已完成项标记 reused）。
    """按特征集聚拢并每组最多同时广播 12 个模型，支持任意中断后零重复续跑。"""
    out: dict[str, dict] = {}  # 汇总结果。
    pending = sorted((s for s in specs if not s.save_path.is_file()), key=lambda s: s.feature_set)  # 同特征聚拢减少重复变换。
    for s in specs:  # 记录已跳过复用的检查点。
        if s.save_path.is_file():  # 已有完整原子落盘文件。
            out[s.name] = {"reused": True, "checkpoint_path": str(s.save_path)}  # 标注断点复用。
    shared_cache = val_buf_cache if val_buf_cache is not None else ({} if (val_tune_days and len(val_tune_days) <= 12) else None)  # 本批跨 chunk 复用早停缓冲。
    chunk_size = 12  # 每组最多同时广播 12 个同特征模型，充分利用 32GB 显存与单次特征变换。
    for start in range(0, len(pending), chunk_size):  # 分批提交广播组。
        group = pending[start : start + chunk_size]  # 切出当前批次模型。
        res = fit_neural_group(group, scales, env, val_tune_days=val_tune_days, eval_scale=CANONICAL_EVAL_SCALE, config=config, val_buf_cache=shared_cache)  # 执行广播训练。
        for name, item in res.items():  # 记录新完成模型摘要。
            out[name] = item.to_dict()  # 转为可序列化字典。
    return out  # 返回全组状态。


def _sweep_stage0_fset(  # 在单一特征集上执行全部参数化架构与 LightGBM 的对称 Stage 0 超参扫描。
    ctx: SuiteContext,  # 全局上下文。
    fset: FeatureSetName,  # 目标校准特征集（raw6 或 derived10_v2）。
    scales: ScaleBundle,  # 全期标准化表与分时尺度。
    env: TrainEnvironment,  # 训练与验证数据环境。
    val_tune_days: tuple[str, ...],  # 12 日早停校准日期。
    *,  # 缓存与输出根目录通过关键字传入。
    out_dir: Path,  # Stage 0 输出目录。
    val_cache: dict[str, tuple],  # 跨特征集复用的早停验证缓冲。
) -> tuple[dict[str, float], dict, dict, dict, dict]:  # 返回 (best_lrs, neural_table, lgb_best, lgb_table, neural_logs)。
    """确保 raw6 与 derived10_v2 各自独立选出最优学习率与树复杂度，消除跨维度超参失配。"""
    lr_grid = (1e-3, 3e-3) if ctx.smoke else _LR_GRID  # 冒烟模式测两档学习率。
    sweep_cfg = TrainConfig(  # 对称 4,000 步扫描配置（冒烟模式 8 步）。
        max_steps=8 if ctx.smoke else 4_000, warmup_steps=2 if ctx.smoke else 300,  # 步数与预热。
        batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 批与组大小。
        eval_every=4 if ctx.smoke else 1_000, extract_workers=ctx.extract_workers,  # 早停频率与并发。
        prefetch_batches=2 if ctx.smoke else 4, device=ctx.device,  # 预取深度与设备。
    )  # 完成神经扫描配置。
    specs = [  # 为六类参数化架构 × 每档学习率构造对称扫描规格。
        NeuralRunSpec(  # 在当前特征集与统一种子下公平比选。
            name=f"{fset}__{arch}_lr_{lr:.0e}", arch=arch, feature_set=fset, lr=lr, seed=202600,  # 统一种子。
            save_path=out_dir / "neural" / f"{fset}__{arch}_lr_{lr:.0e}.pt",  # 检查点路径。
        )  # 完成单规格。
        for arch in ALL_NEURAL_ARCHS for lr in lr_grid  # 覆盖全部六架构与全部学习率。
    ]  # 形成扫描任务表。
    neural_logs = _run_missing_broadcast(specs, scales, env, val_tune_days, sweep_cfg, val_buf_cache=val_cache)  # 广播执行扫描。

    need_eval = [s for s in specs if neural_logs.get(s.name, {}).get("best_val_huber") is None]  # 仅对断点复用的检查点补评。
    nn_eval = (  # 按需单遍补评缺失分数。
        evaluate_with_causal_ts({s.name: load_neural_spec(s.save_path, feature_set=fset, tables=scales.tables, device=ctx.device) for s in need_eval}, env.val_library, env.metadata, val_tune_days, options=EvalOptions(workers=ctx.extract_workers))  # 仅评缺项。
        if need_eval else {}  # 全部新训则零开销跳过。
    )  # 取得补评结果。
    best_lrs: dict[str, float] = {}  # 保存每个架构在本特征集的最优学习率。
    neural_table: dict[str, dict] = {}  # 保存完整扫描记录供审计。
    for arch in ALL_NEURAL_ARCHS:  # 逐架构挑最低 Huber_uni。
        cands = []  # 收集本架构各学习率三项核心指标。
        for lr in lr_grid:  # 逐档汇总。
            tag = f"{fset}__{arch}_lr_{lr:.0e}"  # 对应运行名。
            if tag in nn_eval:  # 取补评结果。
                sm = nn_eval[tag]["summary"]  # 汇总字典。
                row = {"huber_uni": sm["huber_uni"], "cs_rank_ic": sm["cs_rank_ic"], "ts_rank_ic": sm["ts_rank_ic"]}  # 统一字段。
            else:  # 直接取广播早停记录的严格同口径指标。
                lg = neural_logs[tag]  # 训练日志。
                row = {"huber_uni": lg["best_val_huber"], "cs_rank_ic": lg["best_val_cs_ic"], "ts_rank_ic": lg["best_val_ts_ic"]}  # 统一字段。
            cands.append((lr, row))  # 记入候选。
        best_lr, _ = min(cands, key=lambda pair: pair[1]["huber_uni"])  # 按最低统一 Huber 选择。
        best_lrs[arch] = float(best_lr)  # 记录锁定学习率。
        neural_table[arch] = {f"{lr:.0e}": row for lr, row in cands}  # 留存明细。

    lgb_grid = _LGB_GRID[:2] if ctx.smoke else _LGB_GRID  # 冒烟测两档配置。
    lgb_specs: dict[str, PredictorSpec] = {}  # 收集树候选用于单遍 val_tune 评测。
    lgb_meta: dict[str, dict] = {}  # 保存每档配置与最优树数。
    for leaves, min_child, lr in lgb_grid:  # 遍历树模型网格。
        tag = f"{fset}__lgb_l{leaves}_m{min_child}_lr{lr:.2f}"  # 生成唯一配置代号。
        lcfg = LGBMTrainConfig(  # 构造对应配置。
            feature_set=fset, learning_rate=lr, num_leaves=leaves, min_child_samples=min_child,  # 网格参数。
            num_boost_round=30 if ctx.smoke else 800, early_stopping_rounds=10 if ctx.smoke else 40,  # 迭代与早停。
            num_threads=ctx.lgbm_threads, seed=202600,  # 线程与种子。
        )  # 完成配置。
        task = LGBMRunTask(  # 组装断点续跑树任务。
            save_dir=out_dir / "lgbm" / tag, config=lcfg, train_stock_days=env.train_requests, scales=scales,  # 路径与数据。
            max_train_rows=4_000 if ctx.smoke else 2_000_000, val_tune_days=val_tune_days, max_val_rows=1_500 if ctx.smoke else 500_000,  # 抽样上限。
        )  # 完成任务。
        model_lgb, tabs_lgb, info = cached_or_fit_lgbm(task, env.train_library, env.val_library, env.metadata, workers=ctx.extract_workers)  # 执行或复用。
        lgb_specs[tag] = make_lgbm_predictor(model_lgb, tabs_lgb, num_threads=ctx.lgbm_threads)  # 登记单遍评测回调。
        lgb_meta[tag] = {"num_leaves": leaves, "min_child_samples": min_child, "learning_rate": lr, "best_iteration": info["best_iteration"]}  # 记录配置与树数。

    lgb_eval = evaluate_with_causal_ts(lgb_specs, env.val_library, env.metadata, val_tune_days, options=EvalOptions(workers=ctx.extract_workers))  # 统一标尺评估树网格。
    best_tag = min(lgb_specs, key=lambda t: lgb_eval[t]["summary"]["huber_uni"])  # 按最低统一 Huber 选出最优树配置。
    lgb_table = {t: {**lgb_meta[t], "huber_uni": lgb_eval[t]["summary"]["huber_uni"], "cs_rank_ic": lgb_eval[t]["summary"]["cs_rank_ic"], "ts_rank_ic": lgb_eval[t]["summary"]["ts_rank_ic"]} for t in lgb_specs}  # 整理树扫描表。
    return best_lrs, neural_table, lgb_meta[best_tag], lgb_table, neural_logs  # 返回本特征集完整校准结果。


def run_stage0(ctx: SuiteContext) -> dict:  # 执行 Stage 0：在 raw6 与 derived10_v2 上分别做对称超参校准。
    """将选定的分特征集最优学习率与 LightGBM 超参写入 stage0/calibrated_hparams.json。"""
    out_dir = ctx.output_root / "stage0"  # Stage 0 输出目录。
    summary_path = out_dir / "calibrated_hparams.json"  # 最终校准配置文件路径。
    if summary_path.is_file():  # 断点续跑：已完成直接返回。
        return load_json(summary_path)  # 返回已冻结超参。

    train_lib = ctx.open_library("train")  # 打开三年训练集缓存。
    val_lib = ctx.open_library("validation")  # 打开 2026 H1 验证集缓存。
    parts = val_date_partitions(val_lib, smoke=ctx.smoke)  # 构造确定性 val_tune 日期。
    train_reqs = list(train_lib.cached_stock_days())  # 枚举三年训练股票日。

    best_lrs_by_fset: dict[str, dict[str, float]] = {}  # 各特征集最优神经学习率。
    lgb_best_by_fset: dict[str, dict] = {}  # 各特征集最优树超参。
    neural_sweep_by_fset: dict[str, dict] = {}  # 各特征集神经扫描审计明细。
    lgb_sweep_by_fset: dict[str, dict] = {}  # 各特征集树扫描审计明细。
    all_nn_logs: dict[str, dict] = {}  # 合并训练日志。

    with ctx.open_metadata() as meta:  # 主线程独占元数据句柄。
        scales = _fit_or_load_full_scales(ctx, train_lib, meta, train_reqs)  # 拟合或复用全期标准化表。
        env = TrainEnvironment(train_lib, val_lib, meta, train_reqs, metadata_path=ctx.metadata_path)  # 构造带异步预取的训练环境。
        val_cache: dict[str, tuple] = {}  # 跨 raw6 与 derived10_v2 共享 12 日早停原始缓冲。
        for fset in _STAGE0_FSETS:  # 分别在 raw6 与 derived10_v2 上对称校准。
            b_lrs, nn_tab, b_lgb, lgb_tab, nn_logs = _sweep_stage0_fset(ctx, fset, scales, env, parts.val_tune, out_dir=out_dir, val_cache=val_cache)  # 执行单特征集校准。
            best_lrs_by_fset[fset] = b_lrs  # 登记该特征集锁定学习率。
            lgb_best_by_fset[fset] = b_lgb  # 登记该特征集锁定树超参。
            neural_sweep_by_fset[fset] = nn_tab  # 登记神经扫描表。
            lgb_sweep_by_fset[fset] = lgb_tab  # 登记树扫描表。
            all_nn_logs.update(nn_logs)  # 合并训练日志。
        val_cache.clear()  # 校准完成立即释放早停缓存。

    payload = {  # 组装冻结的超参校准配置（同时保留顶层兼容字段指向 derived10_v2）。
        "eval_scale": CANONICAL_EVAL_SCALE, "val_tune_days": list(parts.val_tune),  # 校准口径信息。
        "neural_best_lr_by_feature": best_lrs_by_fset, "lgbm_best_by_feature": lgb_best_by_fset,  # 分特征集锁定超参。
        "neural_best_lr": best_lrs_by_fset["derived10_v2"], "lgbm_best": lgb_best_by_fset["derived10_v2"],  # 向后兼容默认字段。
        "neural_sweep": neural_sweep_by_fset, "lgbm_sweep": lgb_sweep_by_fset, "neural_train_logs": all_nn_logs,  # 审计明细。
    }  # 完成字典。
    save_json_atomic(summary_path, payload)  # 原子落盘 Stage 0 配置。
    return payload  # 返回已冻结超参。


def _calibrate_baselines(  # 拟合或重载全部七项价格动量/反转基线的分时非负斜率。
    cache_path: Path,  # 基线斜率归档路径。
    train_lib,  # 训练行情库。
    meta: Metadata,  # 主线程元数据。
    train_reqs: list[tuple[str, str]],  # 训练股票日。
    scales: ScaleBundle,  # 冻结分时收益尺度。
    *,  # 冒烟开关与并发通过关键字传入。
    smoke: bool,  # 是否冒烟规模。
    workers: int,  # 并行抽取线程数。
) -> dict[str, CalibratedBaseline]:  # 返回七项校准基线字典。
    """一次性抽取训练抽样股票日，同批拟合全部七项基线的分时非负 Huber 斜率。"""
    if cache_path.is_file():  # 命中缓存直接恢复。
        with np.load(cache_path, allow_pickle=False) as data:  # 安全加载纯浮点数组。
            return {  # 逐项恢复 CalibratedBaseline。
                kind: CalibratedBaseline(kind=kind, slopes=data[f"{kind}_slopes"].astype(np.float32), global_slope=float(data[f"{kind}_global"]))  # 重建对象。
                for kind in ALL_BASELINES  # 遍历全部七基线。
            }  # 返回恢复字典。
    rng = np.random.default_rng(20261128)  # 独立固定基线抽样种子。
    k = min(len(train_reqs), 96 if smoke else 6_000)  # 正式抽取 6,000 个训练股票日（约 90 万样本）。
    idx = rng.choice(len(train_reqs), size=k, replace=False)  # 无放回均匀抽样。
    chosen = [train_reqs[int(i)] for i in idx]  # 构造抽样清单。
    batches: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []  # 缓存在内存中复用给 7 个基线。
    for start in range(0, len(chosen), 256):  # 分组并行抽取。
        raw6, mins, ys = _extract_labeled_group(train_lib, meta, chosen[start : start + 256], workers=workers)  # 抽取有效标签样本。
        if len(mins):  # 仅保留非空批次。
            batches.append((raw6, mins, ys))  # 存入共用批次列表。
    fitted = {kind: fit_price_baseline(kind, batches, minute_return_scales=scales.minute_return_scales) for kind in ALL_BASELINES}  # 逐项拟合斜率。
    payload: dict[str, np.ndarray] = {}  # 准备原子保存。
    for kind, obj in fitted.items():  # 展开斜率数组。
        payload[f"{kind}_slopes"] = obj.slopes  # 保存 1440 槽斜率表。
        payload[f"{kind}_global"] = np.asarray(obj.global_slope, dtype=np.float64)  # 保存全局回退斜率。
    cache_path.parent.mkdir(parents=True, exist_ok=True)  # 确保目录存在。
    tmp = cache_path.with_suffix(".tmp.npz")  # 临时归档名。
    np.savez(tmp, **payload)  # 落盘。
    tmp.replace(cache_path)  # 原子发布。
    return fitted  # 返回七项基线字典。


def _aggregate_seed_summaries(reports: dict[str, dict], seed_names: list[str]) -> dict:  # 跨随机种子汇总关键指标均值与标准差。
    """对多种子同一配置的指标计算均值与样本标准差，兼顾 CS 与 TS 双方向。"""
    keys = ("huber_uni", "cs_rank_ic", "cs_icir_daily", "d10_minus_d1_bp", "top1_bp", "ts_rank_ic", "ts_icir_daily", "ts_p5_minus_p1_bp")  # 关键双方向指标。
    out: dict[str, dict[str, float | None]] = {}  # 存储均值与标准差。
    for k in keys:  # 逐指标汇总。
        vals = [reports[n]["summary"][k] for n in seed_names if reports[n]["summary"][k] is not None]  # 提取非空值。
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0} if vals else {"mean": None, "std": None}  # 汇总统计。
    return out  # 返回多种子统计。


_UNION16_ARCHS: tuple[ArchName, ...] = ALL_NEURAL_ARCHS  # 全部六类参数化架构均跑 union16，消除架构遗漏。
_CTRL5M_ARCHS: tuple[ArchName, ...] = ("tcn16", "tcn32", "res_mlp", "gru48")  # 四大主力深层架构均跑 5M 等样本对照。
_ABLATION_ARCHS: tuple[ArchName, ...] = ("tcn16", "tcn32", "res_mlp")  # 三大核心架构均跑 3 种子通道消融。


def _build_exp1_specs(out_dir: Path, hparams: dict, seeds: tuple[int, ...]) -> tuple[list[NeuralRunSpec], list[NeuralRunSpec], list[NeuralRunSpec]]:  # 构造 Exp 1 全部参数化模型运行规格。
    """依次返回 (主矩阵与桥接与全架构并集规格, 四主力 5M 等样本对照规格, 三种子原生通道消融规格)。"""
    main_specs: list[NeuralRunSpec] = []  # 12,000 步全量训练组。
    for arch in ALL_NEURAL_ARCHS:  # 主矩阵：6 架构（含 linear）× 3 正式特征（raw6/derived10_v2/union16）× 种子。
        for fset in ("raw6", "derived10_v2", "union16"):  # 全对称覆盖全部三套正式特征。
            lr = lookup_neural_lr(hparams, arch, fset)  # 查询该特征集校准学习率。
            for sd in seeds:  # 多种子独立初始化。
                name = f"{arch}__{fset}__s{sd}"  # 规范命名。
                main_specs.append(NeuralRunSpec(name=name, arch=arch, feature_set=fset, lr=lr, seed=sd, save_path=out_dir / "ckpt" / f"{name}.pt"))  # 添加规格。
    for arch in ("tcn16", "tcn32", "res_mlp"):  # 旧版 derived8_legacy 桥接对照（三主力 × 多种子）。
        lr = lookup_neural_lr(hparams, arch, "derived8_legacy")  # 查询衍生特征桶学习率。
        for sd in seeds:  # 相同多种子。
            name = f"{arch}__derived8_legacy__s{sd}"  # 桥接命名。
            main_specs.append(NeuralRunSpec(name=name, arch=arch, feature_set="derived8_legacy", lr=lr, seed=sd, save_path=out_dir / "ckpt" / f"{name}.pt"))  # 添加桥接。
    ctrl_5m = [  # 5M 等样本对照：四大深层主力与 LightGBM 精确对齐 500 万样本量（2,442 步 × 2,048）。
        NeuralRunSpec(name=f"{arch}__derived10_v2_5m__s{sd}", arch=arch, feature_set="derived10_v2", lr=lookup_neural_lr(hparams, arch, "derived10_v2"), seed=sd, save_path=out_dir / "ckpt" / f"{arch}__derived10_v2_5m__s{sd}.pt")  # 等样本规格。
        for arch in _CTRL5M_ARCHS for sd in seeds  # 四大主力 × 多种子。
    ]  # 完成等样本规格。
    ablation = [  # 四组语义通道消融（三核心架构 × 多种子，原生通道维不补零）。
        NeuralRunSpec(name=f"{arch}__v2_{gname}__s{sd}", arch=arch, feature_set="derived10_v2", lr=lookup_neural_lr(hparams, arch, "derived10_v2"), seed=sd, channel_indices=cols, save_path=out_dir / "ckpt" / f"{arch}__v2_{gname}__s{sd}.pt")  # 消融规格。
        for arch in _ABLATION_ARCHS for gname, cols in _V2_ABLATION_GROUPS.items() for sd in seeds  # 全多种子消融。
    ]  # 完成消融规格。
    return main_specs, ctrl_5m, ablation  # 返回三类规格列表。


def _register_exp1_ensembles(all_specs: dict[str, PredictorSpec], seeds: tuple[int, ...]) -> list[str]:  # 为全部多种子组自动注册零开销等权集成规格。
    """当 seeds 不少于 2 个时，按前缀自动聚合全部神经、5M、消融与 LightGBM 多种子组并返回集成键列表。"""
    if len(seeds) < 2:  # 单种子冒烟无需集成。
        return []  # 返回空列表。
    by_prefix: dict[str, list[str]] = {}  # 按去除 __s<seed> 后的模型组前缀归类。
    suffix_set = {f"__s{sd}" for sd in seeds}  # 合法种子后缀集合。
    for name in list(all_specs.keys()):  # 扫描所有已注册单种子模型。
        for suf in suffix_set:  # 匹配后缀。
            if name.endswith(suf):  # 命中多种子成员。
                by_prefix.setdefault(name[: -len(suf)], []).append(name)  # 归入对应前缀组。
                break  # 跳出后缀循环。
    ens_names: list[str] = []  # 记录新增集成键名。
    for prefix, members in by_prefix.items():  # 仅对完整凑齐全部种子的组注册集成。
        if len(members) == len(seeds):  # 成员齐全。
            ens_key = f"{prefix}__ens"  # 规范集成名。
            all_specs[ens_key] = make_ensemble_spec(sorted(members))  # 注册零额外前向等权集成。
            ens_names.append(ens_key)  # 记入集成列表。
    return ens_names  # 返回全部集成名。


def _summarize_exp1_winners(eval_h1: dict, eval_q2: dict, seeds: tuple[int, ...], out_dir: Path) -> tuple[dict, dict, dict]:  # 汇总全部多种子组（含均值±标准差与集成）并按零污染 val_q2 选出神经与线性冠军。
    """冠军竞选完整覆盖全部六架构 × raw6/derived10_v2/union16，同时保存多种子等权集成指标。"""
    seed_groups: dict[str, dict] = {}  # 按 (架构, 特征集) 汇总多种子 H1 与 Q2 指标。
    combos: list[tuple[str, FeatureSetName]] = [(a, f) for a in ALL_NEURAL_ARCHS for f in ("raw6", "derived10_v2", "union16")]  # 全主矩阵与全架构 union16。
    combos.extend([(a, "derived8_legacy") for a in ("tcn16", "tcn32", "res_mlp")])  # 纳入旧版桥接组合。
    for arch, fset in combos:  # 汇总每组参数化模型多种子统计与集成指标。
        key = f"{arch}__{fset}"  # 组键。
        names = [f"{key}__s{sd}" for sd in seeds]  # 对应多种子键。
        if all(n in eval_h1 and n in eval_q2 for n in names):  # 仅对已完整运行的组合汇总。
            ens_key = f"{key}__ens"  # 对应等权集成键。
            seed_groups[key] = {  # 同时保存单种子均值±标准差与等权集成摘要。
                "val_h1": _aggregate_seed_summaries(eval_h1, names), "val_q2": _aggregate_seed_summaries(eval_q2, names),  # 多种子分布统计。
                "val_h1_ens": eval_h1[ens_key]["summary"] if ens_key in eval_h1 else None,  # H1 集成摘要。
                "val_q2_ens": eval_q2[ens_key]["summary"] if ens_key in eval_q2 else None,  # Q2 集成摘要。
                "members": names,  # 成员列表。
            }  # 完成单组汇总。
    for fset in ("raw6", "derived10_v2", "derived8_legacy", "union16"):  # 汇总 LightGBM 多种子统计与集成。
        key = f"lgbm__{fset}"  # 树组键。
        names = [f"{key}__s{sd}" for sd in seeds]  # 树多种子名。
        ens_key = f"{key}__ens"  # 树等权集成键。
        seed_groups[key] = {  # 保存树多种子分布与集成摘要。
            "val_h1": _aggregate_seed_summaries(eval_h1, names), "val_q2": _aggregate_seed_summaries(eval_q2, names),  # 多种子统计。
            "val_h1_ens": eval_h1[ens_key]["summary"] if ens_key in eval_h1 else None,  # H1 树集成。
            "val_q2_ens": eval_q2[ens_key]["summary"] if ens_key in eval_q2 else None,  # Q2 树集成。
            "members": names,  # 成员列表。
        }  # 完成树汇总。

    def _pick_best(archs: tuple[ArchName, ...], fallback: tuple[ArchName, FeatureSetName]) -> dict:  # 在候选架构 × 全部正式特征中按零污染 val_q2 挑冠军。
        best_key: tuple[ArchName, FeatureSetName] = fallback  # 回退冠军。
        best_q2 = float("inf")  # 追踪 val_q2 最小统一 Huber。
        for arch in archs:  # 遍历目标架构集合。
            for fset in ("raw6", "derived10_v2", "union16"):  # 完整覆盖三套正式特征（不含桥接旧版）。
                key = f"{arch}__{fset}"  # 组合键。
                if key not in seed_groups:  # 跳过未运行组合。
                    continue  # 下一特征。
                hq2 = seed_groups[key]["val_q2"]["huber_uni"]["mean"]  # 取零污染 Q2 多种子平均统一 Huber。
                if hq2 is not None and hq2 < best_q2:  # 刷新冠军。
                    best_q2 = float(hq2)  # 更新最低 Q2 损失。
                    best_key = (arch, fset)  # 更新冠军组合。
        w_arch, w_fset = best_key  # 解包优胜组合。
        s_q2 = seed_groups[f"{w_arch}__{w_fset}"]["val_q2"]  # 取出优胜组合 Q2 双方向指标。
        return {  # 组装标准化冠军字典供 Exp 2/3 与封存确认继承。
            "arch": w_arch, "feature_set": w_fset, "selection_split": "val_q2",  # 显式标明零污染选拔口径。
            "huber_uni": best_q2, "cs_rank_ic": s_q2["cs_rank_ic"]["mean"], "ts_rank_ic": s_q2["ts_rank_ic"]["mean"],  # 同步记录双方向 IC。
            "checkpoint": str(out_dir / "ckpt" / f"{w_arch}__{w_fset}__s{seeds[0]}.pt"),  # 主代表检查点路径。
            "checkpoints": [str(out_dir / "ckpt" / f"{w_arch}__{w_fset}__s{sd}.pt") for sd in seeds],  # 全部种子检查点列表。
        }  # 完成冠军字典。

    winner_nn = _pick_best(_NONLINEAR_ARCHS, ("tcn16", "derived10_v2"))  # 选出最佳非线性神经冠军。
    winner_lin = _pick_best(("linear",), ("linear", "derived10_v2"))  # 选出最佳全特征线性基线。
    return seed_groups, winner_nn, winner_lin  # 返回全组汇总与双冠军字典。


def run_exp1(ctx: SuiteContext) -> dict:  # 执行完整实验一并产出汇总 JSON 与 Markdown 报告。
    """涵盖 9 基线、含线性主矩阵、桥接、5M 等样本对照、union16、通道消融、滞后增益及零污染 val_q2 冠军选拔。"""
    out_dir = ctx.output_root / "exp1"  # 实验一产物目录。
    summary_path = out_dir / "summary.json"  # 最终汇总文件。
    if summary_path.is_file():  # 已完整运行则直接读取返回。
        return load_json(summary_path)  # 断点复用。

    hparams = run_stage0(ctx)  # 确保 Stage 0 已完成并取得分特征锁定超参。
    seeds = (EXP1_SEEDS[0],) if ctx.smoke else EXP1_SEEDS  # 冒烟跑 1 种子，正式跑 3 种子。

    train_lib = ctx.open_library("train")  # 打开训练缓存。
    val_lib = ctx.open_library("validation")  # 打开验证缓存。
    parts = val_date_partitions(val_lib, smoke=ctx.smoke)  # 构造验证日期切分。
    train_reqs = list(train_lib.cached_stock_days())  # 枚举三年训练股票日。

    with ctx.open_metadata() as meta:  # 主线程独占元数据句柄。
        scales = _fit_or_load_full_scales(ctx, train_lib, meta, train_reqs)  # 复用 Stage 0 拟合的冻结标准化表。
        env = TrainEnvironment(train_lib, val_lib, meta, train_reqs, metadata_path=ctx.metadata_path)  # 异步训练环境。
        baselines = _calibrate_baselines(out_dir / "baselines_slopes.npz", train_lib, meta, train_reqs, scales, smoke=ctx.smoke, workers=ctx.extract_workers)  # 校准九项基线。

        main_specs, ctrl_5m_specs, abl_specs = _build_exp1_specs(out_dir, hparams, seeds)  # 构造全部参数化模型规格。
        main_cfg = TrainConfig(  # 正式 12,000 步广播训练配置。
            max_steps=10 if ctx.smoke else 12_000, warmup_steps=2 if ctx.smoke else 500,  # 步数与预热。
            batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 批与组。
            eval_every=5 if ctx.smoke else 2_000, extract_workers=ctx.extract_workers,  # 早停频率与并发。
            prefetch_batches=2 if ctx.smoke else 4, device=ctx.device,  # 预取与设备。
        )  # 完成主训练配置。
        ctrl_cfg = TrainConfig(  # 5M 等样本对照配置（5,000,000 / 2,048 = 2,442 步）。
            max_steps=6 if ctx.smoke else 2_442, warmup_steps=2 if ctx.smoke else 200,  # 等样本步数。
            batch_size=512 if ctx.smoke else 2_048, stock_days_per_group=16 if ctx.smoke else 128,  # 对齐批大小。
            eval_every=3 if ctx.smoke else 610, extract_workers=ctx.extract_workers,  # 等距验证早停。
            prefetch_batches=2 if ctx.smoke else 4, device=ctx.device,  # 预取与设备。
        )  # 完成等样本配置。

        exp1_val_cache: dict[str, tuple] = {}  # 全实验一跨组复用 12 日早停缓冲，仅抽取一次。
        nn_logs = _run_missing_broadcast(main_specs + abl_specs, scales, env, parts.val_tune, main_cfg, val_buf_cache=exp1_val_cache)  # 训练主矩阵、桥接、并集与消融。
        nn_logs.update(_run_missing_broadcast(ctrl_5m_specs, scales, env, parts.val_tune, ctrl_cfg, val_buf_cache=exp1_val_cache))  # 复用同一早停缓冲训练 5M 等样本对照。
        del exp1_val_cache  # 神经训练完毕立即释放早停内存缓冲。

        # 训练全部 LightGBM 模型（raw6、derived10_v2、derived8_legacy、union16 × seeds），按特征集取校准树超参。
        lgb_specs_eval: dict[str, PredictorSpec] = {}  # 保存树模型推理规格。
        lgb_infos: dict[str, dict] = {}  # 保存树模型最优迭代与 30 分钟滞后增益。
        for fset in ("raw6", "derived10_v2", "derived8_legacy", "union16"):  # 覆盖全部四套特征。
            lgb_hp = lookup_lgbm_hparams(hparams, fset)  # 查询该特征集锁定的树超参。
            for sd in seeds:  # 多种子训练。
                tag = f"lgbm__{fset}__s{sd}"  # 统一命名。
                lcfg = LGBMTrainConfig(  # 应用 Stage 0 分特征锁定树超参。
                    feature_set=fset, learning_rate=float(lgb_hp["learning_rate"]), num_leaves=int(lgb_hp["num_leaves"]),  # 特征与树形。
                    min_child_samples=int(lgb_hp["min_child_samples"]), num_boost_round=40 if ctx.smoke else 1_200,  # 最大迭代数。
                    early_stopping_rounds=10 if ctx.smoke else 50, num_threads=ctx.lgbm_threads, seed=sd,  # 早停与种子。
                )  # 完成配置。
                task = LGBMRunTask(  # 构造 5M 样本树任务。
                    save_dir=out_dir / "lgbm" / tag, config=lcfg, train_stock_days=train_reqs, scales=scales,  # 路径与数据。
                    max_train_rows=4_000 if ctx.smoke else 5_000_000, val_tune_days=parts.val_tune, max_val_rows=1_500 if ctx.smoke else 800_000,  # 5M 训练与早停验证。
                )  # 完成任务。
                model_lgb, tabs_lgb, info = cached_or_fit_lgbm(task, train_lib, val_lib, meta, workers=ctx.extract_workers)  # 执行或复用。
                lgb_specs_eval[tag] = make_lgbm_predictor(model_lgb, tabs_lgb, num_threads=ctx.lgbm_threads)  # 登记评测回调。
                lgb_infos[tag] = info  # 登记树数与滞后增益。

        # 组装全部模型规格并在 val_h1（无因果切点）和 val_q2（含严格 Q1 先验因果切点与延迟/滑点摩擦）上单遍评测。
        all_specs: dict[str, PredictorSpec] = {}  # 汇总全部待测预测器。
        for kind, b_obj in baselines.items():  # 注册九项价格基线（排序与物理预测分离）。
            all_specs[f"base__{kind}"] = PredictorSpec(  # 绑定双回调。
                predict_fn=b_obj.predict_return, rank_fn=lambda raw6, mins, o=b_obj: o.predict_rank_score(raw6),  # 保留原始方向排序。
            )  # 注册完成。
        for s in main_specs + ctrl_5m_specs + abl_specs:  # 注册全部参数化模型检查点。
            all_specs[s.name] = load_neural_spec(s.save_path, feature_set=s.feature_set, tables=scales.tables, device=ctx.device, channel_indices=s.channel_indices)  # 重载权重。
        all_specs.update(lgb_specs_eval)  # 注册全部树模型。
        ens_names = _register_exp1_ensembles(all_specs, seeds)  # 零额外推理开销注册全部 3 种子等权集成。

        eval_h1, eval_q2 = evaluate_h1_q2(all_specs, val_lib, meta, parts, options=EvalOptions(workers=ctx.extract_workers, compute_friction=True))  # 单遍产出 H1 与 Q2。

    seed_groups, winner_nn, winner_lin = _summarize_exp1_winners(eval_h1, eval_q2, seeds, out_dir)  # 按零污染 val_q2（含 union16）选出冠军。
    ref_rev = eval_q2["base__rev_vwc10"]["daily"]  # 以训练集最强单因子 rev_vwc10 作严苛参照。
    ref_tcn_key = "tcn16__raw6__ens" if "tcn16__raw6__ens" in eval_q2 else f"tcn16__raw6__s{seeds[0]}"  # 正式 3 种子模式用等权集成对齐原始 TCN 对照。
    ref_tcn = eval_q2[ref_tcn_key]["daily"]  # 原始 TCN 逐日参照明细。
    paired_vs_rev = {n: paired_bootstrap_test(eval_q2[n]["daily"], ref_rev, n_resamples=1_000 if ctx.smoke else 10_000) for n in all_specs if n != "base__rev_vwc10"}  # 相对最强单因子检验。
    paired_vs_tcn = {n: paired_bootstrap_test(eval_q2[n]["daily"], ref_tcn, n_resamples=1_000 if ctx.smoke else 10_000) for n in all_specs if n != ref_tcn_key}  # 相对原 TCN 检验。

    report_md = "\n".join([  # 自动生成人类可读的双方向 Markdown 报告。
        "# 实验一：特征表示 × 模型家族全面对照报告", "",  # 标题。
        f"- 最佳神经组合（按零污染 `val_q2` 多种子平均统一 Huber，含 `union16` 竞选）：`{winner_nn['arch']}` + `{winner_nn['feature_set']}`（`Huber_uni={winner_nn['huber_uni']:.5f}`）",  # 神经冠军摘要。
        f"- 最佳全特征线性基线：`linear` + `{winner_lin['feature_set']}`（`Huber_uni={winner_lin['huber_uni']:.5f}`）", "",  # 线性基线摘要。
        format_dual_metric_table("2026 Q2 纯净验证期（主选模口径，含 Q1 先验严格因果 TS P5-P1，60 日）", eval_q2, ref_name="base__rev_vwc10"),  # Q2 主表。
        format_dual_metric_table("2026 H1 全验证期（全期参考，无半期切点，116 日）", eval_h1, ref_name="base__rev_vwc10"),  # H1 参考表。
    ])  # 完成报告文本。
    save_text_atomic(out_dir / "report.md", report_md)  # 落盘 Markdown 报告。

    payload = {  # 汇总全部结构化实验结果（保留完整 summary 与 daily 供后续统计）。
        "winner_neural": winner_nn, "winner_linear": winner_lin, "ensemble_models": ens_names,  # 供 Exp 2/3 与封存终测继承。
        "seeds": list(seeds), "seed_groups": seed_groups, "lgbm_info": lgb_infos, "neural_train_logs": nn_logs,  # 多种子与训练信息。
        "val_h1": eval_h1, "val_q2": eval_q2, "paired_q2_vs_rev_vwc10": paired_vs_rev, "paired_q2_vs_tcn16_raw6": paired_vs_tcn,  # 完整评测与显著性检验。
    }  # 完成输出负载。
    save_json_atomic(summary_path, payload)  # 原子落盘实验一总摘要。
    return payload  # 返回给后续实验复用。
