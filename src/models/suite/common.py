"""端到端实验套件的共享上下文、确定性日历切分、尺度缓存、树模型封装与统一评估工具。

所有阶段严格复用同一套只读缓存、统一评估标尺（16.3853 bp）、因果时序分位切点
以及原子 JSON/Markdown 落盘，支持断点续跑并在到达 sealed_test 前严禁打开测试集缓存。
"""

from __future__ import annotations  # 允许前向引用当前模块定义的数据类。

import gc  # 树模型训练后主动释放大型浮点矩阵以稳定内存峰值。
import json  # 原子读写阶段结果、超参配置与冻结协议。
from collections.abc import Iterable, Sequence  # 声明日期与股票日序列接口。
from dataclasses import dataclass  # 封装全局实验上下文与日期切分结构。
from hashlib import file_digest  # 流式计算检查点与标准化表的 SHA-256 校验值。
from pathlib import Path  # 统一管理缓存、元数据与输出目录路径。
from time import perf_counter  # 统计单次训练与评测耗时。

import numpy as np  # 执行等距抽样、日历切分与基线拟合数组操作。

from src.data.metadata import Metadata  # 读取股票日元数据。
from src.data.minutes import MinuteLibrary  # 读取只读股票日行情缓存。
from src.features.derived import (  # 复用特征集类型与标准化表变换接口。
    FeatureSetName,  # 限定合法特征集名。
    StandardizationTables,  # 冻结标准化查找表。
    apply_feature_transform,  # 树模型验证时与训练一致的前向变换。
)  # 完成衍生特征接口导入。
from src.features.samples import split_for  # 核对日期分集边界。
from src.models.architectures import (  # 复用神经模型检查点重载入口。
    load_neural_checkpoint,  # 载入已落盘神经网络检查点。
)  # 完成神经架构接口导入。
from src.models.lgbm import (  # 复用 LightGBM 训练、持久化、重载与增益汇总接口。
    LGBMReturnModel,  # 树模型封装对象。
    LGBMTrainConfig,  # 树模型超参数配置。
    fit_lgbm_model,  # 执行 Huber 树训练。
    load_lgbm_bundle,  # 校验 SHA-256 并安全重载树模型、表与元数据。
    save_lgbm_bundle,  # 落盘树模型与校验清单。
)  # 完成 LightGBM 接口导入。
from src.models.metrics import (  # 复用单遍多模型评测、因果切点与配对统计检验。
    EvalOptions,  # 批量、股票池过滤、摩擦开关与并发选项。
    PredictorSpec,  # 单模型预测与排序回调规格。
    evaluate_h1_and_q2_single_pass,  # 单遍扫完 Q1+Q2 同时生成 H1 与含因果切点的 Q2。
    evaluate_models_single_pass,  # 单遍读盘同时评测多个模型。
    fit_causal_ts_cutoffs_single_pass,  # 在严格先验窗口单遍拟合每只股票的 P20/40/60/80 切点。
    paired_bootstrap_test,  # 5 日循环区块自助法与 Newey-West HAC 检验。
)  # 完成评测接口导入。
from src.models.trainer import (  # 复用统一标尺、尺度拟合、推理回调与表格收集器。
    CANONICAL_EVAL_SCALE,  # 跨窗口固定评估标尺（16.3853 bp）。
    ScaleBundle,  # 冻结标准化表与分时收益尺度包。
    ScaleFitOptions,  # 尺度拟合抽样选项。
    SplitLibraryRouter,  # 跨 train/validation Q1 的安全只读路由器。
    TabularCollectOptions,  # 树模型样本收集选项。
    collect_lgbm_dataset,  # 收集预分配单精度树模型训练矩阵。
    fit_training_scales,  # 拟合当前训练窗口标准化表与标签尺度。
    open_metadata,  # 由清单 JSON 路径打开独立只读 Metadata。
    select_device,  # 解析并校验计算设备。
)  # 完成训练公共接口导入。


@dataclass(frozen=True)  # 集中管理整套基准实验的路径、设备、并发与冒烟模式开关。
class SuiteContext:
    """所有实验阶段共享同一个不可变上下文，避免路径或运行模式漂移。"""

    qlib_dir: Path  # 原始 Qlib 目录（云端纯缓存模式只需包含 calendars/1min.txt 与 instruments/all.txt）。
    cache_root: Path  # 股票日缓存根目录（下含 train、validation、test 子目录）。
    metadata_path: Path  # 固定元数据清单 metadata.json 路径。
    output_root: Path  # 本次实验输出根目录（保存各阶段检查点、摘要 JSON 与 Markdown 报告）。
    verify_cache_source: bool = True  # 云端无 features/ 目录时由 --trust-cache-manifest 设为 False。
    device: str = "auto"  # PyTorch 计算设备（auto/cuda/mps/cpu）。
    extract_workers: int = 4  # CPU 并行采样缓存窗口线程数。
    lgbm_threads: int = 8  # LightGBM OpenMP 并行线程数。
    smoke: bool = False  # 为 True 时使用极小步数与日期切片执行端到端冒烟验收。

    def open_library(self, split: str) -> MinuteLibrary:  # 按分集名称打开对应只读股票日缓存行情库。
        """split 取 train、validation 或 test；test 仅允许由 run_sealed_test 调用。"""
        if split not in ("train", "validation", "test"):  # 拒绝未知分集名称。
            raise ValueError(f"不支持的数据分集：{split!r}")  # 报出非法分集。
        return MinuteLibrary(  # 绑定对应分集缓存并传递校验策略。
            self.qlib_dir,  # 提供日历与证券覆盖范围。
            stock_day_cache=self.cache_root / split,  # 指向目标分集缓存目录。
            verify_cache_source=self.verify_cache_source,  # 按部署环境决定是否校验原始二进制字段。
        )  # 返回已就绪行情库。

    def open_metadata(self) -> Metadata:  # 打开当前实验上下文关联的只读股票日元数据。
        """返回支持 with 上下文的 Metadata 实例。"""
        return open_metadata(self.metadata_path)  # 按清单路径及其父目录加载元数据。


@dataclass(frozen=True)  # 保存 2026 H1 验证集的确定性日期子集划分。
class ValPartitions:
    """严格区分 Q1 调参早停集（val_tune）、Q1 其余日、完整 H1 与纯 Q2 验证集。"""

    val_h1: tuple[str, ...]  # 全部 2026 H1 验证日（正式 116 日）。
    val_q1: tuple[str, ...]  # 2026 Q1 验证日（<= 2026-03-31，正式 56 日）。
    val_q2: tuple[str, ...]  # 2026 Q2 验证日（>= 2026-04-01，正式 60 日，用于因果 TS P5-P1 与 Exp 3C）。
    val_tune: tuple[str, ...]  # 从 Q1 等距抽取的 12 日（冒烟模式取 2 日），专供早停与超参校准。
    val_h1_notune: tuple[str, ...]  # 剔除 val_tune 后的纯样本外 H1 验证日。


def val_date_partitions(val_library: MinuteLibrary, *, smoke: bool = False) -> ValPartitions:  # 由验证缓存确定性构造全部验证日期子集。
    """不依赖随机种子；等距抽样确保 val_tune 均匀覆盖 2026 Q1 全部月份与波动状态。"""
    days = sorted({day for _, day in val_library.cached_stock_days() if split_for(day) == "validation"})  # 枚举全部验证日。
    if not days:  # 拒绝空验证缓存。
        raise ValueError("验证缓存中未找到任何 validation 交易日")  # 立刻报出空缓存。
    q1 = [d for d in days if d <= "2026-03-31"]  # 划分一季度验证日。
    q2 = [d for d in days if d >= "2026-04-01"]  # 划分二季度验证日。
    if smoke:  # 冒烟模式取前 4 个 Q1 日与前 3 个 Q2 日，总耗时控制在分钟级。
        q1 = q1[:4]  # 保留 4 个 Q1 交易日。
        q2 = q2[:3]  # 保留 3 个 Q2 交易日。
        days = q1 + q2  # 合并冒烟全验证期。
        tune = tuple(q1[:2])  # 取前 2 日作冒烟早停集。
    else:  # 正式模式从 2026 Q1 均匀等距抽取 12 日作为 val_tune。
        k = min(12, len(q1))  # 固定 12 个等距早停日。
        idx = np.linspace(0, len(q1) - 1, num=k, dtype=int)  # 均匀跨越整季度。
        tune = tuple(q1[int(i)] for i in idx)  # 锁定确定性日期列表。
    tune_set = set(tune)  # 构造集合加速排除。
    notune = tuple(d for d in days if d not in tune_set)  # 纯样本外 H1 日集合。
    return ValPartitions(val_h1=tuple(days), val_q1=tuple(q1), val_q2=tuple(q2), val_tune=tune, val_h1_notune=notune)  # 返回不可变切分对象。


def sha256_file(path: Path) -> str:  # 流式计算磁盘文件的 SHA-256 十六进制摘要。
    """用于冻结测试协议前锁定每个模型检查点与标准化表，防止任何事后篡改。"""
    with path.open("rb") as stream:  # 流式读取大文件避免峰值内存占用。
        return file_digest(stream, "sha256").hexdigest()  # 返回 64 位十六进制摘要。


def save_json_atomic(path: Path, payload: dict | list) -> None:  # 原子落盘 UTF-8 JSON 文件。
    """先写入 .tmp 再原子替换，确保断点续跑绝不会读到写了一半的损坏文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录。
    tmp = path.with_suffix(path.suffix + ".tmp")  # 同目录临时文件保证同文件系统原子重命名。
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 写出缩进可读文本。
    tmp.replace(path)  # 原子发布正式文件。


def load_json(path: Path) -> dict:  # 读取 UTF-8 JSON 字典文件。
    """文件不存在或格式损坏时直接向调用方抛出异常。"""
    return json.loads(path.read_text(encoding="utf-8"))  # 解析并返回字典。


def save_text_atomic(path: Path, text: str) -> None:  # 原子落盘 Markdown 或文本报告。
    """先写临时文件再替换目标文件，保证报告完整性。"""
    path.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录。
    tmp = path.with_suffix(path.suffix + ".tmp")  # 同目录临时路径。
    tmp.write_text(text, encoding="utf-8")  # 写入完整文本内容。
    tmp.replace(path)  # 原子发布。


def cached_or_fit_scales(  # 若目标路径已存在则直接重载冻结尺度包，否则拟合后原子落盘。
    cache_path: Path,  # 尺度包 .npz 归档目标路径。
    library: MinuteLibrary | SplitLibraryRouter,  # 当前训练窗口对应的只读行情库。
    metadata: Metadata,  # 主线程元数据读取器。
    stock_days: Sequence[tuple[str, str]],  # 当前训练窗口内的股票日清单。
    *,  # 拟合选项通过关键字传入。
    options: ScaleFitOptions,  # 抽样上限、种子、衍生版本、权重与线程配置。
) -> ScaleBundle:  # 返回就绪的 ScaleBundle。
    """实现尺度拟合步骤的断点续跑，避免重复扫描 12,288 个股票日。"""
    if cache_path.is_file():  # 已有完整落盘文件则直接重载。
        return ScaleBundle.load_npz(cache_path)  # 秒级恢复冻结表。
    bundle = fit_training_scales(library, metadata, stock_days, options=options)  # 首次运行执行两遍流式拟合。
    bundle.save_npz(cache_path)  # 原子写入磁盘供后续阶段复用。
    return bundle  # 返回新拟合尺度包。


def make_lgbm_predictor(  # 将已加载 LightGBM 模型与标准化表封装为共享预处理的评测规格。
    model: LGBMReturnModel,  # 已训练好的 LightGBM 模型对象。
    tables: StandardizationTables,  # 与训练严格一致的冻结标准化表。
    *,  # 并发线程数与在线切点预热天数通过关键字传入。
    num_threads: int = 8,  # 推理线程数。
    online_ts_warmup_days: int = 0,  # 大于 0 时启用逐日在线严格因果 TS P5-P1 切点。
) -> PredictorSpec:  # 返回就绪的 PredictorSpec。
    """使用 preprocess_key 共享标准化特征变换，避免同特征多树/多神经模型重复计算衍生列。"""
    fset = model.feature_set  # 绑定该树特征集。
    key = f"{fset}@{id(tables)}"  # 同特征集同表共享一次变换。

    def _prep(raw6: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 共享特征标准化回调。
        return apply_feature_transform(raw6, minutes, feature_set=fset, tables=tables)  # 返回标准化三维数组。

    def _predict(feat: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 直接接收已标准化三维特征推理。
        if len(minutes) == 0:  # 兼容空批次。
            return np.empty(0, dtype=np.float64)  # 返回空预测向量。
        return model.predict_from_standardized(feat, minutes, num_threads=num_threads)  # 展平、推理并还原物理收益率。

    return PredictorSpec(predict_fn=_predict, preprocess_key=key, preprocess_fn=_prep, online_ts_warmup_days=online_ts_warmup_days)  # 返回共享预处理规格。


def make_ensemble_spec(  # 构造零重复推理的多种子等权集成评测规格。
    members: Sequence[str],  # 同批待测字典中已注册的成员模型名列表（至少 2 个）。
    *,  # 在线切点预热天数通过关键字传入。
    online_ts_warmup_days: int = 0,  # 大于 0 时对集成输出启用逐日在线严格因果 TS P5-P1 切点。
) -> PredictorSpec:  # 返回声明 ensemble_members 的 PredictorSpec。
    """在单遍评估引擎内直接对已推理成员矩阵求等权均值，零额外 GPU/树推理开销。"""
    m_tuple = tuple(members)  # 冻结成员名元组。
    if len(m_tuple) < 2:  # 至少需要两个成员才构成集成。
        raise ValueError("make_ensemble_spec 至少需要 2 个成员模型名")  # 拒绝单成员或空成员。

    def _unused(_feat: np.ndarray, _mins: np.ndarray) -> np.ndarray:  # 集成项不会直接触发基础预测回调。
        raise RuntimeError("集成 PredictorSpec 不应直接调用 predict_fn，应由单遍评测引擎聚合")  # 防御性报错。

    return PredictorSpec(predict_fn=_unused, ensemble_members=m_tuple, online_ts_warmup_days=online_ts_warmup_days)  # 返回零开销集成规格。


def load_neural_spec(  # 从检查点路径安全重载神经模型并构造共享预处理的评测规格。
    ckpt_path: Path,  # .pt 检查点文件路径。
    *,  # 特征集、标准化表、设备、可选通道裁剪与在线预热天数通过关键字传入。
    feature_set: FeatureSetName,  # 训练时使用的特征集名。
    tables: StandardizationTables,  # 与训练严格一致的冻结标准化表。
    device: str,  # 推理计算设备。
    channel_indices: tuple[int, ...] | None = None,  # 可选通道消融保留索引。
    online_ts_warmup_days: int = 0,  # 大于 0 时启用逐日在线严格因果 TS P5-P1 切点。
) -> PredictorSpec:  # 返回就绪的 PredictorSpec。
    """同特征集同表的多个神经模型共享一次 CPU 特征变换，大幅压缩大批量评测耗时。"""
    import torch  # 延迟导入以保持轻量模块启动。

    dev = select_device(device)  # 解析推理设备。
    model, _ = load_neural_checkpoint(ckpt_path, device=dev)  # 严格校验目标并重载参数。
    model.eval()  # 锁定推理模式。
    key = f"{feature_set}@{id(tables)}"  # 绑定共享预处理键。

    def _prep(raw6: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 共享特征标准化回调。
        return apply_feature_transform(raw6, minutes, feature_set=feature_set, tables=tables)  # 标准化。

    def _predict(feat: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 直接接收已标准化三维特征做设备前向。
        if len(minutes) == 0:  # 兼容空批次。
            return np.empty(0, dtype=np.float64)  # 返回空向量。
        arr = np.ascontiguousarray(feat[:, channel_indices, :], dtype=np.float32) if channel_indices is not None else feat  # 可选消融切片。
        with torch.inference_mode():  # 纯前向无梯度。
            x_d = torch.from_numpy(arr).to(device=dev, non_blocking=dev.type == "cuda")  # 搬运特征。
            m_d = torch.from_numpy(np.asarray(minutes, dtype=np.int64)).to(device=dev, non_blocking=dev.type == "cuda")  # 搬运分钟。
            return model(x_d, m_d).detach().cpu().numpy().astype(np.float64, copy=False)  # 输出物理收益。

    return PredictorSpec(predict_fn=_predict, preprocess_key=key, preprocess_fn=_prep, online_ts_warmup_days=online_ts_warmup_days)  # 交付共享预处理规格。


@dataclass(frozen=True)  # 封装单次 LightGBM 训练与落盘的完整任务参数。
class LGBMRunTask:
    """支持带 val_tune 早停与 Exp 3C 固定树数无早停两种模式。"""

    save_dir: Path  # 树模型目录（保存 model.txt、tables.npz 与 meta.json）。
    config: LGBMTrainConfig  # 树模型全部超参数。
    train_stock_days: Sequence[tuple[str, str]]  # 训练窗口股票日清单。
    scales: ScaleBundle  # 当前训练窗口冻结标准化表与标签尺度。
    max_train_rows: int  # 训练样本行数上限（默认五百万行）。
    day_weights: dict[str, float] | None = None  # 可选日期指数权重（实验 3B）。
    val_tune_days: Sequence[str] = ()  # 非空时抽样构建早停验证集；空时按 num_boost_round 锁定训练。
    max_val_rows: int = 800_000  # 早停验证集抽样上限以控制内存。


def cached_or_fit_lgbm(  # 断点续跑式训练单个 LightGBM 模型并原子落盘，同时返回滞后增益统计。
    task: LGBMRunTask,  # 树模型任务配置。
    train_library: MinuteLibrary | SplitLibraryRouter,  # 训练行情库或路由器。
    val_library: MinuteLibrary,  # 验证行情库（仅 val_tune_days 非空时读取）。
    metadata: Metadata,  # 主线程元数据读取器。
    *,  # 并发与评估标尺通过关键字传入。
    workers: int = 4,  # 采样线程数。
    eval_scale: float = CANONICAL_EVAL_SCALE,  # 写入模型元数据的统一评估标尺。
) -> tuple[LGBMReturnModel, StandardizationTables, dict]:  # 返回 (树模型, 标准化表, 训练信息与滞后增益摘要)。
    """完成直方图构建后立刻释放原始浮点矩阵并触发垃圾回收，保证 5M 行内存可控。"""
    meta_file = task.save_dir / "meta.json"  # 检查是否已完成落盘。
    if meta_file.is_file() and (task.save_dir / "booster.txt").is_file():  # 命中断点缓存直接安全重载。
        model, tables, meta = load_lgbm_bundle(task.save_dir)  # 校验 SHA-256 并加载。
        return model, tables, {"reused": True, "best_iteration": model.best_iteration, "lag_gain": meta["gain_importance"]}  # 返回复用信息。
    t0 = perf_counter()  # 开始计时。
    tr_opts = TabularCollectOptions(  # 组装训练采样配置。
        max_rows=task.max_train_rows, feature_set=task.config.feature_set, seed=task.config.seed,  # 数量、特征与种子。
        day_weights=task.day_weights, workers=workers,  # 可选日期加权与线程数。
    )  # 完成采样配置。
    x_tr, y_tr, _ = collect_lgbm_dataset(train_library, metadata, task.train_stock_days, task.scales, options=tr_opts)  # 收集训练矩阵。
    val_pair = None  # 默认无早停验证集（Exp 3C 固定树数模式）。
    if task.val_tune_days:  # 需要早停时从 val_tune 日收集独立验证矩阵。
        val_day_set = set(task.val_tune_days)  # 构造快速日期过滤集合。
        val_reqs = [(c, d) for c, d in val_library.cached_stock_days() if d in val_day_set]  # 筛选 val_tune 股票日。
        va_opts = TabularCollectOptions(max_rows=task.max_val_rows, feature_set=task.config.feature_set, seed=task.config.seed + 7, workers=workers)  # 验证采样配置。
        x_va, y_va, _ = collect_lgbm_dataset(val_library, metadata, val_reqs, task.scales, options=va_opts)  # 收集早停验证矩阵。
        val_pair = (x_va, y_va)  # 打包验证对。
    model = fit_lgbm_model(  # 执行 LightGBM 正式训练（内部会在 construct 后释放原始数组）。
        x_tr, y_tr, config=task.config, return_scale=eval_scale,  # 训练矩阵、配置与标尺。
        minute_return_scales=task.scales.minute_return_scales, val_data=val_pair,  # 分时反归一化表与可选早停对。
    )  # 训练完成。
    del x_tr, y_tr, val_pair  # 立刻解除大型矩阵引用。
    gc.collect()  # 主动回收内存。
    save_lgbm_bundle(model, task.save_dir, tables=task.scales.tables, config=task.config)  # 落盘模型文本、标准化表与 SHA-256 清单。
    info = {  # 整理可序列化训练摘要。
        "reused": False, "elapsed_sec": perf_counter() - t0, "best_iteration": model.best_iteration,  # 耗时与最优树数。
        "lag_gain": model.gain_importance_summary(),  # 30 分钟滞后增益衰减曲线。
    }  # 完成摘要字典。
    return model, task.scales.tables, info  # 交付模型、表与训练信息。


def evaluate_h1_q2(  # 统一单遍入口：仅扫描 2026 H1 一次即同步交付 val_h1 与含严格 Q1 因果切点的 val_q2。
    predictors: dict[str, PredictorSpec],  # 全部待测模型规格。
    val_library: MinuteLibrary,  # 2026 H1 验证缓存库。
    metadata: Metadata,  # 主线程元数据读取器。
    parts: ValPartitions,  # 确定性验证集日期切分。
    *,  # 评测选项通过关键字传入。
    options: EvalOptions | None = None,  # 批量、股票池、摩擦与线程配置。
) -> tuple[dict[str, dict], dict[str, dict]]:  # 返回 (eval_h1, eval_q2)。
    """省去 Q1 重复推理与 Q2 重复指标计算，总评测耗时直接减半且结果与双遍完全一致。"""
    return evaluate_h1_and_q2_single_pass(  # 委托底层单遍流式引擎。
        predictors, val_library, metadata, parts.val_q1, parts.val_q2, eval_scale=CANONICAL_EVAL_SCALE, options=options,  # 统一固定标尺。
    )  # 返回两份完整汇总与逐日表。


def evaluate_with_causal_ts(  # 在指定评测窗口上先拟合严格先验 TS 切点（若提供先验期），再单遍评测全部模型。
    predictors: dict[str, PredictorSpec],  # 模型名到推理规格的映射。
    library: MinuteLibrary,  # 目标评测期行情库（validation 或封存 test）。
    metadata: Metadata,  # 主线程元数据读取器。
    eval_days: Sequence[str],  # 评测期交易日列表。
    *,  # 先验切点库、日期与评测选项通过关键字传入。
    prior_library: MinuteLibrary | None = None,  # 拟合因果 TS 切点的先验行情库（如 val_q1 或 val_h1）。
    prior_days: Sequence[str] = (),  # 拟合因果 TS 切点的先验交易日列表。
    options: EvalOptions | None = None,  # 批量、股票池过滤、摩擦开关与并发选项。
) -> dict[str, dict]:  # 返回 {模型名: {"summary": ..., "daily": [...]}}。
    """若提供 prior_days，先在严格先验窗口拟合每只股票的 P20/P80，再在 eval_days 输出无泄露 TS P5-P1。"""
    cfg = options if options is not None else EvalOptions()  # 默认评测参数。
    specs = dict(predictors)  # 浅拷贝字典避免改写调用方入参。
    if prior_days:  # 仅对未启用在线扩张切点的静态模型拟合先验期切点，避免刷新模型混入样本内打分。
        static_specs = {n: s for n, s in specs.items() if s.online_ts_warmup_days <= 0}  # 过滤静态先验模型。
        if static_specs:  # 存在静态模型时才扫描先验期。
            p_lib = prior_library if prior_library is not None else library  # 默认复用同一行情库。
            cutoffs = fit_causal_ts_cutoffs_single_pass(static_specs, p_lib, metadata, prior_days, options=cfg)  # 先验期单遍拟合各静态模型切点。
            for name in static_specs:  # 将拟合好的先验切点绑定回对应模型规格（在线模型保持原样）。
                spec = specs[name]  # 取出原规格。
                specs[name] = PredictorSpec(  # 重组规格并保留共享预处理与集成成员元数据。
                    predict_fn=spec.predict_fn, rank_fn=spec.rank_fn, ts_cutoffs=cutoffs[name],  # 绑定先验切点。
                    preprocess_key=spec.preprocess_key, preprocess_fn=spec.preprocess_fn,  # 透传共享预处理。
                    online_ts_warmup_days=spec.online_ts_warmup_days, ensemble_members=spec.ensemble_members,  # 透传在线开关与集成成员。
                )  # 完成单模型绑定。
    return evaluate_models_single_pass(specs, library, metadata, eval_days, eval_scale=CANONICAL_EVAL_SCALE, options=cfg)  # 执行单遍全维评测。


def format_dual_metric_table(title: str, reports: dict[str, dict], *, ref_name: str | None = None) -> str:  # 将多模型评测汇总格式化为双方向 Markdown 对比表。
    """每行并列展示 CS Rank IC / CS ICIR / D10-D1 / Top-1% 与 TS Rank IC / TS ICIR / TS P5-P1 及 Huber。"""
    lines = [  # 组装 Markdown 标题与表头。
        f"### {title}", "",  # 小节标题。
        "| 模型 | Huber↓ | CS IC | CS ICIR(日) | D10-D1(bp) | Top-1%(bp) | TS IC | TS ICIR(日) | TS P5-P1(bp) | 胜日率(vs参照) |",  # 双方向并列表头。
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",  # 对齐分隔线。
    ]  # 表头就绪。
    ref_daily = reports[ref_name]["daily"] if (ref_name and ref_name in reports) else None  # 取参照模型逐日明细。

    def _fmt(v: float | None, digits: int = 4) -> str:  # 格式化可选浮点数。
        return "—" if v is None else f"{v:.{digits}f}"  # 缺失项显示破折号。

    for name, item in reports.items():  # 逐模型输出指标行。
        s = item["summary"]  # 取出汇总字典。
        win_txt = "—"  # 默认无配对胜日率。
        if ref_daily is not None and name != ref_name:  # 计算相对参照模型的 CS/TS 胜日率摘要。
            bt = paired_bootstrap_test(item["daily"], ref_daily, metrics=("cs_rank_ic", "ts_rank_ic"), n_resamples=2_000, seed=2026)  # 配对检验。
            cw, tw = bt["cs_rank_ic"]["win_rate"], bt["ts_rank_ic"]["win_rate"]  # 提取双方向胜日率。
            if cw is not None and tw is not None:  # 双项有效时并列显示。
                win_txt = f"CS {cw * 100:.0f}% / TS {tw * 100:.0f}%"  # 简洁展示双方向胜率。
        lines.append(  # 拼接本行表格内容。
            f"| `{name}` | {_fmt(s['huber_uni'], 5)} | {_fmt(s['cs_rank_ic'], 4)} | {_fmt(s['cs_icir_daily'], 2)} | "
            f"{_fmt(s['d10_minus_d1_bp'], 2)} | {_fmt(s['top1_bp'], 2)} | {_fmt(s['ts_rank_ic'], 4)} | "
            f"{_fmt(s['ts_icir_daily'], 2)} | {_fmt(s['ts_p5_minus_p1_bp'], 2)} | {win_txt} |"  # 完整行。
        )  # 追加模型行。
    lines.append("")  # 表末空行。
    return "\n".join(lines)  # 返回完整 Markdown 表格文本。


def filter_stock_days_by_date(stock_days: Iterable[tuple[str, str]], *, start: str | None = None, end: str | None = None) -> list[tuple[str, str]]:  # 按起止日期闭区间筛选股票日清单。
    """start 与 end 为可选北京时间 YYYY-MM-DD 字符串（两端均含）。"""
    return [  # 过滤落在闭区间内的股票日。
        (c, d) for c, d in stock_days  # 逐条判断。
        if (start is None or d >= start) and (end is None or d <= end)  # 两端均为闭区间。
    ]  # 返回过滤后的股票日列表。
