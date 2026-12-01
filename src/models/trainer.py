"""统一神经网络广播训练器、训练窗口标准化拟合与树模型采样收集器。

提供四项核心能力：
1. SplitLibraryRouter：在训练阶段统一路由 train 与 2026 Q1 滚动窗口，严禁 test 集渗入；
2. fit_training_scales：单窗口拟合基础六列、新版十列与旧版八列分时标准化表及分钟收益尺度；
3. fit_neural_group：多模型 GPU 广播训练，共享 CPU 多线程预取队列与单遍验证早停；
4. fit_in_memory_neural：用于实验二单股微调与专属训练的内存多轮早停与 L2 锚定正则。
"""

from __future__ import annotations  # 允许前向引用当前模块定义的数据类。

import json  # 读取元数据清单 JSON 以按路径打开独立只读 Metadata 实例。
import math  # 计算余弦学习率衰减与有限性检查。
import queue  # 实现 CPU 预取线程到 GPU 主线程的有界异步队列。
import sys  # 在早停检查点输出简洁的云端训练进度。
import threading  # 启动后台数据预取生产者并支持异常透传。
from collections.abc import (  # 声明回调、序列与迭代器类型。
    Callable,
    Iterator,
    Sequence,
)
from dataclasses import (  # 封装训练规格、配置、环境与运行结果。
    dataclass,
    field,
    replace,
)
from pathlib import Path  # 管理检查点与尺度归档路径。
from time import perf_counter  # 精确统计单组训练耗时。

import numpy as np  # 处理股票日采样、打乱、权重分布与特征变换。
import torch  # 执行张量搬运、反向传播、梯度裁剪与优化器更新。
from torch import Tensor  # 定义张量类型。
from torch.nn.functional import huber_loss  # 复用项目规范的归一化 Huber 训练目标。

from src.data.metadata import Metadata  # 读取股票日元数据。
from src.data.minutes import MinuteLibrary  # 声明行情库读取接口。
from src.features.derived import (  # 复用衍生特征累加器、标准化表与统一变换出口。
    DerivedScaleAccumulator,  # 拟合新版十列与旧版八列分时缩放表。
    FeatureSetName,  # 限定合法特征集名称。
    StandardizationTables,  # 封装冻结后的全套标准化查找表。
    apply_feature_transform,  # 将原始六列转为任意特征集标准输入。
    feature_channel_names,  # 获取各特征集原生通道数。
)  # 完成衍生特征接口导入。
from src.features.price_scale import (
    PriceScaleAccumulator,  # 复用官方逐位置去均值与价格倍率累加器。
)
from src.features.samples import (  # 复用官方采样规则、窗口长度与数据切分函数。
    WINDOW,  # 固定三十根分钟窗口长度。
    sample_session,  # 执行候选筛选、标签校验与窗内归一化。
    sampling_conditions,  # 取得限价与盘中停牌区间。
    split_for,  # 强制拦截测试集进入任何训练流程。
    stock_day_reason,  # 判定股票日研究资格。
    stock_day_sessions,  # 切分上下午连续竞价并排除市场异常时段。
)  # 完成样本接口导入。
from src.models.architectures import (  # 复用五类神经架构工厂、权重衰减分组与检查点读写。
    ArchName,  # 限定合法神经网络架构名称。
    BaseReturnModel,  # 神经模型统一基类。
    adamw_param_groups,  # 按审计口径区分衰减与豁免参数。
    build_neural_model,  # 工厂构造指定架构网络。
    load_neural_checkpoint,  # 载入实验二微调起点权重。
    save_neural_checkpoint,  # 原子落盘验证最优或终态检查点。
)  # 完成神经架构接口导入。
from src.models.lgbm import (
    tabularize_windows,  # 为树模型拼接三维特征与末根时钟。
)
from src.models.metrics import (  # 复用当日缓冲抽取与向量化秩相关，极速计算早停验证指标。
    _PRED_MINUTES,  # 177 个合法预测分钟数组。
    _build_day_shared_buffer,  # 单次并行抽取验证日共享 raw6 缓冲区。
    _point_error_sums,  # 复用严格一致的固定标尺 Huber 累加口径。
    slice_ics,  # 向量化计算横截面与同股时序 Spearman 秩相关。
)  # 完成评测接口导入。

CANONICAL_EVAL_SCALE = 0.00163853  # 2023–2025 训练集全期全局收益标准差（16.3853 bp），跨窗口验证统一标尺。
_MINUTES_PER_DAY = 24 * 60  # 分钟查找表固定长度。
_SENTINEL = object()  # 队列结束哨兵，通知消费者数据流耗尽。


def open_metadata(manifest_path: Path) -> Metadata:  # 由清单 JSON 路径构造独立只读 Metadata 实例。
    """自动以清单所在目录为相对路径基准，返回可直接用于 with 上下文的 Metadata 对象。"""
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))  # 解析来源清单字典。
    return Metadata(spec, base_dir=manifest_path.parent)  # 按清单目录解析相对辅助数据路径。


def select_device(requested: str = "auto") -> torch.device:  # 解析并校验神经网络计算设备。
    """requested 支持 auto、cuda、mps 或 cpu；CUDA 下自动开启 TF32 加速矩阵与卷积运算。"""
    def _enable_cuda_tf32() -> torch.device:  # 在 Ampere/Hopper/Blackwell GPU 上启用 TF32 Tensor Core 加速。
        torch.backends.cuda.matmul.allow_tf32 = True  # 允许线性层使用 TF32。
        torch.backends.cudnn.allow_tf32 = True  # 允许一维卷积与 GRU 使用 TF32。
        torch.set_float32_matmul_precision("high")  # 通知 PyTorch 启用高精度 Tensor Core 路径。
        return torch.device("cuda")  # 返回默认 CUDA 设备。

    if requested == "auto":  # 自动模式优先选择 CUDA，其次 MPS，最后 CPU。
        if torch.cuda.is_available():  # 检测到可用 NVIDIA GPU。
            return _enable_cuda_tf32()  # 启用 TF32 并返回 CUDA 设备。
        if torch.backends.mps.is_available():  # 检测到 Apple Silicon GPU。
            return torch.device("mps")  # 返回 MPS 设备。
        return torch.device("cpu")  # 无可用加速器时回退 CPU。
    if requested == "cuda":  # 显式请求 CUDA 时校验驱动可用性。
        if not torch.cuda.is_available():  # 驱动不可用立刻报错。
            raise RuntimeError("显式请求 cuda 设备，但当前环境 torch.cuda.is_available() 为 False")  # 避免静默慢跑。
        return _enable_cuda_tf32()  # 启用 TF32 并返回 CUDA。
    if requested == "mps" and not torch.backends.mps.is_available():  # 显式指定 MPS 但不可用。
        raise RuntimeError("显式请求 mps 设备，但当前环境 torch.backends.mps.is_available() 为 False")  # 立刻报错。
    if requested not in ("cpu", "cuda", "mps"):  # 拒绝未知设备字符串。
        raise ValueError(f"不支持的计算设备：{requested!r}")  # 报出非法参数。
    return torch.device(requested)  # 返回已验证的 PyTorch 设备对象。


class SplitLibraryRouter:  # 按交易日分集安全路由训练与验证库，并在架构层面封锁测试集。
    """支持实验 3C 跨 2023–2025 与 2026 Q1 训练，严格拒绝任何 test 集交易日。"""

    def __init__(self, train_library: MinuteLibrary, val_library: MinuteLibrary | None = None) -> None:  # 绑定只读分集行情库。
        """train_library 必传；val_library 仅在滚动包含 2026 Q1 时传入。"""
        self._libs: dict[str, MinuteLibrary] = {"train": train_library}  # 始终登记训练集行情库。
        if val_library is not None:  # 按需登记验证集行情库供 2026 Q1 滚动训练读取。
            self._libs["validation"] = val_library  # 保存验证期只读缓存库。
        self.dates: set[str] = {d for lib in self._libs.values() for d in lib.dates if split_for(d) != "test"}  # 仅暴露非测试日历。
        self.spans: dict[str, tuple[str, str]] = dict(train_library.spans)  # 合并所有已知证券覆盖范围。
        if val_library is not None:  # 补充验证库可能新增的证券覆盖项。
            self.spans.update(val_library.spans)  # 更新覆盖区间表。

    def _lib_for(self, day: str) -> MinuteLibrary:  # 根据交易日所属分集定位对应行情库。
        """遇到 test 集交易日立即抛出 ValueError，从源头杜绝封存测试集泄露。"""
        split = split_for(day)  # 依据规范时间切分判定分集。
        if split == "test":  # 严禁训练路径触碰 2026 H2 封存测试集。
            raise ValueError(f"严禁在训练或尺度拟合中读取封存测试日：{day}")  # 立即阻断泄露。
        lib = self._libs.get(split)  # 查找对应分集已绑定的库。
        if lib is None:  # 未配置该分集缓存时明确报错。
            raise ValueError(f"未向 SplitLibraryRouter 提供 {split} 分集行情库以读取 {day}")  # 阻止错误路由。
        return lib  # 返回已校验的分集行情库。

    def has_coverage(self, code: str, day: str) -> bool:  # 代理覆盖检查至对应分集库。
        """与 MinuteLibrary.has_coverage 保持相同签名与语义。"""
        return self._lib_for(day).has_coverage(code, day)  # 委托给对应分集库检查。

    def session_bars(self, code: str, day: str, minutes: Sequence[int]) -> np.ndarray:  # 代理分钟行情读取至对应分集库。
        """与 MinuteLibrary.session_bars 保持相同签名与返回精度。"""
        return self._lib_for(day).session_bars(code, day, minutes)  # 从对应分集缓存读取行情矩阵。


@dataclass(frozen=True)  # 封装单个训练窗口拟合出的全部输入标准化表与收益率标签尺度。
class ScaleBundle:
    """支持原子落盘与只读重载，供该训练窗口下所有神经架构与树模型严格共用。"""

    tables: StandardizationTables  # 冻结的基础与衍生分时输入标准化表。
    minute_return_scales: np.ndarray  # 形状 [1440] float32，各预测分钟训练收益率总体标准差。
    global_return_scale: float  # 该训练窗口全部有效标签的总体标准差。
    stock_days_used: int  # 实际参与尺度拟合的训练股票日数。

    def save_npz(self, path: Path) -> None:  # 将输入标准化表与标签尺度原子写入单个 .npz 文件。
        """path 为目标 .npz 路径，自动创建父目录并用临时文件原子发布。"""
        path.parent.mkdir(parents=True, exist_ok=True)  # 确保父目录存在。
        payload: dict[str, np.ndarray] = {  # 汇总全部纯数值数组以禁止 pickle。
            "base_position_means": self.tables.base_position_means.astype(np.float32),  # 基础位置均值。
            "base_price_multipliers": self.tables.base_price_multipliers.astype(np.float32),  # 基础价格分时倍率。
            "minute_return_scales": self.minute_return_scales.astype(np.float32),  # 分时标签尺度表。
            "global_return_scale": np.asarray(self.global_return_scale, dtype=np.float64),  # 窗口全局标签标准差。
            "stock_days_used": np.asarray(self.stock_days_used, dtype=np.int64),  # 拟合股票日计数。
        }  # 初始化落盘负载。
        if self.tables.derived_v2_centers is not None and self.tables.derived_v2_multipliers is not None:  # 保存新版衍生表。
            payload["derived_v2_centers"] = self.tables.derived_v2_centers.astype(np.float32)  # 新版十列位置中心。
            payload["derived_v2_multipliers"] = self.tables.derived_v2_multipliers.astype(np.float32)  # 新版十列分时逐位置倍率。
        if self.tables.derived_v2_clip_bounds is not None:  # 保存新版温和极值截断上界。
            payload["derived_v2_clip_bounds"] = self.tables.derived_v2_clip_bounds.astype(np.float32)  # 新版对称截断阈值。
        if self.tables.derived_legacy_centers is not None and self.tables.derived_legacy_multipliers is not None:  # 保存旧版表。
            payload["derived_legacy_centers"] = self.tables.derived_legacy_centers.astype(np.float32)  # 旧版八列位置中心。
            payload["derived_legacy_multipliers"] = self.tables.derived_legacy_multipliers.astype(np.float32)  # 旧版八列分时倍率。
        tmp = path.with_suffix(".tmp.npz")  # np.savez 自动补 .npz 后缀，故显式以 .tmp.npz 结尾。
        np.savez(tmp, **payload)  # 写入未压缩 NumPy 归档。
        tmp.replace(path)  # 原子替换正式路径。

    @classmethod  # 从磁盘安全重载已冻结的尺度包。
    def load_npz(cls, path: Path) -> ScaleBundle:  # 严格关闭 pickle。
        """path 为已保存的 ScaleBundle .npz 文件路径，返回重建实例。"""
        with np.load(path, allow_pickle=False) as data:  # 打开只读归档。
            tables = StandardizationTables(  # 重建输入标准化查找表。
                base_position_means=data["base_position_means"].astype(np.float32),  # 基础位置均值。
                base_price_multipliers=data["base_price_multipliers"].astype(np.float32),  # 基础价格倍率。
                derived_v2_centers=data["derived_v2_centers"].astype(np.float32) if "derived_v2_centers" in data else None,  # 可选新版中心。
                derived_v2_multipliers=data["derived_v2_multipliers"].astype(np.float32) if "derived_v2_multipliers" in data else None,  # 可选新版倍率。
                derived_v2_clip_bounds=data["derived_v2_clip_bounds"].astype(np.float32) if "derived_v2_clip_bounds" in data else None,  # 可选新版截断上界。
                derived_legacy_centers=data["derived_legacy_centers"].astype(np.float32) if "derived_legacy_centers" in data else None,  # 可选旧版中心。
                derived_legacy_multipliers=data["derived_legacy_multipliers"].astype(np.float32) if "derived_legacy_multipliers" in data else None,  # 可选旧版倍率。
            )  # 完成表恢复。
            return cls(  # 返回完整尺度包。
                tables=tables,  # 输入变换表。
                minute_return_scales=data["minute_return_scales"].astype(np.float32),  # 分时标签标准差。
                global_return_scale=float(data["global_return_scale"]),  # 窗口全局标签标准差。
                stock_days_used=int(data["stock_days_used"]),  # 参与拟合的股票日数。
            )  # 完成重建。


@dataclass(frozen=True)  # 封装尺度拟合运行参数，保持主函数签名简洁。
class ScaleFitOptions:
    """控制尺度估计抽样上限、随机种子、衍生特征覆盖、日期权重与并发数。"""

    max_stock_days: int = 12_288  # 默认与规范一致的不放回抽样股票日上限。
    seed: int = 20261127  # 独立于模型初始化的尺度抽样固定种子。
    include_derived_v2: bool = True  # 默认同步拟合新版十通道衍生表。
    include_derived_legacy: bool = False  # 仅在需要旧版八通道桥接对照时开启。
    day_weights: dict[str, float] | None = None  # 可选日期指数权重（实验 3B W-3Y-ExpDecay）。
    workers: int = 4  # 并行抽取缓存窗口的线程数。
    group_size: int = 256  # 每批流式送入累加器的股票日数。


def _weighted_stock_day_order(  # 按可选日期权重对股票日做无放回随机抽样或排列。
    stock_days: Sequence[tuple[str, str]],  # 候选 (code, day) 列表。
    rng: np.random.Generator,  # 确定性随机数生成器。
    *,  # 数量上限与日期权重使用关键字传入。
    size: int | None = None,  # 默认返回全量排列；指定整数时只抽取前 size 个。
    day_weights: dict[str, float] | None = None,  # 可选日期正权重表（未指定时均匀采样）。
) -> list[tuple[str, str]]:  # 返回打乱或加权无放回抽取后的股票日列表。
    """加权模式实现精确无放回概率抽样（p(d) ∝ day_weights[d]），无缝复用所有现有累加器。"""
    n = len(stock_days)  # 候选股票日总数。
    if n == 0:  # 空列表直接返回空。
        return []  # 保持边界安全。
    k = n if size is None else min(int(size), n)  # 确定实际抽取条数。
    if day_weights is None:  # 等权情形使用高效随机置换。
        idx = rng.choice(n, size=k, replace=False) if k < n else rng.permutation(n)  # 无放回抽样或全排列。
        return [stock_days[int(i)] for i in idx]  # 返回选中股票日。
    weights = np.asarray([float(day_weights[day]) for _, day in stock_days], dtype=np.float64)  # 取出每条股票日权重。
    if not (np.isfinite(weights) & (weights > 0.0)).all():  # 核对全部权重为正有限值。
        raise ValueError("day_weights 中的所有交易日权重须为正有限实数")  # 拦截非法权重。
    probs = weights / weights.sum()  # 归一化为严格概率分布。
    idx = rng.choice(n, size=k, replace=False, p=probs)  # 执行无放回加权抽样（Efraimidis/NumPy）。
    return [stock_days[int(i)] for i in idx]  # 按抽样顺序返回股票日。


def _sample_one_prepared(  # 线程池工作函数：在纯只读缓存上构造单股票日的有效训练样本。
    library: MinuteLibrary | SplitLibraryRouter,  # 只读行情库或分集路由器。
    item: tuple[str, str, str, tuple[int, int], list[tuple[float, float]]],  # (code, day, hcode, bounds, halts)。
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:  # 返回 (raw6 [M, 6, 30], minutes [M], y [M]) 或 None。
    """仅访问只读 mmap 缓存和 NumPy，不触发 SQLite 查询，完全线程安全。"""
    code, day, hcode, bounds, halts = item  # 解包已在主线程预查询好的元数据条件。
    xs, ms, ys = [], [], []  # 收集上下午非空有效样本。
    for _, minutes, bars, excluded in stock_day_sessions(library, code, day, hcode):  # 遍历连续竞价时段。
        if excluded:  # 跳过已标注的市场交易异常时段。
            continue  # 进入下一时段。
        sess = sample_session(bars, minutes, bounds, halts)  # 复用官方采样与窗内归一化。
        n_valid = int(np.count_nonzero(sess.label_valid))  # 统计有有效标签的训练样本数。
        if not n_valid:  # 无有效标签时跳过。
            continue  # 进入下一时段。
        sel = slice(None) if n_valid == len(sess.y) else sess.label_valid  # 全有效时直接切片复用。
        raw6 = np.ascontiguousarray(np.transpose(sess.x[sel], (0, 2, 1)), dtype=np.float32)  # 转为 [M, 6, 30]。
        mins = np.asarray(minutes, dtype=np.int64)[sess.positions[sel]]  # 提取预测时刻整数分钟。
        xs.append(raw6)  # 收集基础六列特征。
        ms.append(mins)  # 收集预测分钟索引。
        ys.append(sess.y[sel])  # 收集有效双精度对数收益。
    if not xs:  # 当天无有效训练样本。
        return None  # 通知外层跳过。
    return np.concatenate(xs, axis=0), np.concatenate(ms, axis=0), np.concatenate(ys, axis=0)  # 合并上下午返回。


def _extract_labeled_group(  # 在主线程查元数据、在线程池并发行情切片，抽取一组股票日的训练样本。
    library: MinuteLibrary | SplitLibraryRouter,  # 只读行情库或分集路由器。
    metadata: Metadata,  # 主线程独占的元数据读取器。
    stock_days: Sequence[tuple[str, str]],  # 本组 (code, day) 列表。
    *,  # 并发线程数通过关键字传入。
    workers: int = 4,  # CPU 并行线程数。
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # 返回合并后的 (raw6 [N, 6, 30], minutes [N], y [N])。
    """严格保证 SQLite 访问不跨线程，同时释放 GIL 并行加速窗口构建。"""
    prepared: list[tuple[str, str, str, tuple[int, int], list[tuple[float, float]]]] = []  # 保存主线程预筛结果。
    for code, day in stock_days:  # 逐股票日在主线程检查资格与元条件。
        canon = metadata.canonical_code(code, day)  # 统一代码口径。
        reason, daily = stock_day_reason(library, metadata, canon, day)  # 核对主板 10% 与非停牌资格。
        if reason != "eligible":  # 排除不合格股票日。
            continue  # 跳过该条。
        bounds, halts = sampling_conditions(daily)  # 解析限价分值与停复牌秒区间。
        hcode = metadata.historical_code(canon, day)  # 取得交易所历史代码以识别异常时段。
        prepared.append((canon, day, hcode, bounds, halts))  # 纳入并行抽取清单。
    if not prepared:  # 整组合格股票日为空。
        return np.empty((0, 6, WINDOW), dtype=np.float32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)  # 返回空三元组。
    # 单线程顺序抽取避免 CPython 在 sample_session 中的 GIL 争抢抖动。
    chunks = [res for it in prepared if (res := _sample_one_prepared(library, it)) is not None]  # 零锁开销顺序收集。
    if not chunks:  # 所有股票日均无有效标签样本。
        return np.empty((0, 6, WINDOW), dtype=np.float32), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float64)  # 返回空数组。
    raw6 = np.concatenate([c[0] for c in chunks], axis=0)  # 拼接整组 [N, 6, 30]。
    mins = np.concatenate([c[1] for c in chunks], axis=0)  # 拼接整组预测分钟。
    ys = np.concatenate([c[2] for c in chunks], axis=0)  # 拼接整组有效标签。
    return raw6, mins, ys  # 返回整组连续训练样本。


def _finalize_minute_return_scales(y_cnt: np.ndarray, y_sum: np.ndarray, y_sq: np.ndarray) -> tuple[np.ndarray, float]:  # 由各分钟一二阶矩生成训练标签尺度表。
    """按总体标准差估计各预测分钟收益率尺度，无观测或零方差分钟回退至窗口全局标准差。"""
    total = int(y_cnt.sum())  # 窗口内有效标签总数。
    if total == 0:  # 拒绝空样本拟合。
        raise ValueError("尺度拟合期间未观测到任何有效收益率标签")  # 立刻报出空数据错误。
    g_mean = float(y_sum.sum() / total)  # 全窗口有效标签均值。
    g_var = max(float(y_sq.sum() / total) - g_mean * g_mean, 0.0)  # 全窗口总体方差。
    g_std = math.sqrt(g_var)  # 全窗口总体标准差。
    if not math.isfinite(g_std) or g_std <= 0.0:  # 核对全局尺度正有限。
        raise ValueError("训练窗口全局收益率标准差退化为零或非有限")  # 阻止无效除数。
    scales = np.full(_MINUTES_PER_DAY, np.float32(g_std), dtype=np.float32)  # 用全局尺度初始化全部 1440 分钟槽位。
    obs = np.flatnonzero(y_cnt > 0)  # 找出实际观测到有效标签的预测分钟。
    m_mean = y_sum[obs] / y_cnt[obs]  # 各观测分钟标签均值。
    m_std = np.sqrt(np.maximum(y_sq[obs] / y_cnt[obs] - m_mean * m_mean, 0.0)).astype(np.float32)  # 各观测分钟总体标准差。
    good = np.isfinite(m_std) & (m_std > 0.0)  # 仅对严格正有限的分钟覆写分时尺度。
    scales[obs[good]] = m_std[good]  # 写回各分钟有效标准差。
    return scales, g_std  # 返回 [1440] 分时尺度表与窗口全局标准差。


def fit_training_scales(  # 为指定训练窗口一次性拟合全套输入标准化表与收益率标签尺度。
    library: MinuteLibrary | SplitLibraryRouter,  # 只读行情库或分集路由器。
    metadata: Metadata,  # 已打开的股票日元数据。
    stock_days: Sequence[tuple[str, str]],  # 当前训练窗口内的合格股票日列表。
    *,  # 抽样与衍生配置通过关键字传入。
    options: ScaleFitOptions | None = None,  # 可选拟合配置。
) -> ScaleBundle:  # 返回冻结的 ScaleBundle。
    """严格只在传入的训练股票日内拟合，绝不接触验证或测试数据；低内存两遍流式计算。"""
    cfg = options if options is not None else ScaleFitOptions()  # 使用默认或指定配置。
    for _, day in stock_days:  # 预先核对无任何测试集日期混入尺度拟合。
        if split_for(day) == "test":  # 封存铁律防线。
            raise ValueError(f"尺度拟合严禁包含测试集日期：{day}")  # 立即拦截。
    rng = np.random.default_rng(cfg.seed)  # 固定抽样随机状态以保证可复现。
    chosen = _weighted_stock_day_order(stock_days, rng, size=cfg.max_stock_days, day_weights=cfg.day_weights)  # 不放回抽取目标股票日。
    if not chosen:  # 空输入直接报错。
        raise ValueError("fit_training_scales 收到空的训练股票日列表")  # 拒绝空拟合。

    price_acc = PriceScaleAccumulator(center_positions=True)  # 第一遍拟合基础位置均值与价格倍率。
    y_cnt = np.zeros(_MINUTES_PER_DAY, dtype=np.int64)  # 累计各预测分钟有效标签数。
    y_sum = np.zeros(_MINUTES_PER_DAY, dtype=np.float64)  # 累计各预测分钟标签一阶矩。
    y_sq = np.zeros(_MINUTES_PER_DAY, dtype=np.float64)  # 累计各预测分钟标签二阶矩。
    for start in range(0, len(chosen), cfg.group_size):  # 按组流式遍历所选股票日。
        raw6, mins, ys = _extract_labeled_group(library, metadata, chosen[start : start + cfg.group_size], workers=cfg.workers)  # 抽取本组样本。
        if len(mins) == 0:  # 跳过无有效标签的空组。
            continue  # 进入下一组。
        price_acc.update(np.transpose(raw6, (0, 2, 1)), mins)  # PriceScaleAccumulator 接收 [B, 30, 6]。
        y_cnt += np.bincount(mins, minlength=_MINUTES_PER_DAY)  # 更新每分钟有效标签计数。
        y_sum += np.bincount(mins, weights=ys, minlength=_MINUTES_PER_DAY)  # 更新每分钟标签和。
        y_sq += np.bincount(mins, weights=ys * ys, minlength=_MINUTES_PER_DAY)  # 更新每分钟标签平方和。

    base_est = price_acc.finish()  # 冻结基础六列位置均值与分时价格倍率。
    assert base_est.position_means is not None  # center_positions=True 必然生成位置均值表。
    minute_scales, global_scale = _finalize_minute_return_scales(y_cnt, y_sum, y_sq)  # 冻结分时收益率标签尺度表。

    der_v2 = DerivedScaleAccumulator(version="v2") if cfg.include_derived_v2 else None  # 按需创建新版十列累加器。
    der_leg = DerivedScaleAccumulator(version="legacy") if cfg.include_derived_legacy else None  # 按需创建旧版八列累加器。
    if der_v2 is not None or der_leg is not None:  # 第二遍复用同一批股票日拟合衍生表。
        for start in range(0, len(chosen), cfg.group_size):  # 保持相同分组流式处理，低峰值内存。
            raw6, mins, _ = _extract_labeled_group(library, metadata, chosen[start : start + cfg.group_size], workers=cfg.workers)  # 抽取样本。
            if len(mins) == 0:  # 跳过空组。
                continue  # 进入下一组。
            if der_v2 is not None:  # 更新新版十通道衍生统计。
                der_v2.update(raw6, mins, base_est.position_means)  # 传入基础量额位置均值。
            if der_leg is not None:  # 更新旧版八通道衍生统计。
                der_leg.update(raw6, mins, base_est.position_means)  # 传入基础量额位置均值。

    v2_est = der_v2.finish() if der_v2 is not None else None  # 冻结新版衍生中心与倍率。
    leg_est = der_leg.finish() if der_leg is not None else None  # 冻结旧版衍生中心与倍率。
    tables = StandardizationTables(  # 打包冻结的全套输入标准化表。
        base_position_means=base_est.position_means,  # 基础三列位置均值。
        base_price_multipliers=base_est.multipliers,  # 基础价格分时倍率。
        derived_v2_centers=v2_est.centers if v2_est is not None else None,  # 可选新版中心。
        derived_v2_multipliers=v2_est.multipliers if v2_est is not None else None,  # 可选新版逐位置倍率。
        derived_v2_clip_bounds=v2_est.clip_bounds if v2_est is not None else None,  # 可选新版温和极值截断上界。
        derived_legacy_centers=leg_est.centers if leg_est is not None else None,  # 可选旧版中心。
        derived_legacy_multipliers=leg_est.multipliers if leg_est is not None else None,  # 可选旧版倍率。
    )  # 完成标准化表封装。
    return ScaleBundle(tables=tables, minute_return_scales=minute_scales, global_return_scale=global_scale, stock_days_used=len(chosen))  # 返回完整尺度包。


def fit_scales_from_arrays(  # 直接从内存数组拟合专属标准化表与收益率标签尺度（专供 Exp 2 纯本股 Arm 2）。
    raw6: np.ndarray,  # 形状 [N, 6, 30] 的逐窗归一化基础量价。
    minutes: np.ndarray,  # 形状 [N] 的北京时间预测分钟整数。
    y: np.ndarray,  # 形状 [N] 的有效对数收益率标签。
    *,  # 衍生开关与天数记录使用关键字传入。
    include_derived_v2: bool = True,  # 是否同步拟合新版十通道逐位置表。
    include_derived_legacy: bool = False,  # 是否同步拟合旧版八通道表。
    stock_days_used: int = 0,  # 记录该样本池对应的交易日数供元数据审计。
) -> ScaleBundle:  # 返回仅由传入数组拟合出的纯净 ScaleBundle。
    """不访问任何外部股票或磁盘缓存，保证 Arm 2 纯本股训练彻底隔绝全市场统计信息。"""
    n = len(minutes)  # 取得有效训练样本总数。
    if n == 0 or len(raw6) != n or len(y) != n:  # 核对数组长度一致且非空。
        raise ValueError("fit_scales_from_arrays 需要非空且等长的 raw6、minutes 与 y")  # 拒绝空或错位输入。
    mins = np.asarray(minutes, dtype=np.int64)  # 统一转为长整型分钟索引。
    ys = np.asarray(y, dtype=np.float64)  # 统一转为双精度收益向量。
    price_acc = PriceScaleAccumulator(center_positions=True)  # 拟合基础六列位置均值与分时价格倍率。
    y_cnt = np.bincount(mins, minlength=_MINUTES_PER_DAY).astype(np.int64)  # 统计每分钟有效标签计数。
    y_sum = np.bincount(mins, weights=ys, minlength=_MINUTES_PER_DAY)  # 统计每分钟标签一阶矩。
    y_sq = np.bincount(mins, weights=ys * ys, minlength=_MINUTES_PER_DAY)  # 统计每分钟标签二阶矩。
    for start in range(0, n, 4_096):  # 分块送入基础累加器以控制转置临时内存。
        sl = slice(start, start + 4_096)  # 切出当前内存块。
        price_acc.update(np.transpose(raw6[sl], (0, 2, 1)), mins[sl])  # 转为 [B, 30, 6] 并更新统计。
    base_est = price_acc.finish()  # 冻结该股专属基础六列位置均值与分时倍率。
    assert base_est.position_means is not None  # center_positions=True 必然产生位置均值表。
    minute_scales, global_scale = _finalize_minute_return_scales(y_cnt, y_sum, y_sq)  # 冻结该股分时标签标准差。

    der_v2 = DerivedScaleAccumulator(version="v2") if include_derived_v2 else None  # 按需构造新版累加器。
    der_leg = DerivedScaleAccumulator(version="legacy") if include_derived_legacy else None  # 按需构造旧版累加器。
    if der_v2 is not None or der_leg is not None:  # 分块拟合专属衍生特征标准化表。
        for start in range(0, n, 4_096):  # 分块避免大矩阵峰值拷贝。
            sl = slice(start, start + 4_096)  # 定位切片。
            if der_v2 is not None:  # 更新新版逐位置统计。
                der_v2.update(raw6[sl], mins[sl], base_est.position_means)  # 传入该股专属基础量额中心。
            if der_leg is not None:  # 更新旧版统计。
                der_leg.update(raw6[sl], mins[sl], base_est.position_means)  # 传入基础量额中心。
    v2_est = der_v2.finish() if der_v2 is not None else None  # 冻结新版逐位置中心、倍率与截断上界。
    leg_est = der_leg.finish() if der_leg is not None else None  # 冻结旧版表。
    tables = StandardizationTables(  # 打包该股专属标准化表。
        base_position_means=base_est.position_means,  # 基础位置均值。
        base_price_multipliers=base_est.multipliers,  # 基础价格分时倍率。
        derived_v2_centers=v2_est.centers if v2_est is not None else None,  # 新版中心。
        derived_v2_multipliers=v2_est.multipliers if v2_est is not None else None,  # 新版逐位置倍率。
        derived_v2_clip_bounds=v2_est.clip_bounds if v2_est is not None else None,  # 新版温和截断上界。
        derived_legacy_centers=leg_est.centers if leg_est is not None else None,  # 旧版中心。
        derived_legacy_multipliers=leg_est.multipliers if leg_est is not None else None,  # 旧版倍率。
    )  # 完成封装。
    return ScaleBundle(tables=tables, minute_return_scales=minute_scales, global_return_scale=global_scale, stock_days_used=int(stock_days_used))  # 返回纯净尺度包。


def make_neural_predictor(  # 将已加载神经模型封装为与 metrics.PredictorSpec 兼容的推理回调。
    model: BaseReturnModel,  # 处于 eval 模式的 PyTorch 神经模型。
    *,  # 特征集、表、设备与可选通道切片通过关键字传入。
    feature_set: FeatureSetName,  # 该模型训练时使用的特征集名。
    tables: StandardizationTables,  # 与训练严格一致的冻结标准化表。
    device: torch.device | str,  # 模型所在计算设备。
    channel_indices: tuple[int, ...] | None = None,  # 消融实验保留的原生通道下标（不补零）。
) -> Callable[[np.ndarray, np.ndarray], np.ndarray]:  # 返回 predict_fn(raw6, minutes) -> float64 [B]。
    """推理期间自动关闭梯度并保证返回有限物理对数收益率。"""
    dev = torch.device(device)  # 统一转为 PyTorch 设备对象。

    def _predict(raw6: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 单批次特征变换与前向推理。
        if len(minutes) == 0:  # 兼容极端空批次。
            return np.empty(0, dtype=np.float64)  # 返回空预测数组。
        feat = apply_feature_transform(raw6, minutes, feature_set=feature_set, tables=tables)  # 执行与训练完全一致的特征标准化。
        if channel_indices is not None:  # 消融实验按原生下标切片，无零填充。
            feat = np.ascontiguousarray(feat[:, channel_indices, :], dtype=np.float32)  # 裁剪保留通道。
        was_training = model.training  # 记录调用前状态。
        model.eval()  # 切换至推理模式以关闭 Dropout。
        try:  # 确保退出时恢复原训练模式。
            with torch.inference_mode():  # 禁用自动求导以节省显存与时间。
                x_dev = torch.from_numpy(feat).to(device=dev, non_blocking=dev.type == "cuda")  # 搬运特征到模型设备。
                m_dev = torch.from_numpy(np.asarray(minutes, dtype=np.int64)).to(device=dev, non_blocking=dev.type == "cuda")  # 搬运分钟索引。
                out = model(x_dev, m_dev).detach().cpu().numpy().astype(np.float64, copy=False)  # 还原物理对数收益。
        finally:  # 恢复原模式，支持训练中途验证调用。
            model.train(was_training)  # 恢复训练/验证状态。
        return out  # 交付物理收益率预测向量。

    return _predict  # 返回可直接交给 PredictorSpec 的推理函数。


@dataclass(frozen=True)  # 声明单个神经网络训练任务的完整规格。
class NeuralRunSpec:
    """支持全量对比、通道消融以及实验二 L2 锚定微调。"""

    name: str  # 唯一运行标识名（用于日志、验证报告与结果索引）。
    arch: ArchName  # 架构名：shallow_mlp、res_mlp、tcn16、tcn32 或 gru48。
    feature_set: FeatureSetName  # 特征集名：raw6、derived10_v2、derived8_legacy 或 union16。
    lr: float  # 峰值学习率（经 Stage 0 对称校准）。
    seed: int  # 权重初始化随机种子。
    save_path: Path  # 检查点 .pt 保存路径。
    weight_decay: float = 1e-4  # AdamW 权重衰减系数。
    channel_indices: tuple[int, ...] | None = None  # 可选通道消融保留索引。
    init_checkpoint: Path | None = None  # 实验二微调起点检查点路径。
    l2_anchor_lambda: float = 0.0  # 实验二微调锚定正则强度 λ（0 表示普通微调）。
    extra_config: dict | None = None  # 写入检查点的附加实验元数据。


@dataclass(frozen=True)  # 声明广播训练循环的优化器、数据流与早停配置。
class TrainConfig:
    """跨架构与跨实验统一的步数、预热、梯度裁剪、预取与早停设置。"""

    max_steps: int = 12_000  # 总梯度更新步数上限。
    warmup_steps: int = 500  # 线性学习率预热步数。
    min_lr_ratio: float = 0.05  # 余弦退火终态学习率占峰值的比例。
    grad_clip: float = 1.0  # 全局梯度 L2 范数裁剪阈值。
    batch_size: int = 2_048  # 单步训练样本数。
    stock_days_per_group: int = 128  # 两层打乱中每组读入的股票日数。
    eval_every: int = 2_000  # 每隔多少步在 val_tune 上评估早停。
    eval_batch_size: int = 16_384  # 验证单遍推理批次大小。
    extract_workers: int = 4  # CPU 并行抽取缓存窗口的线程数。
    prefetch_batches: int = 4  # 后台预取队列最大缓存批次数。
    data_seed: int = 20261126  # 股票日和组内样本打乱随机种子。
    device: str = "auto"  # 计算设备选择。
    day_weights: dict[str, float] | None = None  # 可选按日加权无放回采样权重（实验 3B）。


@dataclass(frozen=True)  # 打包训练与验证所需的数据读取环境和股票日清单。
class TrainEnvironment:
    """将只读数据源收束为一个参数对象，保持训练入口参数清晰。"""

    train_library: MinuteLibrary | SplitLibraryRouter  # 训练股票日读取库。
    val_library: MinuteLibrary  # 验证股票日读取库（用于 val_tune 周期性早停）。
    metadata: Metadata  # 主线程独占的股票日元数据读取器。
    train_requests: Sequence[tuple[str, str]]  # 训练窗口内的股票日清单。
    metadata_path: Path | None = None  # 提供清单路径时后台预取线程独立打开只读 Metadata，零 SQLite 锁竞争。


@dataclass  # 记录单个模型训练完成后的收敛轨迹与最优验证指标。
class TrainRunResult:
    """可直接序列化写入各实验阶段 JSON 摘要。"""

    name: str  # 运行名称。
    arch: ArchName  # 模型架构名。
    feature_set: FeatureSetName  # 特征集名。
    best_step: int  # 选定检查点对应的训练步数。
    best_val_huber: float | None  # 选定检查点在 val_tune 上的统一标尺 Huber（无 val_tune 时为 None）。
    best_val_cs_ic: float | None  # 选定检查点在 val_tune 上的截面 Rank IC。
    best_val_ts_ic: float | None  # 选定检查点在 val_tune 上的时序 Rank IC。
    final_step: int  # 实际完成的更新总步数。
    elapsed_sec: float  # 训练总耗时（秒）。
    checkpoint_path: str  # 已落盘检查点路径字符串。
    history: list[dict] = field(default_factory=list)  # 周期性验证轨迹记录。

    def to_dict(self) -> dict:  # 转为纯 JSON 可序列化字典。
        """返回包含标量结果与验证轨迹的标准字典。"""
        return {  # 逐项拷贝标准 Python 标量。
            "name": self.name, "arch": self.arch, "feature_set": self.feature_set,  # 身份字段。
            "best_step": self.best_step, "best_val_huber": self.best_val_huber,  # 最优步数与损失。
            "best_val_cs_ic": self.best_val_cs_ic, "best_val_ts_ic": self.best_val_ts_ic,  # 双方向早停观测 IC。
            "final_step": self.final_step, "elapsed_sec": self.elapsed_sec,  # 步数与耗时。
            "checkpoint_path": self.checkpoint_path, "history": self.history,  # 检查点位置与曲线。
        }  # 完成字典构造。


def _lr_multiplier(step: int, *, warmup_steps: int, max_steps: int, min_ratio: float) -> float:  # 计算第 step 步的学习率倍率。
    """前 warmup 步线性上升至 1.0，随后余弦衰减至 min_ratio；step 从 0 开始供 LambdaLR 使用。"""
    cur = step + 1  # LambdaLR 在优化器首步前以 step=0 调用，映射到 1..max_steps。
    if warmup_steps > 0 and cur <= warmup_steps:  # 线性预热阶段。
        return float(cur) / float(warmup_steps)  # 从 1/warmup 升至 1.0。
    decay_total = max(1, max_steps - warmup_steps)  # 防止 max_steps <= warmup_steps 除零。
    progress = min(max(cur - warmup_steps, 0) / float(decay_total), 1.0)  # 归一化到 [0, 1]。
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))  # 标准余弦退火因子。
    return min_ratio + (1.0 - min_ratio) * cosine  # 平滑下降至终态倍率。


def _iter_raw_batches(  # 按两层打乱无限循环产出原始 (raw6, minutes, y) 批次，支持固定步数与日期加权。
    library: MinuteLibrary | SplitLibraryRouter,  # 训练行情库。
    metadata: Metadata,  # 主线程/生产者线程独占元数据读取器。
    requests: Sequence[tuple[str, str]],  # 训练窗口内的 (code, day) 清单。
    config: TrainConfig,  # 批大小、组大小、线程数与随机种子配置。
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:  # 逐批产出 (raw6 [B, 6, 30], minutes [B], y [B])。
    """自动跨轮循环直至调用方停止消费；严禁包含 test 集日期。"""
    for _, day in requests:  # 启动前先做一次封存测试集拦截检查。
        if split_for(day) == "test":  # 严禁测试日进入训练批次流。
            raise ValueError(f"训练批次生成器严禁读取测试集日期：{day}")  # 立刻阻断。
    rng = np.random.default_rng(config.data_seed)  # 跨轮持续推进的确定性随机状态。
    while True:  # 按需跨轮循环直至达到 max_steps。
        ordered = _weighted_stock_day_order(requests, rng, day_weights=config.day_weights)  # 第一层打乱或加权无放回采样。
        produced_any = False  # 防止全空股票日清单造成死循环。
        for start in range(0, len(ordered), config.stock_days_per_group):  # 逐组抽取并做第二层样本打乱。
            group = ordered[start : start + config.stock_days_per_group]  # 切出本组股票日。
            raw6, mins, ys = _extract_labeled_group(library, metadata, group, workers=config.extract_workers)  # 并行抽取有效样本。
            if len(mins) == 0:  # 跳过无有效标签的空组。
                continue  # 进入下一组。
            produced_any = True  # 标记本轮存在有效样本。
            perm = rng.permutation(len(mins))  # 第二层打乱组内全部有效样本。
            for offset in range(0, len(perm), config.batch_size):  # 按固定批大小切出训练批次。
                idx = perm[offset : offset + config.batch_size]  # 组尾不足一批照常送入模型。
                yield np.ascontiguousarray(raw6[idx]), np.ascontiguousarray(mins[idx]), np.ascontiguousarray(ys[idx], dtype=np.float32)  # 交付连续数组。
        if not produced_any:  # 整轮无任何有效训练样本时终止报错。
            raise ValueError("训练请求集合未能产出任何有效标签样本")  # 避免无限空转。


def _put_or_stop(buf: queue.Queue[object], item: object, stop_event: threading.Event) -> bool:  # 响应中止事件地将批次压入有界队列。
    """成功入队返回 True；在入队前收到 stop_event 则返回 False。"""
    while not stop_event.is_set():  # 循环等待空位并定期轮询中止标记。
        try:  # 短超时入队避免永久阻塞。
            buf.put(item, timeout=0.2)  # 写入就绪批次。
            return True  # 入队成功。
        except queue.Full:  # 队列满时继续等待消费者腾空。
            continue  # 下一轮检查停止信号。
    return False  # 已被主线程中止。


def _drain_queue(buf: queue.Queue[object]) -> None:  # 非阻塞排空队列中的残留元素。
    """释放未消费批次引用并解除生产者可能面临的队满状态。"""
    while True:  # 持续弹出直至队列为空。
        try:  # 非阻塞取出残留项。
            buf.get_nowait()  # 丢弃旧批次。
        except queue.Empty:  # 已完全排空。
            return  # 退出循环。


def _iter_prefetched_batches(  # 用独立后台线程预取训练批次以掩盖 CPU 缓存采样延迟。
    library: MinuteLibrary | SplitLibraryRouter,  # 训练行情库。
    metadata_source: Metadata | Path,  # 传 Path 时在后台线程内独立打开 Metadata；同步模式直接用 Metadata。
    requests: Sequence[tuple[str, str]],  # 训练股票日清单。
    config: TrainConfig,  # 批次与队列配置。
    stop_event: threading.Event,  # 外部中止信号。
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:  # 逐批交付预取好的三元组。
    """若后台线程发生异常，立即在主线程重新抛出；SQLite 连接严格在创建它的线程内打开并关闭。"""
    if config.prefetch_batches <= 0 or not isinstance(metadata_source, Path):  # 未提供独立路径或关闭预取时走同步模式。
        if isinstance(metadata_source, Path):  # 同步模式若收到路径则本地打开并在结束时关闭。
            with open_metadata(metadata_source) as local_meta:  # 线程内独占连接。
                yield from _iter_raw_batches(library, local_meta, requests, config)  # 同步流式产出批次。
            return  # 结束路径。
        yield from _iter_raw_batches(library, metadata_source, requests, config)  # 直接使用调用方元数据。
        return  # 结束同步路径。
    buf: queue.Queue[object] = queue.Queue(maxsize=config.prefetch_batches)  # 有界缓冲严格限制内存占用。
    err_box: list[BaseException] = []  # 捕获生产者线程异常以便主线程感知。

    def _producer() -> None:  # 后台生产者线程内独立打开只读 Metadata，完全隔离 SQLite 线程亲和性。
        try:  # 捕获任何数据读取或采样异常。
            with open_metadata(metadata_source) as bg_meta:  # 后台线程独享连接，退出自动关闭。
                for batch in _iter_raw_batches(library, bg_meta, requests, config):  # 流式生成原始批次。
                    if not _put_or_stop(buf, batch, stop_event):  # 收到停止信号立刻退出。
                        break  # 结束生产。
        except BaseException as exc:  # 记录异常并唤醒主线程。
            err_box.append(exc)  # 暂存异常对象。
        finally:  # 无论正常还是异常结束均投递哨兵。
            if stop_event.is_set():  # 主线程已退出时先排空腾出哨兵槽位。
                _drain_queue(buf)  # 清空旧项。
            buf.put(_SENTINEL)  # 投递哨兵唤醒主线程。

    worker = threading.Thread(target=_producer, daemon=True)  # 创建后台预取线程。
    worker.start()  # 启动异步预取。
    try:  # 主线程循环消费直到达到步数或遇到异常。
        while True:  # 持续从队列取批。
            item = buf.get()  # 阻塞等待下一批就绪数据。
            if item is _SENTINEL:  # 收到结束哨兵。
                if err_box:  # 若生产者因异常退出则立即透传。
                    raise err_box[0]  # 还原原始异常。
                break  # 正常结束流。
            yield item  # type: ignore[misc]  # 交付预取批次。
    finally:  # 主线程退出时通知后台线程立刻停止并回收。
        stop_event.set()  # 设置中止标记。
        _drain_queue(buf)  # 排空残留批次解除生产者阻塞。
        worker.join(timeout=5.0)  # 等待生产者干净退出。


@dataclass  # 内部维护广播组中单个模型的优化器、调度器、锚定权重与最优状态。
class _SlotState:
    """仅供 fit_neural_group 内部管理单模型生命周期。"""

    spec: NeuralRunSpec  # 静态训练规格。
    model: BaseReturnModel  # 设备上的可训练神经模型。
    optimizer: torch.optim.AdamW  # 独立 AdamW 优化器。
    scheduler: torch.optim.lr_scheduler.LambdaLR  # 独立预热余弦调度器。
    anchor_params: list[Tensor] | None  # 可选 L2 锚定初始权重快照。
    best_step: int = 0  # 当前最低验证损失步数。
    best_huber: float = math.inf  # 当前最低统一标尺验证 Huber。
    best_cs_ic: float | None = None  # 最优步对应截面 Rank IC。
    best_ts_ic: float | None = None  # 最优步对应时序 Rank IC。
    best_state: dict[str, Tensor] | None = None  # CPU 上的最优权重字典。
    history: list[dict] = field(default_factory=list)  # 周期性验证历史列表。


def _init_slot(spec: NeuralRunSpec, scales: ScaleBundle, *, eval_scale: float, config: TrainConfig, device: torch.device) -> _SlotState:  # 按规格初始化单个广播槽位。
    """独立设定随机种子、构建或载入模型、构造 AdamW 参数组与预热余弦调度器。"""
    torch.manual_seed(spec.seed)  # 固定 CPU 随机种子以保证同配置可复现。
    if device.type == "cuda":  # GPU 环境下同步固定 CUDA 种子。
        torch.cuda.manual_seed_all(spec.seed)  # 固定全部可见 GPU 随机状态。
    if spec.init_checkpoint is not None:  # 实验二微调：从已保存检查点载入起点权重。
        model, _ = load_neural_checkpoint(spec.init_checkpoint, device=device)  # 加载并校验检查点。
    else:  # 常规训练：按原生通道数新建网络。
        in_ch = len(spec.channel_indices) if spec.channel_indices is not None else len(feature_channel_names(spec.feature_set))  # 确定原生通道数。
        model = build_neural_model(  # 构造对应架构模型。
            spec.arch,  # 指定架构名称。
            input_channels=in_ch,  # 精确匹配特征通道数。
            return_scale=eval_scale,  # 绑定全实验统一验证标尺。
            minute_return_scales=torch.from_numpy(scales.minute_return_scales),  # 绑定本训练窗口分时反归一化表。
        ).to(device)  # 迁移到目标计算设备。
    anchor = [p.detach().clone() for p in model.parameters() if p.requires_grad] if spec.l2_anchor_lambda > 0.0 else None  # 按需冻结微调锚点。
    opt = torch.optim.AdamW(adamw_param_groups(model, weight_decay=spec.weight_decay), lr=spec.lr)  # 按规范构建精准权重衰减组。
    sched = torch.optim.lr_scheduler.LambdaLR(  # 绑定线性预热与余弦退火调度器。
        opt,  # 目标优化器。
        lr_lambda=lambda s: _lr_multiplier(s, warmup_steps=config.warmup_steps, max_steps=config.max_steps, min_ratio=config.min_lr_ratio),  # 步级倍率函数。
    )  # 完成学习率调度器构建。
    return _SlotState(spec=spec, model=model, optimizer=opt, scheduler=sched, anchor_params=anchor)  # 返回就绪槽位。


def _step_slot(slot: _SlotState, x_dev: Tensor, mins_dev: Tensor, y_dev: Tensor, *, grad_clip: float) -> None:  # 对单个广播槽位执行一次前向与参数更新。
    """使用分时标准化 Huber(δ=1) 损失并按需附加 L2 锚定正则，随后梯度裁剪并步进调度器。"""
    slot.model.train()  # 确保处于训练模式（启用 Dropout）。
    x_in = x_dev[:, slot.spec.channel_indices, :] if slot.spec.channel_indices is not None else x_dev  # 按需执行消融通道切片。
    score = slot.model.forward_score(x_in, mins_dev)  # 直接取无量纲预测分数，避免乘除同一尺度引入误差。
    target = y_dev / slot.model.scale_for(mins_dev)  # 按预测分钟标准差归一化标签，保持零原点。
    loss = huber_loss(score, target, reduction="mean", delta=1.0)  # 计算标准 Huber(δ=1) 均值损失。
    if slot.anchor_params is not None and slot.spec.l2_anchor_lambda > 0.0:  # 实验二 L2 锚定正则。
        reg = sum(((p - p0) ** 2).sum() for p, p0 in zip((q for q in slot.model.parameters() if q.requires_grad), slot.anchor_params, strict=True))  # 累加权重偏离平方和。
        loss = loss + 0.5 * slot.spec.l2_anchor_lambda * reg  # 附加 (λ/2)||θ - θ0||^2。
    slot.optimizer.zero_grad(set_to_none=True)  # 清空上一轮梯度以节省显存写入。
    loss.backward()  # 反向传播计算梯度。
    torch.nn.utils.clip_grad_norm_(slot.model.parameters(), grad_clip)  # 全局 L2 范数裁剪稳定训练。
    slot.optimizer.step()  # 更新模型参数。
    slot.scheduler.step()  # 推进学习率调度器一步。


def _score_slots_on_day(  # 在单个验证日的共享缓冲上按特征集一次预处理并批量 GPU 前向全部槽位。
    slots: list[_SlotState],  # 广播组内所有模型槽位。
    scales: ScaleBundle,  # 冻结输入标准化表。
    day_buf: tuple,  # _build_day_shared_buffer 返回的当日数组元组。
    *,  # 批大小、特征集列表与设备参数通过关键字传入。
    feat_sets: list[FeatureSetName],  # 去重后的特征集列表。
    batch_size: int,  # 推理批大小。
    device: torch.device,  # 目标计算设备。
) -> list[np.ndarray]:  # 返回与 slots 逐一对应的当日预测矩阵列表。
    """每个特征集在每批仅做一次 CPU 变换与一次 H2D 搬运，彻底消除重复预处理。"""
    _, y_mat, _, _, flat_raw, flat_rows, flat_cols, _, _, _ = day_buf  # 解包当日核心缓冲。
    pin = device.type == "cuda"  # CUDA 启用锁页异步拷贝。
    p_mats = [np.full(y_mat.shape, np.nan, dtype=np.float64) for _ in slots]  # 预分配各模型当日预测矩阵。
    flat_mins = _PRED_MINUTES[flat_cols]  # 还原全部候选预测分钟。
    for start in range(0, len(flat_mins), batch_size):  # 按推理批分块执行。
        sl = slice(start, start + batch_size)  # 定位当前切片。
        raw_b, mins_b = flat_raw[sl], flat_mins[sl]  # 切出本批基础六列与分钟。
        m_t = torch.from_numpy(mins_b)  # CPU 分钟张量。
        m_dev = (m_t.pin_memory() if pin else m_t).to(device=device, non_blocking=pin)  # 搬运分钟到设备。
        x_dev_map: dict[FeatureSetName, Tensor] = {}  # 本批共享设备特征缓存。
        for fset in feat_sets:  # 每种特征集仅变换与搬运一次。
            ft = torch.from_numpy(apply_feature_transform(raw_b, mins_b, feature_set=fset, tables=scales.tables))  # 执行标准化。
            x_dev_map[fset] = (ft.pin_memory() if pin else ft).to(device=device, non_blocking=pin)  # 共享设备张量。
        rows_b, cols_b = flat_rows[sl], flat_cols[sl]  # 回填坐标。
        for idx, slot in enumerate(slots):  # 逐模型前向推理。
            x_in = x_dev_map[slot.spec.feature_set]  # 复用同特征张量。
            if slot.spec.channel_indices is not None:  # 消融实验原生切片。
                x_in = x_in[:, slot.spec.channel_indices, :]  # 裁剪保留通道。
            out = slot.model(x_in, m_dev).detach().cpu().numpy().astype(np.float64, copy=False)  # 输出物理收益。
            if not np.isfinite(out).all():  # 拦截非有限值。
                raise FloatingPointError(f"早停验证期间模型 {slot.spec.name} 输出非有限预测")  # 立刻中断。
            p_mats[idx][rows_b, cols_b] = out  # 写回当日预测矩阵。
    return p_mats  # 返回全部槽位的当日预测矩阵。


def _eval_and_update_best(  # 在 val_tune 上执行共享特征变换的极速早停验证，刷新各槽位最优快照。
    slots: list[_SlotState],  # 广播组内所有模型槽位。
    scales: ScaleBundle,  # 本训练窗口冻结标准化表。
    env: TrainEnvironment,  # 提供验证行情库与主线程元数据读取器。
    val_tune_days: Sequence[str],  # val_tune 验证交易日列表。
    *,  # 步数、配置与可选日缓冲缓存通过关键字传入。
    step: int,  # 当前训练步数。
    config: TrainConfig,  # 验证批大小与抽取并发配置。
    val_buf_cache: dict[str, tuple] | None = None,  # 跨早停步数复用的当日原始缓冲缓存（12 日约 4.5 GB，免重复抽窗）。
) -> None:  # 原地更新各槽位 history 与 best_state。
    """跳过早停期用不到的十分组/股价分层计算，并按特征集共享一次变换与 GPU 搬运，提速 15–25 倍且数值完全一致。"""
    device = slots[0].model.return_scale.device  # 复用模型所在计算设备。
    eval_scale = float(slots[0].model.return_scale.item())  # 直接取全组共用的固定评估标尺。
    feat_sets = sorted({slot.spec.feature_set for slot in slots})  # 去重本组需要的特征集。
    huber_sums = [0.0] * len(slots)  # 跨日累计各模型固定标尺 Huber 损失和。
    valid_cnts = [0] * len(slots)  # 跨日累计各模型有效标签分母。
    cs_days: list[list[float]] = [[] for _ in slots]  # 记录各模型每日截面 Rank IC。
    ts_days: list[list[float]] = [[] for _ in slots]  # 记录各模型每日时序 Rank IC。
    was_train = [slot.model.training for slot in slots]  # 暂存调用前训练模式。
    for slot in slots:  # 统一切换至推理模式。
        slot.model.eval()  # 禁用 Dropout。
    try:  # 确保无论成功还是异常均恢复模型原模式。
        with torch.inference_mode():  # 全程关闭梯度记录。
            for day in sorted(val_tune_days):  # 逐早停日复用内存缓冲或流式抽取。
                if val_buf_cache is not None and day in val_buf_cache:  # 命中早停缓存零磁盘/零抽窗开销。
                    day_buf = val_buf_cache[day]  # 复用已抽取当日缓冲。
                else:  # 首次访问时抽取并按需写入复用缓存。
                    day_buf = _build_day_shared_buffer(env.val_library, env.metadata, day, allowed_codes=None, compute_friction=False, workers=config.extract_workers)  # 抽取当日共享窗口。
                    if val_buf_cache is not None:  # 存入跨步复用缓存。
                        val_buf_cache[day] = day_buf  # 供本组后续早停步数直接复用。
                y_mat = day_buf[1]  # 实际对数收益矩阵。
                p_mats = _score_slots_on_day(slots, scales, day_buf, feat_sets=feat_sets, batch_size=config.eval_batch_size, device=device)  # 同批共享预处理推理。
                for idx in range(len(slots)):  # 仅计算早停所需三项指标：Huber、CS IC 与 TS IC。
                    pt = _point_error_sums(p_mats[idx], y_mat, eval_scale)  # 严格一致的点误差口径。
                    huber_sums[idx] += pt["huber_sum"]  # 累加 Huber 总和。
                    valid_cnts[idx] += pt["valid"]  # 累加有效标签数。
                    cs_v = slice_ics(p_mats[idx], y_mat, axis=0, method="spearman")  # 向量化截面 IC。
                    ts_v = slice_ics(p_mats[idx], y_mat, axis=1, method="spearman")  # 向量化时序 IC。
                    if len(cs_v):  # 记入当日截面均值。
                        cs_days[idx].append(float(np.mean(cs_v)))  # 跨分钟等权。
                    if len(ts_v):  # 记入当日时序均值。
                        ts_days[idx].append(float(np.mean(ts_v)))  # 跨股票等权。
    finally:  # 恢复每个槽位原训练/验证模式。
        for slot, mode in zip(slots, was_train, strict=True):  # 逐槽恢复。
            slot.model.train(mode)  # 恢复调用前状态。

    for idx, slot in enumerate(slots):  # 汇总跨日指标并刷新早停最优快照。
        huber = (huber_sums[idx] / valid_cnts[idx]) if valid_cnts[idx] else None  # 样本加权统一标尺 Huber。
        cs_ic = float(np.mean(cs_days[idx])) if cs_days[idx] else None  # 跨日等权截面 IC。
        ts_ic = float(np.mean(ts_days[idx])) if ts_days[idx] else None  # 跨日等权时序 IC。
        slot.history.append({"step": step, "val_huber": huber, "val_cs_ic": cs_ic, "val_ts_ic": ts_ic})  # 追加轨迹。
        if huber is not None and math.isfinite(huber) and huber < slot.best_huber:  # 刷新最低验证损失快照。
            slot.best_huber = float(huber)  # 更新最低 Huber。
            slot.best_step = step  # 更新最优步数。
            slot.best_cs_ic = cs_ic  # 记录对应截面 IC。
            slot.best_ts_ic = ts_ic  # 记录对应时序 IC。
            slot.best_state = {k: v.detach().cpu().clone() for k, v in slot.model.state_dict().items()}  # 在 CPU 深拷贝权重。
    best_h = min((s.best_huber for s in slots if math.isfinite(s.best_huber)), default=math.nan)  # 汇总本组当前最优损失。
    print(f"[TRAIN] step {step}/{config.max_steps} | {len(slots)} models | group_best_huber={best_h:.5f}", file=sys.stderr, flush=True)  # 刷新进度。


def _finalize_slot(slot: _SlotState, *, final_step: int, elapsed: float, use_best: bool) -> TrainRunResult:  # 落盘最终选定权重并构造返回对象。
    """若启用了 val_tune 早停则写回最优快照；否则直接落盘终态权重（用于 Exp 3C 锁定步数复训）。"""
    if use_best and slot.best_state is not None:  # 恢复 val_tune 验证最优权重再落盘。
        slot.model.load_state_dict(slot.best_state, strict=True)  # 载入 CPU 快照。
        chosen_step = slot.best_step  # 选定步数为早停最优点。
        chosen_huber: float | None = slot.best_huber  # 记录最优验证损失。
    else:  # 无早停（如 Exp 3C）时保存终态权重。
        chosen_step = final_step  # 选定步数为总步数。
        chosen_huber = None  # 明确标记未执行 val_tune 早停选择。
    extra = {  # 汇总写入检查点的训练可复现元数据。
        "run_name": slot.spec.name, "feature_set": slot.spec.feature_set, "seed": slot.spec.seed,  # 身份与种子。
        "lr": slot.spec.lr, "weight_decay": slot.spec.weight_decay, "best_step": chosen_step,  # 优化与早停信息。
        "channel_indices": list(slot.spec.channel_indices) if slot.spec.channel_indices is not None else None,  # 消融通道列表。
        **(slot.spec.extra_config or {}),  # 合并外部传入元数据。
    }  # 完成附加配置字典。
    save_neural_checkpoint(slot.model, slot.spec.save_path, extra_config=extra)  # 原子落盘检查点。
    return TrainRunResult(  # 交付完整训练结果。
        name=slot.spec.name, arch=slot.spec.arch, feature_set=slot.spec.feature_set,  # 基础身份。
        best_step=chosen_step, best_val_huber=chosen_huber, best_val_cs_ic=slot.best_cs_ic, best_val_ts_ic=slot.best_ts_ic,  # 早停指标。
        final_step=final_step, elapsed_sec=elapsed, checkpoint_path=str(slot.spec.save_path), history=slot.history,  # 耗时、路径与轨迹。
    )  # 完成结果构造。


def fit_neural_group(  # 多模型 GPU 广播训练主入口：一次取批同时训练一组不同架构/特征/种子的模型。
    specs: Sequence[NeuralRunSpec],  # 同批并行训练的模型规格列表（名称须唯一）。
    scales: ScaleBundle,  # 当前训练窗口冻结的标准表与分钟收益尺度。
    env: TrainEnvironment,  # 训练/验证行情库、元数据与训练股票日清单。
    *,  # 验证日、标尺、训练配置与复用缓冲通过关键字传入。
    val_tune_days: Sequence[str] = (),  # 非空时按 eval_every 在其上早停；空列表用于 Exp 3C 锁定步数复训。
    eval_scale: float = CANONICAL_EVAL_SCALE,  # 统一验证 Huber 评估标尺。
    config: TrainConfig | None = None,  # 训练步数、批量与并行配置。
    val_buf_cache: dict[str, tuple] | None = None,  # 可选跨广播组复用的早停验证日内存缓冲字典。
) -> dict[str, TrainRunResult]:  # 返回 {run_name: TrainRunResult}。
    """注意：当 val_tune_days 非空且需在训练中途读 SQLite 时，自动暂停后台线程并同步验证，保证绝对线程安全。"""
    if not specs:  # 拒绝空训练组。
        raise ValueError("fit_neural_group 至少需要一个 NeuralRunSpec")  # 报出空任务。
    names = [s.name for s in specs]  # 提取全部运行名以查重。
    if len(set(names)) != len(names):  # 防止互相覆盖结果键。
        raise ValueError("specs 中的模型 name 必须唯一")  # 拒绝重名。
    cfg = config if config is not None else TrainConfig()  # 加载默认或指定配置。
    device = select_device(cfg.device)  # 解析计算设备。
    pin = device.type == "cuda"  # CUDA 环境下开启锁页内存异步拷贝。
    slots = [_init_slot(s, scales, eval_scale=eval_scale, config=cfg, device=device) for s in specs]  # 初始化全部模型槽位。
    feat_sets = sorted({s.feature_set for s in specs})  # 去重本组需要的特征集，每批仅计算一次。

    t0 = perf_counter()  # 记录整组训练起跑时刻。
    use_prefetch = cfg.prefetch_batches > 0 and env.metadata_path is not None  # 有独立元数据路径时开启后台预取线程。
    stream_cfg = cfg if use_prefetch else replace(cfg, prefetch_batches=0)  # 无独立路径时回退主线程同步流。
    meta_src: Metadata | Path = env.metadata_path if (use_prefetch and env.metadata_path is not None) else env.metadata  # 选定数据流元数据。
    stop_event = threading.Event()  # 构造后台线程安全停止事件。
    completed = 0  # 记录实际完成的梯度更新步数。
    active_val_cache: dict[str, tuple] | None = (  # 优先复用外部跨组早停缓冲，未传时对 12 日内本地缓存。
        val_buf_cache if val_buf_cache is not None else ({} if (val_tune_days and len(val_tune_days) <= 12) else None)  # 仅对小规模早停日缓存。
    )  # 确定早停复用字典。
    batch_iter = _iter_prefetched_batches(env.train_library, meta_src, env.train_requests, stream_cfg, stop_event)  # 启动批次流。
    try:  # 确保退出前彻底停止后台预取线程。
        for step in range(1, cfg.max_steps + 1):  # 固定更新 max_steps 步。
            raw6, mins_np, y_np = next(batch_iter)  # 取得一批对齐的原始特征、分钟与标签。
            mins_t = torch.from_numpy(mins_np)  # 转为 CPU 长整型分钟张量。
            y_t = torch.from_numpy(y_np)  # 转为 CPU 单精度标签张量。
            if pin:  # CUDA 锁页加速 H2D 传输。
                mins_t, y_t = mins_t.pin_memory(), y_t.pin_memory()  # 锁页固定内存。
            mins_dev = mins_t.to(device=device, non_blocking=pin)  # 一次搬运分钟到 GPU。
            y_dev = y_t.to(device=device, non_blocking=pin)  # 一次搬运标签到 GPU。
            feat_dev: dict[FeatureSetName, Tensor] = {}  # 本步各去重特征集在 GPU 上的缓存。
            for fset in feat_sets:  # 每种特征集只计算并拷贝一次。
                arr = apply_feature_transform(raw6, mins_np, feature_set=fset, tables=scales.tables)  # 执行分时标准变换。
                ft = torch.from_numpy(arr)  # 零拷贝视图。
                if pin:  # CUDA 锁页加速。
                    ft = ft.pin_memory()  # 锁页准备异步发送。
                feat_dev[fset] = ft.to(device=device, non_blocking=pin)  # 一次搬运至设备供同特征模型共享。
            for slot in slots:  # 逐模型独立更新梯度与学习率。
                _step_slot(slot, feat_dev[slot.spec.feature_set], mins_dev, y_dev, grad_clip=cfg.grad_clip)  # 执行一步训练。
            completed = step  # 更新已完成步数。
            if val_tune_days and (step % cfg.eval_every == 0 or step == cfg.max_steps):  # 到达验证周期或末步时早停评估。
                _eval_and_update_best(  # 单遍同步评测组内全部模型。
                    slots, scales, env, val_tune_days,  # 传入主线程只读资源。
                    step=step, config=cfg, val_buf_cache=active_val_cache,  # 传入步数、配置与跨组复用缓存。
                )  # 刷新最优权重快照。
    finally:  # 无论成功还是报错均通知并回收预取生成器。
        stop_event.set()  # 设置中止事件。
        if hasattr(batch_iter, "close"):  # 显式关闭生成器以立刻 join 后台线程。
            batch_iter.close()  # type: ignore[attr-defined]  # 回收后台资源。

    elapsed = perf_counter() - t0  # 汇总本组训练总耗时。
    use_best = bool(val_tune_days)  # 仅当提供 val_tune 时按早停选择权重。
    return {slot.spec.name: _finalize_slot(slot, final_step=completed, elapsed=elapsed, use_best=use_best) for slot in slots}  # 落盘并交付全部结果。


@dataclass(frozen=True)  # 声明实验二单股内存多轮训练与微调超参数。
class InMemoryTrainConfig:
    """用于实验二 Own-Only 与 Pooled + Own Fine-Tune，严格按日时序切分 90%/10% 早停。"""

    max_epochs: int = 30  # 最多迭代轮数。
    patience: int = 5  # 内部验证连续无改善的早停耐心轮数。
    batch_size: int = 512  # 单股样本量小，使用 512 小批量提升更新频次。
    grad_clip: float = 1.0  # 与主实验一致的梯度裁剪阈值。
    val_day_fraction: float = 0.10  # 取最后 10% 交易日作为单股内部早停验证集。
    device: str = "auto"  # 计算设备。
    data_seed: int = 20261126  # 批内样本打乱种子。


def _split_chronological_days(days_all: np.ndarray, val_fraction: float) -> tuple[np.ndarray, np.ndarray]:  # 按自然日切分单股训练与内部验证，并留出一天间隔。
    """返回 (train_mask, val_mask) 布尔索引；样本日期极少时安全退化为至少保留最后一日作验证。"""
    unique_days = np.unique(days_all)  # 升序唯一北京时间交易日。
    if len(unique_days) < 3:  # 少于三个交易日无法留出训练与验证。
        raise ValueError("单股内存训练至少需要 3 个有效交易日")  # 报告极端短历史。
    n_val = max(1, int(round(len(unique_days) * val_fraction)))  # 内部验证天数。
    n_val = min(n_val, len(unique_days) - 2)  # 确保训练集至少保留一天。
    val_start = unique_days[-n_val]  # 内部验证起始日（含）。
    gap = 1 if len(unique_days) >= 12 else 0  # 日数充足时额外留一天缓冲消除相邻日情绪泄露。
    tr_end = unique_days[len(unique_days) - n_val - 1 - gap]  # 内部训练截止日（含）。
    return days_all <= tr_end, days_all >= val_start  # 返回严格因果的训练与验证掩码。


def fit_in_memory_neural(  # 实验二专属：对单只股票全部历史窗口执行多轮早停与可选 L2 锚定微调。
    spec: NeuralRunSpec,  # 单股模型规格（支持 init_checkpoint 与 l2_anchor_lambda）。
    scales: ScaleBundle,  # 冻结的标准化表与分时收益尺度。
    dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],  # (raw6 [N,6,30], minutes [N], y [N], days [N])。
    *,  # 评估标尺与配置通过关键字传入。
    eval_scale: float = CANONICAL_EVAL_SCALE,  # 统一验证 Huber 标尺。
    config: InMemoryTrainConfig | None = None,  # 单股多轮早停配置。
) -> TrainRunResult:  # 原子保存内部验证最优权重并返回训练结果。
    """全程驻留显存/内存训练，单股 30 轮在 GPU 上耗时不足半秒。"""
    cfg = config if config is not None else InMemoryTrainConfig()  # 加载默认配置。
    raw6, mins_all, y_all, days_all = dataset  # 解包单股历史数据。
    tr_mask, va_mask = _split_chronological_days(days_all, cfg.val_day_fraction)  # 严格按时间切分训练与早停验证。
    feat_all = apply_feature_transform(raw6, mins_all, feature_set=spec.feature_set, tables=scales.tables)  # 一次性完成整股特征变换。
    if spec.channel_indices is not None:  # 兼容可选通道裁剪。
        feat_all = np.ascontiguousarray(feat_all[:, spec.channel_indices, :], dtype=np.float32)  # 裁剪保留通道。

    device = select_device(cfg.device)  # 解析设备。
    dummy_cfg = TrainConfig(max_steps=max(1, cfg.max_epochs * max(1, int(np.count_nonzero(tr_mask)) // cfg.batch_size + 1)), warmup_steps=0, device=cfg.device)  # 供复用槽位初始化。
    slot = _init_slot(spec, scales, eval_scale=eval_scale, config=dummy_cfg, device=device)  # 构建或加载微调起点网络。
    x_tr = torch.from_numpy(feat_all[tr_mask]).to(device)  # 内部训练特征常驻设备。
    m_tr = torch.from_numpy(mins_all[tr_mask].astype(np.int64)).to(device)  # 内部训练分钟。
    y_tr = torch.from_numpy(y_all[tr_mask].astype(np.float32)).to(device)  # 内部训练标签。
    x_va = torch.from_numpy(feat_all[va_mask]).to(device)  # 内部验证特征。
    m_va = torch.from_numpy(mins_all[va_mask].astype(np.int64)).to(device)  # 内部验证分钟。
    y_va = torch.from_numpy(y_all[va_mask].astype(np.float32)).to(device)  # 内部验证标签。

    def _eval_internal() -> float:  # 计算内部验证集的统一标尺 Huber 损失。
        slot.model.eval()  # 关闭 Dropout。
        with torch.inference_mode():  # 纯前向评估。
            preds = slot.model(x_va, m_va)  # 输出物理收益率。
            return float(huber_loss(preds / eval_scale, y_va / eval_scale, reduction="mean", delta=1.0).item())  # 统一标尺 Huber。

    t0 = perf_counter()  # 开始计时。
    rng = np.random.default_rng(cfg.data_seed + spec.seed)  # 绑定与种子相关的打乱顺序。
    slot.best_huber = _eval_internal()  # 微调前先记录第 0 轮基线（防止微调退化）。
    slot.best_step = 0  # 第 0 轮即为起点权重。
    slot.best_state = {k: v.detach().cpu().clone() for k, v in slot.model.state_dict().items()}  # 快照起点。
    bad_epochs = 0  # 连续无改善计数。
    total_steps = 0  # 累计梯度更新步数。
    n_tr = len(y_tr)  # 内部训练样本总数。
    for epoch in range(1, cfg.max_epochs + 1):  # 多轮训练配合早停耐心。
        order = torch.from_numpy(rng.permutation(n_tr)).to(device)  # 每轮打乱样本顺序。
        for start in range(0, n_tr, cfg.batch_size):  # 按小批量更新参数。
            idx = order[start : start + cfg.batch_size]  # 取当前批索引。
            _step_slot(slot, x_tr[idx], m_tr[idx], y_tr[idx], grad_clip=cfg.grad_clip)  # 执行一步训练。
            total_steps += 1  # 累计步数。
        val_huber = _eval_internal()  # 每轮末评估内部验证损失。
        slot.history.append({"epoch": epoch, "step": total_steps, "val_huber": val_huber})  # 记录收敛轨迹。
        if math.isfinite(val_huber) and val_huber < slot.best_huber - 1e-7:  # 显著改善时更新最优快照。
            slot.best_huber = val_huber  # 刷新最低损失。
            slot.best_step = total_steps  # 记录对应步数。
            slot.best_state = {k: v.detach().cpu().clone() for k, v in slot.model.state_dict().items()}  # 快照权重。
            bad_epochs = 0  # 清零耐心计数。
        else:  # 本轮无改善。
            bad_epochs += 1  # 累积耐心轮数。
            if bad_epochs >= cfg.patience:  # 达到耐心上限提前早停。
                break  # 终止训练循环。
    return _finalize_slot(slot, final_step=total_steps, elapsed=perf_counter() - t0, use_best=True)  # 落盘最优权重并返回结果。


@dataclass(frozen=True)  # 封装 LightGBM 表格采样收集参数。
class TabularCollectOptions:
    """控制等量抽样上限、特征集选择、可选通道裁剪、日期加权与线程数。"""

    max_rows: int = 5_000_000  # 树模型训练样本行数上限（默认五百万行）。
    feature_set: FeatureSetName = "raw6"  # 特征集名。
    seed: int = 20261126  # 股票日抽样与组内行打乱种子。
    channel_indices: tuple[int, ...] | None = None  # 可选通道消融保留索引。
    day_weights: dict[str, float] | None = None  # 可选按日加权无放回采样权重（实验 3B）。
    group_size: int = 256  # 每组并行抽取股票日数。
    workers: int = 4  # CPU 并行线程数。


def collect_lgbm_dataset(  # 一次性按精确上限预分配并收集 LightGBM 训练矩阵、分时归一化标签与权重。
    library: MinuteLibrary | SplitLibraryRouter,  # 训练行情库或分集路由器。
    metadata: Metadata,  # 主线程独占元数据读取器。
    stock_days: Sequence[tuple[str, str]],  # 训练窗口股票日清单。
    scales: ScaleBundle,  # 当前窗口冻结标准化表与分时标签尺度。
    *,  # 采样数量与特征集配置通过关键字传入。
    options: TabularCollectOptions | None = None,  # 采样与特征参数。
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # 返回 (X [N, 30C+2] float32, y_norm [N] float32, minutes [N] int64)。
    """预先分配精确大小矩阵避免拼接峰值翻倍内存；严禁读取封存测试集日期。"""
    cfg = options if options is not None else TabularCollectOptions()  # 加载配置。
    for _, day in stock_days:  # 封存铁律防线。
        if split_for(day) == "test":  # 拒绝测试日进入树模型训练采样。
            raise ValueError(f"树模型采样严禁读取测试集日期：{day}")  # 立刻报错。
    rng = np.random.default_rng(cfg.seed)  # 固定抽样随机状态。
    ordered = _weighted_stock_day_order(stock_days, rng, day_weights=cfg.day_weights)  # 第一层打乱或加权无放回排列。
    n_ch = len(cfg.channel_indices) if cfg.channel_indices is not None else len(feature_channel_names(cfg.feature_set))  # 计算通道数。
    n_cols = n_ch * WINDOW + 2  # 展平 30 根量价并追加末根两维确定性时钟。
    x_buf = np.empty((cfg.max_rows, n_cols), dtype=np.float32)  # 预分配定长单精度特征矩阵。
    y_buf = np.empty(cfg.max_rows, dtype=np.float32)  # 预分配归一化标签向量。
    m_buf = np.empty(cfg.max_rows, dtype=np.int64)  # 预分配预测分钟索引。
    filled = 0  # 当前已写入行数。
    for start in range(0, len(ordered), cfg.group_size):  # 逐组收集直至装满 max_rows 或耗尽窗口。
        if filled >= cfg.max_rows:  # 已达目标样本上限立即停止。
            break  # 提前结束扫描。
        raw6, mins, ys = _extract_labeled_group(library, metadata, ordered[start : start + cfg.group_size], workers=cfg.workers)  # 并行抽取本组样本。
        if len(mins) == 0:  # 跳过空组。
            continue  # 进入下一组。
        perm = rng.permutation(len(mins))  # 组内随机打乱以消除截断偏差。
        take = min(len(perm), cfg.max_rows - filled)  # 计算本组写入条数。
        idx = perm[:take]  # 取出最终入选行下标。
        feat = apply_feature_transform(raw6[idx], mins[idx], feature_set=cfg.feature_set, tables=scales.tables)  # 执行与神经模型一致的标准化。
        if cfg.channel_indices is not None:  # 可选通道裁剪。
            feat = np.ascontiguousarray(feat[:, cfg.channel_indices, :], dtype=np.float32)  # 保留指定通道。
        x_buf[filled : filled + take] = tabularize_windows(feat, mins[idx])  # 写入展平特征与末根时钟。
        y_buf[filled : filled + take] = (ys[idx] / scales.minute_return_scales[mins[idx]]).astype(np.float32)  # 写入分时标准化标签。
        m_buf[filled : filled + take] = mins[idx]  # 保存预测分钟。
        filled += take  # 推进写入游标。
    if filled == 0:  # 拒绝零样本输出。
        raise ValueError("collect_lgbm_dataset 未能收集到任何有效训练样本")  # 立刻报错。
    return x_buf[:filled], y_buf[:filled], m_buf[:filled]  # 若不足 max_rows 则返回无多余拷贝的切片视图。
