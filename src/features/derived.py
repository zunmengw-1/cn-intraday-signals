"""构造严格因果的无量纲衍生量价特征及配套的分时分位置标准化表。

输入为逐窗归一化后、去均值前的 float32/float64 [B, 6, 30] 量价窗口。
支持两套衍生表示：由 2023–2025 训练集多尺度扫描确定的 10 通道 derived10_v2，
以及用于桥接对比前序工作的 8 通道 derived8_legacy；所有通道均按预测分钟
与有效窗内位置去均值，并缩放至同分钟基础量额残差标准差。
"""

from __future__ import annotations  # 允许类方法注解引用当前模块内后续定义的数据类。

from dataclasses import dataclass  # 封装冻结后的标准化查找表与统计信息。
from typing import Literal  # 限定特征集与衍生版本的合法字符串字面量。

import numpy as np  # 执行双精度因果计算、流式矩累计与分时缩放。

from src.features.price_scale import (  # 统一复用基础六列中的价格通道边界。
    PRICE_CHANNELS,  # 价格通道在六列中的截止索引。
)  # 完成价格通道常量导入。
from src.features.samples import (  # 统一复用基础量价列名与三十根窗口长度。
    FEATURES,  # 基础六列量价特征名。
    WINDOW,  # 历史输入窗口固定长度三十。
)  # 完成样本基础常量导入。

_MINUTES_PER_DAY = 24 * 60  # 所有分时标准化表均以北京时间自午夜起的分钟数索引。
DERIVED_V2_CLIP_SIGMA: float = 8.0  # 新版衍生特征标准化后的温和极端值截断倍数（±8 倍同分钟量额标准差）。

DERIVED_V2_FEATURES: tuple[str, ...] = (  # 重构版十通道衍生特征的固定顺序。
    "bar_jump_1",  # 通道 0：分钟间跳空 o[j] - c[j-1]，首根置零。
    "candle_body_1",  # 通道 1：单分钟 K 线实体 c[j] - o[j]。
    "ret_3",  # 通道 2：过去 3 分钟累计对数收益（训练集截面反转 ICIR 峰值）。
    "ret_30_skip3",  # 通道 3：剔除近 3 分钟后的前段累计收益（与通道 2 零重叠）。
    "range_pos_15",  # 通道 4：收盘价在过去 15 分钟高低区间内的相对位置。
    "bar_range_1",  # 通道 5：单分钟高低振幅 h[j] - l[j]。
    "hl_range_30",  # 通道 6：窗口内截至当前根的累计高低振幅。
    "vol_acc_1_10",  # 通道 7：近 1 分钟相对近 10 分钟的放量加速度。
    "c_minus_vwc_10",  # 通道 8：收盘价偏离过去 10 分钟量加权收盘对数均值。
    "signed_vol_30",  # 通道 9：窗口内截至当前根的有符号成交量方向动量。
)  # 完成新版十通道定义。

_V2_ACTIVE_START: tuple[int, ...] = (1, 0, 0, 3, 0, 0, 0, 1, 1, 0)  # 各新版通道非恒零的起始窗内位置（0/7/8 首根恒零，3 前三根恒零）。

DERIVED_LEGACY_FEATURES: tuple[str, ...] = (  # 旧版硬编码 5 分钟八通道（供重构桥接对照）。
    "return_1",  # 旧通道 0：单分钟对数收益。
    "return_5",  # 旧通道 1：过去 5 分钟累计收益。
    "candle_body",  # 旧通道 2：单分钟实体。
    "close_range_position_5",  # 旧通道 3：5 分钟高低区间相对位置。
    "return_rms_5",  # 旧通道 4：5 分钟收益率均方根波动率。
    "directional_efficiency_5",  # 旧通道 5：5 分钟路径效率。
    "volume_acceleration_3_10",  # 旧通道 6：3 分钟对 10 分钟放量加速度。
    "close_minus_volume_weighted_close_5",  # 旧通道 7：5 分钟量加权收盘偏离。
)  # 完成旧版八通道定义。

_LEGACY_ACTIVE_START: tuple[int, ...] = (0, 0, 0, 0, 0, 0, 0, 0)  # 旧版八通道所有位置均有定义。
_TRAILING_COUNTS: dict[int, np.ndarray] = {  # 预计算各常用滚动窗口在左边界自动截断后的长度。
    k: np.minimum(np.arange(1, WINDOW + 1, dtype=np.float64), float(k))  # 位置 j 处可用根数为 min(j+1, k)。
    for k in (3, 5, 10, 15)  # 覆盖新版与旧版衍生特征所需的滚动长度。
}  # 完成截断长度预计算。

FeatureSetName = Literal["raw6", "derived10_v2", "derived8_legacy", "union16"]  # 声明项目支持的四套原生特征集。


def feature_channel_names(feature_set: FeatureSetName) -> tuple[str, ...]:  # 返回指定特征集的有序通道名。
    """feature_set 为 raw6、derived10_v2、derived8_legacy 或 union16，未知名称抛出 ValueError。"""
    if feature_set == "raw6":  # 基础六列原始归一化量价。
        return FEATURES  # 直接沿用采样模块定义的六列名。
    if feature_set == "derived10_v2":  # 数据驱动重构的十列衍生特征。
        return DERIVED_V2_FEATURES  # 返回十列固定名称。
    if feature_set == "derived8_legacy":  # 旧版八列桥接对照特征。
        return DERIVED_LEGACY_FEATURES  # 返回旧版八列名称。
    if feature_set == "union16":  # 基础六列与新版十列按通道拼接的并集。
        return FEATURES + DERIVED_V2_FEATURES  # 前六列为基础，后十列为新版衍生。
    raise ValueError(f"不支持的特征集名称：{feature_set!r}")  # 拒绝未声明的特征配置。


def _trailing_sum(values: np.ndarray, span: int) -> np.ndarray:  # 沿时间轴计算严格因果滚动和。
    """values 为 [B, 30] 浮点数组，span 为正整数窗口长度，返回同形状滚动和。"""
    prefix = np.cumsum(values, axis=1)  # 计算每个位置截至当前的前缀和。
    if span < values.shape[1]:  # 仅当窗口短于总长时扣除滑出左侧的历史部分。
        prefix[:, span:] = prefix[:, span:] - prefix[:, :-span]  # 保持左边界自然截断。
    return prefix  # 返回严格因果滚动和。


def _trailing_extrema(high: np.ndarray, low: np.ndarray, span: int) -> tuple[np.ndarray, np.ndarray]:  # 求滚动最高与最低价。
    """high、low 为 [B, 30] 双精度数组，span 为窗口长度，返回同形状因果滚动最值。"""
    if span >= WINDOW:  # 窗口覆盖整段时直接用前缀累积最值，速度更快。
        return np.maximum.accumulate(high, axis=1), np.minimum.accumulate(low, axis=1)  # O(T) 求因果前缀最值。
    highest, lowest = high.copy(), low.copy()  # 初始化 lag=0 处的局部最值。
    for lag in range(1, span):  # 仅向更早位置回看，严格保证不访问未来。
        np.maximum(highest[:, lag:], high[:, :-lag], out=highest[:, lag:])  # 原地更新因果滚动最高价。
        np.minimum(lowest[:, lag:], low[:, :-lag], out=lowest[:, lag:])  # 原地更新因果滚动最低价。
    return highest, lowest  # 返回对齐的因果最高价与最低价矩阵。


def _safe_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:  # 安全除法，分母为零处返回零。
    """numerator 与 denominator 为同形状浮点数组，避免零除产生 NaN 或 Inf。"""
    return np.divide(numerator, denominator, where=denominator != 0.0, out=np.zeros_like(numerator, dtype=np.float64))  # 除零归零。


def _validate_raw6(x: np.ndarray) -> np.ndarray:  # 核对原始六列窗口的形状、类型与合法性。
    """x 须为有限实数 [B, 6, 30] 且对数成交量非负，不合法时抛出 ValueError。"""
    arr = np.asarray(x)  # 统一转为 NumPy 数组视图。
    if arr.ndim != 3 or arr.shape[1:] != (len(FEATURES), WINDOW) or arr.dtype.kind != "f":  # 校验三维卷积布局与浮点类型。
        raise ValueError(f"预期浮点量价窗口形状 [B, {len(FEATURES)}, {WINDOW}]，实际为 {arr.shape}")  # 指出维度错误。
    if len(arr) and (not np.isfinite(arr).all() or np.any(arr[:, 4] < 0)):  # 检查有限性与成交量非负。
        raise ValueError("输入窗口必须全部有限且对数成交量通道非负")  # 阻断异常值进入衍生公式。
    return arr  # 返回通过校验的数组视图。


def _derive_v2_chunk(chunk: np.ndarray, out: np.ndarray) -> None:  # 计算单块新版十通道衍生特征。
    """chunk 为 [B, 6, 30]，结果原地写入 float32 [B, 10, 30] 数组 out。"""
    o, h, lo, c, logv = np.moveaxis(chunk[:, :5].astype(np.float64), 1, 0)  # 在双精度下拆出开高低收与对数成交量。
    ret = np.empty_like(c)  # 预分配每根分钟线的 1 分钟对数收益矩阵。
    ret[:, 0] = c[:, 0] - o[:, 0]  # 首根使用分钟内开收到收收益。
    ret[:, 1:] = c[:, 1:] - c[:, :-1]  # 后续分钟使用相邻收盘价之差。
    jump = np.zeros_like(c)  # 预分配分钟间跳空矩阵，首根位置恒为零。
    jump[:, 1:] = o[:, 1:] - c[:, :-1]  # 计算分钟边界开盘相对上根收盘的跳动。
    ret_all = np.cumsum(ret, axis=1)  # 截至当前位置 j 的全窗口累计收益。
    ret_3 = _trailing_sum(ret, 3)  # 计算近 3 分钟累计收益（截面反转主轴）。
    ret_skip3 = np.zeros_like(c)  # 预分配剔除近 3 分钟后的前段累计收益。
    ret_skip3[:, 3:] = ret_all[:, :-3]  # 位置 j>=3 时严格累加 0..j-3，与 ret_3 零重叠。
    h15, l15 = _trailing_extrema(h, lo, 15)  # 计算过去 15 分钟的因果最高价与最低价。
    sp15 = h15 - l15  # 计算 15 分钟高低价差。
    h30, l30 = _trailing_extrema(h, lo, WINDOW)  # 计算截至当前根的累计最高价与最低价。
    vol = np.expm1(logv)  # 还原相对成交量 V / m_V（零成交分钟精确为零）。
    v_slow10 = _trailing_sum(vol, 10) / _TRAILING_COUNTS[10]  # 计算近 10 分钟平均相对成交量。
    mass10 = _trailing_sum(vol, 10)  # 计算近 10 分钟量加权总权重。
    mean_c10 = _safe_ratio(_trailing_sum(np.expm1(c) * vol, 10), mass10)  # 用 expm1 保持小价差精度。
    mass30 = np.cumsum(vol, axis=1)  # 计算窗口内截至当前根的累计成交量权重。
    signed_sum30 = np.cumsum(np.sign(c - o) * vol, axis=1)  # 累计单根 K 线方向加权成交量。

    out[:, 0] = jump  # 写入通道 0：分钟间跳空。
    out[:, 1] = c - o  # 写入通道 1：单分钟 K 线实体。
    out[:, 2] = ret_3  # 写入通道 2：3 分钟超短反转收益。
    out[:, 3] = ret_skip3  # 写入通道 3：剔除近 3 分钟后的长段收益。
    out[:, 4] = _safe_ratio(2.0 * (c - l15) - sp15, sp15)  # 写入通道 4：15 分钟区间相对位置。
    out[:, 5] = h - lo  # 写入通道 5：单分钟瞬时振幅。
    out[:, 6] = h30 - l30  # 写入通道 6：30 分钟累计波动振幅。
    out[:, 7] = _safe_ratio(vol - v_slow10, vol + v_slow10)  # 写入通道 7：1 对 10 分钟放量加速度。
    out[:, 8] = np.where(mass10 > 0.0, c - np.log1p(mean_c10), 0.0)  # 写入通道 8：10 分钟量加权收盘偏离。
    out[:, 9] = np.where(mass30 > 0.0, _safe_ratio(signed_sum30, mass30), 0.0)  # 写入通道 9：30 分钟有符号量能动量。


def _derive_legacy_chunk(chunk: np.ndarray, out: np.ndarray) -> None:  # 计算单块旧版八通道衍生特征。
    """chunk 为 [B, 6, 30]，结果原地写入 float32 [B, 8, 30] 数组 out，与旧版完全对齐。"""
    o, h, lo, c, logv = np.moveaxis(chunk[:, :5].astype(np.float64), 1, 0)  # 提取双精度开高低收与对数成交量。
    ret = np.empty_like(c)  # 预分配单分钟对数收益矩阵。
    ret[:, 0] = c[:, 0] - o[:, 0]  # 首根使用分钟内收益。
    ret[:, 1:] = c[:, 1:] - c[:, :-1]  # 后续根使用相邻收盘差。
    ret5 = _trailing_sum(ret, 5)  # 计算 5 分钟累计收益。
    h5, l5 = _trailing_extrema(h, lo, 5)  # 计算 5 分钟因果高低价。
    sp5 = h5 - l5  # 计算 5 分钟价差。
    vol = np.expm1(logv)  # 还原相对成交量。
    fast3 = _trailing_sum(vol, 3) / _TRAILING_COUNTS[3]  # 计算 3 分钟平均相对成交量。
    slow10 = _trailing_sum(vol, 10) / _TRAILING_COUNTS[10]  # 计算 10 分钟平均相对成交量。
    mass5 = _trailing_sum(vol, 5)  # 计算 5 分钟累计相对成交量。
    mean_c5 = _safe_ratio(_trailing_sum(np.expm1(c) * vol, 5), mass5)  # 计算 5 分钟量加权价格偏移。

    out[:, 0] = ret  # 旧通道 0：单分钟收益。
    out[:, 1] = ret5  # 旧通道 1：5 分钟收益。
    out[:, 2] = c - o  # 旧通道 2：单根实体。
    out[:, 3] = _safe_ratio(2.0 * (c - l5) - sp5, sp5)  # 旧通道 3：5 分钟区间位置。
    out[:, 4] = np.sqrt(_trailing_sum(ret * ret, 5) / _TRAILING_COUNTS[5])  # 旧通道 4：5 分钟均方根波动率。
    out[:, 5] = _safe_ratio(ret5, _trailing_sum(np.abs(ret), 5))  # 旧通道 5：5 分钟路径效率。
    out[:, 6] = _safe_ratio(fast3 - slow10, fast3 + slow10)  # 旧通道 6：3 对 10 分钟放量加速度。
    out[:, 7] = np.where(mass5 > 0.0, c - np.log1p(mean_c5), 0.0)  # 旧通道 7：5 分钟量加权收盘偏离。


def derive_windows_v2(x: np.ndarray) -> np.ndarray:  # 批量构造重构版十通道因果衍生特征。
    """将逐窗归一化后的 float [B, 6, 30] 转换为 float32 [B, 10, 30]，输入非法时抛出 ValueError。"""
    arr = _validate_raw6(x)  # 核对输入形状与数值有效性。
    out = np.empty((len(arr), len(DERIVED_V2_FEATURES), WINDOW), dtype=np.float32)  # 预分配连续单精度输出。
    for start in range(0, len(arr), 4096):  # 分块双精度运算以控制峰值内存。
        sl = slice(start, start + 4096)  # 定位当前分块切片。
        _derive_v2_chunk(arr[sl], out[sl])  # 原地写入当前分块的十列特征。
    if len(out) and not np.isfinite(out).all():  # 最终防守检查非有限输出。
        raise FloatingPointError("新版衍生特征计算结果出现非有限数值")  # 防止坏值污染模型。
    return out  # 返回对齐的单精度衍生特征张量。


def derive_windows_legacy(x: np.ndarray) -> np.ndarray:  # 批量构造旧版八通道因果衍生特征。
    """将逐窗归一化后的 float [B, 6, 30] 转换为 float32 [B, 8, 30]，供重构桥接对照。"""
    arr = _validate_raw6(x)  # 核对输入形状与数值有效性。
    out = np.empty((len(arr), len(DERIVED_LEGACY_FEATURES), WINDOW), dtype=np.float32)  # 预分配八通道输出。
    for start in range(0, len(arr), 4096):  # 分块运算控制内存峰值。
        sl = slice(start, start + 4096)  # 定位当前分块。
        _derive_legacy_chunk(arr[sl], out[sl])  # 原地计算旧版八通道。
    if len(out) and not np.isfinite(out).all():  # 核对有限性。
        raise FloatingPointError("旧版衍生特征计算结果出现非有限数值")  # 报告异常计算结果。
    return out  # 返回单精度旧版八通道数组。


@dataclass(frozen=True)  # 封装衍生特征分时标准化后的冻结结果。
class DerivedScaleEstimate:  # 保存衍生特征位置中心、倍率、可选截断上界与基础量额目标尺度。
    """v2 的 multipliers 为 [1440, 10, 30]（逐位置缩放）且带 clip_bounds [1440]；legacy 为 [1440, 8]。"""

    version: Literal["v2", "legacy"]  # 标识该套表对应的衍生特征版本。
    feature_names: tuple[str, ...]  # 按通道顺序记录特征名以供核验。
    centers: np.ndarray  # 各预测分钟、各通道、各窗内位置的训练均值。
    multipliers: np.ndarray  # 各预测分钟缩放到基础量额尺度的倍率（v2 为逐位置 [1440, C, 30]，legacy 为 [1440, C]）。
    flow_target: np.ndarray  # 各预测分钟基础量额残差的均方根标准差目标。
    counts: np.ndarray  # 各预测分钟实际参与拟合的训练窗口数。
    clip_bounds: np.ndarray | None = None  # 可选各分钟温和极端值对称截断阈值（v2 为 8 * flow_target）。


class DerivedScaleAccumulator:  # 流式累计衍生特征的分时位置均值与有效位置残差标准差。
    """支持普通等权与 Exp 3B 日期指数加权累计，避免保存全量训练窗口。"""

    def __init__(self, *, version: Literal["v2", "legacy"] = "v2") -> None:  # 按衍生版本分配统计缓冲区。
        """version 取 v2（10 通道）或 legacy（8 通道），其他值抛出 ValueError。"""
        if version not in ("v2", "legacy"):  # 限制仅接受已定义的衍生版本。
            raise ValueError(f"不支持的衍生版本：{version!r}")  # 报出无效版本名。
        self.version: Literal["v2", "legacy"] = version  # 保存版本标识供完成阶段写入元数据。
        self._names = DERIVED_V2_FEATURES if version == "v2" else DERIVED_LEGACY_FEATURES  # 选取对应通道名。
        self._starts = _V2_ACTIVE_START if version == "v2" else _LEGACY_ACTIVE_START  # 选取有效位置起点。
        channels = len(self._names)  # 取得当前版本的通道数。
        self._weights = np.zeros(_MINUTES_PER_DAY, dtype=np.float64)  # 累计每个预测分钟的总权重（等权时即窗口数）。
        self._counts = np.zeros(_MINUTES_PER_DAY, dtype=np.int64)  # 累计每个预测分钟的实际窗口计数。
        self._sums = np.zeros((_MINUTES_PER_DAY, channels, WINDOW), dtype=np.float64)  # 累计衍生各位置加权和。
        self._squares = np.zeros((_MINUTES_PER_DAY, channels, WINDOW), dtype=np.float64)  # 累计衍生各位置加权平方和。
        self._flow_sum = np.zeros((_MINUTES_PER_DAY, 2), dtype=np.float64)  # 累计去均值后基础量额一阶矩。
        self._flow_sq = np.zeros((_MINUTES_PER_DAY, 2), dtype=np.float64)  # 累计去均值后基础量额二阶矩。

    def update(  # 用一批逐窗归一化后的原始六列特征更新衍生尺度统计。
        self,  # 当前累加器实例。
        raw6: np.ndarray,  # 形状 [B, 6, 30] 的窗内归一化特征（未去均值）。
        minutes: np.ndarray,  # 形状 [B] 的北京时间预测分钟整数（0–1439）。
        base_position_means: np.ndarray,  # 形状 [1440, 30, 3] 的基础收盘/量/额位置均值表。
        *,  # 可选样本权重通过关键字传入。
        sample_weights: np.ndarray | None = None,  # 可选形状 [B] 的正样本权重，默认等权为 1。
    ) -> None:  # 原地更新累加器内部一二阶矩。
        """输入维度不匹配、分钟越界或权重非正时抛出 ValueError；允许空批次。"""
        arr = _validate_raw6(raw6)  # 检验原始六列特征合法性。
        mins = np.asarray(minutes)  # 统一转为 NumPy 索引数组。
        if mins.shape != (len(arr),) or not np.issubdtype(mins.dtype, np.integer):  # 核对分钟长度与整数类型。
            raise ValueError("minutes 须为与窗口逐行对齐的一维整数数组")  # 拒绝不对齐的时刻。
        if len(arr) == 0:  # 空批次不改变任何统计。
            return  # 提前结束。
        if ((mins < 0) | (mins >= _MINUTES_PER_DAY)).any():  # 核对日内分钟范围。
            raise ValueError("minutes 须位于 0 至 1439 之间")  # 阻断越界索引。
        if base_position_means.shape != (_MINUTES_PER_DAY, WINDOW, 3):  # 核对基础位置均值表布局。
            raise ValueError("base_position_means 须为形状 [1440, 30, 3] 的数组")  # 避免错位读取量额均值。
        weights = np.ones(len(arr), dtype=np.float64) if sample_weights is None else np.asarray(sample_weights, dtype=np.float64)  # 准备样本权重。
        if weights.shape != (len(arr),) or not (np.isfinite(weights) & (weights > 0)).all():  # 校验权重有效性。
            raise ValueError("sample_weights 须为正有限且与批次等长")  # 防止无效权重破坏方差估计。

        order = np.argsort(mins, kind="stable")  # 按预测分钟稳定排序以便使用 reduceat 分组聚合。
        m_ord = mins[order].astype(np.intp, copy=False)  # 取得排序后的分钟索引。
        levels, starts, counts = np.unique(m_ord, return_index=True, return_counts=True)  # 找出每组起点与条数。
        xb = arr[order]  # 按分钟顺序重排基础六列窗口。
        w = weights[order]  # 同步重排样本权重。
        z = (derive_windows_v2(xb) if self.version == "v2" else derive_windows_legacy(xb)).astype(np.float64)  # 计算双精度衍生特征。
        base_va = np.transpose(base_position_means[m_ord, :, 1:], (0, 2, 1)).astype(np.float64)  # 取出对齐的 [B, 2, 30] 量额均值。
        flows = xb[:, PRICE_CHANNELS:, :].astype(np.float64) - base_va  # 计算基础量额去均值残差。

        self._counts[levels] += counts  # 累计各分钟观测窗口数。
        self._weights[levels] += np.add.reduceat(w, starts, axis=0)  # 累计各分钟总权重。
        w3 = w[:, None, None]  # 将一维权重广播到 [B, C, 30]。
        self._sums[levels] += np.add.reduceat(z * w3, starts, axis=0)  # 累计衍生各位置加权一阶矩。
        self._squares[levels] += np.add.reduceat((z * z) * w3, starts, axis=0)  # 累计衍生各位置加权二阶矩。
        self._flow_sum[levels] += np.add.reduceat(flows.sum(axis=2) * w[:, None], starts, axis=0)  # 累计基础量额残差加权和。
        self._flow_sq[levels] += np.add.reduceat((flows * flows).sum(axis=2) * w[:, None], starts, axis=0)  # 累计基础量额残差平方和。

    def _compute_stats(self, weights: np.ndarray, sums: np.ndarray, squares: np.ndarray, f_sum: np.ndarray, f_sq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:  # 由分组矩计算中心、目标尺度与残差标准差。
        """v2 返回逐位置标准差 [G, C, 30] 以拉平累计类通道首尾幅度，legacy 返回有效位置合并标准差 [G, C]。"""
        centers = sums / weights[:, None, None]  # 计算每个分组、通道和位置的加权均值。
        pos_var = np.maximum(squares / weights[:, None, None] - centers * centers, 0.0)  # 计算每个位置的组内总体方差。
        flow_bars = weights[:, None] * float(WINDOW)  # 基础量额每分钟有效位置总权重。
        flow_var = np.maximum(f_sq / flow_bars - np.square(f_sum / flow_bars), 0.0)  # 计算基础量额两列总体方差。
        target = np.sqrt(flow_var.mean(axis=1))  # 量额两列方差均值开根作为统一目标幅度。
        if self.version == "v2":  # 新版采用逐位置标准差，消除累计收益与累计振幅前后五倍尺度差。
            spreads = np.sqrt(pos_var)  # 形状 [G, C, 30]，每格独立估计残差标准差。
            for ch, start_pos in enumerate(self._starts):  # 强制将左边界恒零位标准差归零。
                if start_pos > 0:  # 仅处理有恒零边界位的通道。
                    spreads[:, ch, :start_pos] = 0.0  # 边界恒零位不参与缩放。
            return centers, target, spreads  # 返回逐位置标准差。
        spreads_ch = np.empty((len(weights), len(self._names)), dtype=np.float64)  # 旧版按通道合并有效位置方差。
        for ch, start_pos in enumerate(self._starts):  # 逐通道仅在有定义的位置上平均方差。
            spreads_ch[:, ch] = np.sqrt(pos_var[:, ch, start_pos:].mean(axis=1))  # 边界恒零位不拉低方差估计。
        return centers, target, spreads_ch  # 返回双精度中心、目标尺度与旧版通道标准差。

    def _safe_global_multipliers(self, gt: np.ndarray, gs: np.ndarray) -> np.ndarray:  # 计算全天回退倍率并安全处理恒零边界或极端单股退化格。
        """gt 为 [1] 全局目标尺度，gs 为 [1, C, 30]（v2）或 [1, C]（legacy），返回同形全天回退倍率。"""
        if not (np.isfinite(gt).all() and gt[0] > 0.0):  # 基础量额全局尺度必须严格为正有限。
            raise ValueError("全局基础量额标准差退化，无法生成正有限倍率")  # 阻断无效基准。
        if self.version == "legacy":  # 旧版保持全通道正有限约束。
            if not (np.isfinite(gs).all() and (gs > 0.0).all()):  # 核对旧版各通道有效。
                raise ValueError("全局衍生或量额标准差退化，无法生成正有限倍率")  # 阻止退化表。
            return gt[:, None] / gs  # 返回 [1, 8] 全局倍率。
        g_mult = np.zeros_like(gs, dtype=np.float64)  # 恒零边界与全常量退化格默认倍率置零（保持输出精确为零）。
        for ch, start_pos in enumerate(self._starts):  # 逐通道处理全部有效位置。
            act = gs[0, ch, start_pos:]  # 取出当前通道有效位置标准差。
            pos_ok = np.isfinite(act) & (act > 0.0)  # 识别正有限标准差格。
            if not np.any(pos_ok):  # 极端单股若整列恒定（如无跳空），保留零倍率安全输出零。
                continue  # 跳过该退化通道。
            ch_fallback = float(np.sqrt(np.mean(np.square(act[pos_ok]))))  # 通道有效均方根作为罕见退化单格回退。
            safe_s = np.where(pos_ok, act, ch_fallback)  # 填补单格零方差而不放大噪声。
            g_mult[0, ch, start_pos:] = gt[0] / safe_s  # 计算该通道逐位置全局回退倍率。
        return g_mult  # 返回 [1, 10, 30] 全局回退倍率。

    def finish(self) -> DerivedScaleEstimate:  # 汇总所有训练样本并生成冻结的查表数组。
        """返回 DerivedScaleEstimate；无观测样本或全局量额尺度退化时抛出 ValueError。"""
        used = self._weights > 0.0  # 找出至少有一个训练窗口的预测分钟。
        if not np.any(used):  # 拒绝未累计任何样本的空估计。
            raise ValueError("衍生尺度累加器未收到任何训练窗口")  # 提前报出空拟合。
        gc, gt, gs = self._compute_stats(  # 先合并全天所有分钟作为未观测分钟的回退值。
            self._weights[used].sum(keepdims=True),  # 全天总权重。
            self._sums[used].sum(axis=0, keepdims=True),  # 全天位置加权和。
            self._squares[used].sum(axis=0, keepdims=True),  # 全天位置平方和。
            self._flow_sum[used].sum(axis=0, keepdims=True),  # 全天量额一阶矩。
            self._flow_sq[used].sum(axis=0, keepdims=True),  # 全天量额二阶矩。
        )  # 完成全天回退统计计算。
        g_mult = self._safe_global_multipliers(gt, gs)  # 计算安全的全天回退倍率。
        centers = np.repeat(gc, _MINUTES_PER_DAY, axis=0)  # 用全天均值初始化全部 1440 分钟槽位。
        multipliers = np.repeat(g_mult, _MINUTES_PER_DAY, axis=0)  # 用全天倍率初始化全部槽位。
        flow_target = np.full(_MINUTES_PER_DAY, float(gt[0]), dtype=np.float64)  # 用全天目标初始化量额尺度表。
        mc, mt, ms = self._compute_stats(  # 计算每个已观测预测分钟各自的中心与标准差。
            self._weights[used], self._sums[used], self._squares[used], self._flow_sum[used], self._flow_sq[used],
        )  # 完成逐分钟估计。
        centers[used] = mc  # 将已观测分钟的精确位置均值写入对应行。
        flow_target[used] = mt  # 写入各分钟基础量额目标尺度。
        specific = multipliers[used].copy()  # 退化位置保留全天回退倍率。
        mt_b = mt[:, None, None] if self.version == "v2" else mt[:, None]  # 将目标尺度广播到对应倍率维度。
        valid_ratio = (ms > 0.0) & (mt_b > 0.0) & np.isfinite(ms) & np.isfinite(mt_b)  # 核对单分钟倍率有效。
        np.divide(mt_b, ms, out=specific, where=valid_ratio)  # 将有效通道或位置缩放到同分钟基础量额幅度。
        multipliers[used] = specific  # 写回逐分钟倍率表。
        for ch, start_pos in enumerate(self._starts):  # 强制保证恒零边界位的中心与倍率精确为零。
            if start_pos > 0:  # 仅处理有左边界零填充的通道。
                centers[:, ch, :start_pos] = 0.0  # 防止浮点舍入给边界位引入非零偏置。
                if self.version == "v2":  # 新版逐位置倍率同步将恒零边界位锁死为零。
                    multipliers[:, ch, :start_pos] = 0.0  # 确保变换后恒零边界严格为零。
        clip_b = (DERIVED_V2_CLIP_SIGMA * flow_target).astype(np.float32) if self.version == "v2" else None  # 仅对新版启用温和极端值截断上界。
        return DerivedScaleEstimate(  # 以单精度交付可持久化与推理共用的冻结表。
            version=self.version,  # 记录衍生特征版本。
            feature_names=self._names,  # 记录对应通道顺序。
            centers=centers.astype(np.float32),  # 冻结位置均值表。
            multipliers=multipliers.astype(np.float32),  # 冻结倍率表（v2 为逐位置 [1440, 10, 30]）。
            flow_target=flow_target.astype(np.float32),  # 冻结量额目标尺度表。
            counts=self._counts.copy(),  # 保存各分钟观测计数供审计。
            clip_bounds=clip_b,  # 冻结新版温和截断上界。
        )  # 完成冻结表构造。


@dataclass(frozen=True)  # 集中管理一次训练对应的全部冻结输入标准化表。
class StandardizationTables:  # 统一交付基础六列与可选衍生列的固定变换参数。
    """所有数组均为 float32，按北京时间自午夜起分钟索引，训练与推理严格共享。"""

    base_position_means: np.ndarray  # 形状 [1440, 30, 3]，依次为收盘、量、额位置均值。
    base_price_multipliers: np.ndarray  # 形状 [1440]，基础四列价格分时倍率。
    derived_v2_centers: np.ndarray | None = None  # 可选新版十列中心 [1440, 10, 30]。
    derived_v2_multipliers: np.ndarray | None = None  # 可选新版十列倍率（逐位置 [1440, 10, 30] 或兼容旧 [1440, 10]）。
    derived_v2_clip_bounds: np.ndarray | None = None  # 可选新版十列温和截断对称上界 [1440]。
    derived_legacy_centers: np.ndarray | None = None  # 可选旧版八列中心 [1440, 8, 30]。
    derived_legacy_multipliers: np.ndarray | None = None  # 可选旧版八列倍率 [1440, 8]。

    def save_npz(self, path) -> None:  # 将全部非空标准化表以未压缩校验格式落盘。
        """path 为目标 .npz 文件路径，自动保存当前拥有的全部查找表。"""
        payload: dict[str, np.ndarray] = {  # 总是写入基础六列表。
            "base_position_means": self.base_position_means.astype(np.float32),  # 基础三列位置均值。
            "base_price_multipliers": self.base_price_multipliers.astype(np.float32),  # 基础价格分时倍率。
        }  # 初始化落盘字典。
        if self.derived_v2_centers is not None and self.derived_v2_multipliers is not None:  # 有新版衍生表时一并保存。
            payload["derived_v2_centers"] = self.derived_v2_centers.astype(np.float32)  # 新版十列位置中心。
            payload["derived_v2_multipliers"] = self.derived_v2_multipliers.astype(np.float32)  # 新版十列倍率。
        if self.derived_v2_clip_bounds is not None:  # 有新版截断上界时一并保存。
            payload["derived_v2_clip_bounds"] = self.derived_v2_clip_bounds.astype(np.float32)  # 新版对称截断阈值。
        if self.derived_legacy_centers is not None and self.derived_legacy_multipliers is not None:  # 有旧版表时一并保存。
            payload["derived_legacy_centers"] = self.derived_legacy_centers.astype(np.float32)  # 旧版八列位置中心。
            payload["derived_legacy_multipliers"] = self.derived_legacy_multipliers.astype(np.float32)  # 旧版八列倍率。
        np.savez(path, **payload)  # 写入二进制归档文件。

    @classmethod  # 从磁盘恢复冻结的标准化表。
    def load_npz(cls, path) -> StandardizationTables:  # 严格禁止 pickle，只读取纯浮点数组。
        """path 为已保存的 .npz 文件路径，返回 StandardizationTables 实例。"""
        with np.load(path, allow_pickle=False) as data:  # 安全打开只读归档。
            return cls(  # 按存在性还原各套表。
                base_position_means=data["base_position_means"].astype(np.float32),  # 恢复基础位置均值。
                base_price_multipliers=data["base_price_multipliers"].astype(np.float32),  # 恢复基础价格倍率。
                derived_v2_centers=data["derived_v2_centers"].astype(np.float32) if "derived_v2_centers" in data else None,  # 按需恢复新版中心。
                derived_v2_multipliers=data["derived_v2_multipliers"].astype(np.float32) if "derived_v2_multipliers" in data else None,  # 按需恢复新版倍率。
                derived_v2_clip_bounds=data["derived_v2_clip_bounds"].astype(np.float32) if "derived_v2_clip_bounds" in data else None,  # 按需恢复新版截断上界。
                derived_legacy_centers=data["derived_legacy_centers"].astype(np.float32) if "derived_legacy_centers" in data else None,  # 按需恢复旧版中心。
                derived_legacy_multipliers=data["derived_legacy_multipliers"].astype(np.float32) if "derived_legacy_multipliers" in data else None,  # 按需恢复旧版倍率。
            )  # 完成对象重建。


def _transform_raw6(raw6: np.ndarray, mins: np.ndarray, tables: StandardizationTables) -> np.ndarray:  # 标准化基础六列。
    """沿用正式口径：先按预测分钟逐位置去均值，再用分时倍率缩放四列价格。"""
    means = np.transpose(tables.base_position_means[mins], (0, 2, 1))  # 对齐为 [B, 3, 30]。
    prices = (raw6[:, :PRICE_CHANNELS, :] - means[:, :1, :]) * tables.base_price_multipliers[mins, None, None]  # 去均值并缩放价格。
    turnover = raw6[:, PRICE_CHANNELS:, :] - means[:, 1:, :]  # 量额各自减去对应位置均值。
    return np.concatenate((prices, turnover), axis=1).astype(np.float32, copy=False)  # 合并为单精度六通道。


def _transform_derived(raw6: np.ndarray, mins: np.ndarray, *, centers: np.ndarray | None, multipliers: np.ndarray | None, clip_bounds: np.ndarray | None, version: Literal["v2", "legacy"]) -> np.ndarray:  # 计算并标准化衍生列。
    """先在未去均值的基础六列上算衍生特征，再逐位置中心化、按逐位置或通道倍率缩放并按需温和截断极值。"""
    if centers is None or multipliers is None:  # 核对目标衍生版本的冻结表已准备齐全。
        raise ValueError(f"StandardizationTables 缺少 {version} 衍生特征标准化表")  # 明确指出缺失的表。
    derived = derive_windows_v2(raw6) if version == "v2" else derive_windows_legacy(raw6)  # 计算严格因果原始衍生值。
    np.subtract(derived, centers[mins], out=derived)  # 原地减去对应预测分钟与位置的训练均值。
    mult = multipliers[mins] if multipliers.ndim == 3 else multipliers[mins, :, None]  # 同时兼容逐位置 3D 倍率与旧版 2D 倍率。
    np.multiply(derived, mult, out=derived)  # 原地乘以对应倍率。
    if clip_bounds is not None:  # 仅对配置了温和截断上界的版本执行对称极值截断。
        bound = clip_bounds[mins, None, None]  # 广播各样本对应分钟的对称截断上界。
        np.clip(derived, -bound, bound, out=derived)  # 抑制厚尾异常尖峰冲击梯度。
    return derived  # 返回单精度标准化衍生数组。


def apply_feature_transform(  # 所有神经模型与 LightGBM 共用的统一特征前向出口。
    raw6: np.ndarray,  # 形状 [B, 6, 30] 的逐窗归一化基础量价（未去均值）。
    minutes: np.ndarray,  # 形状 [B] 的北京时间预测分钟整数（0–1439）。
    *,  # 特征集选择与查找表使用关键字传入。
    feature_set: FeatureSetName,  # 指定输出 raw6、derived10_v2、derived8_legacy 或 union16。
    tables: StandardizationTables,  # 训练阶段冻结的标准化表。
) -> np.ndarray:  # 返回严格有限的 float32 [B, C, 30] 模型输入特征。
    """输入非法时抛 ValueError，变换结果含非有限值时抛 FloatingPointError。"""
    arr = _validate_raw6(raw6).astype(np.float32, copy=False)  # 核对输入并统一到单精度。
    mins = np.asarray(minutes, dtype=np.intp)  # 转换分钟为安全整数索引。
    if mins.shape != (len(arr),) or (len(mins) and ((mins < 0) | (mins >= _MINUTES_PER_DAY)).any()):  # 校验分钟形状与范围。
        raise ValueError("minutes 须为与批次对齐且位于 0–1439 内的一维整数数组")  # 拒绝错位索引。
    if feature_set == "raw6":  # 仅返回标准化后的基础六列。
        out = _transform_raw6(arr, mins, tables)  # 执行基础六列变换。
    elif feature_set == "derived10_v2":  # 仅返回标准化后的新版十列衍生特征。
        out = _transform_derived(arr, mins, centers=tables.derived_v2_centers, multipliers=tables.derived_v2_multipliers, clip_bounds=tables.derived_v2_clip_bounds, version="v2")  # 执行新版十列变换。
    elif feature_set == "derived8_legacy":  # 仅返回标准化后的旧版八列衍生特征。
        out = _transform_derived(arr, mins, centers=tables.derived_legacy_centers, multipliers=tables.derived_legacy_multipliers, clip_bounds=None, version="legacy")  # 执行旧版八列变换。
    elif feature_set == "union16":  # 返回基础六列与新版十列原生拼接的十六列。
        base = _transform_raw6(arr, mins, tables)  # 变换前六列基础特征。
        der = _transform_derived(arr, mins, centers=tables.derived_v2_centers, multipliers=tables.derived_v2_multipliers, clip_bounds=tables.derived_v2_clip_bounds, version="v2")  # 变换后十列新版衍生特征。
        out = np.concatenate((base, der), axis=1)  # 沿通道维原生拼接，无零填充。
    else:  # 兜底拒绝未知特征集。
        raise ValueError(f"不支持的特征集：{feature_set!r}")  # 报出不支持的特征配置。
    if len(out) and not np.isfinite(out).all():  # 严禁任何非有限值流入模型。
        raise FloatingPointError(f"特征集 {feature_set} 标准化后出现非有限值")  # 立即中断并报告特征集名称。
    return np.ascontiguousarray(out, dtype=np.float32)  # 返回内存连续的单精度张量数组。
