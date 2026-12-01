"""实现 9 项由训练样本确定的价格动量与反转基线模型。

严格区分排序口径（直接对原始有符号信号 f(x_t) 排序，避免反向基线斜率归零导致退化）
与点误差口径（在训练抽样上按预测分钟拟合非负无截距 Huber 缩放斜率 beta_t >= 0）。
"""

from __future__ import annotations  # 支持类型注解引用同模块数据类。

from collections.abc import Iterable  # 声明流式训练样本批次的迭代接口。
from dataclasses import dataclass  # 封装校准后的基线斜率表与元数据。
from typing import Literal  # 限定合法的基线名称字面量。

import numpy as np  # 执行双精度信号提取与一维凸 Huber IRLS 求解。

from src.features.derived import (  # 复用新版衍生特征计算与基础输入校验。
    derive_windows_v2,  # 复用精确一致的三十期有符号成交量公式。
)  # 完成衍生特征接口导入。
from src.features.samples import (  # 复用正式窗口长度与六列量价常量。
    FEATURES,  # 核对原始六列通道维数。
    WINDOW,  # 核对三十根分钟线时间维数。
)  # 完成样本基础常量导入。

_MINUTES_PER_DAY = 24 * 60  # 分时校准斜率表按北京时间自午夜起分钟索引。

BaselineKind = Literal[  # 声明九项正式价格与量能基线代号。
    "zero",  # 恒预测零基线。
    "rev_2m",  # 近两分钟反转（训练集截面 IC 峰值）。
    "rev_3m",  # 近三分钟反转（训练集截面 ICIR 峰值）。
    "rev_30m",  # 近三十分钟反转（训练集同股时序 IC 峰值）。
    "rev_vwc10",  # 近十分钟量加权收盘偏离反转（训练集扫描最强单因子）。
    "rev_jump1",  # 分钟间跳空反转（训练集扫描最高截面 ICIR 单因子）。
    "mom_30m",  # 近三十分钟朴素动量（与 rev_30m 严格反号）。
    "mom_30m_skip10",  # 剔除近十分钟反转后的中段价格动量。
    "mom_signed_vol30",  # 三十分钟有符号成交量持续性动量。
]  # 完成基线枚举声明。

ALL_BASELINES: tuple[BaselineKind, ...] = (  # 按实验一表格固定顺序导出九项基线。
    "zero",  # 恒零锚点。
    "rev_2m",  # 最优价格截面反转（IC 峰）。
    "rev_3m",  # 最优价格截面反转（ICIR 峰）。
    "rev_30m",  # 最优价格时序反转（TS IC 峰）。
    "rev_vwc10",  # 训练集单因子冠军（量价偏离反转）。
    "rev_jump1",  # 训练集截面 ICIR 冠军（微观跳空反转）。
    "mom_30m",  # 朴素端到端价格动量。
    "mom_30m_skip10",  # 剔除近端反转的中段价格动量。
    "mom_signed_vol30",  # 量价方向持续性动量。
)  # 完成基线列表定义。


def raw_baseline_signal(raw6: np.ndarray, kind: BaselineKind) -> np.ndarray:  # 从未去均值六列窗口计算原始有符号排序信号。
    """raw6 为 float [B, 6, 30]，返回 float64 [B] 排序信号；输入不合法时抛出 ValueError。"""
    arr = np.asarray(raw6)  # 统一转为 NumPy 数组视图。
    if arr.ndim != 3 or arr.shape[1:] != (len(FEATURES), WINDOW):  # 核对卷积布局输入维度。
        raise ValueError(f"基线信号预期形状 [B, {len(FEATURES)}, {WINDOW}]，实际为 {arr.shape}")  # 报告维度不符。
    if kind == "zero":  # 恒零基线输出全零向量。
        return np.zeros(len(arr), dtype=np.float64)  # 返回全零信号。
    o = arr[:, 0, :].astype(np.float64)  # 提取双精度相对开盘价序列。
    c = arr[:, 3, :].astype(np.float64)  # 提取双精度相对收盘价序列。
    if kind == "rev_2m":  # 近两分钟反转取 -(c[29] - c[27])。
        return -(c[:, 29] - c[:, 27])  # 等价于 -ln(close[t] / close[t-2])。
    if kind == "rev_3m":  # 近三分钟反转取 -(c[29] - c[26])。
        return -(c[:, 29] - c[:, 26])  # 等价于 -ln(close[t] / close[t-3])。
    if kind == "rev_30m":  # 全窗口三十分钟反转取 -(c[29] - o[0])。
        return -(c[:, 29] - o[:, 0])  # 等价于 -ln(close[t] / open[t-29])。
    if kind == "rev_vwc10":  # 十分钟量加权收盘偏离取反（通道 8 末根）。
        return -derive_windows_v2(arr)[:, 8, 29].astype(np.float64)  # 偏离筹码均价越高则看空反转。
    if kind == "rev_jump1":  # 分钟间跳空取反（通道 0 末根）。
        return -derive_windows_v2(arr)[:, 0, 29].astype(np.float64)  # 向上跳空看空回补，向下跳空看多回补。
    if kind == "mom_30m":  # 朴素三十分钟动量与 rev_30m 严格反号。
        return c[:, 29] - o[:, 0]  # 等价于 +ln(close[t] / open[t-29])。
    if kind == "mom_30m_skip10":  # 剔除最近十根后的前二十根累计收益。
        return c[:, 19] - o[:, 0]  # 对应 [t-29, t-10] 区间累计对数收益。
    if kind == "mom_signed_vol30":  # 复用新版十通道第 9 列的三十期有符号量能。
        return derive_windows_v2(arr)[:, 9, 29].astype(np.float64)  # 取预测时刻末根值。
    raise ValueError(f"不支持的基线类型：{kind!r}")  # 拒绝未注册基线名。


def _fit_nonnegative_huber_slope(x: np.ndarray, y: np.ndarray, *, max_iter: int = 25) -> float:  # 用 IRLS 求解一维非负 Huber 斜率。
    """x、y 为无量纲一维双精度向量，求 min_{beta>=0} sum Huber(beta * x, y; delta=1)。"""
    if len(x) == 0:  # 空样本直接返回零斜率。
        return 0.0  # 防止除零。
    denom0 = float(np.dot(x, x))  # 计算最小二乘分母。
    if denom0 <= 0.0:  # 信号恒为零时斜率无定义，返回零。
        return 0.0  # 退化为恒零预测。
    beta = max(0.0, float(np.dot(x, y)) / denom0)  # 用非负 OLS 作为凸优化初值。
    for _ in range(max_iter):  # Huber 为全局凸函数，IRLS 约十余步即可收敛至双精度。
        resid = np.abs(beta * x - y)  # 计算当前归一化绝对残差。
        weights = np.where(resid <= 1.0, 1.0, 1.0 / np.maximum(resid, 1e-12))  # 阈值外残差按 1/|r| 降权。
        weighted_denom = float(np.dot(weights * x, x))  # 计算加权最小二乘分母。
        if weighted_denom <= 0.0:  # 防守性检查避免退化分母。
            return 0.0  # 退化返回零。
        next_beta = max(0.0, float(np.dot(weights * x, y)) / weighted_denom)  # 投影回非负半轴锁定理论方向。
        if abs(next_beta - beta) <= 1e-10 * (1.0 + abs(beta)):  # 达到相对收敛容差即提前停止。
            return next_beta  # 返回精确最优斜率。
        beta = next_beta  # 更新迭代值。
    return beta  # 返回达到迭代上限时的斜率。


@dataclass(frozen=True)  # 封装分时校准后的价格动量或反转基线。
class CalibratedBaseline:  # 统一交付排序信号与校准后物理收益预测。
    """kind 标识基线名，slopes 为 float32 [1440] 的非负分时物理缩放斜率。"""

    kind: BaselineKind  # 记录基线类型以便序列化和推理调用。
    slopes: np.ndarray  # 各预测分钟的非负物理斜率（直接把信号映射为物理对数收益）。
    global_slope: float  # 全天合并估计的回退非负斜率。

    def predict_rank_score(self, raw6: np.ndarray) -> np.ndarray:  # 返回用于 Rank IC 与分位排序的原始有符号信号。
        """raw6 为 [B, 6, 30]，返回 float64 [B] 排序分数，不因斜率归零而退化。"""
        return raw_baseline_signal(raw6, self.kind)  # 始终按理论方向排序。

    def predict_return(self, raw6: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 返回校准后的物理对数收益率预测。
        """raw6 为 [B, 6, 30]，minutes 为 [B] 北京时间分钟整数，返回 float64 [B] 物理预测。"""
        signal = raw_baseline_signal(raw6, self.kind)  # 先计算原始有符号排序信号。
        if self.kind == "zero":  # 恒零基线直接返回零向量。
            return signal  # 节省查表开销。
        mins = np.asarray(minutes, dtype=np.intp)  # 转换为安全分钟索引。
        return signal * self.slopes[mins].astype(np.float64)  # 乘以对应分钟的非负物理斜率。


def fit_price_baseline(  # 从训练抽样流式拟合一维分时非负 Huber 缩放斜率。
    kind: BaselineKind,  # 七项动量或反转基线之一。
    samples_iter: Iterable[tuple[np.ndarray, np.ndarray, np.ndarray]],  # 每项为 (raw6[B,6,30], minutes[B], y[B])。
    *,  # 分钟尺度表通过关键字传入。
    minute_return_scales: np.ndarray,  # 形状 [1440] 的正有限训练期标签分时标准差。
) -> CalibratedBaseline:  # 返回冻结的 CalibratedBaseline 对象。
    """仅拟合非负物理缩放斜率，不改变原始排序信号方向；输入尺度非法时抛出 ValueError。"""
    scales = np.asarray(minute_return_scales, dtype=np.float64)  # 转为双精度分钟尺度表。
    if scales.shape != (_MINUTES_PER_DAY,) or not (np.isfinite(scales) & (scales > 0)).all():  # 核对分钟尺度合法性。
        raise ValueError("minute_return_scales 须为形状 [1440] 的正有限数组")  # 拒绝无效尺度。
    if kind == "zero":  # 恒零基线无需遍历数据。
        return CalibratedBaseline(kind="zero", slopes=np.zeros(_MINUTES_PER_DAY, dtype=np.float32), global_slope=0.0)  # 直接返回零表。

    by_min_x: dict[int, list[np.ndarray]] = {}  # 按预测分钟收集归一化信号向量。
    by_min_y: dict[int, list[np.ndarray]] = {}  # 按预测分钟收集归一化标签向量。
    all_x: list[np.ndarray] = []  # 同步收集全天数据以估计未观测分钟的回退斜率。
    all_y: list[np.ndarray] = []  # 同步收集全天归一化标签。
    for raw6, minutes, y in samples_iter:  # 逐批消费训练抽样窗口。
        sig = raw_baseline_signal(raw6, kind)  # 计算本批原始排序信号。
        mins = np.asarray(minutes, dtype=np.intp)  # 提取本批预测分钟索引。
        y_arr = np.asarray(y, dtype=np.float64)  # 提取本批实际物理收益。
        sc = scales[mins]  # 查出每条样本对应的分时标签标准差。
        x_norm = sig / sc  # 将输入信号缩放到与标签一致的无量纲单位。
        y_norm = y_arr / sc  # 归一化标签以便与神经网络共用 delta=1 Huber。
        all_x.append(x_norm)  # 追加至全天池。
        all_y.append(y_norm)  # 追加至全天池。
        for minute in np.unique(mins):  # 按分钟切分存入字典。
            mask = mins == minute  # 定位当前分钟的行。
            by_min_x.setdefault(int(minute), []).append(x_norm[mask])  # 缓存该分钟归一化信号。
            by_min_y.setdefault(int(minute), []).append(y_norm[mask])  # 缓存该分钟归一化标签。
    if not all_x:  # 无训练样本时拒绝拟合。
        raise ValueError("基线校准未收到任何有效训练样本")  # 明确报告空输入。

    global_slope = _fit_nonnegative_huber_slope(np.concatenate(all_x), np.concatenate(all_y))  # 拟合全天回退斜率。
    slopes = np.full(_MINUTES_PER_DAY, global_slope, dtype=np.float64)  # 用全天值填充默认斜率表。
    for minute, x_list in by_min_x.items():  # 逐预测分钟拟合专属非负斜率。
        x_cat = np.concatenate(x_list)  # 合并该分钟所有训练信号。
        if len(x_cat) >= 20:  # 样本量充足时才覆盖全天回退值。
            slopes[minute] = _fit_nonnegative_huber_slope(x_cat, np.concatenate(by_min_y[minute]))  # 求解该分钟最优斜率。
    return CalibratedBaseline(kind=kind, slopes=slopes.astype(np.float32), global_slope=float(global_slope))  # 返回冻结校准表。
