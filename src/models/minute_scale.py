"""从固定的训练股票日抽样估计各预测分钟的收益率尺度。

使用正式训练批次的有效标签，按北京时间的预测分钟流式汇总样本量和总体矩。
返回单精度尺度表及可写入训练报告的原始收益率统计。
"""

from collections.abc import Iterator  # 声明缓存股票日抽样的惰性迭代接口。
from itertools import islice  # 按随机索引从缓存中读取指定股票日。
from math import fsum, isfinite, sqrt  # 按样本数合并分钟统计，核对收益率尺度。

import numpy as np  # 用固定种子抽样并按日内分钟累计标签数量和矩。

from src.data.metadata import Metadata  # 声明读取股票日元数据的接口。
from src.data.minutes import MinuteLibrary  # 声明训练分钟库和股票日缓存接口。
from src.features.batches import (  # 导入训练样本的现有入口。
    iter_training_batches,  # 使用正式训练路径构造相同口径的有效标签。
)  # 完成训练取批接口导入。
from src.features.price_scale import (
    PriceScaleAccumulator,  # 在同一次训练抽样中累计价格尺度。
)
from src.features.samples import split_for  # 检查抽中的股票日都属于训练集。

_MINUTES_PER_DAY = 24 * 60  # 尺度表以北京时间午夜起算的每一分钟为索引。


def _sample_stock_days(  # 按需读取缓存中的随机股票日。
    library: MinuteLibrary,  # 已配置训练股票日缓存的 Qlib 分钟库。
    positions: np.ndarray,  # 按升序排列且不重复的缓存索引。
) -> Iterator[tuple[str, str]]:  # 每次交付所选股票代码和北京时间交易日。
    """流式跳过未抽中的索引。缓存长度不足或抽中非训练日期时抛出 ValueError。"""
    requests = iter(library.cached_stock_days())  # 从缓存重新开始遍历股票日索引。
    previous = -1  # 第一项的上一索引置为负一，便于计算要跳过的距离。
    for position in positions:  # 在单次扫描中按顺序读取所选股票日。
        request = next(islice(requests, int(position) - previous - 1, None), None)  # 跳过间隔内未抽中的股票日。
        if request is None:  # 缓存索引不足以访问所选位置。
            raise ValueError("训练股票日缓存短于声明的股票日数量")  # 避免对不完整样本计算尺度。
        if split_for(request[1]) != "train":  # 不允许验证或测试标签用于尺度估计。
            raise ValueError(f"分钟尺度的抽样日期不属于训练集：{request[1]}")  # 明确报告源范围有误。
        yield request  # 只把抽中的股票日交给正式训练取批。
        previous = int(position)  # 记录当前索引，下一次继续向后读取。


def _training_minute_statistics(  # 汇总同一训练抽样中每个预测分钟的有效收益率。
    library: MinuteLibrary,  # 提供分钟行情及训练股票日索引。
    metadata: Metadata,  # 调用方在估计期间保持打开的元数据读取器。
    stock_day_count: int,  # 已核对的缓存索引股票日数。
    *,  # 抽样及备用尺度设置按名称传入。
    seed: int,  # 固定抽样索引和统计读取顺序用的独立随机种子。
    sample_size: int = 12_288,  # 默认不放回均匀抽取的训练股票日数量。
    price_accumulator: PriceScaleAccumulator | None = None,  # 选用相同的训练窗口估计价格输入倍率。
) -> list[dict[str, int | float]]:  # 交付各预测分钟的有限标签数、均值和总体标准差。
    """仅使用正式训练标签计算总体标准差，分钟为北京时间从午夜起算的整数。

    每个有观测的分钟返回样本数、算术均值和总体标准差。
    提供 price_accumulator 时，同步更新训练窗口的一二阶矩供估计价格输入倍率。
    抽样参数无效、缓存范围与训练集冲突时抛出 ValueError。
    """
    if stock_day_count <= 0 or sample_size <= 0:  # 至少需要一个可抽样的训练股票日。
        raise ValueError("分钟尺度的缓存股票日数量和抽样数量必须为正")  # 明确指定无效的范围。
    rng = np.random.default_rng(seed)  # 使用独立随机状态，避免影响正式训练顺序。
    positions = np.sort(rng.choice(stock_day_count, size=min(sample_size, stock_day_count), replace=False))  # 不放回抽样并按缓存索引排序。
    requests = _sample_stock_days(library, positions)  # 保留惰性读取，只向训练取批交付抽样请求。
    counts = np.zeros(_MINUTES_PER_DAY, dtype=np.int64)  # 记录每个预测分钟收到的标签条数。
    sums = np.zeros(_MINUTES_PER_DAY, dtype=np.float64)  # 双精度累计标签的一阶矩。
    squares = np.zeros_like(sums)  # 双精度累计标签平方和。
    minima = np.full_like(sums, np.inf)  # 识别全部标签都相同的分钟，避免舍入误差引入假波动。
    maxima = np.full_like(sums, -np.inf)  # 对每个预测分钟同步维护标签最大值。
    for batch in iter_training_batches(library, metadata, requests, rng=rng):  # 复用正式训练样本口径，只处理抽样股票日。
        minutes = batch.t.astype(np.int64) % _MINUTES_PER_DAY  # 将北京时间分钟戳换算成日期内索引。
        if price_accumulator is not None:  # 抽样窗口已有所需的窗内归一化量价。
            price_accumulator.update(batch.x, minutes)  # 使用相同批次拟合输入尺度，无须重新建样。
        counts += np.bincount(minutes, minlength=_MINUTES_PER_DAY)  # 统计该批标签分布在各分钟的数量。
        sums += np.bincount(minutes, weights=batch.y, minlength=_MINUTES_PER_DAY)  # 将每条有效收益归入对应分钟。
        squares += np.bincount(minutes, weights=np.square(batch.y), minlength=_MINUTES_PER_DAY)  # 将每条收益的平方归入对应分钟。
        np.minimum.at(minima, minutes, batch.y)  # 更新每个分钟的最小有效收益率。
        np.maximum.at(maxima, minutes, batch.y)  # 更新每个分钟的最大有效收益率。

    observed = np.flatnonzero(counts)  # 只报告至少有一个有效标签的分钟。
    means = sums[observed] / counts[observed]  # 以每个分钟自身样本数计算算术均值。
    variances = squares[observed] / counts[observed] - np.square(means)  # 根据二阶矩与均值计算总体方差。
    constant = minima[observed] == maxima[observed]  # 判断所有观测值完全相等的分钟。
    means[constant] = minima[observed[constant]]  # 常数样本直接取原值，避免累加误差改变分钟均值。
    variances[constant] = 0.0  # 全部标签同值时总体方差为零。
    stds = np.sqrt(np.maximum(variances, 0.0))  # 忽略舍入可能引入的微小负方差。
    stats = [  # 保存可序列化的原始统计，便于复验训练使用的尺度。
        {  # 一个观测到的预测分钟对应一条统计记录。
            "minute": int(minute),  # 北京时间从午夜起算的分钟数。
            "samples": int(counts[minute]),  # 对应分钟的有限标签总数。
            "mean": float(mean),  # 原始对数收益率均值。
            "std": float(std),  # 原始对数收益率总体标准差。
        }  # 完成一个预测分钟的统计记录。
        for minute, mean, std in zip(observed, means, stds, strict=True)  # 按分钟升序对应均值与标准差。
    ]  # 完成尺度估计的统计报告。
    return stats  # 交付同一训练标签的分时统计。


def _minute_table(stats, fallback_scale: float) -> np.ndarray:  # 用已估计的分钟标准差和备用全局值构造模型表。
    """stats 含训练标签的各分钟统计，fallback_scale 供未观察或退化的分钟使用。"""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):  # 核对实际模型精度下的数值。
        fallback = np.float32(fallback_scale)  # 模型采用单精度的收益率单位。
        if not isfinite(fallback) or fallback <= 0:  # 全局尺度必须是正有限值。
            raise ValueError("分钟尺度的备用值必须为单精度可表示的正有限数")  # 拒绝归一化到无效单位。
        scales = np.full(_MINUTES_PER_DAY, fallback, dtype=np.float32)  # 为无可用局部标准差的分钟预置全局尺度。
        for row in stats:  # 逐个处理有真实标签的北京时间分钟。
            local = np.float32(row["std"])  # 精度与模型的固定尺度表保持一致。
            if row["samples"] >= 2 and isfinite(local) and local > 0:  # 至少两个样本且总体标准差正有限时才覆盖。
                scales[int(row["minute"])] = local  # 将局部尺度写入对应分钟。
    return scales  # 交付可随模型检查点保存的固定分钟表。


def fit_label_scales(  # 从同一次训练抽样估计全局评估尺度与各分钟训练尺度。
    library: MinuteLibrary,  # 提供合格股票日缓存和分钟行情。
    metadata: Metadata,  # 复用正式训练样本的元数据筛选规则。
    stock_day_count: int,  # 指定已核对的训练缓存股票日数。
    *,  # 抽样控制参数使用名称传入。
    seed: int,  # 独立的训练股票日抽样种子。
    sample_size: int = 12_288,  # 默认最多抽取 12,288 个训练股票日。
    price_accumulator: PriceScaleAccumulator | None = None,  # 可在同一批训练窗口上配套拟合输入表。
) -> tuple[float, np.ndarray, list[dict[str, int | float]]]:  # 依次返回全局标准差、分时表和可复核的统计。
    """仅使用训练抽样的自然有效标签拟合总体标准差，零方差或无标签时抛出 ValueError。"""
    stats = _training_minute_statistics(  # 读取当前目标的有效训练标签并按分钟汇总。
        library, metadata, stock_day_count, seed=seed, sample_size=sample_size, price_accumulator=price_accumulator,  # 使用同一组训练窗口。
    )  # 全局和局部估计都复用这些标签。
    count = sum(int(row["samples"]) for row in stats)  # 取得参与估计的所有有效标签数。
    if count < 2:  # 拒绝空训练集及不能估计正标准差的单一样本。
        raise ValueError("估计全局尺度至少需要两个有效训练标签")  # 在开始训练前报告样本不足。
    origin = stats[0]["mean"]  # 用已观察的分钟均值作数值原点，保证相同标签的总方差严格为零。
    offset = fsum(row["samples"] * (row["mean"] - origin) for row in stats) / count  # 对各分钟均值的偏移按样本数加权。
    variance = fsum(  # 合并各分钟内方差以及各分钟均值相对总体均值的方差。
        row["samples"] * (row["std"] ** 2 + ((row["mean"] - origin) - offset) ** 2) for row in stats  # 每条有效收益等权。
    ) / count  # 总体方差的分母是实际有效条数。
    scale = float(np.float32(sqrt(variance)))  # 将全局尺度冻结为检查点实际保存的精度。
    return scale, _minute_table(stats, scale), stats  # 表构造会拒绝非正或非有限的全局尺度。


def estimate_minute_scales(  # 为原先显式提供全局备用值的调用方保留接口。
    library: MinuteLibrary,  # 提供分钟行情和训练股票日索引。
    metadata: Metadata,  # 提供训练筛选所需的股票日元数据。
    stock_day_count: int,  # 已校验的训练缓存长度。
    *,  # 其余参数以名称传入。
    seed: int,  # 指定抽样和读取顺序。
    sample_size: int = 12_288,  # 使用原有的抽样规模。
    fallback_scale: float,  # 显式传入历史模型采用的备用收益率尺度。
    price_accumulator: PriceScaleAccumulator | None = None,  # 可选用相同训练窗口估计输入变换。
) -> tuple[np.ndarray, list[dict[str, int | float]]]:  # 保持历史接口的两项返回结果。
    """依调用方给定的备用值生成分钟尺度表，返回表和对应训练统计。"""
    stats = _training_minute_statistics(  # 复用新旧训练入口共用的标签计算与统计。
        library, metadata, stock_day_count, seed=seed, sample_size=sample_size, price_accumulator=price_accumulator,  # 沿用原来的抽样与训练规则。
    )  # 完成训练有效收益率的分组统计。
    return _minute_table(stats, fallback_scale), stats  # 按调用方指定的历史单位补齐退化和缺失分钟。
