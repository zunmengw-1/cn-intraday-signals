"""验证重构版 10 通道衍生特征、旧版 8 通道特征及分时标准化的正确性。

通过可手算的小型窗口测试严格因果性、无损加性分解、零成交边界与分时残差尺度对齐。
"""

import numpy as np  # 构造可手算的测试行情窗口并验证数值精度。
import pytest  # 校验异常输入是否按契约抛出预期错误。

from src.features.derived import (  # 导入待验收的衍生特征与标准化接口。
    DERIVED_LEGACY_FEATURES,  # 检查旧版 8 通道的固定列名顺序。
    DERIVED_V2_CLIP_SIGMA,  # 检查新版温和极值截断倍数常量。
    DERIVED_V2_FEATURES,  # 检查新版 10 通道的固定列名顺序。
    DerivedScaleAccumulator,  # 检验按有效位置累计的分时残差尺度。
    StandardizationTables,  # 检验打包后的统一标准化查表对象。
    apply_feature_transform,  # 检验四套特征集的统一变换出口。
    derive_windows_legacy,  # 检验旧版 8 通道的因果计算。
    derive_windows_v2,  # 检验重构版 10 通道的因果计算。
    feature_channel_names,  # 检验各特征集对应的通道名列表。
)  # 完成待测接口导入。
from src.features.price_scale import (  # 与正式基础六列尺度联动测试。
    PriceScaleAccumulator,  # 累计基础六列位置均值与分时价格倍率。
)  # 完成基础价格尺度接口导入。


def _synthetic_raw6(seed: int = 7, count: int = 64) -> np.ndarray:  # 构造一批合法的窗内归一化六列量价。
    """seed 固定随机数，count 指定窗口条数，返回 float32 [count, 6, 30]。"""
    rng = np.random.default_rng(seed)  # 使用局部随机数生成器避免污染全局状态。
    steps = rng.normal(0.0, 0.002, size=(count, 30))  # 模拟每分钟对数收盘步长。
    close = np.cumsum(steps, axis=1)  # 累计得到相对对数收盘轨迹。
    close -= np.median(close, axis=1, keepdims=True)  # 对齐窗内收盘中位数为零。
    open_ = close + rng.normal(0.0, 0.001, size=(count, 30))  # 构造围绕收盘波动的开盘价。
    high = np.maximum(open_, close) + np.abs(rng.normal(0.0, 0.001, size=(count, 30)))  # 保证最高价不低于开收。
    low = np.minimum(open_, close) - np.abs(rng.normal(0.0, 0.001, size=(count, 30)))  # 保证最低价不高于开收。
    vol = np.log1p(np.abs(rng.lognormal(0.0, 0.6, size=(count, 30))))  # 构造非负对数成交股数特征。
    amt = np.log1p(np.abs(rng.lognormal(0.0, 0.6, size=(count, 30))))  # 构造非负对数成交额特征。
    return np.stack((open_, high, low, close, vol, amt), axis=1).astype(np.float32)  # 拼为卷积布局单精度数组。


def test_derived_v2_hand_identities_and_causality() -> None:  # 核对新版十通道的加性恒等式与因果边界。
    """验证跳空加实体等于单分钟收益、短长收益之和等于三十期收益，且改动未来不影响过去。"""
    raw = _synthetic_raw6(seed=11, count=12)  # 构造十二条非退化测试窗口。
    out = derive_windows_v2(raw)  # 计算重构版十通道衍生特征。
    assert out.shape == (12, 10, 30) and out.dtype == np.float32  # 核对输出形状与单精度类型。
    assert len(DERIVED_V2_FEATURES) == 10  # 核对通道名称元数据数量一致。
    np.testing.assert_allclose(out[:, 0, 0], 0.0, atol=0.0)  # 首根分钟线不存在上一分钟，跳空恒为零。
    np.testing.assert_allclose(out[:, 3, :3], 0.0, atol=0.0)  # 前三根无跳过近三根后的历史，长段收益恒为零。
    c = raw[:, 3, :].astype(np.float64)  # 取出双精度对数收盘用于手算核对。
    o = raw[:, 0, :].astype(np.float64)  # 取出双精度对数开盘用于手算核对。
    ret1 = c[:, 1:] - c[:, :-1]  # 手算位置一至二十九的收盘对收盘单分钟收益。
    np.testing.assert_allclose(out[:, 0, 1:] + out[:, 1, 1:], ret1, rtol=1e-5, atol=1e-6)  # 跳空加实体严格等于单分钟收益。
    ret30 = c[:, 29] - o[:, 0]  # 手算整窗三十根分钟线的总对数收益。
    np.testing.assert_allclose(out[:, 2, 29] + out[:, 3, 29], ret30, rtol=1e-5, atol=1e-6)  # 短反转加长段收益等于全窗收益。

    mutated = raw.copy()  # 复制输入并仅修改第十二根之后的未来行情。
    mutated[:, :, 12:] += 0.05  # 给未来片段施加明显扰动以检验信息泄露。
    out_mut = derive_windows_v2(mutated)  # 重新计算扰动后的衍生特征。
    np.testing.assert_array_equal(out[:, :, :12], out_mut[:, :, :12])  # 第十二根之前必须逐比特一致。


def test_derived_zero_volume_and_flat_price_safe() -> None:  # 核对零成交与一字平盘不会产生无效数。
    """构造全零成交及零振幅片段，确认所有比值通道安全返回零而非 NaN 或 Inf。"""
    raw = np.zeros((2, 6, 30), dtype=np.float32)  # 构造价格全零且成交全零的极端窗口。
    out_v2 = derive_windows_v2(raw)  # 计算新版十通道衍生特征。
    out_old = derive_windows_legacy(raw)  # 计算旧版八通道衍生特征。
    assert out_v2.shape == (2, 10, 30) and np.isfinite(out_v2).all()  # 新版输出必须全部有限。
    assert out_old.shape == (2, 8, 30) and np.isfinite(out_old).all()  # 旧版输出必须全部有限。
    np.testing.assert_array_equal(out_v2, 0.0)  # 全平全零窗口的新版衍生值均应归零。
    np.testing.assert_array_equal(out_old, 0.0)  # 全平全零窗口的旧版衍生值均应归零。


def test_derived_scale_alignment_and_transform() -> None:  # 核对分时残差尺度对齐与四套特征统一变换。
    """验证有效位置标准差与基础量额目标对齐，恒零边界位保持零，并核对全部特征集形状。"""
    raw = _synthetic_raw6(seed=23, count=256)  # 构造足够样本以估计稳定的总体标准差。
    minutes = np.full(len(raw), 600, dtype=np.int64)  # 统一映射到北京时间十点整预测分钟。
    price_acc = PriceScaleAccumulator(center_positions=True)  # 用正式六列累加器拟合位置均值与价格倍率。
    price_acc.update(np.transpose(raw, (0, 2, 1)), minutes)  # 传入采样布局 [B, 30, 6]。
    price_est = price_acc.finish()  # 得到基础六列的位置均值表和价格倍率表。
    assert price_est.position_means is not None  # 确认已生成三列位置均值表。

    der_acc = DerivedScaleAccumulator(version="v2")  # 构造新版十通道分时标准化累加器。
    der_acc.update(raw, minutes, price_est.position_means)  # 传入同一批训练窗口累计矩。
    der_est = der_acc.finish()  # 冻结分时位置均值、逐位置倍率与温和截断上界。
    assert der_est.centers.shape == (1440, 10, 30)  # 检查中心表形状与通道数。
    assert der_est.multipliers.shape == (1440, 10, 30)  # 新版升级为逐位置倍率表 [1440, 10, 30]。
    assert der_est.clip_bounds is not None and der_est.clip_bounds.shape == (1440,)  # 检查温和截断上界表。

    leg_acc = DerivedScaleAccumulator(version="legacy")  # 同步核对旧版八通道保持原始 2D 通道倍率且不截断。
    leg_acc.update(raw, minutes, price_est.position_means)  # 累计旧版统计。
    leg_est = leg_acc.finish()  # 冻结旧版表。
    assert leg_est.multipliers.shape == (1440, 8) and leg_est.clip_bounds is None  # 旧版维持原口径不变。

    tables = StandardizationTables(  # 打包四套特征共用的固定标准化表。
        base_position_means=price_est.position_means,  # 存入基础六列位置均值。
        base_price_multipliers=price_est.multipliers,  # 存入基础四列价格倍率。
        derived_v2_centers=der_est.centers,  # 存入新版十列中心表。
        derived_v2_multipliers=der_est.multipliers,  # 存入新版十列逐位置倍率表。
        derived_v2_clip_bounds=der_est.clip_bounds,  # 存入新版温和截断上界表。
        derived_legacy_centers=leg_est.centers,  # 存入旧版八列中心表。
        derived_legacy_multipliers=leg_est.multipliers,  # 存入旧版八列倍率表。
    )  # 完成查表对象构造。
    z_std = apply_feature_transform(raw, minutes, feature_set="derived10_v2", tables=tables)  # 执行新版十列标准化。
    assert z_std.shape == (256, 10, 30) and np.isfinite(z_std).all()  # 检查输出形状与有限性。
    np.testing.assert_allclose(z_std[:, 0, 0], 0.0, atol=0.0)  # 跳空零号位保持严格为零。
    np.testing.assert_allclose(z_std[:, 3, :3], 0.0, atol=0.0)  # 长段收益前三边界位保持严格为零。

    target = float(der_est.flow_target[600])  # 读取十点整基础量额的目标均方根标准差。
    for ch, start_pos in enumerate((1, 0, 0, 3, 0, 0, 0, 1, 1, 0)):  # 逐通道逐有效位置核对标准差独立对齐。
        for pos in range(start_pos, 30):  # 每一有效格（含累计振幅首末位）标准差均应对齐基础量额。
            assert np.isclose(np.std(z_std[:, ch, pos].astype(np.float64)), target, rtol=1e-2)  # 逐格拉平尺度。

    spiked = raw[:2].copy()  # 构造注入极端价格尖峰的测试样本验证温和截断生效。
    spiked[0, 1, 15] += 0.5  # 注入极端最高价尖峰（约 50% 单分钟巨幅振幅）。
    z_spike = apply_feature_transform(spiked, minutes[:2], feature_set="derived10_v2", tables=tables)  # 执行含截断变换。
    bound = float(DERIVED_V2_CLIP_SIGMA * target)  # 计算十点整对称截断上界。
    assert float(np.max(np.abs(z_spike))) <= bound + 1e-5  # 所有极端值须被温和截断在 ±8*sigma_flow 内。

    x6 = apply_feature_transform(raw, minutes, feature_set="raw6", tables=tables)  # 生成基础六列输入。
    x16 = apply_feature_transform(raw, minutes, feature_set="union16", tables=tables)  # 生成十六列并集输入。
    assert x6.shape == (256, 6, 30) and x16.shape == (256, 16, 30)  # 核对原生通道数。
    np.testing.assert_array_equal(x16[:, :6], x6)  # 并集前六列应与基础六列完全相同。
    np.testing.assert_array_equal(x16[:, 6:], z_std)  # 并集后十列应与新版十列完全相同。
    assert len(feature_channel_names("union16")) == 16  # 核对并集通道名总数。
    assert len(DERIVED_LEGACY_FEATURES) == 8  # 核对旧版桥接通道名总数。


def test_derived_validation_rejects_bad_inputs() -> None:  # 核对非法形状、负量与非有限输入均抛异常。
    """确认特征函数在契约违背时立刻报 ValueError。"""
    with pytest.raises(ValueError):  # 通道数错误应被拒绝。
        derive_windows_v2(np.zeros((2, 5, 30), dtype=np.float32))  # 传入五列而非六列。
    bad_vol = np.zeros((2, 6, 30), dtype=np.float32)  # 构造合法形状数组。
    bad_vol[0, 4, 0] = -0.1  # 写入非法的负对数成交量。
    with pytest.raises(ValueError):  # 负对数成交量应被拒绝。
        derive_windows_v2(bad_vol)  # 触发输入校验异常。
