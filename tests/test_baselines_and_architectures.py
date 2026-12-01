"""验证七项动量/反转基线与五类神经网络架构的精确参数量、前向逻辑、权重衰减分组及检查点重载。"""

from pathlib import Path  # 使用临时路径验证检查点原子读写。

import numpy as np  # 构造可手算的合成窗口和标签。
import pytest  # 校验异常输入保护。
import torch  # 核对张量输出、梯度回传与检查点一致性。

from src.models.architectures import (  # 导入待测神经网络工厂与检查点工具。
    adamw_param_groups,  # 检验 weight_norm 与时钟门控的参数衰减分组。
    build_neural_model,  # 检验五种架构的构造与参数量。
    load_neural_checkpoint,  # 检验安全重载与严格校验。
    save_neural_checkpoint,  # 检验原子落盘。
)  # 完成架构接口导入。
from src.models.baselines import (  # 导入待测价格动量与反转基线接口。
    ALL_BASELINES,  # 核对七项基线枚举完整。
    fit_price_baseline,  # 检验分时非负 Huber 斜率校准。
    raw_baseline_signal,  # 检验原始有符号排序信号手算公式。
)  # 完成基线接口导入。


def _make_raw6(seed: int = 5, count: int = 40) -> np.ndarray:  # 构造一批合成六列归一化量价窗口。
    """seed 固定随机状态，count 指定窗口数，返回 float32 [count, 6, 30]。"""
    rng = np.random.default_rng(seed)  # 局部随机状态避免影响其他测试。
    c = np.cumsum(rng.normal(0.0, 0.002, size=(count, 30)), axis=1)  # 构造对数收盘序列。
    o = c + rng.normal(0.0, 0.001, size=(count, 30))  # 构造对数开盘序列。
    h = np.maximum(o, c) + np.abs(rng.normal(0.0, 0.001, size=(count, 30)))  # 构造最高价。
    lo = np.minimum(o, c) - np.abs(rng.normal(0.0, 0.001, size=(count, 30)))  # 构造最低价。
    v = np.log1p(np.abs(rng.lognormal(0.0, 0.5, size=(count, 30))))  # 构造非负对数成交量。
    a = np.log1p(np.abs(rng.lognormal(0.0, 0.5, size=(count, 30))))  # 构造非负对数成交额。
    return np.stack((o, h, lo, c, v, a), axis=1).astype(np.float32)  # 拼为卷积布局单精度数组。


def test_baselines_exact_signs_and_nonnegative_calibration() -> None:  # 核对九项基线方向与非负校准分离。
    """验证反向基线在斜率归零时仍保留非零原始排序信号，新增单因子冠军方向精确，正向关联基线拟合出正确正斜率。"""
    assert len(ALL_BASELINES) == 9  # 确认包含恒零、五反转（含 vwc10 与 jump1）、三动量共九项基线。
    raw = _make_raw6(seed=13, count=80)  # 构造测试窗口。
    rev30 = raw_baseline_signal(raw, "rev_30m")  # 计算三十分钟反转信号。
    mom30 = raw_baseline_signal(raw, "mom_30m")  # 计算三十分钟动量信号。
    np.testing.assert_allclose(rev30, -mom30, atol=1e-12)  # 两者必须严格反号。
    rev_jump1 = raw_baseline_signal(raw, "rev_jump1")  # 计算分钟间跳空反转信号。
    np.testing.assert_allclose(rev_jump1, -(raw[:, 0, 29].astype(np.float64) - raw[:, 3, 28].astype(np.float64)), atol=1e-6)  # 核对跳空取反手算式。
    rev_vwc10 = raw_baseline_signal(raw, "rev_vwc10")  # 计算量加权收盘偏离反转信号。
    assert rev_vwc10.shape == (80,) and np.isfinite(rev_vwc10).all() and float(np.std(rev_vwc10)) > 0.0  # 核对有效非退化输出。

    mins = np.full(len(raw), 600, dtype=np.int64)  # 全部放在十点整槽位。
    scales = np.full(1440, 0.002, dtype=np.float32)  # 使用固定分时标签标准差。
    y_true = 0.25 * rev30  # 构造与 rev_30m 严格正相关、与 mom_30m 严格负相关的目标收益。
    cal_rev = fit_price_baseline("rev_30m", [(raw, mins, y_true)], minute_return_scales=scales)  # 校准反转基线。
    cal_mom = fit_price_baseline("mom_30m", [(raw, mins, y_true)], minute_return_scales=scales)  # 校准动量基线。
    assert np.isclose(float(cal_rev.slopes[600]), 0.25, rtol=1e-3)  # 正向关系应精确还原斜率 0.25。
    assert float(cal_mom.slopes[600]) == 0.0  # 反向关系受非负约束归零，点误差退化为恒零。
    np.testing.assert_allclose(cal_mom.predict_return(raw, mins), 0.0, atol=0.0)  # 校准物理预测为零。
    np.testing.assert_allclose(cal_mom.predict_rank_score(raw), mom30, atol=1e-12)  # 排序信号仍保留非零原始动量。


def test_architectures_exact_param_counts_and_roundtrip(tmp_path: Path) -> None:  # 核对五类架构精确参数量与重载一致。
    """参数量须与实验设计规范表逐一相等，且检查点重载后前向输出逐比特一致。"""
    expected = {  # 按 (架构, 通道数) 列出规范中的精确参数量。
        ("linear", 6): 183,  # 全特征线性基线六通道（182 权重 + 1 偏置）。
        ("linear", 10): 303,  # 全特征线性基线十通道（302 权重 + 1 偏置）。
        ("linear", 16): 483,  # 全特征线性基线十六通道（482 权重 + 1 偏置）。
        ("shallow_mlp", 6): 5_889,  # 浅层 MLP 六通道。
        ("shallow_mlp", 10): 9_729,  # 浅层 MLP 十通道。
        ("shallow_mlp", 16): 15_489,  # 浅层 MLP 十六通道。
        ("res_mlp", 6): 30_049,  # ResMLP 六通道。
        ("res_mlp", 10): 37_729,  # ResMLP 十通道。
        ("res_mlp", 16): 49_249,  # ResMLP 十六通道。
        ("tcn16", 6): 5_825,  # TCN-16 六通道。
        ("tcn16", 10): 6_081,  # TCN-16 十通道。
        ("tcn16", 16): 6_193,  # TCN-16 十六通道（输入输出同宽 16，首块捷径退化为恒等映射少 272 参数）。
        ("tcn32", 6): 21_345,  # TCN-32 六通道。
        ("tcn32", 10): 21_857,  # TCN-32 十通道。
        ("tcn32", 16): 22_625,  # TCN-32 十六通道。
        ("gru48", 6): 23_361,  # GRU-48 六通道。
        ("gru48", 10): 23_937,  # GRU-48 十通道。
        ("gru48", 16): 24_801,  # GRU-48 十六通道。
    }  # 完成参数量锚点表。
    scales = torch.full((1440,), 0.0016, dtype=torch.float32)  # 构造合法分钟尺度表。
    mins = torch.tensor([600, 615, 810, 896], dtype=torch.long)  # 覆盖上下午合法预测分钟。
    for (arch, ch), want in expected.items():  # 逐一构造并检验每组规格。
        model = build_neural_model(arch, input_channels=ch, return_scale=0.0016, minute_return_scales=scales)  # 实例化模型。
        got = sum(p.numel() for p in model.parameters())  # 统计全部可训练参数量。
        assert got == want, f"{arch}({ch}ch) 参数量不符：{got} != {want}"  # 严格核对精确一致。
        if ch == 10:  # 对十通道配置额外测试前向推理与原子重载。
            model.eval()  # 切换推理模式禁用 Dropout 随机性。
            x = torch.randn(4, ch, 30, dtype=torch.float32)  # 构造随机标准输入。
            with torch.inference_mode():  # 无梯度推理。
                pred = model(x, mins)  # 取得物理收益预测。
            assert pred.shape == (4,) and torch.isfinite(pred).all()  # 确认输出形状与有限性。
            ckpt = tmp_path / f"{arch}.pt"  # 指向临时检查点路径。
            save_neural_checkpoint(model, ckpt, extra_config={"seed": 1})  # 原子保存检查点。
            restored, cfg = load_neural_checkpoint(ckpt)  # 安全重载并校验目标元数据。
            restored.eval()  # 切换推理模式。
            with torch.inference_mode():  # 对比重载前后的预测输出。
                torch.testing.assert_close(restored(x, mins), pred, rtol=0.0, atol=0.0)  # 必须逐比特相等。
            assert cfg["trainable_parameters"] == want  # 确认配置记录的参数量一致。


def test_adamw_param_groups_handles_weight_norm_and_gates() -> None:  # 核对 weight_norm 方向向量与时钟门零衰减。
    """验证 TCN 的 original0 在衰减组、original1 与 clock_gate 在零衰减组，且覆盖全部参数不重不漏。"""
    scales = torch.full((1440,), 0.0016, dtype=torch.float32)  # 构造分钟尺度表。
    tcn = build_neural_model("tcn16", input_channels=6, return_scale=0.0016, minute_return_scales=scales)  # 构造门控 TCN。
    groups = adamw_param_groups(tcn, weight_decay=1e-4)  # 生成衰减与零衰减两组。
    by_wd = {g["weight_decay"]: {id(p) for p in g["params"]} for g in groups}  # 按衰减系数索引参数对象。
    all_ids = {id(p) for p in tcn.parameters()}  # 模型全部可训练参数集合。
    assert by_wd[1e-4] | by_wd[0.0] == all_ids and not (by_wd[1e-4] & by_wd[0.0])  # 不重不漏完整覆盖。
    for name, param in tcn.named_parameters():  # 逐参数核对分组规则。
        if "clock_gate" in name or name.endswith("original1") or name.endswith(".bias"):  # 应豁免衰减的参数。
            assert id(param) in by_wd[0.0], f"{name} 应位于零衰减组"  # 确认豁免。
        elif name.endswith("original0"):  # weight_norm 幅值参数应施加衰减。
            assert id(param) in by_wd[1e-4], f"{name} 应位于衰减组"  # 确认衰减。

    with pytest.raises(ValueError):  # 非法预测分钟（如午休 12:00 = 720）必须报错。
        tcn(torch.zeros(1, 6, 30), torch.tensor([720], dtype=torch.long))  # 触发合法分钟校验异常。
