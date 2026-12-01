"""验收统一广播训练器、尺度拟合、单股微调、封存路由拦截与树模型采样。"""

from __future__ import annotations  # 启用现代类型注解。

from decimal import Decimal  # 构造模拟股票日前收盘价。
from types import SimpleNamespace  # 构造轻量只读行情库与元数据替身。

import numpy as np  # 生成合成连续竞价行情与核对数值精度。
import pytest  # 组织单元测试与异常断言。

from src.features.samples import TRADING_MINUTES  # 复用每日 237 根连续竞价分钟网格。
from src.models.architectures import (
    load_neural_checkpoint,  # 核对训练产出的检查点可严格重载。
)
from src.models.trainer import (  # 导入被测训练核心接口。
    InMemoryTrainConfig,  # 单股内存多轮早停配置。
    NeuralRunSpec,  # 单模型运行规格。
    ScaleBundle,  # 冻结尺度包读写接口。
    ScaleFitOptions,  # 尺度拟合选项。
    SplitLibraryRouter,  # 分集行情安全路由器。
    TabularCollectOptions,  # 树模型采样收集选项。
    TrainConfig,  # 广播训练循环配置。
    TrainEnvironment,  # 训练环境封装。
    collect_lgbm_dataset,  # 树模型矩阵收集入口。
    fit_in_memory_neural,  # 单股内存多轮训练与微调入口。
    fit_neural_group,  # 多模型广播训练主入口。
    fit_training_scales,  # 训练窗口尺度拟合入口。
    make_neural_predictor,  # 推理回调封装。
)  # 完成被测接口导入。


def _synthetic_bars(rng: np.random.Generator, base_price: float = 10.0) -> np.ndarray:  # 构造单个股票日的 237 根合法七列分钟行情。
    """生成严格满足低<=开/收<=高、成交量非负且未触涨跌停的合成连续竞价矩阵。"""
    n = len(TRADING_MINUTES)  # 每日 237 根分钟线。
    rets = rng.normal(0.0, 0.0012, size=n)  # 温和波动确保不触及 10% 涨跌停。
    close = base_price * np.exp(np.cumsum(rets))  # 随机游走收盘价。
    open_p = close * np.exp(rng.normal(0.0, 0.0005, size=n))  # 微小开收差。
    high = np.maximum(open_p, close) * (1.0 + rng.uniform(0.0002, 0.0015, size=n))  # 最高价覆盖开收。
    low = np.minimum(open_p, close) * (1.0 - rng.uniform(0.0002, 0.0015, size=n))  # 最低价低于开收。
    vol = rng.uniform(5_000.0, 50_000.0, size=n)  # 正成交股数。
    amt = vol * 0.5 * (open_p + close)  # 成交额与价量自洽。
    fac = np.ones(n, dtype=np.float64)  # 单位缩放因子便于检验。
    return np.column_stack((open_p, high, low, close, vol, amt, fac)).astype(np.float64)  # 返回 [237, 7]。


def _make_fake_env(seed: int = 7) -> tuple[SimpleNamespace, SimpleNamespace, SimpleNamespace, list[tuple[str, str]], list[str]]:  # 构建覆盖训练与验证日的合成只读环境。
    """返回 (train_lib, val_lib, metadata, train_requests, val_days)。"""
    rng = np.random.default_rng(seed)  # 确定性随机源。
    codes = [f"SH6000{i:02d}" for i in range(6)]  # 六只主板股票。
    train_days = [f"2025-12-{d:02d}" for d in (1, 2, 3, 4, 5, 8, 9, 10)]  # 八个训练交易日。
    val_days = ["2026-01-05", "2026-01-06"]  # 两个验证交易日。
    train_bars = {(c, d): _synthetic_bars(rng, 10.0 + i) for i, c in enumerate(codes) for d in train_days}  # 合成训练行情。
    val_bars = {(c, d): _synthetic_bars(rng, 10.0 + i) for i, c in enumerate(codes) for d in val_days}  # 合成验证行情。
    spans = {c: ("2025-01-01 09:30:00", "2026-10-30 15:00:00") for c in codes}  # 全期覆盖区间。
    train_lib = SimpleNamespace(  # 模拟训练行情库。
        dates=set(train_days), spans=spans,  # 日历与覆盖范围。
        has_coverage=lambda c, d: (c, d) in train_bars,  # 精确覆盖查询。
        session_bars=lambda c, d, m: train_bars[(c, d)].copy(),  # 返回七列行情。
    )  # 完成训练库替身。
    val_lib = SimpleNamespace(  # 模拟验证行情库。
        dates=set(val_days), spans=spans,  # 日历与覆盖范围。
        has_coverage=lambda c, d: (c, d) in val_bars,  # 精确覆盖查询。
        session_bars=lambda c, d, m: val_bars[(c, d)].copy(),  # 返回七列行情。
    )  # 完成验证库替身。
    daily = SimpleNamespace(  # 普通 10% 主板正常交易日状态。
        preclose=Decimal("12.00"), st=False, trading=True, ipo=False, delist=False, full_halt=False, intraday_halts=(),  # 无停牌无 ST。
    )  # 完成日线替身。
    metadata = SimpleNamespace(  # 模拟只读元数据接口。
        canonical_code=lambda c, d: c, historical_code=lambda c, d: c,  # 无代码别名。
        is_mainboard=lambda c, d: True, day=lambda c, d: daily,  # 全主板合格。
    )  # 完成元数据替身。
    return train_lib, val_lib, metadata, sorted(train_bars.keys()), val_days  # 交付完整测试环境。


def test_router_blocks_test_split_and_scales_roundtrip(tmp_path):  # 验证封存测试拦截、尺度拟合与加权采样落盘重载。
    """确认 SplitLibraryRouter 正常路由 train/validation 且严格阻断 2026 H2 测试日。"""
    train_lib, val_lib, meta, train_reqs, val_days = _make_fake_env(11)  # 构建合成环境。
    router = SplitLibraryRouter(train_lib, val_lib)  # 组装跨训练与验证滚动路由器。
    assert router.has_coverage("SH600000", "2025-12-01") and router.has_coverage("SH600000", val_days[0])  # 允许读取训练与验证 Q1。
    with pytest.raises(ValueError, match="封存测试日"):  # 必须拦截 2026 H2 测试日。
        router.has_coverage("SH600000", "2026-07-01")  # 测试集首日必触发异常。

    weights = {d: float(idx + 1) for idx, d in enumerate(sorted({d for _, d in train_reqs}))}  # 构造递增日期权重。
    opts = ScaleFitOptions(max_stock_days=24, seed=42, include_derived_v2=True, include_derived_legacy=True, day_weights=weights, workers=2)  # 拟合全三套表。
    bundle = fit_training_scales(router, meta, train_reqs, options=opts)  # 执行尺度拟合。
    assert bundle.stock_days_used == 24 and bundle.global_return_scale > 0.0  # 核对股票日计数与全局尺度。
    assert bundle.tables.derived_v2_centers is not None and bundle.tables.derived_legacy_centers is not None  # 新旧衍生表均齐备。
    path = tmp_path / "scales.npz"  # 落盘归档路径。
    bundle.save_npz(path)  # 原子落盘。
    reloaded = ScaleBundle.load_npz(path)  # 安全重载。
    np.testing.assert_array_equal(reloaded.minute_return_scales, bundle.minute_return_scales)  # 分钟尺度逐位一致。
    np.testing.assert_array_equal(reloaded.tables.derived_v2_multipliers, bundle.tables.derived_v2_multipliers)  # 衍生倍率逐位一致。


def test_broadcast_trainer_in_memory_finetune_and_lgbm_collector(tmp_path):  # 端到端验证多模型广播、早停、无验证复训、单股微调与树收集。
    """同组广播训练 raw6 TCN-16、derived10_v2 ResMLP 与原生通道消融 ShallowMLP，并检验检查点重载一致。"""
    train_lib, val_lib, meta, train_reqs, val_days = _make_fake_env(19)  # 构建合成环境。
    scales = fit_training_scales(train_lib, meta, train_reqs, options=ScaleFitOptions(max_stock_days=30, workers=1))  # 拟合标准化表。
    specs = [  # 同一批次同时训练三种不同架构与特征集。
        NeuralRunSpec(name="tcn16_raw6", arch="tcn16", feature_set="raw6", lr=1e-3, seed=1, save_path=tmp_path / "tcn16.pt"),  # 基准 TCN。
        NeuralRunSpec(name="resmlp_v2", arch="res_mlp", feature_set="derived10_v2", lr=1e-3, seed=2, save_path=tmp_path / "resmlp.pt"),  # 新版衍生 ResMLP。
        NeuralRunSpec(name="mlp_ablate", arch="shallow_mlp", feature_set="derived10_v2", lr=1e-3, seed=3, save_path=tmp_path / "ablate.pt", channel_indices=(0, 1, 2, 4, 5)),  # 原生五通道消融。
    ]  # 完成广播组规格。
    env = TrainEnvironment(train_library=train_lib, val_library=val_lib, metadata=meta, train_requests=train_reqs)  # 同步模式环境。
    cfg = TrainConfig(max_steps=6, warmup_steps=2, batch_size=256, stock_days_per_group=8, eval_every=3, eval_batch_size=512, extract_workers=1, prefetch_batches=0, device="cpu")  # 轻量 CPU 步数。
    res = fit_neural_group(specs, scales, env, val_tune_days=val_days, eval_scale=scales.global_return_scale, config=cfg)  # 执行广播训练。
    assert set(res.keys()) == {"tcn16_raw6", "resmlp_v2", "mlp_ablate"}  # 三模型全部返回结果。
    for spec in specs:  # 逐模型核对检查点落盘与推理有限性。
        r = res[spec.name]  # 取出训练摘要。
        assert r.best_step in (3, 6) and len(r.history) == 2 and spec.save_path.is_file()  # 验证周期记录和落盘完整。
        loaded, cfg_meta = load_neural_checkpoint(spec.save_path, device="cpu")  # 安全重载。
        assert cfg_meta["run_name"] == spec.name  # 核对元数据一致。
        pred_fn = make_neural_predictor(loaded, feature_set=spec.feature_set, tables=scales.tables, device="cpu", channel_indices=spec.channel_indices)  # 构造推理回调。
        sample_raw = np.zeros((4, 6, 30), dtype=np.float32)  # 零窗口核对有限预测输出。
        out = pred_fn(sample_raw, np.array([600, 610, 810, 850], dtype=np.int64))  # 触发前向。
        assert out.shape == (4,) and np.isfinite(out).all()  # 确认输出形状和数值有限。

    # 验证 Exp 3C 无 val_tune 锁定步数模式（不泄露验证早停）。
    frozen_spec = NeuralRunSpec(name="frozen_tcn", arch="tcn16", feature_set="raw6", lr=1e-3, seed=5, save_path=tmp_path / "frozen.pt")  # 锁定步数规格。
    frozen_res = fit_neural_group([frozen_spec], scales, env, val_tune_days=(), eval_scale=scales.global_return_scale, config=cfg)  # 空验证日。
    assert frozen_res["frozen_tcn"].best_step == 6 and frozen_res["frozen_tcn"].best_val_huber is None  # 必须保存末步权重。

    # 验证 Exp 2 单股内存多轮微调（含 L2 锚定正则）。
    rng = np.random.default_rng(31)  # 构造单股五日合成历史。
    n_own = 400  # 单股总样本数。
    x_own = rng.normal(0.0, 0.01, size=(n_own, 6, 30)).astype(np.float32)  # 价格对数小幅波动。
    x_own[:, 4:, :] = np.abs(x_own[:, 4:, :])  # 保证对数成交量额非负。
    m_own = rng.choice(np.array([600, 615, 630, 810, 840], dtype=np.int64), size=n_own)  # 合法预测分钟。
    y_own = rng.normal(0.0, 0.0015, size=n_own).astype(np.float32)  # 合成标签。
    d_own = np.repeat(np.array(["2025-12-01", "2025-12-02", "2025-12-03", "2025-12-04", "2025-12-05"]), n_own // 5)  # 五个有序交易日。
    ft_spec = NeuralRunSpec(  # 以刚训好的 tcn16 为起点做 L2 锚定微调。
        name="own_ft", arch="tcn16", feature_set="raw6", lr=5e-4, seed=9, save_path=tmp_path / "own_ft.pt",  # 基础规格。
        init_checkpoint=tmp_path / "tcn16.pt", l2_anchor_lambda=0.01,  # 启用起点与锚定正则。
    )  # 完成微调规格。
    ft_res = fit_in_memory_neural(ft_spec, scales, (x_own, m_own, y_own, d_own), eval_scale=scales.global_return_scale, config=InMemoryTrainConfig(max_epochs=4, patience=2, batch_size=64, device="cpu"))  # 执行单股微调。
    assert ft_spec.save_path.is_file() and ft_res.best_val_huber is not None  # 核对检查点与内部早停记录。

    # 验证 LightGBM 表格采样收集器（raw6 = 182 列，且禁止读取测试集）。
    x_tab, y_tab, m_tab = collect_lgbm_dataset(train_lib, meta, train_reqs, scales, options=TabularCollectOptions(max_rows=500, feature_set="raw6", seed=13, workers=1))  # 收集五百行表格样本。
    assert x_tab.shape == (500, 182) and x_tab.dtype == np.float32 and y_tab.shape == (500,) and m_tab.shape == (500,)  # 核对维度与精度。
    assert np.isfinite(x_tab).all() and np.isfinite(y_tab).all()  # 核对全部值严格有限。
    with pytest.raises(ValueError, match="测试集日期"):  # 核对树模型采样同样阻断封存测试日。
        collect_lgbm_dataset(train_lib, meta, [("SH600000", "2026-07-01")], scales, options=TabularCollectOptions(max_rows=10))  # 必触发拦截。
