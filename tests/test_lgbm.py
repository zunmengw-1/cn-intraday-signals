"""验证 LightGBM 表格展平、分时 Huber 拟合、滞后增益剖析与 SHA-256 模型包重载。"""

from pathlib import Path  # 使用临时目录检验模型包完整读写与篡改检测。

import numpy as np  # 构造可学习合成数据并核对预测一致性。
import pytest  # 检验 SHA-256 损坏拦截。

from src.features.derived import (  # 构造配套标准化表以验证整包落盘。
    StandardizationTables,  # 测试打包落盘与重载。
    feature_channel_names,  # 核对滞后列名总数。
)  # 完成衍生接口导入。
from src.models.lgbm import (  # 导入待验收的 LightGBM 封装接口。
    LGBMTrainConfig,  # 配置轻量测试树参数。
    fit_lgbm_model,  # 验证分时 Huber 拟合与早停。
    load_lgbm_bundle,  # 验证 SHA-256 校验重载。
    save_lgbm_bundle,  # 验证模型包持久化。
    tabular_feature_names,  # 核对显式滞后列名规则。
    tabularize_windows,  # 核对三维窗口展平与时钟追加。
)  # 完成 LightGBM 接口导入。


def test_lgbm_tabularize_fit_importance_and_bundle_roundtrip(tmp_path: Path) -> None:  # 端到端检验展平、训练、剖析与安全重载。
    """验证 LightGBM 能在合成反转信号上学出正相关预测，且重载后输出逐比特一致。"""
    ch_names = feature_channel_names("derived10_v2")  # 取得新版十通道名称。
    col_names = tabular_feature_names(ch_names)  # 生成 302 个表格列名。
    assert len(col_names) == 302  # 十通道乘三十步加两列时钟等于三百零二。
    assert col_names[0] == "bar_jump_1_lag29" and col_names[29] == "bar_jump_1_lag0"  # 核对滞后零位于每通道末尾。
    assert col_names[-2:] == ["is_afternoon", "session_progress"]  # 核对末两列为确定性时钟。

    rng = np.random.default_rng(101)  # 固定随机状态确保确定性测试通过。
    x_std = rng.normal(0.0, 0.5, size=(1200, 10, 30)).astype(np.float32)  # 构造标准化十通道窗口。
    mins = rng.choice(np.array([600, 630, 810, 870], dtype=np.int64), size=1200)  # 分配上下午合法分钟。
    y_norm = (-0.8 * x_std[:, 2, 29] + rng.normal(0.0, 0.4, size=1200)).astype(np.float32)  # 注入 ret_3_lag0 主导信号。
    x_tab = tabularize_windows(x_std, mins)  # 展平为 [1200, 302]。
    assert x_tab.shape == (1200, 302) and x_tab.dtype == np.float32  # 校验输出形状与单精度。

    scales = np.full(1440, 0.0016, dtype=np.float32)  # 构造分时反归一化表。
    cfg = LGBMTrainConfig(  # 构造轻量快速单测树配置。
        feature_set="derived10_v2", learning_rate=0.1, num_leaves=15, min_child_samples=20,  # 适配小样本测试。
        num_boost_round=30, early_stopping_rounds=10, num_threads=2, seed=202601,  # 快速完成早停。
    )  # 完成配置构造。
    model = fit_lgbm_model(  # 在前 900 条训练、后 300 条早停。
        x_tab[:900], y_norm[:900], config=cfg, return_scale=0.0016,  # 传入训练特征与尺度。
        minute_return_scales=scales, val_data=(x_tab[900:], y_norm[900:]),  # 传入验证早停集。
    )  # 完成拟合。
    pred = model.predict_from_standardized(x_std[900:], mins[900:], num_threads=2)  # 推理物理收益率预测。
    assert pred.shape == (300,) and np.isfinite(pred).all()  # 确认输出形状与有限性。
    assert np.corrcoef(pred, y_norm[900:])[0, 1] > 0.5  # 模型必须清晰学出注入的反转信号。

    imp = model.gain_importance_summary()  # 导出通道与滞后分裂增益占比。
    assert imp["by_channel"]["ret_3"] > 0.3 and imp["by_lag"]["lag0"] > 0.3  # 注入的主导通道与 lag0 应占主导增益。

    tables = StandardizationTables(  # 构造最小标准化表供整包持久化测试。
        base_position_means=np.zeros((1440, 30, 3), dtype=np.float32),  # 占位基础中心表。
        base_price_multipliers=np.ones(1440, dtype=np.float32),  # 占位基础价格倍率表。
        derived_v2_centers=np.zeros((1440, 10, 30), dtype=np.float32),  # 占位新版中心表。
        derived_v2_multipliers=np.ones((1440, 10), dtype=np.float32),  # 占位新版倍率表。
    )  # 完成测试表构造。
    bundle_dir = tmp_path / "lgb_bundle"  # 指向临时模型包目录。
    save_lgbm_bundle(model, bundle_dir, tables=tables, config=cfg)  # 写出树模型、表与 SHA-256。
    restored, _, meta = load_lgbm_bundle(bundle_dir)  # 严格校验并重载模型包。
    pred2 = restored.predict_from_standardized(x_std[900:], mins[900:], num_threads=2)  # 用重载模型再次预测。
    np.testing.assert_allclose(pred2, pred, rtol=0.0, atol=1e-12)  # 重载输出必须精确一致。
    assert meta["best_iteration"] == model.best_iteration  # 核对元数据记录的最优树数一致。

    # 回归测试：基于 init_model 继续小步提升（Exp 2 Arm 4 路径）须安全运行并产出有限预测。
    ft_cfg = LGBMTrainConfig(  # 构造小步微调配置。
        feature_set="derived10_v2", learning_rate=0.05, num_leaves=15, min_child_samples=20,  # 轻量微调参数。
        num_boost_round=10, early_stopping_rounds=5, num_threads=2, seed=202602,  # 最多追加十棵树。
    )  # 完成微调配置。
    ft_model = fit_lgbm_model(  # 从已落盘 booster.txt 继续提升。
        x_tab[:900], y_norm[:900], config=ft_cfg, return_scale=0.0016,  # 训练数据与标尺。
        minute_return_scales=scales, val_data=(x_tab[900:], y_norm[900:]),  # 内部早停验证集。
        init_model=bundle_dir / "booster.txt",  # 指定预训练起点。
    )  # 完成继续提升。
    ft_pred = ft_model.predict_from_standardized(x_std[900:], mins[900:], num_threads=2)  # 微调后推理。
    assert ft_pred.shape == (300,) and np.isfinite(ft_pred).all() and ft_model.best_iteration >= model.best_iteration  # 树数与预测均合法。

    (bundle_dir / "booster.txt").write_text("corrupted", encoding="utf-8")  # 故意破坏树文件模拟磁盘损坏。
    with pytest.raises(ValueError, match="SHA-256"):  # 重载时必须触发校验失败。
        load_lgbm_bundle(bundle_dir)  # 验证损坏拦截生效。
