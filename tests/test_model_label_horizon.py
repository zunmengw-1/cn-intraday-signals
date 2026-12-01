"""核对模型的收益目标能沿检查点、监测和 Parquet 导出传递。

使用一只股票的两个完整连续竞价时段。下一分钟与第五分钟的端点故意不同，
并给最后一个目标分钟设置零成交，分别观察候选、有效标签和恒零基线的分母。
"""

from types import SimpleNamespace  # 用最小行情接口传入一只股票的完整分钟矩阵。

import numpy as np  # 构造逐根不同的物理收益率并独立计算预期损失。
import pyarrow.parquet as pq  # 通过磁盘上的预测文件核对目标信息及空标签。
import pytest  # 按测试场景生成行情并检查失败路径。
import torch  # 构造和严格重载正式 TCN 模型。

from scripts.train_tcn import _export_predictions  # 使用 pilot 同一个导出入口。
from src.data.minutes import CLOSE, OPEN, VOLUME  # 独立从下一根 bar 取出标签端点。
from src.features.samples import TRADING_MINUTES  # 真实上午和下午的分钟末顺序。
from src.models import evaluation  # 使用正式逐日预测和固定范围验证接口。
from src.models.tcn import ReturnTCN  # 使用实际模型和检查点解析逻辑。

DAY = "2026-01-05"  # 研究验证期的第一个交易日。
ONE = "next_open_to_t_plus_1_close"  # 一分钟开盘到收盘的模型目标。
FIVE = "next_open_to_t_plus_5_close"  # 历史下一分钟开盘至第五分钟收盘目标。


@pytest.fixture  # 复用同一股票日，模型类型只改变目标语义。
def quotes(monkeypatch):  # 提供全部时段均可形成历史窗口的合成原始行情。
    """用完整 OHLC 和无停牌日级资格隔离未来有效性，返回读取器和独立验算所需的原始矩阵。"""
    bars = np.tile([10.04, 10.9, 9.9, 10.1, 100.0, 1000.0, 1.0], (len(TRADING_MINUTES), 1))  # 价格在限价内，输入字段都有效。
    bars[:, CLOSE] += np.arange(len(bars)) * 0.0002  # 不同退出分钟的收盘价必须可区分。
    bars[-1, VOLUME] = 0  # 最后一条下午候选的下一分钟标签不可用，仍应输出预测。
    library = SimpleNamespace(dates={DAY}, spans={"SH600001": None}, session_bars=lambda *args: bars)  # 提供两段行情共用的单日原始序列。
    metadata = SimpleNamespace(historical_code=lambda code, day: code)  # 保持股票代码一致。
    monkeypatch.setattr(evaluation, "_eligible_stock_days", lambda *args: iter([("SH600001", (900, 1100), ())]))  # 固定日级资格，保留正式窗口和模型计算。
    return library, metadata, bars  # 交付真实预测路径用的读取器与原始标签依据。


def test_native_minute_monitor_and_export(quotes, tmp_path):  # 核对当前检查点、监测和导出共用同一标签。
    """用合成行情独立验算逐行预测键、自然有效性、全局 Huber 和文件级目标元数据。"""
    library, metadata, bars = quotes  # 取得两段行情及对应的七字段分钟矩阵。
    model = ReturnTCN(return_scale=0.02)  # 使用易于手工验算的全局 Huber 尺度。
    config = {"return_label": ONE, "entry_offset_minutes": 1, "exit_offset_minutes": 1, "candidate_end_offset_minutes": 1}  # 声明正式的新目标与边界。
    reloaded = ReturnTCN.from_checkpoint({"config": config, "model": model.state_dict()})  # 独立从磁盘同款格式恢复。
    assert model.return_label == reloaded.return_label == ONE  # 新实例和严格重载模型都对应一分钟。
    forecast = evaluation.predict_day(reloaded, library, metadata, DAY, batch_size=128, device="cpu")  # 包含未来标签不可用的候选。
    expected_minutes = np.r_[600:690, 810:897]  # 上午 10:00 至 11:29、下午 13:30 至 14:56。
    np.testing.assert_array_equal(forecast["t"].astype(np.int64) % 1440, expected_minutes)  # 每只股票在完整日有 177 个固定时点。
    rows = np.searchsorted(TRADING_MINUTES, expected_minutes) + 1  # 两个价格都从预测后第一根分钟线读取。
    valid = bars[rows, VOLUME] > 0  # 本夹具只有下一分钟零成交可使标签无效。
    expected_y = np.where(valid, np.log(bars[rows, CLOSE] / bars[rows, OPEN]), np.nan)  # 独立用输入行情计算物理收益。
    np.testing.assert_array_equal(forecast["label_valid"], valid)  # 不引用第五分钟的成交情况。
    np.testing.assert_allclose(forecast["label"], expected_y, rtol=0, atol=0, equal_nan=True)  # 对每个候选核实退出与入场价格。
    stats = evaluation.evaluate(reloaded, library, metadata, [DAY], batch_size=128, device="cpu")  # 经正式监控路径重新计算同一天的损失。
    scaled = np.abs((forecast["prediction"][valid] - expected_y[valid]) / reloaded.return_scale.item())  # 用检查点的全局总体标准差计算残差。
    np.testing.assert_allclose(stats["mean_huber"], np.where(scaled <= 1, scaled**2 / 2, scaled - 0.5).mean())  # Huber 逐样本等权。
    assert stats["huber_samples"] == stats["labels_available"] == 176 and stats["candidates"] == 177  # 全部可用标签进入监控。
    path = tmp_path / "predictions.parquet"  # 保留完整写盘和重读路径。
    summary = _export_predictions(path, [forecast], scale=reloaded.return_scale.item(), return_label=ONE)  # 导出模型的原始预测与零基线评估。
    table = pq.read_table(path)  # 读回交付物并核对文件本身携带的含义。
    assert table.num_rows == summary["rows"] == 177 and table["label"].null_count == 1  # 确认无标签预测保留且仅缺一条标签。
    for key in ("return_label", "entry_offset_minutes", "exit_offset_minutes", "candidate_end_offset_minutes", "label_validity_policy", "label_training_support"):  # 核查足以区分历史对照和当前目标的元数据。
        assert table.schema.metadata[key.encode()].decode() == str(forecast[key])  # 物理文件注明实际模型目标及可用性口径。
    loss_zero = np.abs(expected_y[valid] / reloaded.return_scale.item())  # 只取新目标有效行，复算预测恒零时的标准化残差。
    assert summary["zero_prediction_huber"] == pytest.approx(np.where(loss_zero <= 1, loss_zero**2 / 2, loss_zero - 0.5).mean())  # 报告和手算零基线分母一致。
    with pytest.raises(ValueError):  # 阻止通过调用者提供的标签名错误标注输出。
        _export_predictions(tmp_path / "mixed.parquet", [forecast], scale=0.02, return_label=FIVE)  # 新模型结果绝不能贴上旧五分钟标签。


@pytest.mark.parametrize("config,label,entry", [({}, "close_to_t_plus_5_close", 0), ({"return_label": FIVE, "entry_offset_minutes": 1, "exit_offset_minutes": 5}, FIVE, 1)])  # 同时覆盖早期收盘入场和后续开盘入场的五分钟模型。
def test_five_minute_checkpoints_score_only_on_original_grid(quotes, config, label, entry):  # 阻止旧权重被新标签错误监测。
    """同一份冻结参数替换两代历史元数据，恢复的模型保留原生收益语义、出分范围和物理预测。"""
    library, metadata, _ = quotes  # 只需要真实的候选构造与旧模型推理。
    model = ReturnTCN(return_scale=0.003)  # 仿照历史模型保存标签尺度。
    restored = ReturnTCN.from_checkpoint({"config": config, "model": model.state_dict()})  # 严格恢复声明目标或无目标字段的历史模型。
    assert (restored.return_label, restored.entry_offset_minutes, restored.exit_offset_minutes) == (label, entry, 5)  # 检查旧模型不会被当前默认改写。
    with torch.inference_mode():  # 通过原始物理输出验证严格重加载的状态。
        windows = torch.ones(3, 6, 30)  # 为保存前后的共享架构提供相同的合格窗口。
        torch.testing.assert_close(model(windows), restored(windows), rtol=0, atol=0)  # 目标元数据不应改变旧权重的数值推理。
    pure = evaluation.predict_day(restored, library, metadata, DAY, batch_size=128, device="cpu", include_labels=False)  # 显式按原生期限纯出分。
    np.testing.assert_array_equal(pure["t"].astype(np.int64) % 1440, np.r_[600:686, 810:893])  # 五分钟模型只在原来的 169 个分钟出分。
    assert np.isfinite(pure["prediction"]).all() and "label" not in pure and "label_valid" not in pure  # 纯出分结果不含其他期限的事后标签。
    assert pure["return_label"] == label  # 下游消费者能识别旧预测的实际定义。
    with pytest.raises(ValueError):  # 当前标签评价路径不能混入任一版本五分钟权重。
        evaluation.evaluate(restored, library, metadata, [DAY], batch_size=128, device="cpu")  # 拒绝计算错误的目标损失。
    with pytest.raises(ValueError):  # 历史预测也不能默认附上当日新的一分钟收益。
        evaluation.predict_day(restored, library, metadata, DAY, batch_size=128, device="cpu")  # 默认带标签导出须拒绝混用。


def test_horizon_offset_conflict_in_checkpoint():  # 确认拒绝错误的期限声明。
    """检查点的标签名称为一分钟，退出偏移却为五分钟，恢复应当报错。"""
    config = {"return_label": ONE, "entry_offset_minutes": 1, "exit_offset_minutes": 5}  # 人为混用新名字和旧偏移。
    with pytest.raises(ValueError):  # 禁止自相矛盾的目标信息进入监测或导出。
        ReturnTCN.from_checkpoint({"config": config, "model": ReturnTCN().state_dict()})  # 使用正式严格恢复入口。


def test_legacy_one_minute_trial_recovers_its_grid_and_training_support(quotes):  # 复现此前一分钟标签与五分钟训练掩码配对的试验。
    """同一原生一分钟目标可以有不同的训练支持和出分范围，检查旧试验重载后三者都准确。"""
    library, metadata, _ = quotes  # 取与当前模型测试相同的行情，其中最后一根 bar 无成交。
    matched = "one_minute_and_legacy_five_minute_valid"  # 旧试验只在两种期限都有效时训练。
    config = {"return_label": ONE, "entry_offset_minutes": 1, "exit_offset_minutes": 1, "candidate_horizon_minutes": 5, "label_training_support": matched}  # 复用早期报告的字段名称。
    model = ReturnTCN.from_checkpoint({"model": ReturnTCN().state_dict(), "config": config})  # 从只在训练中受限的旧试验恢复。
    forecast = evaluation.predict_day(model, library, metadata, DAY, batch_size=128, device="cpu")  # 验证按这个模型实际预测的一分钟口径取标签。
    assert forecast["label_training_support"] == matched and forecast["label_validity_policy"] == "native_horizon"  # 明确区分旧训练交集和自然验证标签。
    assert forecast["candidate_end_offset_minutes"] == 5 and forecast["return_label"] == ONE  # 检查原来的出分边界和预测期限分别恢复。
    assert len(forecast["label"]) == 169 and forecast["label_valid"].all()  # 旧网格末个候选的第五分钟零成交，对一分钟自然评估无影响。
