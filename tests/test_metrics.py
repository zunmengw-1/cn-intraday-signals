"""验证流式全维评价引擎的每一项核心数学算法：CS/TS Rank IC、十分组、因果时序五分组、换手、滑点、Bootstrap 与 PSI。"""

import numpy as np  # 构造可精确手算的合成预测矩阵和收益矩阵。
import pytest  # 验证边界输入报错保护。

from src.models.metrics import (  # 导入待验证的评价与统计检验接口。
    DayPanel,  # 构造合成单日预测面板。
    PredictorSpec,  # 校验零开销多种子集成预测规格。
    _score_all_predictors_on_day,  # 核对单日推理直接聚合集成矩阵且零重复前向。
    aggregate_evaluation,  # 验证跨日汇总、单调步数与年化 ICIR。
    compute_day_metrics,  # 验证单日全维指标计算。
    evaluate_panels_online_causal_ts,  # 验证逐日在线严格因果 TS P5-P1 切点。
    fit_causal_ts_cutoffs,  # 验证严格因果时序五分组切点拟合。
    paired_bootstrap_test,  # 验证循环区块自助法与 Newey-West HAC 检验。
    psi_and_wasserstein,  # 验证协变量漂移 PSI 与 Wasserstein-1。
    rank_ic_1d,  # 验证单组 Spearman 基准。
    slice_ics,  # 验证向量化批量 IC 与单组逐位一致。
)  # 完成待测接口导入。


def test_vectorized_slice_ics_matches_1d_exact() -> None:  # 核对向量化 CS/TS Rank IC 与单组实现逐位一致。
    """含 NaN、并列平值与常数行时，slice_ics 结果须与逐切片调用 rank_ic_1d 完全重合。"""
    rng = np.random.default_rng(19)  # 固定随机状态。
    p = rng.normal(0.0, 1.0, size=(35, 30))  # 构造三十五只股、三十个分钟的预测矩阵。
    y = 0.4 * p + rng.normal(0.0, 1.0, size=(35, 30))  # 构造带正相关性的收益矩阵。
    y[y > 1.2] = 1.2  # 人为制造并列平值核对平均秩处理。
    p[0, :] = 0.5  # 人为制造常数股票行检验零方差排除。
    y[1, :20] = np.nan  # 人为制造有效样本不足二十的股票行。

    for axis in (0, 1):  # 同时校验横截面（0）与同股日内时序（1）两个方向。
        got = slice_ics(p, y, axis=axis, method="spearman")  # 向量化批量计算。
        ref = [  # 逐切片调用参考单组实现。
            val for i in range(p.shape[1 - axis])  # 遍历另一维的每个切片。
            if (val := rank_ic_1d(p[:, i] if axis == 0 else p[i, :], y[:, i] if axis == 0 else y[i, :])) is not None  # 过滤无效切片。
        ]  # 完成参考列表构造。
        np.testing.assert_allclose(got, np.asarray(ref), rtol=1e-12, atol=1e-12)  # 两者必须精确相等。


def test_day_metrics_deciles_ts_quintiles_turnover_and_friction() -> None:  # 核对完整单日全维指标、因果切点与滑点。
    """构造含正信号、四档股价、相邻分钟换手与延迟收益的合成多日面板并核对全部汇总口径。"""
    rng = np.random.default_rng(77)  # 固定随机状态。
    n_st, n_min = 100, 177  # 一百只股票、完整一百七十七个预测分钟。
    codes = np.asarray([f"SH60{i:04d}" for i in range(n_st)], dtype="U8")  # 按字典序升序的代码。
    prices = np.repeat(np.array([3.0, 10.0, 30.0, 80.0]), 25)[:, None] * np.ones((1, n_min))  # 每档股价二十五只股（均达 >=20 门槛）。
    prior_panels = []  # 构造三个先验日供拟合因果时序五分组切点。
    for idx in range(3):  # 三天累计每只股 531 个候选，触发个股专属切点路径。
        p_raw = rng.normal(0.0, 0.001, size=(n_st, n_min))  # 先验日预测分数。
        y_raw = 0.5 * p_raw + rng.normal(0.0, 0.001, size=(n_st, n_min))  # 带正信号的收益。
        prior_panels.append(DayPanel(f"2026-01-0{idx + 5}", codes, p_raw, y_raw, np.ones((n_st, n_min), dtype=bool), prices))  # 收集先验日。
    cutoffs = fit_causal_ts_cutoffs(prior_panels)  # 拟合冻结因果切点。
    assert len(cutoffs.stock_cutoffs) == n_st  # 百只股票均应满足 >=2 日且 >=200 候选。

    daily_rows = []  # 在十个验证日上运行全维评估。
    for idx in range(10):  # 模拟十个交易日以检验日级 ICIR 与汇总逻辑。
        p = rng.normal(0.0, 0.001, size=(n_st, n_min))  # 当日预测。
        y = 0.6 * p + rng.normal(0.0, 0.001, size=(n_st, n_min))  # 强正相关收益，保证十分组单调与正 IC。
        y2 = 0.2 * p + rng.normal(0.0, 0.001, size=(n_st, n_min))  # 较弱的 t+2 延迟收益。
        o_next = prices.copy()  # 构造未复权开盘价。
        c_next = o_next * np.exp(y)  # 按实际收益还原未复权收盘价。
        panel = DayPanel(f"2026-04-{idx + 1:02d}", codes, p, y, np.ones((n_st, n_min), dtype=bool), prices, y_delay2=y2, open_next_unadj=o_next, close_next_unadj=c_next)  # 封装完整面板。
        daily_rows.append(compute_day_metrics(panel, eval_scale=0.0016, ts_cutoffs=cutoffs))  # 计算单日指标。

    summary = aggregate_evaluation(daily_rows, eval_scale=0.0016)  # 跨日汇总。
    assert summary["cs_rank_ic"] > 0.35 and summary["ts_rank_ic"] > 0.35  # CS 与 TS Rank IC 均显著为正。
    assert summary["cs_icir_ann"] > summary["cs_icir_daily"] > 0.0  # 年化 ICIR 正确放大 sqrt(242)。
    assert summary["ts_icir_ann"] > summary["ts_icir_daily"] > 0.0  # 时序年化 ICIR 同样有效。
    assert summary["monotonic_steps"] == 9 and summary["d10_minus_d1_bp"] > 10.0  # 十分组严格单调递增。
    assert summary["ts_p5_minus_p1_bp"] > 5.0  # 因果同股日内 P5-P1 显著为正。
    assert summary["d10_slip2_bp"] < summary["d10_slip1_bp"] < summary["deciles_bp"][9]  # 滑点递增时毛收益严格递减。
    assert summary["delay_t_plus_2"]["cs_rank_ic"] < summary["cs_rank_ic"]  # 延迟一分钟后信号显著衰减。
    for tier in ("lt5", "5_15", "15_50", "ge50"):  # 核对全部四档股价均同时输出 CS 与 TS IC。
        assert summary["price_tiers"][tier]["cs_rank_ic"] > 0.2 and summary["price_tiers"][tier]["ts_rank_ic"] > 0.2  # 检验四档均非空且有效。


def test_paired_bootstrap_and_psi_drift() -> None:  # 核对循环区块自助法、Newey-West HAC 与 PSI/Wasserstein。
    """构造显著占优的逐日差序列及分布平移样本，确认显著性检验与漂移指标方向精确。"""
    rng = np.random.default_rng(2026)  # 固定随机种子。
    daily_a, daily_b = [], []  # 构造六十个共同交易日的逐日模拟记录。
    for d in range(60):  # 满足渐近正态与 5 日循环区块要求。
        base_ic = 0.05 + rng.normal(0.0, 0.01)  # 共享市场日波动。
        daily_a.append({"day": f"2026-04-{d:02d}", "valid": 1000, "huber_sum": 310.0, "cs_rank_ic": base_ic + 0.015, "ts_rank_ic": 0.030, "d10_minus_d1_bp": 4.5, "ts_quintiles": {"ts_p5_minus_p1_bp": 1.6}})  # 占优模型 A。
        daily_b.append({"day": f"2026-04-{d:02d}", "valid": 1000, "huber_sum": 315.0, "cs_rank_ic": base_ic, "ts_rank_ic": 0.020, "d10_minus_d1_bp": 4.0, "ts_quintiles": {"ts_p5_minus_p1_bp": 1.2}})  # 基准模型 B。
    test_res = paired_bootstrap_test(daily_a, daily_b, block_size=5, n_resamples=2_000, seed=2026)  # 执行配对统计检验。
    assert test_res["cs_rank_ic"]["ci95"][0] > 0.0 and test_res["cs_rank_ic"]["nw_p"] < 1e-4  # CS IC 差应显著为正。
    assert test_res["ts_rank_ic"]["mean_diff"] > 0.009 and test_res["huber_uni"]["win_rate"] == 1.0  # TS IC 与 Huber 胜率均应精准。

    same = psi_and_wasserstein(rng.normal(0.0, 1.0, 20_000), rng.normal(0.0, 1.0, 20_000))  # 同分布样本应接近零漂移。
    shifted = psi_and_wasserstein(rng.normal(0.0, 1.0, 20_000), rng.normal(0.8, 1.3, 20_000))  # 显著偏移样本应给出高 PSI 与 W1。
    assert same["psi"] < 0.02 and shifted["psi"] > 0.25 and shifted["wasserstein1"] > 0.7  # 核对漂移度量灵敏度。
    with pytest.raises(ValueError):  # 空样本须报错。
        psi_and_wasserstein(np.empty(0), np.ones(5))  # 检验边界校验。


def test_online_causal_ts_cutoffs_warmup_and_no_future_leak() -> None:  # 核对逐日在线因果 TS 切点的预热规则与严格无前视泄露。
    """前 warmup 日 ts_quintiles 须为 None，之后严格仅依赖更早交易日，篡改未来日绝不影响前序日输出。"""
    rng = np.random.default_rng(202607)  # 固定随机种子。
    n_st, n_min = 40, 177  # 四十只股票、完整一百七十七个预测分钟。
    codes = np.asarray([f"SH60{i:04d}" for i in range(n_st)], dtype="U8")  # 升序规范代码。
    prices = np.full((n_st, n_min), 12.0, dtype=np.float64)  # 统一中价位测试价格。
    panels = []  # 构造八个连续评测日面板。
    for idx in range(8):  # 覆盖三日预热 + 五日正式在线分档。
        p = rng.normal(0.0, 0.001, size=(n_st, n_min))  # 模拟样本外预测。
        y = 0.5 * p + rng.normal(0.0, 0.001, size=(n_st, n_min))  # 构造正相关真实收益。
        panels.append(DayPanel(f"2026-07-{idx + 1:02d}", codes, p, y, np.ones((n_st, n_min), dtype=bool), prices))  # 收集面板。

    rows = evaluate_panels_online_causal_ts(panels, eval_scale=0.0016, warmup_days=3)  # 三日预热、后五日在线切点。
    assert all(r["ts_quintiles"] is None for r in rows[:3])  # 前三日预热期不产生 TS P5-P1。
    assert all(r["cs_rank_ic"] is not None and r["ts_rank_ic"] is not None for r in rows)  # 全八日排序指标均有效。
    assert all(r["ts_quintiles"] is not None and r["ts_quintiles"]["ts_p5_minus_p1_bp"] > 5.0 for r in rows[3:])  # 后五日正收益显著。
    summary = aggregate_evaluation(rows, eval_scale=0.0016)  # 汇总全八日指标。
    assert summary["ts_p5_minus_p1_bp"] is not None and summary["ts_p5_minus_p1_bp"] > 5.0  # 跨日聚合自动跳过预热日 None。

    # 篡改第 6 日（下标 5）之后的全部预测值，验证前 5 日（下标 0..4）输出逐比特完全不变。
    mutated = list(panels)  # 浅拷贝面板列表。
    for idx in range(5, 8):  # 对未来三日注入巨大偏移。
        orig = mutated[idx]  # 取出原面板。
        mutated[idx] = DayPanel(orig.day, orig.codes, orig.pred * 50.0 + 1.0, orig.y_log, orig.cand_mask, orig.price_unadj)  # 巨幅扰动未来日。
    rows_mut = evaluate_panels_online_causal_ts(mutated, eval_scale=0.0016, warmup_days=3)  # 重新运行在线评测。
    for idx in range(5):  # 前五日（含两个已触发在线切点的交易日）的 P5-P1 必须逐比特完全相同。
        assert rows_mut[idx]["ts_quintiles"] == rows[idx]["ts_quintiles"]  # 证明零前视泄露。
    with pytest.raises(ValueError):  # 预热天数小于 1 必须报错。
        evaluate_panels_online_causal_ts(panels, eval_scale=0.0016, warmup_days=0)  # 触发非法参数异常。


def test_zero_overhead_ensemble_scoring_in_single_pass() -> None:  # 核对多种子集成零额外前向且均值精确。
    """验证声明 ensemble_members 的规格不重复触发成员模型，且输出严格等于成员预测矩阵算术平均。"""
    calls = {"a": 0, "b": 0}  # 记录成员前向调用次数。

    def _pred_a(raw: np.ndarray, _mins: np.ndarray) -> np.ndarray:  # 成员 A 回调。
        calls["a"] += 1  # 累计调用次数。
        return np.full(len(raw), 0.001, dtype=np.float64)  # 返回常数预测。

    def _pred_b(raw: np.ndarray, _mins: np.ndarray) -> np.ndarray:  # 成员 B 回调。
        calls["b"] += 1  # 累计调用次数。
        return np.full(len(raw), 0.003, dtype=np.float64)  # 返回常数预测。

    from src.models.suite.common import make_ensemble_spec  # 导入正式集成规格工厂。

    specs = {  # 同时注册两基础成员及其零开销等权集成。
        "m_a": PredictorSpec(predict_fn=_pred_a),  # 成员 A。
        "m_b": PredictorSpec(predict_fn=_pred_b),  # 成员 B。
        "m_ens": make_ensemble_spec(("m_a", "m_b")),  # 等权集成。
    }  # 完成规格字典。
    flat_raw = np.zeros((4, 6, 30), dtype=np.float32)  # 四个候选窗口。
    flat_rows = np.array([0, 0, 1, 1], dtype=np.intp)  # 两只股票各两个分钟。
    flat_cols = np.array([0, 5, 0, 5], dtype=np.intp)  # 合法预测分钟列号。
    scored = _score_all_predictors_on_day(specs, (2, 177), flat_raw, flat_rows, flat_cols, batch_size=16)  # 执行单日推理。
    assert calls == {"a": 1, "b": 1}  # 每个成员仅推理一次，集成零重复调用。
    ens_mat = scored["m_ens"][0]  # 取出集成预测矩阵。
    np.testing.assert_allclose(ens_mat[flat_rows, flat_cols], 0.002, rtol=0.0, atol=1e-12)  # 精确等于 (0.001 + 0.003) / 2。
    assert np.isnan(ens_mat[0, 1])  # 非候选位置保持 NaN。
