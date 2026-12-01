"""验证实验套件 v3 核心升级：分特征超参查表、含 union16 的 val_q2 选优、单股独立尺度拟合与双轨 H1 窗口顺延。"""

from pathlib import Path  # 构造虚拟检查点路径核验冠军选拔与指纹校验。

import numpy as np  # 构造合成单股窗口与验证数组精度。
import pytest  # 校验篡改检测异常。

from src.models.metrics import PredictorSpec  # 构造最小评测规格核验自动集成注册。
from src.models.suite.exp3_drift_and_final import (  # 导入待测窗口顺延、Top-2 选优、集成聚合与协议校验函数。
    _register_protocol_ensembles,  # 核对封存协议双轨多种子自动集成与切点模式继承。
    _select_top2_neural_from_exp1,  # 核对按 val_q2 覆盖 union16 的 Top-2 选优。
    _shifted_h1_window_reqs,  # 核对最优窗口右端顺延至 2026-06-30。
    _verify_frozen_protocol,  # 核对双轨 SHA-256 篡改阻断。
)  # 完成实验三函数导入。
from src.models.suite.stage0_and_exp1 import (  # 导入 Stage 0 查表、Exp 1 规格构造、集成注册与冠军选拔。
    _build_exp1_specs,  # 核对全架构 union16、四主力 5M 对照与全多种子消融覆盖。
    _register_exp1_ensembles,  # 核对多种子自动集成注册逻辑。
    _summarize_exp1_winners,  # 核对 Exp 1 同时覆盖 union16 且严格按 val_q2 选优。
    lookup_lgbm_hparams,  # 核对树超参按特征集查表。
    lookup_neural_lr,  # 核对神经学习率按特征集查表。
)  # 完成实验一函数导入。
from src.models.trainer import (  # 导入单股内存独立尺度拟合函数。
    fit_scales_from_arrays,  # 核对 Arm 2 纯本股独立尺度拟合与落盘一致。
)  # 完成训练器函数导入。


def test_stage0_feature_bucket_lookup_and_legacy_fallback() -> None:  # 核对分特征超参查表与旧版配置向后兼容。
    """raw6 查 raw6 桶，derived10_v2/union16/derived8_legacy 查 derived10_v2 桶；旧版字典安全回退。"""
    hp = {  # 构造新版分特征校准字典。
        "neural_best_lr_by_feature": {"raw6": {"tcn16": 3e-3, "linear": 1e-3}, "derived10_v2": {"tcn16": 1e-3, "linear": 3e-4}},  # 分特征学习率。
        "lgbm_best_by_feature": {"raw6": {"num_leaves": 31, "min_child_samples": 1000, "learning_rate": 0.03}, "derived10_v2": {"num_leaves": 63, "min_child_samples": 500, "learning_rate": 0.05}},  # 分特征树超参。
        "neural_best_lr": {"tcn16": 1e-3}, "lgbm_best": {"num_leaves": 63, "min_child_samples": 500, "learning_rate": 0.05},  # 兼容字段。
    }  # 完成测试字典。
    assert lookup_neural_lr(hp, "tcn16", "raw6") == 3e-3  # raw6 命中专属学习率。
    assert lookup_neural_lr(hp, "tcn16", "derived10_v2") == 1e-3  # derived10_v2 命中衍生桶。
    assert lookup_neural_lr(hp, "tcn16", "union16") == 1e-3  # union16 归入衍生桶。
    assert lookup_lgbm_hparams(hp, "raw6")["num_leaves"] == 31  # raw6 树超参独立。
    assert lookup_lgbm_hparams(hp, "union16")["num_leaves"] == 63  # union16 归入衍生桶。

    legacy_hp = {"neural_best_lr": {"tcn16": 2e-3}, "lgbm_best": {"num_leaves": 31, "min_child_samples": 500, "learning_rate": 0.03}}  # 旧版无分桶字段。
    assert lookup_neural_lr(legacy_hp, "tcn16", "derived10_v2") == 2e-3  # 安全回退旧字段。
    assert lookup_lgbm_hparams(legacy_hp, "derived10_v2")["num_leaves"] == 31  # 树超参安全回退。


def test_exp1_and_top2_pick_union16_by_val_q2_not_val_h1(tmp_path: Path) -> None:  # 核对冠军与 Top-2 含 union16 且严格按零污染 val_q2 选优。
    """构造 val_h1 与 val_q2 排名相反的场景，确认最终选拔遵循零早停污染的 val_q2 且不会漏掉 union16。"""
    def _entry(huber: float, cs: float = 0.05, ts: float = 0.04) -> dict:  # 构造最小评测汇总条目。
        return {"summary": {"huber_uni": huber, "cs_rank_ic": cs, "cs_icir_daily": 3.0, "d10_minus_d1_bp": 4.0, "top1_bp": 5.0, "ts_rank_ic": ts, "ts_icir_daily": 2.5, "ts_p5_minus_p1_bp": 2.0}}  # 返回单模型摘要。

    seeds = (202601,)  # 单测试种子。
    eval_h1: dict[str, dict] = {}  # 故意让 raw6 在含早停日 val_h1 最低。
    eval_q2: dict[str, dict] = {}  # 故意让 tcn32__union16 在零污染 val_q2 夺冠、res_mlp__derived10_v2 亚军。
    for arch in ("linear", "shallow_mlp", "res_mlp", "tcn16", "tcn32", "gru48"):  # 填充主矩阵。
        for fset in ("raw6", "derived10_v2"):  # 两主特征。
            tag = f"{arch}__{fset}__s202601"  # 键名。
            eval_h1[tag] = _entry(0.290 if (arch == "tcn16" and fset == "raw6") else 0.310)  # val_h1 误导项。
            eval_q2[tag] = _entry(0.295 if (arch == "res_mlp" and fset == "derived10_v2") else 0.305)  # val_q2 真实排名。
    for arch in ("linear", "tcn16", "tcn32", "res_mlp"):  # 填充 union16。
        tag = f"{arch}__union16__s202601"  # 并集键名。
        eval_h1[tag] = _entry(0.308)  # val_h1 非最优。
        eval_q2[tag] = _entry(0.280 if arch == "tcn32" else (0.285 if arch == "linear" else 0.302))  # tcn32__union16 在 val_q2 夺冠，linear__union16 为最佳线性。
    for fset in ("raw6", "derived10_v2", "derived8_legacy", "union16"):  # 填充树模型。
        tag = f"lgbm__{fset}__s202601"  # 树键名。
        eval_h1[tag], eval_q2[tag] = _entry(0.300), _entry(0.299)  # 填充树分值。

    seed_groups, winner_nn, winner_lin = _summarize_exp1_winners(eval_h1, eval_q2, seeds, tmp_path)  # 执行冠军选拔。
    assert winner_nn["arch"] == "tcn32" and winner_nn["feature_set"] == "union16"  # 必须选中 val_q2 冠军 union16。
    assert winner_nn["selection_split"] == "val_q2"  # 显式标注零污染口径。
    assert winner_lin["arch"] == "linear" and winner_lin["feature_set"] == "union16"  # 同步选出最佳全特征线性基线。
    top2 = _select_top2_neural_from_exp1({"seed_groups": seed_groups})  # 执行 Top-2 选拔。
    assert top2 == [("tcn32", "union16"), ("res_mlp", "derived10_v2")]  # 严防漏选 union16 且严格按 val_q2 排序。


def test_fit_scales_from_arrays_and_h1_window_shift(tmp_path: Path) -> None:  # 核对单股独立尺度拟合与双轨 H1 顺延窗口边界。
    """单股内存拟合应产出逐位置 v2 表与温和截断上界，且顺延窗口严格截止 2026-06-30。"""
    rng = np.random.default_rng(31)  # 固定种子。
    n = 120  # 构造单股样本。
    c = np.cumsum(rng.normal(0.0, 0.002, size=(n, 30)), axis=1)  # 收盘轨迹。
    o = c + rng.normal(0.0, 0.001, size=(n, 30))  # 开盘。
    h = np.maximum(o, c) + np.abs(rng.normal(0.0, 0.001, size=(n, 30)))  # 最高。
    lo = np.minimum(o, c) - np.abs(rng.normal(0.0, 0.001, size=(n, 30)))  # 最低。
    v = np.log1p(np.abs(rng.lognormal(0.0, 0.5, size=(n, 30))))  # 量。
    a = np.log1p(np.abs(rng.lognormal(0.0, 0.5, size=(n, 30))))  # 额。
    raw6 = np.stack((o, h, lo, c, v, a), axis=1).astype(np.float32)  # 合并六列。
    mins = np.full(n, 600, dtype=np.int64)  # 十点整预测分钟。
    ys = rng.normal(0.0, 0.0015, size=n)  # 合成对数收益标签。
    sc = fit_scales_from_arrays(raw6, mins, ys, include_derived_v2=True, stock_days_used=12)  # 单股内存独立拟合。
    assert sc.tables.derived_v2_multipliers is not None and sc.tables.derived_v2_multipliers.shape == (1440, 10, 30)  # 逐位置倍率。
    assert sc.tables.derived_v2_clip_bounds is not None and sc.tables.derived_v2_clip_bounds.shape == (1440,)  # 温和截断上界。
    npz_path = tmp_path / "own_sc.npz"  # 落盘路径。
    sc.save_npz(npz_path)  # 原子落盘。
    reloaded = sc.load_npz(npz_path)  # 安全重载。
    np.testing.assert_array_equal(reloaded.tables.derived_v2_clip_bounds, sc.tables.derived_v2_clip_bounds)  # 截断表逐位一致。

    all_pre_h2 = [("SH600000", d) for d in ("2023-01-03", "2024-07-02", "2025-07-01", "2026-01-05", "2026-04-01", "2026-06-15")]  # 跨年股票日。
    w1y, st1y, en1y, dec1y = _shifted_h1_window_reqs("W_1Y", all_pre_h2)  # 顺延一年窗口。
    assert (st1y, en1y, dec1y) == ("2025-07-01", "2026-06-30", False) and [d for _, d in w1y] == ["2025-07-01", "2026-01-05", "2026-04-01", "2026-06-15"]  # 精确覆盖近一年。
    w3d, st3d, en3d, dec3d = _shifted_h1_window_reqs("W_3Y_ExpDecay", all_pre_h2)  # 顺延指数衰减三年窗口。
    assert (st3d, en3d, dec3d) == ("2023-01-01", "2026-06-30", True) and len(w3d) == len(all_pre_h2)  # 保留完整 3.5 年且衰减锚点顺延。

    # 核对双轨封存协议 SHA-256 校验可精准阻断任意文件篡改。
    base_f = tmp_path / "base.npz"  # 模拟基线斜率文件。
    ckpt_f = tmp_path / "track_b.pt"  # 模拟轨道 B 权重文件。
    base_f.write_bytes(b"ok-base")  # 写入内容。
    ckpt_f.write_bytes(b"ok-ckpt")  # 写入内容。
    from src.models.suite.common import sha256_file  # 复用正式 SHA-256 工具。

    proto = {  # 构造最小双轨协议。
        "baselines_slopes": str(base_f), "baselines_sha256": sha256_file(base_f),  # 基线锁。
        "models": [{"name": "refresh_h1__tcn", "track": "B_refreshed_h1", "kind": "neural", "checkpoint": str(ckpt_f), "checkpoint_sha256": sha256_file(ckpt_f), "scales": str(npz_path), "scales_sha256": sha256_file(npz_path)}],  # 轨道 B 锁。
    }  # 完成协议。
    _verify_frozen_protocol(proto)  # 完好文件应校验通过。
    ckpt_f.write_bytes(b"tampered")  # 篡改轨道 B 权重一字节。
    with pytest.raises(ValueError):  # 必须立刻拦截篡改。
        _verify_frozen_protocol(proto)  # 触发校验失败异常。


def test_exp1_polish_coverage_and_auto_ensemble_registration(tmp_path: Path) -> None:  # 核对全架构 union16、四主力 5M、三架构多种子消融与零开销自动集成。
    """验证正式 3 种子规格闭环覆盖以及 _register_exp1_ensembles 仅对完整多种子组生成等权集成。"""
    hp = {"neural_best_lr": {"linear": 1e-3, "shallow_mlp": 1e-3, "res_mlp": 1e-3, "tcn16": 1e-3, "tcn32": 1e-3, "gru48": 1e-3}}  # 最小超参字典。
    seeds = (202601, 202602, 202603)  # 正式三随机种子。
    main_specs, ctrl_5m, abl = _build_exp1_specs(tmp_path, hp, seeds)  # 构造全部规格。
    union_archs = {s.arch for s in main_specs if s.feature_set == "union16"}  # 统计覆盖 union16 的架构。
    assert union_archs == {"linear", "shallow_mlp", "res_mlp", "tcn16", "tcn32", "gru48"}  # 六大架构全闭环。
    assert {s.arch for s in ctrl_5m} == {"tcn16", "tcn32", "res_mlp", "gru48"} and len(ctrl_5m) == 12  # 四主力 5M × 3 种子。
    assert {s.arch for s in abl} == {"tcn16", "tcn32", "res_mlp"} and len(abl) == 36  # 三架构 × 4 消融组 × 3 种子。

    dummy = PredictorSpec(predict_fn=lambda x, m: np.zeros(len(m), dtype=np.float64))  # 占位预测器。
    specs = {  # 构造两个完整 3 种子组、一个缺种子组与一个无后缀基线。
        "base__rev_3m": dummy,  # 基线不参与集成。
        "tcn32__union16__s202601": dummy, "tcn32__union16__s202602": dummy, "tcn32__union16__s202603": dummy,  # 完整神经组。
        "lgbm__union16__s202601": dummy, "lgbm__union16__s202602": dummy, "lgbm__union16__s202603": dummy,  # 完整树组。
        "gru48__raw6__s202601": dummy, "gru48__raw6__s202602": dummy,  # 缺失第 3 种子。
    }  # 完成测试字典。
    ens = _register_exp1_ensembles(specs, seeds)  # 注册自动集成。
    assert set(ens) == {"tcn32__union16__ens", "lgbm__union16__ens"}  # 仅完整组生成集成。
    assert specs["tcn32__union16__ens"].ensemble_members == ("tcn32__union16__s202601", "tcn32__union16__s202602", "tcn32__union16__s202603")  # 成员有序齐全。
    assert _register_exp1_ensembles({"tcn16__raw6__s202601": dummy}, (202601,)) == []  # 单种子冒烟不生成集成。


def test_sealed_protocol_dual_track_ensemble_registration() -> None:  # 核对封存协议双轨多种子自动集成及因果切点模式严格继承。
    """轨道 A 集成保持 online_ts_warmup_days=0，轨道 B 集成严格继承 online_ts_warmup_days=5 并与轨道 A 对偶命名匹配。"""
    dummy = PredictorSpec(predict_fn=lambda x, m: np.zeros(len(m), dtype=np.float64))  # 占位预测器。
    proto_models = [  # 模拟双轨冻结协议条目。
        {"name": "full__tcn32__union16__s202601", "track": "A_frozen_2025", "kind": "neural", "ts_cutoff_mode": "prior_h1"},  # 轨道 A 神经 1。
        {"name": "full__tcn32__union16__s202602", "track": "A_frozen_2025", "kind": "neural", "ts_cutoff_mode": "prior_h1"},  # 轨道 A 神经 2。
        {"name": "refresh_h1__tcn32__union16__s202601", "track": "B_refreshed_h1", "kind": "neural", "ts_cutoff_mode": "online_causal", "online_ts_warmup_days": 5},  # 轨道 B 神经 1。
        {"name": "refresh_h1__tcn32__union16__s202602", "track": "B_refreshed_h1", "kind": "neural", "ts_cutoff_mode": "online_causal", "online_ts_warmup_days": 5},  # 轨道 B 神经 2。
        {"name": "exp1__lgbm_union16__s202601", "track": "A_frozen_2025", "kind": "lgbm", "ts_cutoff_mode": "prior_h1"},  # 轨道 A 树 1。
        {"name": "exp1__lgbm_union16__s202602", "track": "A_frozen_2025", "kind": "lgbm", "ts_cutoff_mode": "prior_h1"},  # 轨道 A 树 2。
        {"name": "refresh_h1__lgbm_union16__s202601", "track": "B_refreshed_h1", "kind": "lgbm", "ts_cutoff_mode": "online_causal", "online_ts_warmup_days": 5},  # 轨道 B 树 1。
        {"name": "refresh_h1__lgbm_union16__s202602", "track": "B_refreshed_h1", "kind": "lgbm", "ts_cutoff_mode": "online_causal", "online_ts_warmup_days": 5},  # 轨道 B 树 2。
        {"name": "legacy_single_no_seed", "track": "A_frozen_2025", "kind": "neural", "ts_cutoff_mode": "prior_h1"},  # 无种子后缀旧条目。
    ]  # 完成协议模拟。
    specs = {e["name"]: dummy for e in proto_models}  # 注册成员。
    created = _register_protocol_ensembles(specs, proto_models)  # 执行协议集成注册。
    by_name = {g["name"]: g for g in created}  # 按集成名索引。
    assert set(by_name) == {"full__tcn32__union16__ens", "refresh_h1__tcn32__union16__ens", "exp1__lgbm_union16__ens", "refresh_h1__lgbm_union16__ens"}  # 精确产出四组双轨集成。
    assert specs["full__tcn32__union16__ens"].online_ts_warmup_days == 0  # 轨道 A 用 H1 先验切点。
    assert specs["refresh_h1__tcn32__union16__ens"].online_ts_warmup_days == 5  # 轨道 B 神经严格继承在线切点。
    assert specs["refresh_h1__lgbm_union16__ens"].online_ts_warmup_days == 5  # 轨道 B 树严格继承在线切点。
    assert "refresh_h1__tcn32__union16__ens".replace("refresh_h1__", "full__") in by_name  # 双轨神经集成对偶对齐。
    assert "refresh_h1__lgbm_union16__ens".replace("refresh_h1__lgbm_", "exp1__lgbm_") in by_name  # 双轨树集成对偶对齐。
