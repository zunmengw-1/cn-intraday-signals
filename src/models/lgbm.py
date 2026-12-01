"""封装 LightGBM 表格特征展平、分时 Huber 训练、滞后增益分析与校验和落盘。

输入为已完成分时分位置标准化的 float32 [B, C, 30] 特征与北京时间预测分钟，
与四类神经网络共享完全一致的信息集、delta=1 分时 Huber 目标及物理收益反归一化。
"""

from __future__ import annotations  # 允许类注解引用当前模块内的数据类。

import gc  # 构造直方图数据集后主动释放原始浮点矩阵以控制内存峰值。
import json  # 读写模型元数据与文件 SHA-256 校验摘要。
from dataclasses import asdict, dataclass  # 封装训练超参数配置与可序列化模型对象。
from hashlib import file_digest  # 流式计算模型文本和标准化表的校验摘要。
from pathlib import Path  # 管理模型目录及内部产物路径。

import lightgbm as lgb  # 使用正式安装的 LightGBM 梯度提升决策树引擎。
import numpy as np  # 执行行主序展平、分时反归一化与增益聚合。

from src.features.derived import (  # 复用特征集类型、通道名与标准化表序列化。
    FeatureSetName,  # 标识该树模型绑定的特征集口径。
    StandardizationTables,  # 与树模型配套持久化冻结输入标准化表。
    feature_channel_names,  # 构造带显式滞后编号的表格列名。
)  # 完成衍生特征接口导入。
from src.features.samples import (  # 复用窗口长度与确定性时钟特征。
    WINDOW,  # 固定三十根历史分钟窗口长度。
    time_features,  # 构造末根两维日内时段特征。
)  # 完成样本基础接口导入。
from src.models.tcn import (  # 统一记录一分钟目标口径元数据。
    TARGET_METADATA_KEYS,  # 核对重载模型目标期限一致。
    target_metadata,  # 取得规范的一分钟收益率元数据。
)  # 完成目标元数据工具导入。

_MINUTES_PER_DAY = 24 * 60  # 分钟尺度表长度。


def tabular_feature_names(channel_names: tuple[str, ...]) -> list[str]:  # 生成带显式滞后位置的列名列表。
    """按行主序排列 [channel_c_lag29 .. channel_c_lag0]，末尾追加两列预测时刻时钟。"""
    names = [f"{channel}_lag{WINDOW - 1 - pos}" for channel in channel_names for pos in range(WINDOW)]  # 显式标注滞后步长。
    names.extend(("is_afternoon", "session_progress"))  # 追加预测分钟的两维确定性时钟。
    return names  # 返回长度 30C + 2 的列名列表。


def tabularize_windows(x_std: np.ndarray, minutes: np.ndarray) -> np.ndarray:  # 将标准化三维窗口展平为 LightGBM 表格。
    """x_std 为 float32 [B, C, 30]，minutes 为 [B] 北京时间预测分钟，返回 float32 [B, 30C + 2]。"""
    arr = np.asarray(x_std, dtype=np.float32)  # 统一单精度连续内存视图。
    mins = np.asarray(minutes, dtype=np.int64)  # 转为整型分钟索引。
    if arr.ndim != 3 or arr.shape[2] != WINDOW:  # 核对三维卷积布局与时间轴长度。
        raise ValueError(f"预期标准化特征形状 [B, C, {WINDOW}]，实际为 {arr.shape}")  # 报告非法输入布局。
    if mins.shape != (len(arr),):  # 核对分钟向量与样本数一致。
        raise ValueError("minutes 须与特征批次样本数一致")  # 拒绝错位样本。
    cols = arr.shape[1] * WINDOW  # 计算量价展平列数 30C。
    out = np.empty((len(arr), cols + 2), dtype=np.float32)  # 预分配输出矩阵避免多次拼接拷贝。
    if len(arr):  # 非空批次才执行填充与时钟查询。
        out[:, :cols] = np.ascontiguousarray(arr).reshape(len(arr), cols)  # 行主序展平量价通道。
        out[:, cols:] = time_features(mins)[:, :, -1]  # 写入末根两维日内时段特征。
    return out  # 返回可直接送入 LightGBM 的单精度表格。


@dataclass(frozen=True)  # 封装单次 LightGBM 训练的全部可复现超参数。
class LGBMTrainConfig:  # 集中管理树结构、正则化、并行线程与早停设置。
    """默认严格对齐实验设计第 2.5 节：delta=1 Huber、max_bin=255、col_wise 确定性训练。"""

    feature_set: FeatureSetName  # 训练使用的原生特征集名称。
    learning_rate: float = 0.03  # 梯度提升步长（由 Stage 0 校准覆盖）。
    num_leaves: int = 63  # 单棵树最大叶子数。
    min_child_samples: int = 500  # 叶子最小样本数防止高频噪声过拟合。
    max_bin: int = 255  # 直方图分箱上限。
    feature_fraction: float = 0.5  # 每棵树随机列采样比例。
    bagging_fraction: float = 0.8  # 每轮行采样比例。
    bagging_freq: int = 1  # 每轮执行行采样。
    lambda_l1: float = 0.0  # L1 正则系数。
    lambda_l2: float = 10.0  # L2 叶子权重正则系数。
    num_boost_round: int = 1_200  # 最大迭代树数上限。
    early_stopping_rounds: int = 50  # 验证集无改善时提前停止轮数。
    num_threads: int = 8  # CPU OpenMP 并行线程数。
    seed: int = 202601  # 控制行列采样与直方图切分的随机种子。

    def to_lgb_params(self) -> dict:  # 转换为 LightGBM 原生参数字典。
        """返回带确定性多线程开关的原生 Huber 回归参数。"""
        return {  # 逐项映射到 LightGBM 核心参数名。
            "boosting_type": "gbdt",  # 标准梯度提升树。
            "objective": "huber",  # 与神经网络统一的 Huber 回归目标。
            "alpha": 1.0,  # 归一化空间下阈值固定为 1.0。
            "metric": "huber",  # 验证早停与训练监控统一用 Huber。
            "learning_rate": float(self.learning_rate),  # 步长。
            "num_leaves": int(self.num_leaves),  # 叶子数上限。
            "max_depth": -1,  # 不额外截断树深，由叶子数和最小样本数约束。
            "max_bin": int(self.max_bin),  # 分箱数。
            "min_child_samples": int(self.min_child_samples),  # 最小叶样本数。
            "feature_fraction": float(self.feature_fraction),  # 列采样比例。
            "bagging_fraction": float(self.bagging_fraction),  # 行采样比例。
            "bagging_freq": int(self.bagging_freq),  # 行采样频率。
            "lambda_l1": float(self.lambda_l1),  # L1 正则。
            "lambda_l2": float(self.lambda_l2),  # L2 正则。
            "num_threads": int(self.num_threads),  # 线程数。
            "seed": int(self.seed),  # 主随机种子。
            "feature_fraction_seed": int(self.seed) + 1,  # 独立列采样种子。
            "bagging_seed": int(self.seed) + 2,  # 独立行采样种子。
            "deterministic": True,  # 强制多线程下严格可复现。
            "force_col_wise": True,  # 列并行建直方图避免多线程非确定性。
            "verbose": -1,  # 关闭刷屏日志，由调用方统一记录指标。
        }  # 完成参数转换。


@dataclass  # 封装训练完毕的 LightGBM 收益预测器及其反归一化尺度。
class LGBMReturnModel:  # 提供与神经网络对齐的物理收益率预测和特征重要性剖析。
    """接收标准化三维窗口或已展平表格，还原为物理对数收益率预测。"""

    booster: lgb.Booster  # 底层训练好的 LightGBM 提升树模型。
    feature_set: FeatureSetName  # 绑定的原生特征集名称。
    channel_names: tuple[str, ...]  # 有序量价或衍生通道名。
    return_scale: float  # 统一评估标尺（全局标签标准差）。
    minute_return_scales: np.ndarray  # 形状 [1440] 的 float32 分时反归一化标准差表。
    best_iteration: int  # 推理使用的最优树棵数。

    def predict_from_standardized(self, x_std: np.ndarray, minutes: np.ndarray, *, num_threads: int = 8) -> np.ndarray:  # 预测物理对数收益率。
        """x_std 为 float32 [B, C, 30]，minutes 为 [B] 分钟索引，返回 float64 [B] 物理预测。"""
        mins = np.asarray(minutes, dtype=np.intp)  # 转为整型分钟索引。
        if len(mins) == 0:  # 空批次直接返回空浮点向量。
            return np.empty(0, dtype=np.float64)  # 避免空矩阵调用预测接口。
        table = tabularize_windows(x_std, mins)  # 按统一规则展平并追加时钟列。
        scores = self.booster.predict(table, num_iteration=self.best_iteration, num_threads=num_threads)  # 预测无量纲分数。
        return np.asarray(scores, dtype=np.float64) * self.minute_return_scales[mins].astype(np.float64)  # 乘分时尺度还原物理收益。

    def gain_importance_summary(self) -> dict[str, dict[str, float]]:  # 按通道与按 30 分钟滞后步长汇总分裂增益占比。
        """返回 by_channel（含 clock）与 by_lag（lag0..lag29）两张总增益与占比表。"""
        gains = np.asarray(self.booster.feature_importance(importance_type="gain", iteration=self.best_iteration), dtype=np.float64)  # 取出每列总分裂增益。
        total = float(gains.sum()) or 1.0  # 防止零树模型除零。
        n_ch = len(self.channel_names)  # 取得量价通道数。
        mat = gains[: n_ch * WINDOW].reshape(n_ch, WINDOW)  # 还原为 [C, 30] 增益矩阵。
        by_channel = {ch: float(mat[idx].sum() / total) for idx, ch in enumerate(self.channel_names)}  # 汇总各通道相对增益占比。
        by_channel["is_afternoon"] = float(gains[n_ch * WINDOW] / total)  # 记录下午标记增益占比。
        by_channel["session_progress"] = float(gains[n_ch * WINDOW + 1] / total)  # 记录时段进度增益占比。
        by_lag = {f"lag{WINDOW - 1 - pos}": float(mat[:, pos].sum() / total) for pos in range(WINDOW)}  # 汇总各滞后分钟增益占比。
        return {"by_channel": by_channel, "by_lag": by_lag, "total_gain": float(gains.sum())}  # 返回结构化剖析字典。


def fit_lgbm_model(  # 训练分时归一化 Huber LightGBM 模型并自动管理原始矩阵内存释放。
    x_train: np.ndarray,  # 形状 [N_tr, 30C+2] 的 float32 训练表格。
    y_norm_train: np.ndarray,  # 形状 [N_tr] 的分时归一化标签 y / sigma_y(t)。
    *,  # 配置与尺度参数使用关键字传入。
    config: LGBMTrainConfig,  # 完整树超参数配置。
    return_scale: float,  # 全局评估标尺。
    minute_return_scales: np.ndarray,  # 形状 [1440] 的训练分时尺度表。
    val_data: tuple[np.ndarray, np.ndarray] | None = None,  # 可选早停验证集 (X_val, y_norm_val)。
    init_model: Path | None = None,  # 可选预训练树路径（用于 Exp 2 Arm 4 个股继续提升）。
) -> LGBMReturnModel:  # 返回封装好的 LGBMReturnModel。
    """构造直方图数据集（free_raw_data=True）后训练模型，尺度或样本非法时抛出 ValueError。"""
    scales = np.asarray(minute_return_scales, dtype=np.float32)  # 校验并固定单精度分钟尺度表。
    if scales.shape != (_MINUTES_PER_DAY,) or not (np.isfinite(scales) & (scales > 0)).all():  # 核对尺度表有效。
        raise ValueError("minute_return_scales 须为形状 [1440] 的正有限数组")  # 阻断无效反归一化表。
    channels = feature_channel_names(config.feature_set)  # 取得特征集有序通道名。
    feat_names = tabular_feature_names(channels)  # 构造对应 30C+2 个显式列名。
    if x_train.ndim != 2 or x_train.shape[1] != len(feat_names) or len(x_train) != len(y_norm_train):  # 核对训练表形状。
        raise ValueError(f"LightGBM 训练矩阵预期 {len(feat_names)} 列且与标签等长")  # 明确指出列数错配。

    params = config.to_lgb_params()  # 生成原生参数字典。
    free_raw = init_model is None  # 传入 init_model 继续提升时 LightGBM 须保留原始数据计算初始残差；从零训大表时立刻释放原始矩阵。
    dtrain = lgb.Dataset(  # 构建直方图训练集。
        x_train, label=y_norm_train.astype(np.float32, copy=False),  # 传入特征与单精度标签。
        feature_name=feat_names, params={"max_bin": config.max_bin}, free_raw_data=free_raw,  # 按模式控制原始内存释放。
    )  # 完成训练集封装。
    if free_raw:  # 仅从零大表模式立即建箱并释放原始数组控制峰值内存。
        dtrain.construct()  # 立即完成分箱并释放内部原始引用。
        gc.collect()  # 提醒回收临时数组控制峰值内存。

    valid_sets: list[lgb.Dataset] = []  # 仅在提供早停集时添加验证句柄。
    callbacks: list = [lgb.log_evaluation(0)]  # 静默训练避免终端刷屏。
    if val_data is not None:  # 配置了外部早停集（例如 val_tune 或本股末尾 10%）。
        xv, yv = val_data  # 解包验证特征与归一化标签。
        dval = lgb.Dataset(xv, label=yv.astype(np.float32, copy=False), reference=dtrain, feature_name=feat_names, free_raw_data=free_raw)  # 共享训练集分箱边界。
        valid_sets.append(dval)  # 注册验证集。
        if config.early_stopping_rounds > 0:  # 启用耐心早停选择最优迭代轮次。
            callbacks.append(lgb.early_stopping(config.early_stopping_rounds, verbose=False))  # 监控验证 Huber 早停。

    booster = lgb.train(  # 执行梯度提升树拟合。
        params, dtrain, num_boost_round=config.num_boost_round,  # 传入参数、数据与最大树数。
        valid_sets=valid_sets or None, callbacks=callbacks,  # 传入早停回调。
        init_model=str(init_model) if init_model is not None else None,  # 支持从预训练树继续提升。
    )  # 完成训练。
    best_iter = int(booster.best_iteration) if booster.best_iteration and booster.best_iteration > 0 else int(booster.current_iteration())  # 确定最优推理树棵数。
    return LGBMReturnModel(  # 返回可直接用于统一流式评估的模型对象。
        booster=booster, feature_set=config.feature_set, channel_names=channels,  # 保存树和特征元数据。
        return_scale=float(return_scale), minute_return_scales=scales.copy(), best_iteration=best_iter,  # 保存尺度与树数。
    )  # 完成结果交付。


def _sha256(path: Path) -> str:  # 流式计算磁盘文件 SHA-256 十六进制摘要。
    """path 为已存在文件路径，返回 64 位小写十六进制校验和。"""
    with path.open("rb") as stream:  # 以二进制只读方式流式读取。
        return file_digest(stream, "sha256").hexdigest()  # 计算校验和。


def save_lgbm_bundle(  # 将 LightGBM 模型、标准化表与校验和元数据原子写入目录。
    model: LGBMReturnModel,  # 已训练好的 LightGBM 模型对象。
    directory: Path,  # 目标模型目录（自动创建）。
    *,  # 标准化表和扩展元数据通过关键字传入。
    tables: StandardizationTables,  # 配套冻结的输入标准化表。
    config: LGBMTrainConfig,  # 训练超参数配置。
    extra_meta: dict | None = None,  # 可选来源签名与实验标签。
) -> None:  # 写出 booster.txt、tables.npz、scales.npy 与 meta.json。
    """保存完整可复现产物并记录核心文件 SHA-256，供后续严格重载核验。"""
    directory.mkdir(parents=True, exist_ok=True)  # 自动创建输出目录。
    booster_path = directory / "booster.txt"  # 提升树文本模型路径。
    tables_path = directory / "tables.npz"  # 标准化表归档路径。
    scales_path = directory / "minute_return_scales.npy"  # 分时标签尺度表路径。
    model.booster.save_model(str(booster_path), num_iteration=model.best_iteration)  # 仅落盘至最优树数。
    tables.save_npz(tables_path)  # 写出输入标准化表。
    np.save(scales_path, model.minute_return_scales.astype(np.float32))  # 写出分时反归一化表。
    meta = {  # 组装含目标口径与校验和的元信息文件。
        "feature_set": model.feature_set,  # 记录原生特征集名称。
        "channel_names": list(model.channel_names),  # 记录有序通道名。
        "return_scale": model.return_scale,  # 记录全局评估尺度。
        "best_iteration": model.best_iteration,  # 记录最优树棵数。
        "train_config": asdict(config),  # 记录完整训练超参数。
        "gain_importance": model.gain_importance_summary(),  # 记录滞后与通道重要性剖析。
        **target_metadata(type("TargetProxy", (), {})),  # 写入规范一分钟目标元数据。
        "files_sha256": {  # 记录三个核心二进制/文本文件的 SHA-256。
            "booster.txt": _sha256(booster_path),  # 树模型文件校验和。
            "tables.npz": _sha256(tables_path),  # 标准化表校验和。
            "minute_return_scales.npy": _sha256(scales_path),  # 收益尺度表校验和。
        },  # 完成校验和记录。
        **(extra_meta or {}),  # 附加调用方记录的数据来源签名。
    }  # 完成元信息字典。
    (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")  # 写出可读 JSON。


def load_lgbm_bundle(directory: Path) -> tuple[LGBMReturnModel, StandardizationTables, dict]:  # 校验 SHA-256 并重载完整 LightGBM 模型包。
    """校验三个核心文件摘要与目标元数据，发现篡改或口径不符时抛出 ValueError。"""
    meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))  # 读取模型包元信息。
    expected_target = target_metadata(type("TargetProxy", (), {}))  # 取得当前一分钟研究口径。
    for key in TARGET_METADATA_KEYS:  # 逐项核对收益期限口径。
        if meta.get(key) != expected_target[key]:  # 拒绝跨期限模型混用。
            raise ValueError(f"LightGBM 模型包目标字段 {key} 不匹配")  # 报出不匹配字段。
    for filename, want_sha in meta["files_sha256"].items():  # 核对每个核心文件校验和。
        if _sha256(directory / filename) != want_sha:  # 检测磁盘损坏或文件替换。
            raise ValueError(f"LightGBM 模型包文件 {filename} SHA-256 校验失败")  # 阻断损坏产物加载。
    booster = lgb.Booster(model_file=str(directory / "booster.txt"))  # 重载树模型。
    tables = StandardizationTables.load_npz(directory / "tables.npz")  # 重载输入标准化表。
    scales = np.load(directory / "minute_return_scales.npy", allow_pickle=False).astype(np.float32)  # 重载分时尺度表。
    model = LGBMReturnModel(  # 重建可推理模型包装对象。
        booster=booster, feature_set=meta["feature_set"], channel_names=tuple(meta["channel_names"]),  # 恢复特征定义。
        return_scale=float(meta["return_scale"]), minute_return_scales=scales, best_iteration=int(meta["best_iteration"]),  # 恢复尺度与树数。
    )  # 完成重建。
    return model, tables, meta  # 交付完整模型、标准化表与元数据。
