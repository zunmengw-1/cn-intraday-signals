"""流式逐日全维评价引擎：覆盖点误差、横截面与同股时序 IC/ICIR、分位收益、换手、股价分层、交易摩擦与统计检验。

严格对齐实验设计规范第 4 节，提供单次扫描多模型批量推理接口 evaluate_models_single_pass，
同一验证日仅抽取一次窗口即可并行评测数十个模型，兼顾速度与逐位精确性。
"""

from __future__ import annotations  # 允许前向引用当前模块定义的数据类。

import multiprocessing as mp  # 使用独立 spawn 进程池绕过 CPython GIL 并发计算多模型单日指标。
import sys  # 在多日长评测过程中向标准错误实时输出进度。
from collections import defaultdict  # 按股票收集因果时序切点历史预测。
from collections.abc import Callable, Iterable  # 声明模型预测回调与日期迭代接口。
from concurrent.futures import (
    ProcessPoolExecutor,  # 跨多核真并行汇总单日全维指标且绝不触碰 CUDA。
)
from dataclasses import dataclass  # 封装当日矩阵面板、因果切点与批量模型规格。
from math import (  # 计算 Top-1% 数量、双侧正态 p 值与年化因子。
    ceil,
    erfc,
    isfinite,
    sqrt,
)

import numpy as np  # 执行向量化排序、分位统计、自助法与 Newey-West 核计算。
from scipy.stats import (  # 复用平均并列秩排序与 Wasserstein-1 距离。
    rankdata,
    wasserstein_distance,
)

from src.data.metadata import Metadata  # 读取股票日元数据。
from src.data.minutes import (  # 复用原始七列行情索引与行情库接口。
    CLOSE,  # 收盘价列索引。
    FACTOR,  # Qlib 缩放因子列索引。
    OPEN,  # 开盘价列索引。
    MinuteLibrary,  # 声明行情库读取接口。
)  # 完成行情列索引与接口导入。
from src.features.samples import (  # 复用正式交易时段、采样规则与标签有效边界。
    SESSIONS,  # 区分上午与下午连续竞价边界以跳过午休换手。
    TRADING_MINUTES,  # 每日全部 237 根连续竞价分钟网格。
    WINDOW,  # 固定三十根历史窗口长度。
    _window_labels,  # 复用正式停牌与端点检查以计算 t+2 延迟收益。
    sample_session,  # 复用正式采样与逐窗归一化。
    stock_day_sessions,  # 按时段切分股票日行情并应用异常时段排除。
)  # 完成样本接口导入。
from src.models.evaluation import (  # 复用稳定的按代码升序合格股票日枚举。
    _eligible_stock_days,  # 生成当日通过资格筛选的规范代码与采样条件。
)  # 完成评价基础接口导入。

_MIN_PAIRS = 20  # 规范规定的单组有效样本对最低门槛。
_ANNUAL_DAYS = 242.0  # A 股年化交易日数基准。
_MINUTES_ALL = np.asarray(TRADING_MINUTES, dtype=np.int64)  # 全天 237 分钟网格。
_PRED_MINUTES = np.asarray(  # 每日固定 177 个合法预测分钟（上午 90 + 下午 87）。
    [m for s in SESSIONS.values() for m in s[WINDOW - 1 : -1]], dtype=np.int64,  # 每段留出最后 1 分钟作目标。
)  # 完成 177 列预测分钟数组构造。
_AFTERNOON_START_COL = len(SESSIONS["morning"]) - WINDOW  # 下午首列索引（90），用于跳过跨午休相邻对。
_PRICE_TIERS: tuple[tuple[str, float, float], ...] = (  # 第 4.6 节规定的四档未复权股价分层。
    ("lt5", 0.0, 5.0),  # 低价股（< 5 元）。
    ("5_15", 5.0, 15.0),  # 中低价股（5–15 元）。
    ("15_50", 15.0, 50.0),  # 中高价股（15–50 元）。
    ("ge50", 50.0, float("inf")),  # 高价股（>= 50 元）。
)  # 完成股价分层定义。


def rank_ic_1d(a: np.ndarray, b: np.ndarray, *, min_pairs: int = _MIN_PAIRS) -> float | None:  # 单组 Spearman 秩相关。
    """共同有限样本少于 min_pairs 或任一列秩恒定时返回 None，与规范第 4.3 节逐位一致。"""
    usable = np.isfinite(a) & np.isfinite(b)  # 仅保留两列均有限的配对位置。
    n = int(np.count_nonzero(usable))  # 统计有效配对数。
    if n < min_pairs:  # 样本数不足门槛时跳过该组。
        return None  # 返回缺失标记。
    ra = rankdata(a[usable], method="average") - (n + 1.0) / 2.0  # 并列取平均秩并平移至零均值。
    rb = rankdata(b[usable], method="average") - (n + 1.0) / 2.0  # 对目标列做相同秩变换。
    denom = sqrt(float(np.dot(ra, ra) * np.dot(rb, rb)))  # 计算两列去中心秩向量范数之积。
    if denom == 0.0:  # 任一列全为常数时相关无定义。
        return None  # 排除常量组。
    return float(np.clip(np.dot(ra, rb) / denom, -1.0, 1.0))  # 消除浮点越界后返回。


def pearson_ic_1d(a: np.ndarray, b: np.ndarray, *, min_pairs: int = _MIN_PAIRS) -> float | None:  # 单组 Pearson 线性相关。
    """共同有限样本少于 min_pairs 或任一列方差为零时返回 None。"""
    usable = np.isfinite(a) & np.isfinite(b)  # 筛选共同有限配对。
    n = int(np.count_nonzero(usable))  # 统计有效对数。
    if n < min_pairs:  # 样本不足跳过。
        return None  # 返回缺失。
    ua = a[usable] - float(np.mean(a[usable]))  # 对预测列去均值。
    ub = b[usable] - float(np.mean(b[usable]))  # 对标签列去均值。
    denom = sqrt(float(np.dot(ua, ua) * np.dot(ub, ub)))  # 计算分母范数积。
    if denom == 0.0:  # 常数列无定义。
        return None  # 排除常量组。
    return float(np.clip(np.dot(ua, ub) / denom, -1.0, 1.0))  # 返回受限相关系数。


def slice_ics(  # 向量化批量计算二维矩阵沿指定轴（0=横截面，1=同股时序）的全部有效组 IC。
    p_mat: np.ndarray,  # 形状 [S, T] 的预测或排序矩阵（非候选为 NaN）。
    y_mat: np.ndarray,  # 形状 [S, T] 的标签矩阵（缺失标签为 NaN）。
    axis: int,  # 0 表示沿股票轴算每分钟横截面 IC，1 表示沿分钟轴算每股日内时序 IC。
    *,  # 相关性类型与门槛通过关键字传入。
    method: str = "spearman",  # spearman 或 pearson。
    min_pairs: int = _MIN_PAIRS,  # 单组最低有效配对数。
) -> np.ndarray:  # 返回一维浮点数组，仅含全部有效组的相关值。
    """与逐组调用 rank_ic_1d / pearson_ic_1d 数值严格一致，速度提升约五十倍。"""
    usable = np.isfinite(p_mat) & np.isfinite(y_mat)  # 统一共同有限掩码，保证两列完全对齐。
    p_clean = np.where(usable, p_mat, np.nan)  # 非共同有效位置统一置 NaN。
    y_clean = np.where(usable, y_mat, np.nan)  # 标签矩阵同步置 NaN。
    counts = np.sum(usable, axis=axis, keepdims=True)  # 统计每切片有效样本数。
    if method == "spearman":  # Spearman 秩相关路径。
        rp = rankdata(p_clean, method="average", axis=axis, nan_policy="omit") - (counts + 1.0) / 2.0  # 向量化秩去中心。
        ry = rankdata(y_clean, method="average", axis=axis, nan_policy="omit") - (counts + 1.0) / 2.0  # 标签向量化秩去中心。
        u = np.where(usable, rp, 0.0)  # 掩码外置零便于直接求内积。
        v = np.where(usable, ry, 0.0)  # 标签掩码外置零。
    elif method == "pearson":  # Pearson 线性相关路径。
        safe_n = np.maximum(counts, 1)  # 避免全空切片除零警告。
        mp = np.sum(np.where(usable, p_clean, 0.0), axis=axis, keepdims=True) / safe_n  # 计算各切片预测均值。
        my = np.sum(np.where(usable, y_clean, 0.0), axis=axis, keepdims=True) / safe_n  # 计算各切片标签均值。
        u = np.where(usable, p_clean - mp, 0.0)  # 预测去均值。
        v = np.where(usable, y_clean - my, 0.0)  # 标签去均值。
    else:  # 拒绝未知相关系数算法。
        raise ValueError(f"不支持的相关系数方法：{method!r}")  # 报出无效方法名。
    denom = np.sqrt(np.sum(u * u, axis=axis) * np.sum(v * v, axis=axis))  # 批量计算分母范数积。
    valid = (counts.squeeze(axis) >= min_pairs) & (denom > 0.0)  # 过滤样本不足或常量切片。
    if not np.any(valid):  # 当日无任何有效分组时返回空数组。
        return np.empty(0, dtype=np.float64)  # 交由调用方跳过该日均值。
    dots = np.sum(u * v, axis=axis)  # 批量计算分子内积。
    return np.clip(dots[valid] / denom[valid], -1.0, 1.0)  # 返回全部有效组相关系数。


@dataclass(frozen=True)  # 封装单日完整预测与行情评估面板。
class DayPanel:  # 所有矩阵均按 [股票行 S, 177 预测分钟列] 逐元对齐。
    """rank_pred 为空时直接复用 pred 排序；基线模型可传入原始有符号信号避免零斜率退化。"""

    day: str  # 北京时间 ISO 交易日。
    codes: np.ndarray  # 形状 [S] 的规范证券代码升序数组。
    pred: np.ndarray  # 形状 [S, 177] 的物理对数收益率预测（用于 Huber/R²/MAE）。
    y_log: np.ndarray  # 形状 [S, 177] 的实际对数收益率（缺失处为 NaN）。
    cand_mask: np.ndarray  # 形状 [S, 177] 的预测资格布尔掩码。
    price_unadj: np.ndarray  # 形状 [S, 177] 的预测时刻未复权收盘价（元）。
    rank_pred: np.ndarray | None = None  # 可选形状 [S, 177] 的纯排序信号矩阵。
    y_delay2: np.ndarray | None = None  # 可选 t+2 延迟一分钟对数收益率矩阵。
    open_next_unadj: np.ndarray | None = None  # 可选 t+1 未复权开盘价（元，用于滑点测试）。
    close_next_unadj: np.ndarray | None = None  # 可选 t+1 未复权收盘价（元，用于滑点测试）。


@dataclass(frozen=True)  # 封装严格历史先验冻结的同股日内五分组切点。
class CausalTSCutoffs:  # 仅使用先验验证期预测拟合，杜绝日内未来信息泄露。
    """global_cutoffs 为 [4]（20/40/60/80%），stock_cutoffs 映射达标股票到其专属 [4] 切点。"""

    global_cutoffs: np.ndarray  # 全局回退四分位切点。
    stock_cutoffs: dict[str, np.ndarray]  # 达标个股（>=2日且>=200候选且严格递增）的专属切点。


def fit_causal_ts_cutoffs(panels: Iterable[DayPanel]) -> CausalTSCutoffs:  # 从先验验证日拟合严格因果时序五分组切点。
    """遍历先验日面板收集全部合格候选排序分数，返回冻结的 CausalTSCutoffs。"""
    all_scores: list[np.ndarray] = []  # 汇总全部候选预测供计算全局回退切点。
    stock_scores: dict[str, list[np.ndarray]] = defaultdict(list)  # 按股票收集历史预测分数。
    stock_days: dict[str, int] = defaultdict(int)  # 统计每只股票在切点期出现的交易日数。
    for panel in panels:  # 逐先验日累加候选分数（不看事后标签）。
        r_mat = panel.pred if panel.rank_pred is None else panel.rank_pred  # 取与排序口径一致的分数矩阵。
        for row, code in enumerate(panel.codes):  # 逐只股票提取当日合格候选分数。
            vals = r_mat[row, panel.cand_mask[row]]  # 仅读取通过预测资格的分钟。
            if len(vals):  # 当日至少有一条候选才计入。
                all_scores.append(vals)  # 加入全局池。
                stock_scores[str(code)].append(vals)  # 加入该股历史池。
                stock_days[str(code)] += 1  # 累计出现天数。
    if not all_scores:  # 先验池无任何候选时拒绝拟合。
        raise ValueError("先验切点池为空，无法拟合时序五分组阈值")  # 报出空输入。
    global_cut = np.quantile(np.concatenate(all_scores), [0.2, 0.4, 0.6, 0.8]).astype(np.float64)  # 计算全局四切点。
    per_stock: dict[str, np.ndarray] = {}  # 保存通过门槛的个股专属切点。
    for code, chunks in stock_scores.items():  # 逐股检查天数与候选数量门槛。
        if stock_days[code] < 2:  # 至少覆盖两个交易日。
            continue  # 否则回退全局切点。
        merged = np.concatenate(chunks)  # 合并该股历史候选预测。
        if len(merged) < 200:  # 至少累计两百条候选。
            continue  # 否则回退全局切点。
        cut = np.quantile(merged, [0.2, 0.4, 0.6, 0.8]).astype(np.float64)  # 估计四个分位阈值。
        if np.all(np.diff(cut) > 0.0):  # 四个切点必须严格递增以区分五档。
            per_stock[code] = cut  # 保存个股专属切点。
    return CausalTSCutoffs(global_cutoffs=global_cut, stock_cutoffs=per_stock)  # 返回不可变切点对象。


def _point_error_sums(pred: np.ndarray, y_log: np.ndarray, eval_scale: float) -> dict[str, float | int]:  # 累计当日样本加权点预测误差。
    """使用统一固定评估标尺 eval_scale 计算 Huber、恒零 Huber、平方误差与绝对误差和。"""
    usable = np.isfinite(pred) & np.isfinite(y_log)  # 只在有效配对上统计点误差。
    n = int(np.count_nonzero(usable))  # 当日有效标签数。
    if n == 0:  # 无有效标签时返回全零计数。
        return {"valid": 0, "huber_sum": 0.0, "zero_huber_sum": 0.0, "sse": 0.0, "y_sq_sum": 0.0, "mae_sum": 0.0, "zero_mae_sum": 0.0}  # 安全返回零统计。
    p = pred[usable]  # 提取有效物理预测。
    y = y_log[usable]  # 提取有效实际对数收益。
    u = np.abs(p - y) / eval_scale  # 归一化模型绝对残差。
    u0 = np.abs(y) / eval_scale  # 归一化恒零绝对残差。
    huber = np.where(u <= 1.0, 0.5 * u * u, u - 0.5)  # 阈值 delta=1 的 Huber 损失。
    zero_huber = np.where(u0 <= 1.0, 0.5 * u0 * u0, u0 - 0.5)  # 同标尺恒零 Huber。
    return {  # 返回可供跨日精确样本加权的原始累加和。
        "valid": n,  # 有效标签分母。
        "huber_sum": float(np.sum(huber)),  # 模型 Huber 总和。
        "zero_huber_sum": float(np.sum(zero_huber)),  # 恒零 Huber 总和。
        "sse": float(np.sum((p - y) ** 2)),  # 预测残差平方和。
        "y_sq_sum": float(np.sum(y * y)),  # 实际收益平方和（恒零基准分母）。
        "mae_sum": float(np.sum(np.abs(p - y))),  # 模型绝对误差总和。
        "zero_mae_sum": float(np.sum(np.abs(y))),  # 恒零绝对误差总和。
    }  # 完成点误差统计。


def _cross_section_deciles_day(  # 计算单日横截面十分组、Top-1%、换入率、相邻自相关与滑点收益。
    panel: DayPanel,  # 当日完整矩阵面板。
    r_bp: np.ndarray,  # 形状 [S, 177] 的简单毛收益率（bp）。
    mask_override: np.ndarray | None = None,  # 可选候选子掩码（用于股价分层内部计算）。
    *,  # 轻量模式开关通过关键字传入。
    lightweight: bool = False,  # 为 True 时仅算 D1、D10 与 Top-1%（供股价分层与延迟测试复用，跳过换手与自相关）。
) -> dict:  # 返回当日分钟等权的分位收益、换手与涨平跌计数。
    """严格先按 (rank_pred 升序, code 升序) 确定分组，再取有效标签求收益，零事后泄露。"""
    rank_mat = panel.pred if panel.rank_pred is None else panel.rank_pred  # 选用对应排序矩阵。
    cmask = panel.cand_mask if mask_override is None else (panel.cand_mask & mask_override)  # 组合候选掩码。
    dec_lists: list[list[float]] = [[] for _ in range(10)]  # 收集每分钟 D1–D10 均值（bp）。
    all_list: list[float] = []  # 收集每分钟全部有效候选均值。
    top1_list: list[float] = []  # 收集每分钟 Top-1% 均值。
    turn_list: list[float] = []  # 收集相邻分钟 D10 换入率。
    autocorr_list: list[float] = []  # 收集相邻分钟打分秩自相关。
    slip1_list: list[float] = []  # 可选单边 1 tick 滑点后 D10 收益。
    slip2_list: list[float] = []  # 可选双边 2 tick 滑点后 D10 收益。
    d10_counts = [0, 0, 0]  # 依次记录 D10 上涨、平盘、下跌有效标签数。
    d1_counts = [0, 0, 0]  # 依次记录 D1 上涨、平盘、下跌有效标签数。
    prev_d10: set[int] | None = None  # 上一相邻分钟 D10 行索引集合。
    prev_col = -2  # 上一次记录的分钟列索引，用于判断是否连续同段。

    for col in range(rank_mat.shape[1]):  # 逐个预测分钟处理横截面。
        rows = np.flatnonzero(cmask[:, col])  # 找出当前分钟通过预测资格的股票行。
        m = len(rows)  # 当前分钟候选总数。
        if m < _MIN_PAIRS:  # 候选不足二十只时跳过并断开相邻换手链。
            prev_d10 = None  # 中断换手追踪。
            continue  # 跳过该分钟。
        # lexsort 按最后一个键作主键：先按预测值升序，同分按升序行号（即代码字典序）确定性破平。
        order = rows[np.lexsort((rows, rank_mat[rows, col]))]  # 完成无泄露确定性排序。
        bins = (np.arange(m, dtype=np.int64) * 10) // m  # 等份划分 0..9 对应 D1..D10。
        col_r = r_bp[order, col]  # 按排序次序取出事后简单收益（bp）。
        valid_all = np.isfinite(col_r)  # 识别本分钟有有效标签的候选。
        if np.any(valid_all):  # 单次 C 级 bincount 汇总全部十组有效均值，消除十遍数组扫描。
            v_bins = bins[valid_all]  # 有效样本所在分位编号。
            v_r = col_r[valid_all]  # 有效样本收益率。
            if not lightweight:  # 完整模式记录整体均收益。
                all_list.append(float(np.mean(v_r)))  # 记入分钟等权整体收益。
            cnts = np.bincount(v_bins, minlength=10)  # 各分位有效条数。
            sums = np.bincount(v_bins, weights=v_r, minlength=10)  # 各分位收益总和。
            for q in (0, 9) if lightweight else range(10):  # 轻量模式只记 D1 与 D10。
                if cnts[q]:  # 组内存在有效标签才记入分钟均值。
                    dec_lists[q].append(float(sums[q] / cnts[q]))  # 组内等权。
        k_top = max(1, ceil(0.01 * m))  # 确定 Top-1% 股票数量。
        top_r = col_r[-k_top:]  # 取预测排名最高的 k_top 只候选。
        top_ok = top_r[np.isfinite(top_r)]  # 过滤缺失标签。
        if len(top_ok):  # 存在有效标签时记入 Top-1%。
            top1_list.append(float(np.mean(top_ok)))  # 记录本分钟 Top-1% 毛收益。
        if lightweight:  # 股价分层与延迟压力测试不需要换手、自相关、涨跌比与滑点。
            continue  # 直接进入下一分钟。
        d10_rows = order[bins == 9]  # 定位 D10 全部入选股票行。
        d1_rows = order[bins == 0]  # 定位 D1 全部入选股票行。
        for target_rows, acc in ((d10_rows, d10_counts), (d1_rows, d1_counts)):  # 统计两端涨平跌计数。
            yv = panel.y_log[target_rows, col]  # 取对应端标签。
            yv = yv[np.isfinite(yv)]  # 仅计入有效标签。
            acc[0] += int(np.count_nonzero(yv > 0.0))  # 累计上涨数。
            acc[1] += int(np.count_nonzero(yv == 0.0))  # 累计平盘数。
            acc[2] += int(np.count_nonzero(yv < 0.0))  # 累计下跌数。
        if panel.open_next_unadj is not None and panel.close_next_unadj is not None:  # 需要滑点压力测试时计算 D10 不利滑点收益。
            o_next = panel.open_next_unadj[d10_rows, col]  # D10 下一分钟未复权开盘价。
            c_next = panel.close_next_unadj[d10_rows, col]  # D10 下一分钟未复权收盘价。
            ok_px = np.isfinite(o_next) & np.isfinite(c_next) & (o_next > 0.0)  # 核对价格有效。
            if np.any(ok_px):  # 存在有效样本时计算单边与双边 1 分钱滑点收益（bp）。
                slip1_list.append(float(np.mean((c_next[ok_px] / (o_next[ok_px] + 0.01) - 1.0) * 1e4)))  # 入场加 1 分钱。
                slip2_list.append(float(np.mean(((c_next[ok_px] - 0.01) / (o_next[ok_px] + 0.01) - 1.0) * 1e4)))  # 进出各 1 分钱。

        cur_d10 = set(d10_rows.tolist())  # 转为集合用于计算换入率。
        same_session_adj = (col == prev_col + 1) and (col != _AFTERNOON_START_COL)  # 严格跳过上午首根与午休边界。
        if same_session_adj and prev_d10 is not None and len(cur_d10):  # 满足连续同段相邻条件。
            turn_list.append(len(cur_d10 - prev_d10) / len(cur_d10))  # 新进股票占本分钟 D10 比例。
            common = cmask[:, col - 1] & cmask[:, col]  # 找两分钟共同候选股票。
            if int(np.count_nonzero(common)) >= _MIN_PAIRS:  # 共同股票达标时算秩自相关。
                ac = rank_ic_1d(rank_mat[common, col - 1], rank_mat[common, col])  # 比较相邻两分钟分数排序。
                if ac is not None:  # 有效非退化相关才记入。
                    autocorr_list.append(ac)  # 记入当日相邻自相关列表。
        prev_d10, prev_col = cur_d10, col  # 推进相邻状态。

    dec_means = [float(np.mean(lst)) if lst else None for lst in dec_lists]  # 日内分钟等权得当日十组均值。
    d10_m, d1_m = dec_means[9], dec_means[0]  # 取出高低两组日均值。
    all_m = float(np.mean(all_list)) if all_list else None  # 取出整体候选日均值。
    return {  # 交付当日横截面分位与稳定性指标。
        "deciles_bp": dec_means,  # D1–D10 日均值（bp）。
        "all_bp": all_m,  # 全候选日均值（bp）。
        "d10_minus_d1_bp": None if (d10_m is None or d1_m is None) else d10_m - d1_m,  # 多空价差。
        "d10_excess_bp": None if (d10_m is None or all_m is None) else d10_m - all_m,  # 多头相对全市场超额。
        "top1_bp": float(np.mean(top1_list)) if top1_list else None,  # Top-1% 日均值。
        "d10_turnover": float(np.mean(turn_list)) if turn_list else None,  # D10 相邻分钟换入率。
        "score_autocorr": float(np.mean(autocorr_list)) if autocorr_list else None,  # 相邻分钟打分秩自相关。
        "d10_up_flat_down": d10_counts,  # D10 涨平跌计数。
        "d1_up_flat_down": d1_counts,  # D1 涨平跌计数。
        "d10_slip1_bp": float(np.mean(slip1_list)) if slip1_list else None,  # 单边 1 tick 滑点收益。
        "d10_slip2_bp": float(np.mean(slip2_list)) if slip2_list else None,  # 双边 2 tick 滑点收益。
    }  # 完成当日分位统计。


def _ts_quintile_day(panel: DayPanel, r_bp: np.ndarray, cutoffs: CausalTSCutoffs) -> dict[str, float | int | None]:  # 计算当日因果时序五分组与配对 P5-P1。
    """仅使用冻结切点实时分档，在同时存在有效 P1 与 P5 的股票日上计算配对差 P5 - P1（bp）。"""
    rank_mat = panel.pred if panel.rank_pred is None else panel.rank_pred  # 读取排序分数矩阵。
    p_lists: list[list[float]] = [[] for _ in range(5)]  # 收集每只股票各档均值。
    paired: list[float] = []  # 收集同股日配对 P5 - P1 差值。
    for row, code in enumerate(panel.codes):  # 逐只股票按冻结切点分档。
        cols = np.flatnonzero(panel.cand_mask[row] & np.isfinite(r_bp[row]))  # 取出有有效标签的候选分钟。
        if len(cols) == 0:  # 无有效分钟时跳过。
            continue  # 进入下一只股票。
        cut = cutoffs.stock_cutoffs.get(str(code), cutoffs.global_cutoffs)  # 优先用个股先验切点，否则回退全局切点。
        groups = np.searchsorted(cut, rank_mat[row, cols], side="right")  # 严格因果实时归入 0..4（P1..P5）。
        rets = r_bp[row, cols]  # 取出对应简单毛收益（bp）。
        stock_means: list[float | None] = [None] * 5  # 记录该股当日五档均值。
        for g in range(5):  # 汇总每个时序档位。
            g_vals = rets[groups == g]  # 筛选落入当前档的分钟。
            if len(g_vals):  # 至少有一分钟落入该档才记均值。
                val = float(np.mean(g_vals))  # 股内分钟等权。
                stock_means[g] = val  # 暂存供配对。
                p_lists[g].append(val)  # 记入当日该档股票列表。
        if stock_means[0] is not None and stock_means[4] is not None:  # 仅在同时出现 P1 与 P5 时做同股日配对。
            paired.append(stock_means[4] - stock_means[0])  # 记录同股日配对收益差。
    return {  # 返回当日股票等权的时序五档收益与配对差。
        "ts_quintiles_bp": [float(np.mean(lst)) if lst else None for lst in p_lists],  # P1–P5 日均值。
        "ts_p5_minus_p1_bp": float(np.mean(paired)) if paired else None,  # 同股日配对 P5-P1。
        "ts_paired_stocks": len(paired),  # 当日可配对股票数。
    }  # 完成时序五分组统计。


def compute_day_metrics(  # 统一计算单个验证交易日的全部多维指标。
    panel: DayPanel,  # 当日完整预测与标签矩阵面板。
    *,  # 评估标尺与可选因果切点通过关键字传入。
    eval_scale: float,  # 全局固定评估 Huber 标尺（如 0.00163853）。
    ts_cutoffs: CausalTSCutoffs | None = None,  # 仅在严格因果先验存在时传入（val_q2 / test_sealed）。
) -> dict:  # 返回可直接序列化的单日全维指标字典。
    """单日流式汇总点误差、CS/TS Rank & Pearson IC、分位收益、换手、四档股价分层与延迟滑点。"""
    if not isfinite(eval_scale) or eval_scale <= 0.0:  # 核对统一标尺正有限。
        raise ValueError("eval_scale 须为正有限实数")  # 拒绝无效标尺。
    rank_mat = panel.pred if panel.rank_pred is None else panel.rank_pred  # 确定排序信号矩阵。
    r_bp = np.where(np.isfinite(panel.y_log), np.expm1(panel.y_log) * 1e4, np.nan)  # 换算简单毛收益率（bp）。
    point = _point_error_sums(panel.pred, panel.y_log, eval_scale)  # 计算样本加权点预测误差累加和。

    cs_r = slice_ics(rank_mat, panel.y_log, axis=0, method="spearman")  # 向量化计算全天各分钟横截面 Rank IC。
    cs_p = slice_ics(rank_mat, panel.y_log, axis=0, method="pearson")  # 横截面 Pearson IC。
    ts_r = slice_ics(rank_mat, panel.y_log, axis=1, method="spearman")  # 向量化计算全天各股票同股时序 Rank IC。
    ts_p = slice_ics(rank_mat, panel.y_log, axis=1, method="pearson")  # 同股时序 Pearson IC。
    dec = _cross_section_deciles_day(panel, r_bp)  # 计算全市场截面十分组、Top-1%、换手与滑点。

    tiers: dict[str, dict[str, float | None]] = {}  # 按四档未复权股价分层统计 CS/TS IC 与分位价差。
    for tier_name, lo_px, hi_px in _PRICE_TIERS:  # 逐档构建紧凑活跃子矩阵并启用轻量分位计算。
        t_mask = panel.cand_mask & np.isfinite(panel.price_unadj) & (panel.price_unadj >= lo_px) & (panel.price_unadj < hi_px)  # 仅用预测时刻已知股价。
        active_rows = np.flatnonzero(t_mask.any(axis=1))  # 仅保留落入该价位档的股票行，消除 75% 全空行排序。
        if len(active_rows) == 0:  # 空价位层直接返回缺失。
            tiers[tier_name] = {"cs_rank_ic": None, "ts_rank_ic": None, "d10_minus_d1_bp": None, "top1_bp": None}  # 无样本。
            continue  # 下一档。
        sub_mask = t_mask[active_rows]  # 紧凑子掩码。
        p_t = np.where(sub_mask, rank_mat[active_rows], np.nan)  # 仅保留该价位层预测。
        y_t = np.where(sub_mask, panel.y_log[active_rows], np.nan)  # 仅保留该价位层标签。
        t_cs = slice_ics(p_t, y_t, axis=0, method="spearman")  # 该层横截面 Rank IC。
        t_ts = slice_ics(p_t, y_t, axis=1, method="spearman")  # 该层同股时序 Rank IC。
        sub_panel = DayPanel(panel.day, panel.codes[active_rows], panel.pred[active_rows], panel.y_log[active_rows], sub_mask, panel.price_unadj[active_rows], rank_pred=rank_mat[active_rows])  # 紧凑面板。
        t_dec = _cross_section_deciles_day(sub_panel, r_bp[active_rows], lightweight=True)  # 轻量模式只算 D1/D10/Top-1%。
        tiers[tier_name] = {  # 汇总该股价层的四项核心诊断指标。
            "cs_rank_ic": float(np.mean(t_cs)) if len(t_cs) else None,  # 层内横截面 Rank IC。
            "ts_rank_ic": float(np.mean(t_ts)) if len(t_ts) else None,  # 层内同股时序 Rank IC。
            "d10_minus_d1_bp": t_dec["d10_minus_d1_bp"],  # 层内多空价差。
            "top1_bp": t_dec["top1_bp"],  # 层内 Top-1% 毛收益。
        }  # 完成当前价位层统计。

    delay_metrics: dict[str, float | None] | None = None  # 可选 t+2 延迟一分钟执行压力测试。
    if panel.y_delay2 is not None:  # 传入延迟标签矩阵时同步评估延迟衰减。
        r2_bp = np.where(np.isfinite(panel.y_delay2), np.expm1(panel.y_delay2) * 1e4, np.nan)  # 延迟简单收益（bp）。
        d2_cs = slice_ics(rank_mat, panel.y_delay2, axis=0, method="spearman")  # 延迟横截面 Rank IC。
        d2_ts = slice_ics(rank_mat, panel.y_delay2, axis=1, method="spearman")  # 延迟同股时序 Rank IC。
        d2_panel = DayPanel(panel.day, panel.codes, panel.pred, panel.y_delay2, panel.cand_mask, panel.price_unadj, rank_pred=rank_mat)  # 复用分位函数。
        d2_dec = _cross_section_deciles_day(d2_panel, r2_bp, lightweight=True)  # 轻量模式算延迟 D1/D10/Top-1%。
        delay_metrics = {  # 记录延迟一分钟后的核心排序与收益指标。
            "cs_rank_ic": float(np.mean(d2_cs)) if len(d2_cs) else None,  # t+2 截面 IC。
            "ts_rank_ic": float(np.mean(d2_ts)) if len(d2_ts) else None,  # t+2 时序 IC。
            "d10_minus_d1_bp": d2_dec["d10_minus_d1_bp"],  # t+2 多空价差。
            "top1_bp": d2_dec["top1_bp"],  # t+2 Top-1%。
        }  # 完成延迟统计。

    ts_q = None if ts_cutoffs is None else _ts_quintile_day(panel, r_bp, ts_cutoffs)  # 按需计算因果时序五分组。
    return {  # 返回完整单日指标字典，供跨日汇总与逐日配对检验。
        "day": panel.day,  # 交易日。
        "candidates": int(np.count_nonzero(panel.cand_mask)),  # 当日合格候选总数。
        **point,  # 展开点预测误差原始累加和。
        "cs_rank_ic": float(np.mean(cs_r)) if len(cs_r) else None,  # 横截面 Rank IC 日均值。
        "cs_pearson_ic": float(np.mean(cs_p)) if len(cs_p) else None,  # 横截面 Pearson IC 日均值。
        "cs_groups": int(len(cs_r)),  # 有效横截面分钟数。
        "ts_rank_ic": float(np.mean(ts_r)) if len(ts_r) else None,  # 同股时序 Rank IC 日均值。
        "ts_pearson_ic": float(np.mean(ts_p)) if len(ts_p) else None,  # 同股时序 Pearson IC 日均值。
        "ts_groups": int(len(ts_r)),  # 有效时序股票日数。
        "ts_positive_rate": float(np.mean(ts_r > 0.0)) if len(ts_r) else None,  # 同股时序 IC 为正的股票占比。
        **dec,  # 展开十分组、Top-1%、换手、自相关与滑点指标。
        "ts_quintiles": ts_q,  # 可选因果时序五分组结果。
        "price_tiers": tiers,  # 四档未复权股价分层诊断。
        "delay_t_plus_2": delay_metrics,  # 可选延迟一分钟压力测试结果。
    }  # 完成单日汇总。


def _mean_and_icir(values: list[float]) -> tuple[float | None, float | None, float | None]:  # 计算日均值、日级 ICIR 与年化 ICIR。
    """values 为非空有限日序列；不足两天时 ICIR 返回 None。"""
    if not values:  # 空序列无均值。
        return None, None, None  # 返回三项缺失。
    arr = np.asarray(values, dtype=np.float64)  # 转为双精度向量。
    mean = float(np.mean(arr))  # 跨日等权均值。
    if len(arr) < 2:  # 仅有一日无法估计样本标准差。
        return mean, None, None  # 仅返回均值。
    std = float(np.std(arr, ddof=1))  # 样本标准差（自由度 1）。
    if std <= 0.0:  # 零方差时 ICIR 无定义。
        return mean, None, None  # 返回缺失 ICIR。
    daily_icir = mean / std  # 日级未年化 ICIR。
    return mean, daily_icir, daily_icir * sqrt(_ANNUAL_DAYS)  # 同时返回年化 ICIR。


def _avg_nonnull(values: Iterable[float | None]) -> float | None:  # 过滤 None 后求等权算术平均。
    """没有有效数值时返回 None。"""
    clean = [float(v) for v in values if v is not None and isfinite(float(v))]  # 过滤缺失与非有限项。
    return float(np.mean(clean)) if clean else None  # 返回等权均值。


def _rate_triplet(rows: list[dict], key: str) -> dict[str, float | None]:  # 跨日汇总 D10/D1 涨、平、跌比例。
    """以全期有效标签总数为分母计算涨平跌占比。"""
    up = sum(r[key][0] for r in rows)  # 全期上涨条数。
    flat = sum(r[key][1] for r in rows)  # 全期平盘条数。
    down = sum(r[key][2] for r in rows)  # 全期下跌条数。
    tot = up + flat + down  # 有效标签总分母。
    if tot == 0:  # 空分母返回缺失。
        return {"up_rate": None, "flat_rate": None, "down_rate": None}  # 避免除零。
    return {"up_rate": up / tot, "flat_rate": flat / tot, "down_rate": down / tot}  # 返回三项比例。


def aggregate_evaluation(daily_rows: list[dict], *, eval_scale: float) -> dict:  # 将逐日结果汇总为完整可序列化评测报告。
    """点误差按全部有效样本加权，IC/分位/换手按有效交易日等权，含单调步数与双方向 ICIR。"""
    if not daily_rows:  # 拒绝空日表。
        raise ValueError("daily_rows 不能为空")  # 报出空输入。
    cands = sum(r["candidates"] for r in daily_rows)  # 全期候选总数。
    valid = sum(r["valid"] for r in daily_rows)  # 全期有效标签总数。
    huber = sum(r["huber_sum"] for r in daily_rows) / valid if valid else None  # 样本加权统一 Huber。
    z_huber = sum(r["zero_huber_sum"] for r in daily_rows) / valid if valid else None  # 恒零基准 Huber。
    huber_drop = None if (huber is None or not z_huber) else (z_huber - huber) / z_huber * 100.0  # 相对恒零降幅百分比。
    sse = sum(r["sse"] for r in daily_rows)  # 残差平方和。
    ysq = sum(r["y_sq_sum"] for r in daily_rows)  # 恒零基准平方和。
    r2_oos = (1.0 - sse / ysq) if ysq > 0.0 else None  # 相对恒零的样本外 R²。
    mae_bp = (sum(r["mae_sum"] for r in daily_rows) / valid * 1e4) if valid else None  # 模型 MAE（bp）。
    z_mae_bp = (sum(r["zero_mae_sum"] for r in daily_rows) / valid * 1e4) if valid else None  # 恒零 MAE（bp）。
    rmse_bp = (sqrt(sse / valid) * 1e4) if valid else None  # 模型 RMSE（bp）。
    z_rmse_bp = (sqrt(ysq / valid) * 1e4) if valid else None  # 恒零 RMSE（bp）。

    cs_ic, cs_icir, cs_icir_ann = _mean_and_icir([r["cs_rank_ic"] for r in daily_rows if r["cs_rank_ic"] is not None])  # 横截面秩 IC 与 ICIR。
    ts_ic, ts_icir, ts_icir_ann = _mean_and_icir([r["ts_rank_ic"] for r in daily_rows if r["ts_rank_ic"] is not None])  # 同股时序秩 IC 与 ICIR。
    deciles = [_avg_nonnull(r["deciles_bp"][q] for r in daily_rows) for q in range(10)]  # 全期 D1–D10 均值曲线。
    mono_steps = sum(1 for q in range(9) if deciles[q] is not None and deciles[q + 1] is not None and deciles[q + 1] > deciles[q])  # 单调步数。
    spreads = [r["d10_minus_d1_bp"] for r in daily_rows if r["d10_minus_d1_bp"] is not None]  # 有效多空价差日序列。
    ts_p5m1 = [r["ts_quintiles"]["ts_p5_minus_p1_bp"] for r in daily_rows if r["ts_quintiles"] and r["ts_quintiles"]["ts_p5_minus_p1_bp"] is not None]  # 时序配对日序列。

    tiers_out = {  # 汇总四档未复权股价分层的横截面与时序诊断。
        name: {  # 每档保留四项核心指标。
            k: _avg_nonnull(r["price_tiers"][name][k] for r in daily_rows)  # 跨日等权平均。
            for k in ("cs_rank_ic", "ts_rank_ic", "d10_minus_d1_bp", "top1_bp")  # 并列 CS 与 TS 指标。
        }  # 完成当前价位层汇总。
        for name, _, _ in _PRICE_TIERS  # 遍历全部四档。
    }  # 完成股价分层汇总。
    delay_out = None  # 若包含延迟测试日则汇总延迟后四项指标。
    if any(r["delay_t_plus_2"] is not None for r in daily_rows):  # 检查是否存在延迟测试记录。
        delay_out = {k: _avg_nonnull(r["delay_t_plus_2"][k] for r in daily_rows if r["delay_t_plus_2"]) for k in ("cs_rank_ic", "ts_rank_ic", "d10_minus_d1_bp", "top1_bp")}  # 汇总延迟指标。

    return {  # 交付完整汇总字典（同时保留精简摘要与逐日明细引用）。
        "days": len(daily_rows), "candidates": cands, "labels_available": valid,  # 样本规模与覆盖。
        "label_coverage": valid / cands if cands else None, "eval_scale": float(eval_scale),  # 覆盖率与固定标尺。
        "huber_uni": huber, "zero_huber_uni": z_huber, "huber_drop_pct": huber_drop,  # 点预测 Huber 及相对恒零降幅。
        "r2_oos": r2_oos, "mae_bp": mae_bp, "zero_mae_bp": z_mae_bp, "rmse_bp": rmse_bp, "zero_rmse_bp": z_rmse_bp,  # 平方与绝对误差。
        "cs_rank_ic": cs_ic, "cs_icir_daily": cs_icir, "cs_icir_ann": cs_icir_ann,  # 横截面排序主指标。
        "cs_pearson_ic": _avg_nonnull(r["cs_pearson_ic"] for r in daily_rows),  # 横截面线性相关。
        "ts_rank_ic": ts_ic, "ts_icir_daily": ts_icir, "ts_icir_ann": ts_icir_ann,  # 同股日内时序排序主指标。
        "ts_pearson_ic": _avg_nonnull(r["ts_pearson_ic"] for r in daily_rows),  # 同股时序线性相关。
        "ts_positive_rate": _avg_nonnull(r["ts_positive_rate"] for r in daily_rows),  # 时序 IC 为正股票占比。
        "deciles_bp": deciles, "monotonic_steps": mono_steps,  # 十分组曲线与单调步数。
        "d10_minus_d1_bp": _avg_nonnull(spreads), "d10_win_day_rate": float(np.mean(np.asarray(spreads) > 0.0)) if spreads else None,  # 多空价差与胜日率。
        "d10_excess_bp": _avg_nonnull(r["d10_excess_bp"] for r in daily_rows), "top1_bp": _avg_nonnull(r["top1_bp"] for r in daily_rows),  # 多头超额与 Top-1%。
        "ts_p5_minus_p1_bp": _avg_nonnull(ts_p5m1),  # 严格因果同股日内 P5-P1（仅在有切点时非空）。
        "d10_turnover": _avg_nonnull(r["d10_turnover"] for r in daily_rows), "score_autocorr": _avg_nonnull(r["score_autocorr"] for r in daily_rows),  # 换手与自相关。
        "d10_rates": _rate_triplet(daily_rows, "d10_up_flat_down"), "d1_rates": _rate_triplet(daily_rows, "d1_up_flat_down"),  # 涨平跌比例。
        "d10_slip1_bp": _avg_nonnull(r["d10_slip1_bp"] for r in daily_rows), "d10_slip2_bp": _avg_nonnull(r["d10_slip2_bp"] for r in daily_rows),  # 滑点压力测试。
        "price_tiers": tiers_out, "delay_t_plus_2": delay_out,  # 股价分层与 1 分钟延迟诊断。
    }  # 完成全期汇总。


def _extract_daily_metric(row: dict, metric: str) -> float | None:  # 从单日记录提取指定待检验指标值。
    """支持 cs_rank_ic、ts_rank_ic、huber_uni、d10_minus_d1_bp、top1_bp 与 ts_p5_minus_p1_bp。"""
    if metric == "huber_uni":  # 单日平均统一 Huber。
        return (row["huber_sum"] / row["valid"]) if row["valid"] else None  # 按当日有效样本求均值。
    if metric == "ts_p5_minus_p1_bp":  # 嵌套在 ts_quintiles 内的时序配对差。
        return None if row["ts_quintiles"] is None else row["ts_quintiles"]["ts_p5_minus_p1_bp"]  # 提取时序配对差。
    return row.get(metric)  # 其余标量字段直接按键读取。


def paired_bootstrap_test(  # 在共同交易日上执行 5 日循环区块自助法与 Newey-West HAC 检验。
    daily_a: list[dict],  # 模型 A 的逐日指标列表（按日期升序）。
    daily_b: list[dict],  # 参照模型 B 的逐日指标列表（按日期升序）。
    *,  # 指标清单与重采样设置使用关键字传入。
    metrics: tuple[str, ...] = ("cs_rank_ic", "ts_rank_ic", "huber_uni", "d10_minus_d1_bp", "ts_p5_minus_p1_bp"),  # 默认五项核心指标。
    block_size: int = 5,  # 连续五个交易日为一个循环区块。
    n_resamples: int = 10_000,  # 自助法重采样次数。
    seed: int = 2026,  # 固定随机种子确保置信区间完全可复现。
) -> dict[str, dict[str, float | int | list[float] | None]]:  # 返回每项指标的均值差、95% CI、胜日比与 NW t/p 值。
    """差值定义为 A 减 B；两序列日期不对齐时抛出 ValueError。"""
    map_a = {r["day"]: r for r in daily_a}  # 建立日期到 A 记录的映射。
    map_b = {r["day"]: r for r in daily_b}  # 建立日期到 B 记录的映射。
    common_days = sorted(set(map_a) & set(map_b))  # 按交易日升序对齐共同日期。
    if not common_days:  # 没有共同日期无法做配对检验。
        raise ValueError("两个模型没有共同验证交易日")  # 报出空交集。
    rng = np.random.default_rng(seed)  # 创建固定种子随机数生成器。
    results: dict[str, dict[str, float | int | list[float] | None]] = {}  # 保存各项指标检验结果。
    for metric in metrics:  # 逐项指标计算逐日差值与统计显著性。
        diffs = []  # 收集共同有效日的差值 A - B。
        for day in common_days:  # 严格保持时间先后顺序（对区块自助和 HAC 至关重要）。
            va, vb = _extract_daily_metric(map_a[day], metric), _extract_daily_metric(map_b[day], metric)  # 读取同日值。
            if va is not None and vb is not None and isfinite(va) and isfinite(vb):  # 仅纳入双方均有效的日期。
                diffs.append(va - vb)  # 计算配对差。
        d_count = len(diffs)  # 有效配对交易日数。
        if d_count < 2:  # 少于两日无法估计置信区间与方差。
            results[metric] = {"days": d_count, "mean_diff": float(diffs[0]) if d_count else None, "ci95": None, "win_rate": None, "nw_t": None, "nw_p": None}  # 标记不足两日。
            continue  # 进入下一指标。
        arr = np.asarray(diffs, dtype=np.float64)  # 转为双精度时间序列向量。
        mean_diff = float(np.mean(arr))  # 日均配对差。
        n_blocks = ceil(d_count / block_size)  # 计算覆盖全长所需的区块个数。
        starts = rng.integers(0, d_count, size=(n_resamples, n_blocks))  # 批量抽取全部重采样区块起点。
        offsets = np.arange(block_size, dtype=np.int64)  # 区块内偏移 0..L-1。
        idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_resamples, n_blocks * block_size)[:, :d_count] % d_count  # 循环取模并截取前 D 个位置。
        boot_means = np.mean(arr[idx], axis=1)  # 一次性算出全部 10,000 次自助均值。
        ci_lo, ci_hi = np.quantile(boot_means, [0.025, 0.975])  # 提取经验 95% 置信区间。
        better = (arr < 0.0) if metric == "huber_uni" else (arr > 0.0)  # Huber 越低越好，其余越高越好。

        centered = arr - mean_diff  # 去均值供计算 Bartlett 核自协方差。
        lag_max = min(block_size, d_count - 1)  # Newey-West 滞后阶数默认取 5。
        gamma0 = float(np.dot(centered, centered)) / d_count  # 零阶自协方差。
        omega2 = gamma0  # 初始化长期方差估计。
        for lag in range(1, lag_max + 1):  # 累加 Bartlett 线性衰减加权自协方差。
            weight = 1.0 - lag / (lag_max + 1.0)  # Bartlett 核权重。
            gamma_k = float(np.dot(centered[lag:], centered[:-lag])) / d_count  # 第 lag 阶样本自协方差。
            omega2 += 2.0 * weight * gamma_k  # 累加对称双向贡献。
        se = sqrt(max(omega2, 0.0) / d_count)  # 计算均值差的标准误。
        nw_t = (mean_diff / se) if se > 0.0 else None  # 计算 Newey-West t 统计量。
        nw_p = erfc(abs(nw_t) / sqrt(2.0)) if nw_t is not None else None  # 标准正态双侧 p 值。
        results[metric] = {  # 汇总本指标的全部检验结果。
            "days": d_count, "mean_diff": mean_diff, "ci95": [float(ci_lo), float(ci_hi)],  # 天数、均值差与 95% CI。
            "win_days": int(np.count_nonzero(better)), "win_rate": float(np.mean(better)),  # 胜出天数与胜率。
            "nw_t": nw_t, "nw_p": nw_p,  # Newey-West HAC t 值与双侧 p 值。
        }  # 完成本指标检验。
    return results  # 返回全部配对统计结果。


def psi_and_wasserstein(  # 计算单通道分布漂移：10 分位 PSI 与一维 Wasserstein-1 距离（Exp 3D）。
    ref_values: np.ndarray,  # 基准季度（如 2023 Q1）一维有限观测值。
    cur_values: np.ndarray,  # 目标季度一维有限观测值。
    *,  # 分箱数与平滑项通过关键字传入。
    n_bins: int = 10,  # 固定十个等频分位箱。
    eps: float = 1e-6,  # 防对数零除的平滑常数。
) -> dict[str, float]:  # 返回 psi 与 wasserstein1 两项非负漂移指标。
    """两数组须为非空有限实数向量，否则抛出 ValueError。"""
    ref = np.asarray(ref_values, dtype=np.float64)  # 转为双精度基准向量。
    cur = np.asarray(cur_values, dtype=np.float64)  # 转为双精度目标向量。
    ref = ref[np.isfinite(ref)]  # 过滤缺失值。
    cur = cur[np.isfinite(cur)]  # 过滤缺失值。
    if len(ref) == 0 or len(cur) == 0:  # 任一侧为空则无法度量分布距离。
        raise ValueError("PSI 与 Wasserstein 计算要求非空有限样本")  # 报出空输入。
    edges = np.quantile(ref, np.linspace(0.0, 1.0, n_bins + 1))  # 以基准期等频分位点划箱。
    edges[0], edges[-1] = -np.inf, np.inf  # 两端延至无穷覆盖目标期越界极值。
    edges = np.unique(edges)  # 退化平值过多时去重避免零宽箱。
    q_cnt, _ = np.histogram(ref, bins=edges)  # 统计基准期各箱频数。
    p_cnt, _ = np.histogram(cur, bins=edges)  # 统计目标期各箱频数。
    q = (q_cnt / len(ref) + eps)  # 基准期平滑占比。
    p = (p_cnt / len(cur) + eps)  # 目标期平滑占比。
    q /= q.sum()  # 重新归一化概率和为一。
    p /= p.sum()  # 重新归一化概率和为一。
    psi = float(np.sum((p - q) * np.log(p / q)))  # 计算标准对称 KL 形式 PSI。
    w1 = float(wasserstein_distance(ref, cur))  # 计算经验分布一维 Wasserstein-1 距离。
    return {"psi": psi, "wasserstein1": w1}  # 返回两项协变量漂移指标。


@dataclass(frozen=True)  # 描述供单次扫描批量评估调用的单个待测模型。
class PredictorSpec:  # 统一抽象神经网络、LightGBM、价格基线及多种子等权集成预测器接口。
    """predict_fn 接收 (batch_input, minutes[B]) 返回物理对数收益 [B]；声明 ensemble_members 时零重复推理直接聚合当日成员预测矩阵。"""

    predict_fn: Callable[[np.ndarray, np.ndarray], np.ndarray]  # 返回物理对数收益预测（集成规格仅作占位）。
    rank_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None  # 可选纯排序信号回调（始终接收原始 raw6）。
    ts_cutoffs: CausalTSCutoffs | None = None  # 可选静态先验因果时序五分组冻结切点。
    preprocess_key: str | None = None  # 相同键的模型共享同批次特征变换结果，消除重复 CPU 计算。
    preprocess_fn: Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None  # 将原始 raw6 转为共享标准化特征。
    online_ts_warmup_days: int = 0  # 大于 0 时启用逐日在线严格因果切点（前 W 日仅预热收集，第 W+1 日起仅用 < d 样本外预测定切点）。
    ensemble_members: tuple[str, ...] | None = None  # 非空时表示多种子等权集成，直接对同日已推理的成员物理收益矩阵求算术平均。


def _extract_single_stock_day(  # 提取单只股票单日的全部候选特征、标签、未复权价与可选延迟信息。
    library: MinuteLibrary,  # 已配置只读缓存的行情库。
    metadata: Metadata,  # 已打开的股票日元数据。
    code: str,  # 规范股票代码。
    day: str,  # 北京时间交易日。
    bounds: tuple[int, int],  # 当日跌停与涨停整数分值。
    halts: list[tuple[float, float]],  # 当日盘中停牌秒数区间。
    compute_friction: bool,  # 是否同步抽取 t+2 延迟收益与 t+1 未复权开收价。
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]]:  # 返回各时段候选元组。
    """供线程池并发调用；只做纯只读缓存访问与 NumPy 窗口计算。"""
    hcode = metadata.historical_code(code, day)  # 获取交易所当日历史代码。
    out = []  # 收集上下午非空时段结果。
    for _, minutes, bars, excluded in stock_day_sessions(library, code, day, hcode):  # 遍历连续竞价时段。
        if excluded:  # 跳过已标注的市场交易异常时段。
            continue  # 进入下一时段。
        sess = sample_session(bars, minutes, bounds, halts)  # 复用正式采样与逐窗归一化。
        if len(sess.positions) == 0:  # 该时段无合格候选时跳过。
            continue  # 进入下一时段。
        mins_arr = np.asarray(minutes, dtype=np.int64)  # 转为数组便于索引预测分钟。
        cols = np.searchsorted(_PRED_MINUTES, mins_arr[sess.positions])  # 映射到 0..176 固定列索引。
        px = bars[sess.positions, CLOSE] / bars[sess.positions, FACTOR]  # 还原预测时刻未复权收盘价。
        y_d2 = o_next = c_next = None  # 默认不额外分配摩擦字段数组。
        if compute_friction:  # 启用压力测试时抽取 t+1 价格与 t+2 延迟标签。
            nxt = sess.positions + 1  # 定位 t+1 行索引。
            o_next = bars[nxt, OPEN] / bars[nxt, FACTOR]  # 还原 t+1 未复权开盘价。
            c_next = bars[nxt, CLOSE] / bars[nxt, FACTOR]  # 还原 t+1 未复权收盘价。
            y_d2 = np.full(len(sess.positions), np.nan, dtype=np.float64)  # 初始化延迟标签为缺失。
            has_d2 = (sess.positions + 2) < len(bars)  # 仅当 t+2 仍在本连续时段内才计算。
            if np.any(has_d2):  # 复用正式停牌与端点检查求 t+2 标签。
                p2 = sess.positions[has_d2]  # 筛选未越界候选位置。
                _, y2_vals = _window_labels(bars, minutes, p2 + 1, p2 + 2, halts)  # 核对 t+2 自身开收与量。
                _, y_span = _window_labels(bars, minutes, p2, p2 + 2, halts)  # 核对 (t, t+2] 全程无停牌。
                y_d2[has_d2] = np.where(np.isfinite(y_span), y2_vals, np.nan)  # 两项均通过才保留延迟标签。
        raw6 = np.ascontiguousarray(np.transpose(sess.x, (0, 2, 1)), dtype=np.float32)  # 转为统一卷积布局 [N, 6, 30]。
        out.append((cols, raw6, sess.y, px, y_d2, o_next, c_next))  # 追加本时段数据包。
    return out  # 返回单股当日候选包。


def _build_day_shared_buffer(  # 单次并发抽取整个交易日全部合格股票的共享 raw6 缓冲区与标签矩阵。
    library: MinuteLibrary,  # 只读行情库。
    metadata: Metadata,  # 只读元数据。
    day: str,  # 目标验证交易日。
    *,  # 股票过滤、摩擦开关与线程数通过关键字传入。
    allowed_codes: set[str] | None,  # 可选限定股票集合（用于 Exp 2 的 200 股或 19 新股池）。
    compute_friction: bool,  # 是否抽取延迟与滑点所需字段。
    workers: int,  # CPU 并行抽取线程数。
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:  # 返回当日共享数组。
    """同一交易日只读一次缓存，返回可供 N 个模型共同推理的扁平 raw6 批次与日期矩阵。"""
    eligible = [  # 按代码升序筛选当日合格股票日。
        item for item in _eligible_stock_days(library, metadata, day)  # 复用正式日级筛选。
        if allowed_codes is None or item[0] in allowed_codes  # 按需过滤目标股票池。
    ]  # 得到有序合格股票日清单。
    n_st = len(eligible)  # 当日股票矩阵行数。
    codes = np.asarray([c for c, _, _ in eligible], dtype="U8")  # 记录规范代码数组。
    y_mat = np.full((n_st, len(_PRED_MINUTES)), np.nan, dtype=np.float64)  # 初始化实际收益矩阵。
    px_mat = np.full_like(y_mat, np.nan)  # 初始化未复权股价矩阵。
    cand_mask = np.zeros((n_st, len(_PRED_MINUTES)), dtype=bool)  # 初始化候选掩码。
    y_d2_mat = np.full_like(y_mat, np.nan) if compute_friction else None  # 按需分配延迟标签矩阵。
    o_nxt_mat = np.full_like(y_mat, np.nan) if compute_friction else None  # 按需分配 t+1 开盘价矩阵。
    c_nxt_mat = np.full_like(y_mat, np.nan) if compute_friction else None  # 按需分配 t+1 收盘价矩阵。

    def _job(item: tuple[int, tuple[str, tuple[int, int], list[tuple[float, float]]]]) -> tuple[int, list]:  # 包装单股抽取任务。
        row_idx, (code, bounds, halts) = item  # 解包股票行号与条件。
        return row_idx, _extract_single_stock_day(library, metadata, code, day, bounds, halts, compute_friction)  # 执行只读抽取。

    # 实测 Linux CPython 下多线程抽取 sample_session 会因 GIL 竞争变慢 4–5 倍，故单线程顺序抽取最快且零锁开销。
    extracted = [_job(pair) for pair in enumerate(eligible)]  # 单线程顺序抽取避免 GIL 抖动。

    raw_chunks, row_chunks, col_chunks = [], [], []  # 收集共享扁平推理缓冲区索引。
    for row_idx, packs in extracted:  # 回填日期矩阵与扁平窗口列表。
        for cols, raw6, y, px, y_d2, o_nxt, c_nxt in packs:  # 遍历每个非空时段。
            cand_mask[row_idx, cols] = True  # 标记合格候选。
            y_mat[row_idx, cols] = y  # 写入事后收益。
            px_mat[row_idx, cols] = px  # 写入预测时未复权收盘价。
            if y_d2_mat is not None and y_d2 is not None:  # 写入延迟标签。
                y_d2_mat[row_idx, cols] = y_d2  # 填充 t+2 对数收益。
            if o_nxt_mat is not None and o_nxt is not None and c_nxt_mat is not None and c_nxt is not None:  # 写入 t+1 价格。
                o_nxt_mat[row_idx, cols] = o_nxt  # 填充未复权开盘价。
                c_nxt_mat[row_idx, cols] = c_nxt  # 填充未复权收盘价。
            raw_chunks.append(raw6)  # 收集原始六列窗口。
            row_chunks.append(np.full(len(cols), row_idx, dtype=np.intp))  # 收集对应股票行号。
            col_chunks.append(cols.astype(np.intp, copy=False))  # 收集对应分钟列号。
    if raw_chunks:  # 合并成连续数组便于固定批量推理。
        flat_raw = np.concatenate(raw_chunks, axis=0)  # [N_day, 6, 30] float32。
        flat_rows = np.concatenate(row_chunks)  # [N_day] 股票行索引。
        flat_cols = np.concatenate(col_chunks)  # [N_day] 分钟列索引。
    else:  # 极端空日安全回退空数组。
        flat_raw = np.empty((0, 6, WINDOW), dtype=np.float32)  # 空特征缓冲。
        flat_rows = np.empty(0, dtype=np.intp)  # 空行索引。
        flat_cols = np.empty(0, dtype=np.intp)  # 空列索引。
    return codes, y_mat, px_mat, cand_mask, flat_raw, flat_rows, flat_cols, y_d2_mat, o_nxt_mat, c_nxt_mat  # 交付当日共享缓冲。


def _score_all_predictors_on_day(  # 在当日共享 raw6 缓冲区上按批次同步推理全部模型，并按 preprocess_key 复用特征变换。
    predictors: dict[str, PredictorSpec],  # 全部待测模型映射（可含声明 ensemble_members 的零开销集成项）。
    shape: tuple[int, int],  # 日期矩阵形状 (S, 177)。
    flat_raw: np.ndarray,  # 当日共享 [N_day, 6, 30] 特征缓冲。
    flat_rows: np.ndarray,  # 对齐的股票行号。
    flat_cols: np.ndarray,  # 对齐的分钟列号。
    batch_size: int,  # 每次前向推理最大样本数。
) -> dict[str, tuple[np.ndarray, np.ndarray | None]]:  # 返回 {模型名: (物理收益矩阵, 可选排序矩阵)}。
    """基础模型共享特征变换批量推理，多种子集成直接复用当日已推理成员矩阵求等权均值（零额外模型前向）。"""
    base_items = [(n, s) for n, s in predictors.items() if not s.ensemble_members]  # 筛选须实际推理的基础模型。
    ens_items = [(n, s) for n, s in predictors.items() if s.ensemble_members]  # 筛选零开销集成模型。
    p_mats = {name: np.full(shape, np.nan, dtype=np.float64) for name in predictors}  # 初始化各模型物理预测矩阵。
    r_mats = {name: (np.full(shape, np.nan, dtype=np.float64) if spec.rank_fn is not None else None) for name, spec in predictors.items()}  # 按需初始化排序矩阵。
    flat_mins = _PRED_MINUTES[flat_cols]  # 还原每条候选的北京时间分钟整数。
    for start in range(0, len(flat_mins), batch_size):  # 分批推理严格控制显存与特征缓存峰值。
        sl = slice(start, start + batch_size)  # 定位当前推理切片。
        raw_b, mins_b = flat_raw[sl], flat_mins[sl]  # 切出本批原始窗口与分钟。
        rows_b, cols_b = flat_rows[sl], flat_cols[sl]  # 切出回填矩阵坐标。
        prep_cache: dict[str, np.ndarray] = {}  # 本批次内各预处理键的共享结果缓存。
        for name, spec in base_items:  # 复用同批预处理结果依次推理全部基础模型。
            if spec.preprocess_key is not None and spec.preprocess_fn is not None:  # 启用了跨模型共享特征变换。
                if spec.preprocess_key not in prep_cache:  # 仅首次遇到该键时执行变换。
                    prep_cache[spec.preprocess_key] = spec.preprocess_fn(raw_b, mins_b)  # 缓存标准化特征。
                feat_in = prep_cache[spec.preprocess_key]  # 零拷贝复用。
            else:  # 未声明共享键时直接送入原始 raw6。
                feat_in = raw_b  # 兼容价格基线与自定义回调。
            preds = np.asarray(spec.predict_fn(feat_in, mins_b), dtype=np.float64)  # 调用模型物理收益预测。
            if not np.isfinite(preds).all():  # 拦截 NaN 或 Inf 预测。
                raise FloatingPointError(f"模型 {name} 推理输出包含非有限收益率预测")  # 立刻报错定位坏模型。
            p_mats[name][rows_b, cols_b] = preds  # 写回日期预测矩阵。
            if r_mats[name] is not None and spec.rank_fn is not None:  # 基线模型同步写入原始排序信号。
                r_mats[name][rows_b, cols_b] = np.asarray(spec.rank_fn(raw_b, mins_b), dtype=np.float64)  # 写回排序矩阵。
    for name, spec in ens_items:  # 零重复前向：直接对同日成员物理预测矩阵求等权均值。
        members = spec.ensemble_members or ()  # 取出成员模型名元组。
        missing = [m for m in members if m not in p_mats]  # 校验成员齐全。
        if missing:  # 缺失成员立即报错，防止静默偏置。
            raise ValueError(f"集成模型 {name} 缺少已注册成员：{missing}")  # 报出缺项。
        p_mats[name] = np.mean(np.stack([p_mats[m] for m in members], axis=0), axis=0)  # 等权平均各成员预测。
    return {name: (p_mats[name], r_mats[name]) for name in predictors}  # 交付当日全部预测矩阵对。


@dataclass(frozen=True)  # 封装单遍多模型评测的可选运行参数以保持入口简洁。
class EvalOptions:
    """单遍评测的批量大小、股票池过滤、摩擦开关与抽取并发配置。"""

    batch_size: int = 16_384  # 推理批次大小（兼顾显存与高吞吐）。
    allowed_codes: set[str] | None = None  # 可选目标股票池过滤（Exp 2）。
    compute_friction: bool = False  # 是否同步运行延迟与滑点压力测试。
    workers: int = 4  # 当日窗口抽取并行线程数。


def _freeze_single_model_cutoffs(  # 由单个模型的历史分值池冻结全局与个股因果四分位切点。
    name: str,  # 模型名称（用于错误提示）。
    g_list: list[np.ndarray],  # 该模型全部先验候选分值片段列表。
    s_map: dict[str, list[np.ndarray]],  # 该模型按股票收集的先验分值片段字典。
    d_map: dict[str, int],  # 该模型每只股票覆盖的交易日数。
) -> CausalTSCutoffs:  # 返回不可变 CausalTSCutoffs。
    """满足 >=2 日、>=200 候选且四切点严格递增的股票获得专属切点，其余回退全局切点。"""
    if not g_list:  # 拒绝空先验池。
        raise ValueError(f"模型 {name} 在先验切点期未产生任何合格候选")  # 立刻报出空模型。
    g_cut = np.quantile(np.concatenate(g_list), [0.2, 0.4, 0.6, 0.8]).astype(np.float64)  # 全局四切点。
    per_stock: dict[str, np.ndarray] = {}  # 达标个股专属切点。
    for code, chunks in s_map.items():  # 核对天数与样本门槛。
        if d_map[code] < 2:  # 至少覆盖两个交易日。
            continue  # 回退全局。
        merged = np.concatenate(chunks)  # 合并个股先验分值。
        if len(merged) < 200:  # 至少两百条候选。
            continue  # 回退全局。
        cut = np.quantile(merged, [0.2, 0.4, 0.6, 0.8]).astype(np.float64)  # 估计个股四切点。
        if np.all(np.diff(cut) > 0.0):  # 必须严格递增以区分五档。
            per_stock[code] = cut  # 冻结个股切点。
    return CausalTSCutoffs(global_cutoffs=g_cut, stock_cutoffs=per_stock)  # 封装不可变切点对象。


def _freeze_cutoffs_from_pools(  # 从流式收集的先验分值池构造各模型冻结因果时序五分组切点。
    all_scores: dict[str, list[np.ndarray]],  # 各模型全局先验候选分数列表。
    stock_scores: dict[str, dict[str, list[np.ndarray]]],  # 各模型分股先验分数列表。
    stock_days: dict[str, dict[str, int]],  # 各模型分股先验出现天数。
) -> dict[str, CausalTSCutoffs]:  # 返回 {模型名: CausalTSCutoffs}。
    """逐模型调用 _freeze_single_model_cutoffs，保证静态先验与在线扩张口径逐位一致。"""
    return {  # 逐模型冻结切点对象。
        name: _freeze_single_model_cutoffs(name, g_list, stock_scores[name], stock_days[name])  # 单模型冻结。
        for name, g_list in all_scores.items()  # 遍历全部模型。
    }  # 返回全模型先验切点字典。


def _accumulate_prior_scores(  # 将单日全部模型推理结果流式汇入先验分值池（不读取事后标签）。
    scored: dict[str, tuple[np.ndarray, np.ndarray | None]],  # 单日推理矩阵对。
    codes: np.ndarray,  # 当日规范代码数组。
    cand_mask: np.ndarray,  # 当日合格候选掩码。
    all_scores: dict[str, list[np.ndarray]],  # 全局池（原地追加）。
    stock_scores: dict[str, dict[str, list[np.ndarray]]],  # 个股池（原地追加）。
    stock_days: dict[str, dict[str, int]],  # 个股天数（原地累加）。
) -> None:  # 原地更新三个先验累计容器。
    """仅读取预测时点通过筛选的候选分值，绝不触碰事后标签。"""
    for name, (p_mat, r_mat) in scored.items():  # 逐模型收集。
        mat = p_mat if r_mat is None else r_mat  # 基线使用原始方向排序分值。
        for row, code in enumerate(codes):  # 逐只股票提取当日合格候选。
            vals = mat[row, cand_mask[row]]  # 仅保留合格候选。
            if len(vals):  # 非空才写入。
                key = str(code)  # 转为字符串键。
                all_scores[name].append(vals)  # 追加全局池。
                stock_scores[name][key].append(vals)  # 追加个股池。
                stock_days[name][key] += 1  # 累计出现天数。


def _compute_day_metrics_worker(args: tuple[str, DayPanel, float, CausalTSCutoffs | None]) -> tuple[str, dict]:  # 供 spawn 进程池调用的顶层纯 NumPy 单日指标工作函数。
    """仅依赖 NumPy/SciPy，不导入 PyTorch 或 CUDA，完全隔离 GIL 且跨平台安全。"""
    name, panel, eval_scale, ts_cut = args  # 解包模型名、当日面板、评估标尺与可选切点。
    return name, compute_day_metrics(panel, eval_scale=eval_scale, ts_cutoffs=ts_cut)  # 返回 (模型名, 单日全维指标)。


def _compute_day_metrics_batch(  # 并发或顺序计算当日全部模型的全维双方向指标。
    predictors: dict[str, PredictorSpec],  # 全部待测模型。
    scored: dict[str, tuple[np.ndarray, np.ndarray | None]],  # 当日已推理好的预测矩阵对。
    day_info: tuple,  # (day, codes, y_mat, px_mat, cand_mask, y_d2, o_nxt, c_nxt)。
    *,  # 标尺、切点与可选常驻进程池通过关键字传入。
    eval_scale: float,  # 固定评估标尺。
    cutoffs_override: dict[str, CausalTSCutoffs | None] | None,  # 可选按模型覆盖的因果切点（支持混合静态与在线模型）。
    pool: ProcessPoolExecutor | None = None,  # 复用同一评测会话的 spawn 进程池，零重复拉起开销。
) -> dict[str, dict]:  # 返回 {模型名: 单日全维指标字典}。
    """多模型时通过 spawn 进程池在多核上零 GIL 真并行，单模型或 workers=1 时直接顺序计算。"""
    day, codes, y_mat, px_mat, cand_mask, y_d2, o_nxt, c_nxt = day_info  # 解包当日共享标签与价格矩阵。
    tasks: list[tuple[str, DayPanel, float, CausalTSCutoffs | None]] = []  # 构造各模型独立任务载荷。
    for name, spec in predictors.items():  # 组装每模型当日面板。
        p_mat, r_mat = scored[name]  # 取出预测矩阵对。
        panel = DayPanel(  # 组装标准面板。
            day=day, codes=codes, pred=p_mat, y_log=y_mat, cand_mask=cand_mask, price_unadj=px_mat,  # 核心矩阵。
            rank_pred=r_mat, y_delay2=y_d2, open_next_unadj=o_nxt, close_next_unadj=c_nxt,  # 可选矩阵。
        )  # 完成面板封装。
        ts_cut = cutoffs_override[name] if (cutoffs_override is not None and name in cutoffs_override) else spec.ts_cutoffs  # 优先取覆盖切点。
        tasks.append((name, panel, eval_scale, ts_cut))  # 追加任务。
    if pool is not None:  # 复用常驻 spawn 进程池真多核并行汇总。
        return dict(pool.map(_compute_day_metrics_worker, tasks))  # 收集全部模型当日指标。
    return dict(_compute_day_metrics_worker(t) for t in tasks)  # 单核零 IPC 顺序计算。


def _online_cutoffs_for_day(  # 为启用逐日在线严格因果切点的模型生成当日生效切点（仅用严格早于当日的样本外分池）。
    online_names: list[str],  # 启用在线切点的模型名列表。
    predictors: dict[str, PredictorSpec],  # 全部待测模型规格。
    day_idx: int,  # 当前评测日 0 起算序号（此前已累计 day_idx 个严格更早评测日）。
    all_scores: dict[str, list[np.ndarray]],  # 在线累计全局分池。
    stock_scores: dict[str, dict[str, list[np.ndarray]]],  # 在线累计分股分池。
    stock_days: dict[str, dict[str, int]],  # 在线累计分股出现天数。
) -> dict[str, CausalTSCutoffs | None] | None:  # 返回需覆盖当日切点的模型字典；无在线模型时返回 None。
    """前 warmup 日返回 None（不计 TS P5-P1，仅累计预热），第 warmup+1 日起严格基于 < d 样本外历史冻结当日切点。"""
    if not online_names:  # 无在线切点模型时零开销跳过。
        return None  # 沿用静态切点。
    override: dict[str, CausalTSCutoffs | None] = {}  # 保存当日在线切点覆盖表。
    for name in online_names:  # 逐在线模型判定是否完成预热。
        if day_idx < predictors[name].online_ts_warmup_days or not all_scores[name]:  # 预热期内或历史为空不输出五分组。
            override[name] = None  # 显式置 None 跳过当日 TS P5-P1。
        else:  # 预热完成：严格由 < day_idx 的样本外历史冻结当日切点。
            override[name] = _freeze_single_model_cutoffs(name, all_scores[name], stock_scores[name], stock_days[name])  # 零前视、零样本内偏差。
    return override  # 返回当日切点覆盖表。


def evaluate_panels_online_causal_ts(  # 对按时间升序排列的单日面板序列执行逐日在线严格因果 TS P5-P1 评测（供单元测试与轻量复核）。
    panels: Iterable[DayPanel],  # 按北京时间交易日升序排列的 DayPanel 序列。
    *,  # 评估标尺与预热天数通过关键字传入。
    eval_scale: float,  # 固定 Huber 评估标尺。
    warmup_days: int = 5,  # 仅累计不评测 TS P5-P1 的预热交易日数（须 >= 1）。
) -> list[dict]:  # 返回与输入面板等长的逐日全维指标列表。
    """严格保证第 d 天仅使用 0..d-1 天的样本外候选预测定切点，绝不触碰第 d 天及之后的数据。"""
    if warmup_days < 1:  # 在线扩张切点至少需要 1 个严格更早的交易日作预热。
        raise ValueError("warmup_days 须为不小于 1 的整数")  # 拒绝零预热防止当日自引用。
    g_list: list[np.ndarray] = []  # 累计全局样本外候选分数。
    s_map: dict[str, list[np.ndarray]] = defaultdict(list)  # 累计个股样本外候选分数。
    d_map: dict[str, int] = defaultdict(int)  # 累计个股出现天数。
    rows: list[dict] = []  # 收集逐日指标。
    for idx0, panel in enumerate(panels):  # 严格按时间顺序推进。
        cut = _freeze_single_model_cutoffs("online", g_list, s_map, d_map) if (idx0 >= warmup_days and g_list) else None  # 先用 < idx0 历史定切点。
        rows.append(compute_day_metrics(panel, eval_scale=eval_scale, ts_cutoffs=cut))  # 评测当日指标。
        r_mat = panel.pred if panel.rank_pred is None else panel.rank_pred  # 当日评测完成后再把当日候选分数纳入次日历史。
        for row, code in enumerate(panel.codes):  # 逐只股票追加当日样本外候选分数。
            vals = r_mat[row, panel.cand_mask[row]]  # 仅收集通过预测资格的分钟。
            if len(vals):  # 非空才写入。
                key = str(code)  # 规范代码键。
                g_list.append(vals)  # 写入全局池。
                s_map[key].append(vals)  # 写入个股池。
                d_map[key] += 1  # 累计天数。
    return rows  # 返回完整逐日评测序列。


def fit_causal_ts_cutoffs_single_pass(  # 单遍扫描先验验证日，同时为全部模型拟合严格因果时序五分组切点。
    predictors: dict[str, PredictorSpec],  # 全部待拟合切点的模型规格。
    library: MinuteLibrary,  # 先验验证期只读行情库（如 val_q1 或 val_h1）。
    metadata: Metadata,  # 主线程元数据读取器。
    dates: Iterable[str],  # 先验期北京时间交易日列表。
    *,  # 批量、股票池与并发配置通过关键字传入。
    options: EvalOptions | None = None,  # 可选批量、股票过滤与线程配置。
) -> dict[str, CausalTSCutoffs]:  # 返回 {模型名: CausalTSCutoffs}。
    """每个先验日仅读取并预处理一次特征，按股票流式累计排序分值以控制内存峰值。"""
    days = sorted(dates)  # 按时间升序扫描先验日。
    if not days or not predictors:  # 拒绝空输入。
        raise ValueError("fit_causal_ts_cutoffs_single_pass 需要非空日期和模型字典")  # 立刻报错。
    cfg = options if options is not None else EvalOptions()  # 默认评测参数。
    all_scores: dict[str, list[np.ndarray]] = {n: [] for n in predictors}  # 各模型全局候选分池。
    stock_scores: dict[str, dict[str, list[np.ndarray]]] = {n: defaultdict(list) for n in predictors}  # 各模型分股候选分池。
    stock_days: dict[str, dict[str, int]] = {n: defaultdict(int) for n in predictors}  # 各模型分股出现天数。
    for day in days:  # 逐先验日单遍推理（不读取事后标签）。
        codes, y_mat, _, cand_mask, flat_raw, flat_rows, flat_cols, _, _, _ = _build_day_shared_buffer(  # 抽取当日共享窗口。
            library, metadata, day, allowed_codes=cfg.allowed_codes, compute_friction=False, workers=cfg.workers,  # 仅需输入特征。
        )  # 取得共享缓冲。
        scored = _score_all_predictors_on_day(predictors, y_mat.shape, flat_raw, flat_rows, flat_cols, cfg.batch_size)  # 同批共享预处理推理。
        _accumulate_prior_scores(scored, codes, cand_mask, all_scores, stock_scores, stock_days)  # 流式汇入先验分池。
    return _freeze_cutoffs_from_pools(all_scores, stock_scores, stock_days)  # 返回全模型先验切点字典。


def evaluate_models_single_pass(  # 单次扫描验证日，批量评测多个模型并输出全维汇总与逐日明细。
    predictors: dict[str, PredictorSpec],  # 映射模型名到其推理规格的字典。
    library: MinuteLibrary,  # 已配置对应验证/测试缓存的行情库。
    metadata: Metadata,  # 已打开的股票日元数据。
    dates: Iterable[str],  # 北京时间升序验证交易日列表。
    *,  # 评估标尺与扩展选项通过关键字传入。
    eval_scale: float,  # 全模型共用的固定 Huber 评估标尺（如 0.00163853）。
    options: EvalOptions | None = None,  # 可选批量、过滤、摩擦与并发设置。
) -> dict[str, dict]:  # 返回 {模型名: {"summary": ..., "daily": [...]}}。
    """每个交易日仅读取和归一化一次缓存，按批次共享特征变换并多线程并行汇总全部模型指标。"""
    days = sorted(dates)  # 按时间先后顺序流式扫描。
    if not days or not predictors:  # 拒绝空日期或空模型集合。
        raise ValueError("evaluate_models_single_pass 需要非空日期列表和非空模型字典")  # 报出空调用。
    cfg = options if options is not None else EvalOptions()  # 未传配置时使用默认运行参数。
    daily_by_name: dict[str, list[dict]] = {name: [] for name in predictors}  # 为每个模型初始化逐日记录表。
    online_names = [name for name, spec in predictors.items() if spec.online_ts_warmup_days > 0]  # 识别启用在线严格因果切点的模型。
    on_all: dict[str, list[np.ndarray]] = {n: [] for n in online_names}  # 在线全局分池。
    on_stock: dict[str, dict[str, list[np.ndarray]]] = {n: defaultdict(list) for n in online_names}  # 在线分股分池。
    on_days: dict[str, dict[str, int]] = {n: defaultdict(int) for n in online_names}  # 在线分股天数。
    use_pool = cfg.workers > 1 and len(predictors) >= 4  # 多模型且多核时启用常驻 spawn 进程池。
    pool = ProcessPoolExecutor(max_workers=min(cfg.workers, len(predictors)), mp_context=mp.get_context("spawn")) if use_pool else None  # 一次拉起全期复用。
    try:  # 确保评测结束或异常时干净关闭子进程。
        for idx, day in enumerate(days, 1):  # 每次只在内存中驻留一个交易日的共享窗口缓冲。
            codes, y_mat, px_mat, cand_mask, flat_raw, flat_rows, flat_cols, y_d2, o_nxt, c_nxt = _build_day_shared_buffer(  # 一次性抽取当日数据。
                library, metadata, day, allowed_codes=cfg.allowed_codes,  # 传入股票池过滤。
                compute_friction=cfg.compute_friction, workers=cfg.workers,  # 传入摩擦开关与线程数。
            )  # 取得当日共享缓冲。
            scored = _score_all_predictors_on_day(predictors, y_mat.shape, flat_raw, flat_rows, flat_cols, cfg.batch_size)  # 同批共享预处理批量推理。
            on_cutoffs = _online_cutoffs_for_day(online_names, predictors, idx - 1, on_all, on_stock, on_days)  # 严格由 < 当日历史生成在线切点。
            day_info = (day, codes, y_mat, px_mat, cand_mask, y_d2, o_nxt, c_nxt)  # 打包当日只读共享矩阵。
            day_metrics = _compute_day_metrics_batch(predictors, scored, day_info, eval_scale=eval_scale, cutoffs_override=on_cutoffs, pool=pool)  # 真多核汇总指标。
            for name, row in day_metrics.items():  # 按模型归档当日指标。
                daily_by_name[name].append(row)  # 追加至日序列表。
            if online_names:  # 当日评测结束后再将当日样本外分数汇入池，供次日及之后使用。
                _accumulate_prior_scores({n: scored[n] for n in online_names}, codes, cand_mask, on_all, on_stock, on_days)  # 推进严格因果历史。
            if idx == 1 or idx % 10 == 0 or idx == len(days):  # 定期输出流式进度便于云端监控。
                print(f"[EVAL] {idx}/{len(days)} days ({day}) | {len(predictors)} models", file=sys.stderr, flush=True)  # 实时刷新进度。
    finally:  # 回收子进程资源。
        if pool is not None:  # 仅在开启进程池时关闭。
            pool.shutdown(wait=True)  # 等待全部子进程干净退出。
    return {  # 汇总全部模型的全期报告并保留逐日明细供配对检验。
        name: {"summary": aggregate_evaluation(rows, eval_scale=eval_scale), "daily": rows}  # 交付汇总与逐日表。
        for name, rows in daily_by_name.items()  # 逐模型聚合。
    }  # 完成多模型单遍评测。


def evaluate_h1_and_q2_single_pass(  # 单遍扫描 Q1 + Q2（共 116 日），零重复推理同时交付 val_h1 与含严格 Q1 因果切点的 val_q2。
    predictors: dict[str, PredictorSpec],  # 全部待测模型规格。
    library: MinuteLibrary,  # 2026 H1 验证缓存行情库。
    metadata: Metadata,  # 主线程元数据读取器。
    q1_days: Iterable[str],  # 2026 Q1 交易日列表（兼作 Q2 严格先验切点期）。
    q2_days: Iterable[str],  # 2026 Q2 交易日列表。
    *,  # 标尺与扩展配置通过关键字传入。
    eval_scale: float,  # 全模型统一评估标尺。
    options: EvalOptions | None = None,  # 可选批量、股票过滤、摩擦开关与并发线程。
) -> tuple[dict[str, dict], dict[str, dict]]:  # 返回 (eval_h1, eval_q2) 两份完整汇总与逐日明细。
    """Q1 仅扫一次同时生成 Q1 指标与因果 TS 切点，Q2 仅扫一次即生成含 TS P5-P1 的 Q2 指标并拼入 H1，节省一半耗时。"""
    q1_sorted, q2_sorted = sorted(q1_days), sorted(q2_days)  # 严格按时间顺序扫描。
    if not q1_sorted or not q2_sorted or not predictors:  # 拒绝空输入。
        raise ValueError("evaluate_h1_and_q2_single_pass 需要非空 Q1、Q2 日期列表与模型字典")  # 报出空调用。
    cfg = options if options is not None else EvalOptions()  # 加载评测配置。
    q1_daily: dict[str, list[dict]] = {n: [] for n in predictors}  # Q1 逐日结果（无因果切点）。
    q2_daily: dict[str, list[dict]] = {n: [] for n in predictors}  # Q2 逐日结果（含严格 Q1 因果切点）。
    all_scores: dict[str, list[np.ndarray]] = {n: [] for n in predictors}  # Q1 先验全局分池。
    stock_scores: dict[str, dict[str, list[np.ndarray]]] = {n: defaultdict(list) for n in predictors}  # Q1 先验分股分池。
    stock_days: dict[str, dict[str, int]] = {n: defaultdict(int) for n in predictors}  # Q1 先验分股天数。

    total_days = len(q1_sorted) + len(q2_sorted)  # 记录 H1 总交易日数用于进度展示。
    use_pool = cfg.workers > 1 and len(predictors) >= 4  # 多模型多核时拉起一次常驻 spawn 进程池。
    pool = ProcessPoolExecutor(max_workers=min(cfg.workers, len(predictors)), mp_context=mp.get_context("spawn")) if use_pool else None  # 全程复用。
    try:  # 确保无论成功还是报错均回收子进程。
        for idx, day in enumerate(q1_sorted, 1):  # 第一段：单遍扫描 Q1，同步收集先验切点与计算 Q1 指标。
            codes, y_mat, px_mat, cand_mask, flat_raw, flat_rows, flat_cols, y_d2, o_nxt, c_nxt = _build_day_shared_buffer(  # 抽取 Q1 单日。
                library, metadata, day, allowed_codes=cfg.allowed_codes, compute_friction=cfg.compute_friction, workers=cfg.workers,  # 保持一致选项。
            )  # 取得缓冲。
            scored = _score_all_predictors_on_day(predictors, y_mat.shape, flat_raw, flat_rows, flat_cols, cfg.batch_size)  # 推理。
            _accumulate_prior_scores(scored, codes, cand_mask, all_scores, stock_scores, stock_days)  # 汇入先验分池。
            day_info = (day, codes, y_mat, px_mat, cand_mask, y_d2, o_nxt, c_nxt)  # 打包共享矩阵。
            for name, row in _compute_day_metrics_batch(predictors, scored, day_info, eval_scale=eval_scale, cutoffs_override=None, pool=pool).items():  # 真多核算 Q1 指标。
                q1_daily[name].append(row)  # 归档 Q1。
            if idx == 1 or idx % 10 == 0 or idx == len(q1_sorted):  # 输出 Q1 扫描进度。
                print(f"[EVAL-H1Q2] {idx}/{total_days} ({day}, Q1) | {len(predictors)} models", file=sys.stderr, flush=True)  # 刷新日志。

        q1_cutoffs = _freeze_cutoffs_from_pools(all_scores, stock_scores, stock_days)  # 严格用 Q1 预测冻结 Q2 因果切点。
        del all_scores, stock_scores, stock_days  # 立即释放 Q1 分值池内存。

        for j, day in enumerate(q2_sorted, 1):  # 第二段：单遍扫描 Q2，应用 Q1 因果切点生成 Q2 全维指标。
            codes, y_mat, px_mat, cand_mask, flat_raw, flat_rows, flat_cols, y_d2, o_nxt, c_nxt = _build_day_shared_buffer(  # 抽取 Q2 单日。
                library, metadata, day, allowed_codes=cfg.allowed_codes, compute_friction=cfg.compute_friction, workers=cfg.workers,  # 保持一致选项。
            )  # 取得缓冲。
            scored = _score_all_predictors_on_day(predictors, y_mat.shape, flat_raw, flat_rows, flat_cols, cfg.batch_size)  # 推理。
            day_info = (day, codes, y_mat, px_mat, cand_mask, y_d2, o_nxt, c_nxt)  # 打包共享矩阵。
            for name, row in _compute_day_metrics_batch(predictors, scored, day_info, eval_scale=eval_scale, cutoffs_override=q1_cutoffs, pool=pool).items():  # 真多核算 Q2 指标。
                q2_daily[name].append(row)  # 归档 Q2。
            done_cnt = len(q1_sorted) + j  # 累计完成日数。
            if j == 1 or done_cnt % 10 == 0 or j == len(q2_sorted):  # 输出 Q2 扫描进度。
                print(f"[EVAL-H1Q2] {done_cnt}/{total_days} ({day}, Q2) | {len(predictors)} models", file=sys.stderr, flush=True)  # 刷新日志。
    finally:  # 回收子进程池。
        if pool is not None:  # 仅在开启进程池时关闭。
            pool.shutdown(wait=True)  # 等待子进程退出。

    eval_h1 = {}  # 汇总 H1（为严格对齐无切点口径，H1 汇总中将 ts_p5_minus_p1_bp 显式置为 None）。
    eval_q2 = {}  # 汇总 Q2（完整保留严格因果 TS P5-P1）。
    for name in predictors:  # 逐模型聚合 H1 与 Q2。
        h1_rows = q1_daily[name] + [{**r, "ts_quintiles": None} for r in q2_daily[name]]  # H1 统一不混入半期切点。
        eval_h1[name] = {"summary": aggregate_evaluation(h1_rows, eval_scale=eval_scale), "daily": h1_rows}  # 交付完整 H1。
        eval_q2[name] = {"summary": aggregate_evaluation(q2_daily[name], eval_scale=eval_scale), "daily": q2_daily[name]}  # 交付完整 Q2。
    return eval_h1, eval_q2  # 一次扫描同时返回两份完整报告。
