"""统一封装 6 类神经网络/线性架构（含全特征线性回归基线）、精准 AdamW 权重衰减分组与检查点序列化。

所有模型接收已完成分时标准化的 float32 [B, C, 30] 特征及北京时间预测分钟 int64 [B]，
内部统一查表获取确定性日内时钟并输出物理对数收益率预测 [B]。
"""

from __future__ import annotations  # 允许工厂方法注解返回基类与具体子类。

from math import isfinite  # 校验全局收益率尺度为正有限实数。
from pathlib import Path  # 管理检查点文件路径。
from typing import Literal  # 限定合法神经网络架构名称。

import numpy as np  # 构造合法预测分钟索引数组。
import torch  # 使用 PyTorch 张量与检查点存取接口。
from torch import Tensor, nn  # 定义神经网络层与持久化缓冲区。

from src.features.samples import (  # 复用项目正式标签目标、时钟与时段定义。
    CANDIDATE_END_OFFSET,  # 出分边界预留分钟数。
    ENTRY_OFFSET,  # 入场偏移分钟数。
    HORIZON,  # 退出偏移分钟数。
    RETURN_LABEL,  # 当前一分钟收益率标签名。
    SESSIONS,  # 连续竞价时段定义。
    WINDOW,  # 三十根历史窗口长度。
    time_features,  # 确定性时钟构造器。
)  # 完成样本基础定义导入。
from src.models.tcn import (  # 复用原库经回归测试验证的因果卷积残差模块。
    TARGET_METADATA_KEYS,  # 统一检查点目标元数据字段集合。
    _main_conv,  # 复用带权重归一化和 LeakyReLU 的一维卷积。
    _ResidualBlock,  # 复用膨胀率一和二的因果残差卷积块。
    target_metadata,  # 提取模型原生目标口径字典。
)  # 完成 TCN 积木与元数据工具导入。

_MINUTES_PER_DAY = 24 * 60  # 分钟尺度表与时钟索引表长度。
_NEGATIVE_SLOPE = 0.01  # 与原库 ReturnTCN 统一的 LeakyReLU 负半轴斜率。

ArchName = Literal["linear", "shallow_mlp", "res_mlp", "tcn16", "tcn32", "gru48"]  # 声明全部六种正式参数化模型配置（含全特征线性基线）。
ALL_NEURAL_ARCHS: tuple[ArchName, ...] = ("linear", "shallow_mlp", "res_mlp", "tcn16", "tcn32", "gru48")  # 实验一有序架构列表。


class WindowClockLookup(nn.Module):  # 按北京时间预测分钟高效查出整窗 30 根分钟线的 2 维时钟。
    """非持久化只读缓冲区，随模型自动迁移至 CPU/MPS/CUDA，不占用检查点体积。"""

    rows: Tensor  # 形状 [1440] 的长整型映射表，非法分钟值为 -1。
    values: Tensor  # 形状 [178, 2, 30] 的 float32 时钟值表。

    def __init__(self) -> None:  # 预计算全部完整窗口预测分钟的时钟值。
        """无需入参，与 src.features.samples.time_features 逐位一致。"""
        super().__init__()  # 初始化模块基类。
        ends = np.asarray([m for session in SESSIONS.values() for m in session[WINDOW - 1 :]], dtype=np.int64)  # 枚举有三十根历史的分钟。
        rows = torch.full((_MINUTES_PER_DAY,), -1, dtype=torch.long)  # 非法预测分钟设为负一以触发索引越界保护。
        rows[torch.from_numpy(ends)] = torch.arange(len(ends), dtype=torch.long)  # 建立分钟到表行的映射。
        self.register_buffer("rows", rows, persistent=False)  # 注册非持久化行索引表。
        self.register_buffer("values", torch.from_numpy(time_features(ends)), persistent=False)  # 注册非持久化时钟矩阵。

    def forward(self, minutes: Tensor) -> Tensor:  # 返回 [B, 2, 30] 的确定性窗口时钟张量。
        """minutes 为一维整型张量，范围须为合法预测分钟，越界时抛出 ValueError。"""
        if minutes.ndim != 1:  # 校验分钟张量维度。
            raise ValueError("minutes 须为一维整数张量")  # 报告非法形状。
        idx = self.rows.index_select(0, minutes.long())  # 查找对应时钟表行号。
        if bool((idx < 0).any()):  # 拦截非连续竞价时段或无完整三十根历史的分钟。
            raise ValueError("存在缺少完整三十根历史窗口的非法预测分钟")  # 显式报错而非静默回绕。
        return self.values.index_select(0, idx)  # 返回对齐的 [B, 2, 30] 浮点时钟。


class BaseReturnModel(nn.Module):  # 统一五种神经网络的输入校验、分时尺度反归一化与目标元数据契约。
    """子类只需实现 forward_score(x, minutes) -> [B]，基类负责校验及物理收益率还原。"""

    return_label = RETURN_LABEL  # 绑定下一根一分钟线开收到收标签。
    entry_offset_minutes = ENTRY_OFFSET  # 绑定 t+1 开盘入场偏移。
    exit_offset_minutes = HORIZON  # 绑定 t+1 收盘退出偏移。
    candidate_end_offset_minutes = CANDIDATE_END_OFFSET  # 绑定时段末预留一分钟边界。
    label_validity_policy = "native_horizon"  # 绑定原生期限标签有效性口径。
    label_training_support = "native_horizon"  # 绑定原生期限训练支持口径。
    return_scale: Tensor  # 持久化全局评估标尺标量。
    minute_return_scales: Tensor  # 持久化 [1440] 训练分时反归一化尺度表。

    def __init__(self, arch: ArchName, input_channels: int, return_scale: float, minute_return_scales: Tensor) -> None:  # 注册公共规格与尺度缓冲区。
        """arch 为架构名，input_channels 为原生通道数，尺度须为正有限 float32。"""
        super().__init__()  # 初始化 PyTorch 模块基类。
        if input_channels <= 0:  # 输入通道数必须为正整数。
            raise ValueError("input_channels 须为正整数")  # 拒绝非法通道数。
        if not isfinite(return_scale) or return_scale <= 0.0:  # 校验全局评估尺度正有限。
            raise ValueError("return_scale 须为正有限实数")  # 阻止无效标尺。
        if minute_return_scales.shape != (_MINUTES_PER_DAY,) or minute_return_scales.dtype != torch.float32:  # 核对分钟表布局与精度。
            raise ValueError("minute_return_scales 须为形状 [1440] 的 float32 张量")  # 拒绝不合规尺度表。
        if not (minute_return_scales.isfinite() & (minute_return_scales > 0)).all():  # 全部 1440 槽位均须正有限。
            raise ValueError("minute_return_scales 的所有元素须正有限")  # 防止反归一化产生无效值。
        self.arch: ArchName = arch  # 保存架构名称供检查点重建。
        self.input_channels = int(input_channels)  # 保存原生输入通道数。
        self.clock = WindowClockLookup()  # 所有架构共享同一套确定性时钟查表。
        self.register_buffer("return_scale", torch.tensor(float(return_scale), dtype=torch.float32))  # 持久化全局尺度。
        self.register_buffer("minute_return_scales", minute_return_scales.detach().clone())  # 持久化独立分时尺度副本。

    def scale_for(self, minutes: Tensor) -> Tensor:  # 按样本预测分钟查出对应的反归一化收益标准差。
        """minutes 为与批次对齐的一维整数张量，返回同设备 [B] float32 尺度。"""
        return self.minute_return_scales.index_select(0, minutes.to(device=self.return_scale.device, dtype=torch.long))  # 查表取尺度。

    def forward_score(self, x: Tensor, minutes: Tensor) -> Tensor:  # 子类实现的无量纲分数前向接口。
        """x 为 [B, C, 30]，minutes 为 [B]，返回无量纲收益率分数 [B]。"""
        raise NotImplementedError  # 由各具体架构覆写。

    def forward(self, x: Tensor, minutes: Tensor) -> Tensor:  # 统一前向入口，输出物理对数收益率预测。
        """校验形状对齐后返回 score * minute_return_scales[minutes]，形状 [B]。"""
        if x.ndim != 3 or x.shape[1:] != (self.input_channels, WINDOW):  # 核对输入张量维度与原生通道数。
            raise ValueError(f"预期输入形状 [B, {self.input_channels}, {WINDOW}]，实际为 {tuple(x.shape)}")  # 明确指出通道错配。
        if minutes.ndim != 1 or len(minutes) != len(x):  # 核对分钟与样本行数一致。
            raise ValueError("minutes 须为一维且长度与批次样本数相同")  # 避免错位索引时钟和尺度。
        mins = minutes.to(device=x.device, dtype=torch.long)  # 将分钟索引对齐到输入所在设备。
        return self.forward_score(x, mins) * self.scale_for(mins)  # 乘分时标准差还原物理对数收益。


def _init_xavier_zero_bias(module: nn.Linear) -> nn.Linear:  # 统一使用 Xavier Uniform 与零偏置初始化线性层。
    """原地初始化线性层权重和偏置并返回该层本身。"""
    nn.init.xavier_uniform_(module.weight)  # 按输入输出维度均衡初始化线性权重。
    nn.init.zeros_(module.bias)  # 将初始偏置置零以保持零收益对称原点。
    return module  # 便于链式构造。


def _make_prediction_head(in_dim: int) -> nn.Sequential:  # 构造四类深层网络统一的 16 维非线性回归头。
    """in_dim 为编码器输出维度，依次经过 Linear(in_dim,16) -> LeakyReLU -> Linear(16,1)。"""
    return nn.Sequential(  # 固定十六维隐藏层预测头，便于跨架构公平比较。
        _init_xavier_zero_bias(nn.Linear(in_dim, 16)),  # 隐藏映射层。
        nn.LeakyReLU(_NEGATIVE_SLOPE),  # 统一负半轴斜率激活函数。
        _init_xavier_zero_bias(nn.Linear(16, 1)),  # 单标量无量纲收益分数输出层。
    )  # 返回标准回归头。


class LinearReturnModel(BaseReturnModel):  # 模型零：全特征 Huber 线性回归基线（30C + 2 -> 1）。
    """无任何隐藏层与非线性激活，专门将“多特征线性叠加”与“深度非线性/时序建模”剥离对照。"""

    def __init__(self, input_channels: int, return_scale: float, minute_return_scales: Tensor) -> None:  # 构造单层线性回归模型。
        """按原生通道数分配 30C+2 到 1 的线性映射（配合 AdamW 权重衰减等价于 Huber-Ridge）。"""
        super().__init__("linear", input_channels, return_scale, minute_return_scales)  # 注册基类元数据与尺度。
        self.proj = _init_xavier_zero_bias(nn.Linear(input_channels * WINDOW + 2, 1))  # 展平量价拼接末根两维时钟直接回归。

    def forward_score(self, x: Tensor, minutes: Tensor) -> Tensor:  # 计算线性基线无量纲分数。
        """展平输入并追加末根时钟，经单层线性加权返回 [B]。"""
        clk_end = self.clock(minutes)[:, :, -1]  # 取出预测分钟末根时钟 [B, 2]。
        flat = torch.cat((x.flatten(1), clk_end), dim=1)  # 拼接为 [B, 30C + 2]。
        return self.proj(flat).squeeze(-1)  # 直接输出标量分数 [B]。


class ShallowMLP(BaseReturnModel):  # 模型一：浅层展平 MLP（30C + 2 -> 32 -> 1）。
    """无残差与归一化层的轻量单隐层网络，raw6 下参数量（5,889）与 ReturnTCN-16 对齐。"""

    def __init__(self, input_channels: int, return_scale: float, minute_return_scales: Tensor) -> None:  # 构造浅层全连接层。
        """按原生通道数分配 30C+2 到 32 再到 1 的两层线性网络。"""
        super().__init__("shallow_mlp", input_channels, return_scale, minute_return_scales)  # 注册基类元数据与尺度。
        self.fc1 = _init_xavier_zero_bias(nn.Linear(input_channels * WINDOW + 2, 32))  # 展平量价拼接末根两维时钟。
        self.act = nn.LeakyReLU(_NEGATIVE_SLOPE)  # 统一 LeakyReLU 激活。
        self.fc2 = _init_xavier_zero_bias(nn.Linear(32, 1))  # 直接输出标量分数。

    def forward_score(self, x: Tensor, minutes: Tensor) -> Tensor:  # 计算浅层 MLP 无量纲分数。
        """展平输入并追加末根时钟，返回 [B]。"""
        clk_end = self.clock(minutes)[:, :, -1]  # 取出预测分钟末根时钟 [B, 2]。
        flat = torch.cat((x.flatten(1), clk_end), dim=1)  # 拼接为 [B, 30C + 2]。
        return self.fc2(self.act(self.fc1(flat))).squeeze(-1)  # 映射为 [B] 分数。


class _PreNormResBlock(nn.Module):  # ResMLP 使用的 Pre-LayerNorm 残差块。
    """结构为 h + Linear(Dropout(LeakyReLU(Linear(LayerNorm(h)))))。"""

    def __init__(self, dim: int, dropout: float = 0.1) -> None:  # 初始化残差块内部层。
        """dim 为隐藏宽度，dropout 默认 0.1。"""
        super().__init__()  # 初始化模块基类。
        self.norm = nn.LayerNorm(dim)  # Pre-Norm 稳定深层残差梯度传播。
        self.fc1 = _init_xavier_zero_bias(nn.Linear(dim, dim))  # 第一层隐层变换。
        self.act = nn.LeakyReLU(_NEGATIVE_SLOPE)  # 统一负半轴斜率激活。
        self.drop = nn.Dropout(dropout)  # 训练期随机失活抑制展平特征过拟合。
        self.fc2 = _init_xavier_zero_bias(nn.Linear(dim, dim))  # 第二层隐层变换。

    def forward(self, h: Tensor) -> Tensor:  # 返回输入与残差支路之和。
        """h 为 [B, dim]，返回同形状张量。"""
        return h + self.fc2(self.drop(self.act(self.fc1(self.norm(h)))))  # 恒等残差连接。


class ResMLP(BaseReturnModel):  # 模型二：深度残差展平 MLP + FiLM 零初始时钟调制。
    """输入投影至 64 维，经时钟 FiLM 门控与两层 Pre-Norm 残差块后送入统一 16 维回归头。"""

    def __init__(self, input_channels: int, return_scale: float, minute_return_scales: Tensor) -> None:  # 构造 ResMLP 各层。
        """固定宽度 64、2 残差块、dropout=0.1，容量与 ReturnTCN-32 和 GRU-48 对齐。"""
        super().__init__("res_mlp", input_channels, return_scale, minute_return_scales)  # 注册基类元数据与尺度。
        self.stem = _init_xavier_zero_bias(nn.Linear(input_channels * WINDOW, 64))  # 将展平窗口投影至 64 维。
        self.film = nn.Linear(2, 128)  # 从末根时钟生成 64 维缩放 gamma 与 64 维平移 beta。
        nn.init.zeros_(self.film.weight)  # FiLM 权重零初始化保证起点为严格恒等映射。
        nn.init.zeros_(self.film.bias)  # FiLM 偏置零初始化。
        self.blocks = nn.ModuleList([_PreNormResBlock(64, dropout=0.1) for _ in range(2)])  # 堆叠两个残差块。
        self.norm_out = nn.LayerNorm(64)  # 预测头前的最终层归一化。
        self.head = _make_prediction_head(64)  # 接统一十六维回归头。

    def forward_score(self, x: Tensor, minutes: Tensor) -> Tensor:  # 计算 ResMLP 无量纲分数。
        """先经 stem 投影与时钟 FiLM 调制，再经两层残差块与回归头输出 [B]。"""
        h = self.stem(x.flatten(1))  # 展平输入并投影至 [B, 64]。
        gamma, beta = self.film(self.clock(minutes)[:, :, -1]).chunk(2, dim=-1)  # 拆分乘性与加性调制项。
        h = h * (1.0 + gamma) + beta  # 施加时钟 FiLM 调制。
        for block in self.blocks:  # 依次通过两个 Pre-Norm 残差块。
            h = block(h)  # 更新隐藏表示。
        return self.head(self.norm_out(h)).squeeze(-1)  # 输出标量分数 [B]。


class FlexibleReturnTCN(BaseReturnModel):  # 模型三：推广至任意原生通道数 C 的门控因果 TCN。
    """保留原库 ReturnTCN 的 30->15->5->1 多尺度因果下采样与首块后逐根时钟门控。"""

    def __init__(self, arch: Literal["tcn16", "tcn32"], input_channels: int, hidden: int, return_scale: float, minute_return_scales: Tensor) -> None:  # 构造指定宽度门控 TCN。
        """arch 区分 tcn16/tcn32，hidden 为统一卷积宽度 16 或 32。"""
        super().__init__(arch, input_channels, return_scale, minute_return_scales)  # 注册基类状态与尺度。
        self.hidden_channels = int(hidden)  # 记录卷积宽度供检查点复核。
        self.minute_block = _ResidualBlock(input_channels, hidden)  # 首块因果残差卷积，保持长度 30。
        self.clock_gate = nn.Linear(2, hidden)  # 逐根两维时钟映射到各隐藏通道的门控偏移。
        nn.init.zeros_(self.clock_gate.weight)  # 门控权重零初始化，初始乘数恒为一。
        nn.init.zeros_(self.clock_gate.bias)  # 门控偏置零初始化。
        self.downsample_pairs = _main_conv(hidden, hidden, kernel_size=2, stride=2)  # 压缩时间轴 30 -> 15。
        self.two_minute_block = _ResidualBlock(hidden, hidden)  # 两分钟尺度因果残差卷积。
        self.downsample_triples = _main_conv(hidden, hidden, kernel_size=3, stride=3)  # 压缩时间轴 15 -> 5。
        self.collapse_time = _main_conv(hidden, hidden, kernel_size=5)  # 聚合全部时间步 5 -> 1。
        self.head = _make_prediction_head(hidden)  # 接统一十六维回归头。

    def forward_score(self, x: Tensor, minutes: Tensor) -> Tensor:  # 执行多尺度因果卷积并返回无量纲分数。
        """输入 [B, C, 30] 与 [B]，返回 [B] 收益率分数。"""
        clk = self.clock(minutes)  # 取出整窗逐根时钟 [B, 2, 30]。
        h = self.minute_block(x)  # 执行一分钟尺度因果残差块。
        gate = self.clock_gate(clk.transpose(1, 2)).transpose(1, 2)  # 生成逐根逐通道门控增量 [B, H, 30]。
        h = h * (1.0 + gate)  # 首块输出乘以逐根时钟门。
        h = self.downsample_pairs(h)  # 下采样至十五步。
        h = self.two_minute_block(h)  # 两分钟尺度因果残差块。
        h = self.downsample_triples(h)  # 下采样至五步。
        h = self.collapse_time(h).squeeze(-1)  # 折叠时间轴为 [B, H]。
        return self.head(h).squeeze(-1)  # 回归头输出 [B]。


class CausalGRU(BaseReturnModel):  # 模型四：两层因果门控循环网络（GRU-48）。
    """每步接收量价与逐根时钟 [B, 30, C+2]，取末步隐藏状态经 LayerNorm 与回归头预测。"""

    def __init__(self, input_channels: int, return_scale: float, minute_return_scales: Tensor) -> None:  # 构造两层 GRU。
        """固定隐藏宽 48、2 层、层间 dropout=0.1，单向严格因果。"""
        super().__init__("gru48", input_channels, return_scale, minute_return_scales)  # 注册基类元数据与尺度。
        self.gru = nn.GRU(  # 构造严格单向两层门控循环单元。
            input_size=input_channels + 2,  # 每根分钟线输入量价与两维时钟。
            hidden_size=48,  # 隐藏状态维度对齐容量档。
            num_layers=2,  # 两层循环提取高阶状态转移。
            batch_first=True,  # 输入布局为 [B, 30, C+2]。
            dropout=0.1,  # 两层之间施加随机失活。
            bidirectional=False,  # 严格禁用双向以保证因果性。
        )  # 完成 GRU 构造。
        self.norm = nn.LayerNorm(48)  # 末步状态层归一化。
        self.head = _make_prediction_head(48)  # 接统一十六维回归头。

    def forward_score(self, x: Tensor, minutes: Tensor) -> Tensor:  # 按时间顺序递推并输出无量纲分数。
        """拼接逐根时钟并转为 [B, 30, C+2] 送入 GRU，返回 [B]。"""
        clk = self.clock(minutes)  # 取得整窗逐根时钟 [B, 2, 30]。
        seq = torch.cat((x, clk), dim=1).transpose(1, 2).contiguous()  # 转为内存连续的序列布局 [B, 30, C+2]。
        out, _ = self.gru(seq)  # 沿时间步递推计算全部隐状态。
        return self.head(self.norm(out[:, -1, :])).squeeze(-1)  # 取预测时刻末步表示输出分数。


def build_neural_model(  # 统一工厂入口：按架构名和原生通道数构造模型。
    arch: ArchName,  # 架构名：linear、shallow_mlp、res_mlp、tcn16、tcn32 或 gru48。
    *,  # 通道数与尺度通过关键字传入。
    input_channels: int,  # 原生特征通道数（如 6、8、10、16）。
    return_scale: float,  # 全局评估标尺（如 0.00163853）。
    minute_return_scales: Tensor,  # 形状 [1440] 的 float32 训练分时标签尺度表。
) -> BaseReturnModel:  # 返回对应的 PyTorch 模型实例。
    """未知架构名抛出 ValueError。"""
    if arch == "linear":  # 构造全特征线性回归基线。
        return LinearReturnModel(input_channels, return_scale, minute_return_scales)  # 返回 LinearReturnModel 实例。
    if arch == "shallow_mlp":  # 构造浅层 MLP。
        return ShallowMLP(input_channels, return_scale, minute_return_scales)  # 返回 ShallowMLP 实例。
    if arch == "res_mlp":  # 构造残差 FiLM MLP。
        return ResMLP(input_channels, return_scale, minute_return_scales)  # 返回 ResMLP 实例。
    if arch == "tcn16":  # 构造十六通道基准门控 TCN。
        return FlexibleReturnTCN("tcn16", input_channels, 16, return_scale, minute_return_scales)  # 返回 TCN-16 实例。
    if arch == "tcn32":  # 构造三十二通道对齐容量门控 TCN。
        return FlexibleReturnTCN("tcn32", input_channels, 32, return_scale, minute_return_scales)  # 返回 TCN-32 实例。
    if arch == "gru48":  # 构造两层四十八维因果 GRU。
        return CausalGRU(input_channels, return_scale, minute_return_scales)  # 返回 GRU-48 实例。
    raise ValueError(f"不支持的神经网络架构：{arch!r}")  # 报出未知架构名。


def adamw_param_groups(model: nn.Module, *, weight_decay: float = 1e-4) -> list[dict]:  # 按审计规范拆分 AdamW 权重衰减组。
    """仅对普通权重矩阵、GRU 权重及 weight_norm 幅值 original0 衰减；排除偏置、Norm、时钟门与 original1。"""
    decay: list[nn.Parameter] = []  # 收集需要施加 L2 权重衰减的参数。
    no_decay: list[nn.Parameter] = []  # 收集不施加权重衰减的参数。
    for name, param in model.named_parameters():  # 遍历模型全部可训练参数。
        if not param.requires_grad:  # 跳过已冻结参数。
            continue  # 不加入优化器组。
        excluded = (  # 识别应豁免权重衰减的参数名模式。
            name.endswith(".bias")  # 所有偏置项（含 GRU bias_ih / bias_hh）。
            or ".bias_" in name  # GRU 的 bias_ih_l0 等偏置命名。
            or "norm" in name  # LayerNorm 的缩放与平移参数。
            or "clock_gate" in name  # TCN 零初始化时钟门控层。
            or "film" in name  # ResMLP 零初始化 FiLM 调制层。
            or name.endswith("original1")  # weight_norm 单位方向向量，防止范数坍缩。
        )  # 完成豁免判定。
        (no_decay if excluded else decay).append(param)  # 分配到对应优化器组。
    groups: list[dict] = []  # 仅返回非空参数组以兼容各边界单测。
    if decay:  # 添加衰减组。
        groups.append({"params": decay, "weight_decay": float(weight_decay)})  # 施加指定权重衰减系数。
    if no_decay:  # 添加零衰减组。
        groups.append({"params": no_decay, "weight_decay": 0.0})  # 豁免权重衰减。
    return groups  # 返回可直接传入 torch.optim.AdamW 的参数组列表。


def save_neural_checkpoint(model: BaseReturnModel, path: Path, *, extra_config: dict | None = None) -> None:  # 原子落盘可严格重载的模型检查点。
    """path 为目标 .pt 文件路径，同时保存原生目标口径、结构规格与全部持久化缓冲区。"""
    config = {  # 组装重建模型所需的最小完备配置。
        "arch": model.arch,  # 记录架构名称。
        "input_channels": model.input_channels,  # 记录原生通道数。
        "return_scale": float(model.return_scale.item()),  # 记录全局评估标尺。
        "trainable_parameters": sum(p.numel() for p in model.parameters()),  # 记录精确可训练参数量。
        **target_metadata(model),  # 记录一分钟收益目标与有效掩码元数据。
        **(extra_config or {}),  # 合并调用方附加的训练与来源配置。
    }  # 完成配置组装。
    path.parent.mkdir(parents=True, exist_ok=True)  # 自动创建父目录。
    tmp = path.with_suffix(".pt.tmp")  # 先写临时文件保证原子替换。
    torch.save({"config": config, "model": {k: v.detach().cpu() for k, v in model.state_dict().items()}}, tmp)  # 统一在 CPU 上序列化。
    tmp.replace(path)  # 原子发布完整检查点。


def load_neural_checkpoint(path: Path, *, device: torch.device | str = "cpu") -> tuple[BaseReturnModel, dict]:  # 严格校验并重载神经网络检查点。
    """使用 weights_only=True 安全加载，校验目标口径与全部张量键后返回 (model, config)。"""
    payload = torch.load(path, map_location="cpu", weights_only=True)  # 禁用任意对象反序列化。
    config, state = payload["config"], payload["model"]  # 取出配置与持久化状态字典。
    expected_target = target_metadata(BaseReturnModel)  # 取得当前研究目标的规范元数据。
    for key in TARGET_METADATA_KEYS:  # 逐项核对检查点声明的目标期限。
        if config.get(key) != expected_target[key]:  # 拒绝与一分钟目标不符的历史权重。
            raise ValueError(f"检查点目标元数据 {key} 不匹配：{config.get(key)!r} != {expected_target[key]!r}")  # 阻断跨期限误用。
    model = build_neural_model(  # 按配置重建同结构网络。
        config["arch"],  # 恢复架构名。
        input_channels=int(config["input_channels"]),  # 恢复原生输入通道数。
        return_scale=float(config["return_scale"]),  # 恢复全局评估尺度。
        minute_return_scales=state["minute_return_scales"],  # 恢复训练分时尺度表。
    )  # 完成骨架创建。
    model.load_state_dict(state, strict=True)  # 严格匹配全部权重与持久化缓冲区。
    return model.to(device), config  # 迁移至目标设备并返回配置字典。
