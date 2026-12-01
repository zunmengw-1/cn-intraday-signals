"""端到端基准实验编排子包，覆盖 Stage 0、Exp 1–3、全量确认与封存测试。"""

from src.models.suite.common import (  # 导出共享上下文与工具函数。
    SuiteContext,  # 实验全局路径、设备与并发配置。
    val_date_partitions,  # 确定性切分 2026 H1 验证集时间段。
)  # 完成公共导出。

__all__ = ["SuiteContext", "val_date_partitions"]  # 声明子包对外公开符号。
