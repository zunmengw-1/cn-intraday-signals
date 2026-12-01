"""端到端基准实验套件命令行总控入口。

支持分阶段断点续跑、本地快速冒烟验收（--smoke）与云端纯缓存部署（--trust-cache-manifest）：
    python scripts/run_benchmark_suite.py --stage all_pretest --output outputs/benchmark_v1
    python scripts/run_benchmark_suite.py --stage sealed_test --output outputs/benchmark_v1
其中 all_pretest 严格依次执行 stage0 -> exp1 -> exp2 -> exp3 -> full_confirm 并自动生成
带 SHA-256 锁的 frozen_test_protocol.json，全过程绝不打开 2026 H2 封存测试集缓存。
"""

from __future__ import annotations  # 启用现代类型注解。

import argparse  # 解析命令行参数。
import importlib.util  # 定位 PyTorch 安装目录以统一 macOS 的 OpenMP 动态库。
import os  # 在 macOS 上按需设置 DYLD_LIBRARY_PATH 并重启当前进程。
import sys  # 支持直接通过 python scripts/... 启动时导入 src 包。
from pathlib import Path  # 统一解析默认项目、缓存与输出路径。
from time import perf_counter  # 汇报各阶段总耗时。

PROJECT_ROOT = Path(__file__).resolve().parents[1]  # 定位策略项目根目录。
_STAGES = ("stage0", "exp1", "exp2", "exp3", "full_confirm", "all_pretest", "sealed_test")  # 合法执行阶段列表。


def _ensure_macos_unified_omp() -> None:  # 在 macOS 上统一 PyTorch 与 LightGBM 共享同一份 libomp.dylib。
    """Linux/CUDA 环境直接空操作；macOS 未配置时自动将 torch/lib 注入 DYLD_LIBRARY_PATH 并无感重启。"""
    if sys.platform != "darwin":  # 仅 macOS 存在 PyTorch 与 Homebrew 双 libomp 冲突。
        return  # Linux 云端直接跳过。
    spec = importlib.util.find_spec("torch")  # 不触发导入即可取得 torch 安装路径。
    if spec is None or not spec.submodule_search_locations:  # 未安装 PyTorch 时无需处理。
        return  # 安全返回。
    torch_lib = str(Path(spec.submodule_search_locations[0]) / "lib")  # 定位 PyTorch 自带 libomp.dylib 目录。
    current = os.environ.get("DYLD_LIBRARY_PATH", "")  # 读取当前动态库搜索路径。
    if torch_lib in current.split(":"):  # 已统一则直接继续执行。
        return  # 避免无限重启。
    env = dict(os.environ)  # 复制当前环境变量。
    env["DYLD_LIBRARY_PATH"] = f"{torch_lib}:{current}" if current else torch_lib  # 将 torch/lib 置于最前。
    os.execve(sys.executable, [sys.executable, *sys.argv], env)  # 无感重启以让 dyld 生效。


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:  # 解析并校验命令行运行选项。
    """argv 默认取 sys.argv[1:]，非法参数由 argparse 自动退出报错。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)  # 保留用法说明。
    parser.add_argument("--stage", choices=_STAGES, required=True, help="执行阶段；all_pretest 顺序跑完所有测试前阶段并冻结协议。")  # 目标阶段。
    parser.add_argument("--qlib", type=Path, default=PROJECT_ROOT.parent / "data/qlib_cn_1min", help="Qlib 目录（纯缓存模式只需日历与证券清单）。")  # Qlib 路径。
    parser.add_argument("--cache-root", type=Path, default=PROJECT_ROOT / "data/stock_day_cache", help="股票日缓存根目录（含 train/validation/test）。")  # 缓存根目录。
    parser.add_argument("--metadata", type=Path, default=PROJECT_ROOT / "data/training_metadata/metadata.json", help="股票日元数据清单路径。")  # 元数据路径。
    parser.add_argument("--output", type=Path, default=PROJECT_ROOT / "outputs/benchmark_suite", help="实验产物与断点输出根目录。")  # 输出路径。
    parser.add_argument("--protocol", type=Path, default=None, help="sealed_test 阶段指定的冻结协议路径（默认 <output>/frozen_test_protocol.json）。")  # 冻结协议路径。
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto", help="PyTorch 计算设备，默认 auto。")  # 设备选择。
    parser.add_argument("--workers", type=int, default=4, help="CPU 并行缓存采样线程数，默认 4。")  # 采样线程数。
    parser.add_argument("--lgbm-threads", type=int, default=8, help="LightGBM OpenMP 线程数，默认 8。")  # 树线程数。
    parser.add_argument("--trust-cache-manifest", action="store_true", help="云端无原始 39 GB Qlib features/ 目录时跳过字段签名核对。")  # 云端纯缓存模式。
    parser.add_argument("--smoke", action="store_true", help="使用极小步数与日期切片执行端到端快速冒烟验收。")  # 冒烟模式。
    args = parser.parse_args(argv)  # 解析参数。
    if args.workers <= 0 or args.lgbm_threads <= 0:  # 核对并发线程数均为正整数。
        parser.error("--workers 与 --lgbm-threads 必须为正整数")  # 拦截非法并发设置。
    return args  # 返回解析结果。


def _run_stage(ctx, stage: str, protocol_path: Path | None) -> None:  # 调度单个阶段并打印耗时摘要。
    """各阶段均自带断点续跑，遇错即停且不覆盖已完成产物。"""
    from src.models.suite.exp2_space_time import (
        run_exp2,  # 延迟导入以兼容直接脚本启动路径。
    )
    from src.models.suite.exp3_drift_and_final import (  # 导入实验三、全量确认与封存测试入口。
        run_exp3,  # 实验三（3A/3B/3C/3D）。
        run_full_confirm,  # 全量一轮确认与协议冻结。
        run_sealed_test,  # 一次性封存 2026 H2 盲测。
    )  # 完成阶段入口导入。
    from src.models.suite.stage0_and_exp1 import (  # 导入 Stage 0 与实验一入口。
        run_exp1,
        run_stage0,
    )

    t0 = perf_counter()  # 开始阶段计时。
    print(f"[SUITE] 开始阶段 {stage}（smoke={ctx.smoke}, device={ctx.device}）", flush=True)  # 实时打印启动日志。
    if stage == "stage0":  # Stage 0 超参校准。
        run_stage0(ctx)  # 运行校准。
    elif stage == "exp1":  # 实验一：特征 × 模型家族。
        run_exp1(ctx)  # 运行实验一。
    elif stage == "exp2":  # 实验二：空间-时间权衡。
        run_exp2(ctx)  # 运行实验二。
    elif stage == "exp3":  # 实验三：分布漂移与窗口 U 型曲线。
        run_exp3(ctx)  # 运行实验三。
    elif stage == "full_confirm":  # 100% 全量一轮确认并冻结封存协议。
        run_full_confirm(ctx)  # 运行全量确认。
    elif stage == "sealed_test":  # 一次性开启 2026 H2 封存测试集。
        proto = protocol_path if protocol_path is not None else (ctx.output_root / "frozen_test_protocol.json")  # 默认定位冻结协议。
        run_sealed_test(ctx, proto)  # 核验 SHA-256 后执行盲测。
    else:  # 防守性分支。
        raise ValueError(f"未知阶段：{stage!r}")  # 报出未知阶段。
    print(f"[SUITE] 完成阶段 {stage}，耗时 {perf_counter() - t0:.1f} 秒", flush=True)  # 输出完成耗时。


def main(argv: list[str] | None = None) -> int:  # CLI 主入口。
    """构造 SuiteContext 并按请求执行单个或全部测试前阶段，成功返回 0。"""
    if argv is None:  # 命令行直接启动时优先统一 macOS OpenMP 动态库。
        _ensure_macos_unified_omp()  # 防止 PyTorch 与 LightGBM 混跑冲突。
    if str(PROJECT_ROOT) not in sys.path:  # 确保无论从哪个工作目录启动均可定位 src 包。
        sys.path.insert(0, str(PROJECT_ROOT))  # 插入项目根目录至导入搜索路径首位。
    from src.models.suite.common import SuiteContext  # 延迟导入全局实验上下文。

    args = _parse_args(argv)  # 解析命令行。
    ctx = SuiteContext(  # 组装全局不可变上下文。
        qlib_dir=args.qlib, cache_root=args.cache_root, metadata_path=args.metadata, output_root=args.output,  # 路径组。
        verify_cache_source=not args.trust_cache_manifest, device=args.device,  # 校验与设备。
        extract_workers=args.workers, lgbm_threads=args.lgbm_threads, smoke=args.smoke,  # 并发与冒烟开关。
    )  # 上下文就绪。
    if args.stage == "all_pretest":  # 顺序跑完测试前全部五阶段，严禁在此路径触碰 sealed_test。
        for sub in ("stage0", "exp1", "exp2", "exp3", "full_confirm"):  # 严格按依赖顺序执行。
            _run_stage(ctx, sub, args.protocol)  # 逐阶段运行并自动断点落盘。
    else:  # 单阶段调度。
        _run_stage(ctx, args.stage, args.protocol)  # 执行指定阶段。
    return 0  # 正常退出码。


if __name__ == "__main__":  # 作为脚本直接执行时进入 main。
    raise SystemExit(main())  # 透传退出码。
