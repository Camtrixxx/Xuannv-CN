"""计算侧加速开关的统一入口。

训练入口、Trainer 和 benchmark 脚本共用这里的函数，避免同一份加速逻辑
在多处复制后逐渐漂移。所有开关都是「模型结构中立」的：不改变参数、
不改变 state_dict 键、不改变损失语义，只影响算子实现与数值精度。

参考 /data/heyuhang/yajiang-aef/docs/experiments/v1.2_training_acceleration.md。
"""
from __future__ import annotations

import torch
from torch import nn


def configure_backend(
    device_type: str,
    allow_tf32: bool = True,
    cudnn_benchmark: bool = True,
    verbose: bool = False,
) -> dict[str, bool]:
    """设置 TF32 与 cuDNN autotuner。

    TF32 是 A800 上最大的单项收益（海淀单卡实测 2.45x，见
    docs/TRAIN_ACCELERATION_PHASE2_COMPUTE_20260820.md §3.2），因为 Ampere
    的 TensorCore 只有走 TF32 才会被 fp32 matmul/conv 命中。它把 fp32 的
    mantissa 从 23 位截到 10 位，指数范围不变——对本项目的重建/对比损失
    量级是安全的，但仍受 `training.allow_tf32` 控制以便排除变量。

    ⚠️ TF32 有两个**互相独立**的开关，且默认值不同：

        torch.backends.cuda.matmul.allow_tf32   默认 False
        torch.backends.cudnn.allow_tf32         默认 True   ← 注意

    因此「不设置」不等于「关闭」：只写 if 分支而漏掉 else，卷积就会一直跑
    TF32。本函数最初就是这么错的，导致 benchmark 的 naive 对照组实际带着
    conv TF32 在跑；本模型 conv 占 kernel 时间 73.5%，于是 TF32 的表观收益
    从 2.45x 被压到 1.12x。两个标志位必须始终显式写 True/False。

    ``cudnn.benchmark`` 让 cuDNN 为每个新的卷积输入形状搜索最快算法。
    本模型的输入形状由 (batch, T, C, H, W) 决定，训练中 T 会随 month
    dropout 变化，形状集合有限且会复用，因此 autotune 的一次性代价可以
    摊销掉。

    Returns:
        实际生效的开关状态，便于写入 benchmark 报告。
    """
    applied = {"allow_tf32": False, "cudnn_benchmark": False}
    if device_type != "cuda":
        return applied

    # 两个开关都显式赋值，不依赖 PyTorch 默认值（见上面的 ⚠️）。
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    torch.backends.cudnn.allow_tf32 = allow_tf32
    # set_float32_matmul_precision 覆盖 torch>=2.0 里独立于上面两个开关的
    # matmul 路径（含 torch.compile 生成的 kernel）。"highest" 才是真 fp32。
    torch.set_float32_matmul_precision("high" if allow_tf32 else "highest")
    applied["allow_tf32"] = allow_tf32

    torch.backends.cudnn.benchmark = cudnn_benchmark
    applied["cudnn_benchmark"] = cudnn_benchmark

    if verbose:
        print(
            f"[accel] device={device_type} tf32={applied['allow_tf32']} "
            f"cudnn_benchmark={applied['cudnn_benchmark']}"
        )
    return applied


def apply_channels_last_1x1(model: nn.Module) -> int:
    """把 1x1 卷积权重转成 channels_last。

    必须在 DDP 包装**之前**调用。1x1 conv 的权重是 [out, in, 1, 1]，
    channels_last 与 contiguous 在这个形状下内存布局等价（无数据搬运、
    无数值变化），但能让 DDP 的梯度 stride 与参数 stride 一致，消除
    ``Grad strides do not match bucket view strides`` 警告。

    注意 ``gradient_as_bucket_view=True`` 并不能消除这个警告——它改的是
    bucket 的来源，不是 stride 的匹配关系。

    Returns:
        转换的卷积层数量。
    """
    count = 0
    for module in model.modules():
        if isinstance(module, nn.Conv2d) and module.kernel_size == (1, 1):
            module.weight.data = module.weight.data.to(
                memory_format=torch.channels_last
            )
            count += 1
    return count


def maybe_compile(
    model: nn.Module,
    enabled: bool,
    mode: str = "max-autotune-no-cudagraphs",
    dynamic: bool | None = False,
    verbose: bool = False,
) -> nn.Module:
    """按需 torch.compile，并对 DDP 不兼容的 mode 做保护。

    调用点必须在 DDP 包装**之前**：``compile(DDP(m))`` 会让 Dynamo 把
    DDP 的 allreduce hook 当成图的一部分，破坏 DDPOptimizer 的
    通信/计算重叠；正确顺序是 ``DDP(compile(m))``。

    纯 ``max-autotune`` 会启用 CUDA graphs，在 DDP 下触发
    ``cudaErrorStreamCaptureInvalidated``，因此这里显式拦截并降级。

    ``dynamic=False`` 是本项目的必需项，不是调优选项。month dropout 会让
    每个 batch 的有效帧数 T 不同，Dynamo 默认会把 T 标记为动态维度并在遇到
    新值时重编译；而 inductor 在 STPBlock 的跨尺度交换处解不出该符号约束，
    抛 ``AssertionError: For 30*s31, expected [s31] to have been codegen-ed``。
    强制静态形状后，每种 T 各编译一份图（T 取值有限且会复用，代价可摊销）。
    """
    if not enabled:
        return model

    if mode == "max-autotune":
        print(
            "[accel] WARNING: mode='max-autotune' 在 DDP 下会因 CUDA graph "
            "捕获失败而崩溃，已自动降级为 'max-autotune-no-cudagraphs'"
        )
        mode = "max-autotune-no-cudagraphs"

    compiled = torch.compile(model, mode=mode, dynamic=dynamic)
    if verbose:
        print(f"[accel] torch.compile enabled (mode={mode}, dynamic={dynamic})")
    return compiled


def unwrap_model(model: nn.Module) -> nn.Module:
    """剥掉 torch.compile 与 DDP 包装，返回原始 module。

    包装顺序是 ``DDP(OptimizedModule(AEFModel))``，所以要先剥 DDP 再剥
    compile。顺序写反或漏剥 compile，会让 state_dict 的每个键都多出
    ``_orig_mod.`` 前缀——``load_state_dict(strict=False)`` 不会报错，
    只会静默地一个参数都不加载。
    """
    # 先剥 DDP（外层）
    if isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    # 再剥 compile（内层）。torch._dynamo.OptimizedModule 暴露 _orig_mod。
    model = getattr(model, "_orig_mod", model)
    # compile 也可能被套在 DDP 外面（不推荐但要能读回来）
    if isinstance(model, nn.parallel.DistributedDataParallel):
        model = model.module
    return model
