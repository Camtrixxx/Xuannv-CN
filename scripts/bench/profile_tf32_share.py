"""按算子类别剖析 TF32 可作用的时间占比。

回答「为什么 TF32 在海淀只有 1.12x，而雅江有 3.10x」。

方法：同一份模型/输入，分别在 TF32 关与开两种状态下用 torch.profiler 采集
CUDA kernel 自用时间，按算子类别归并，比较各类别的耗时变化。TF32 只影响
matmul 与 cudnn conv，因此「TF32 可作用份额」s 可以直接量出来，再用 Amdahl
定律 1/((1-s)+s/k) 与实测整体倍率交叉验证。

单卡运行即可：TF32 是算子级精度开关，与 DDP 无关。
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.profiler import ProfilerActivity, profile

# 算子归类。按 CUDA kernel 的 aten 算子名前缀匹配，顺序敏感（先特例后通用）。
CATEGORIES: list[tuple[str, tuple[str, ...]]] = [
    ("matmul", ("aten::mm", "aten::bmm", "aten::addmm", "aten::matmul",
                "aten::baddbmm", "aten::linear", "aten::einsum")),
    ("conv", ("aten::conv", "aten::cudnn_convolution", "aten::_conv",
              "aten::convolution", "aten::thnn_conv")),
    ("sdpa", ("aten::scaled_dot_product_attention", "aten::_scaled_dot_product")),
    ("norm", ("aten::batch_norm", "aten::native_batch_norm", "aten::group_norm",
              "aten::native_group_norm", "aten::layer_norm",
              "aten::native_layer_norm", "aten::_native_batch_norm")),
    ("softmax", ("aten::softmax", "aten::_softmax")),
    ("datamove", ("aten::copy_", "aten::cat", "aten::contiguous", "aten::clone",
                  "aten::permute", "aten::reshape", "aten::view", "aten::expand",
                  "aten::transpose", "aten::stack", "aten::to", "aten::index",
                  "aten::slice", "aten::select", "aten::unfold", "aten::pad",
                  "aten::constant_pad", "aten::repeat", "aten::gather",
                  "aten::narrow", "aten::split", "aten::chunk", "aten::squeeze",
                  "aten::unsqueeze", "aten::as_strided", "aten::empty",
                  "aten::zeros", "aten::ones", "aten::full", "aten::fill_")),
    ("interp", ("aten::upsample", "aten::interpolate", "aten::_upsample",
                "aten::grid_sampler", "aten::avg_pool", "aten::max_pool",
                "aten::adaptive_avg_pool")),
    ("reduction", ("aten::sum", "aten::mean", "aten::var", "aten::std",
                   "aten::norm", "aten::linalg", "aten::prod", "aten::cumsum",
                   "aten::amax", "aten::amin", "aten::max", "aten::min",
                   "aten::argmax", "aten::topk", "aten::sort")),
]

# 这两类是 TF32 唯一能作用的地方（cudnn conv 受 cudnn.allow_tf32 控制）
TF32_ELIGIBLE = {"matmul", "conv"}


def categorize(name: str) -> str:
    for cat, prefixes in CATEGORIES:
        for p in prefixes:
            if name.startswith(p):
                return cat
    return "elementwise_other"


def set_tf32(matmul: bool, conv: bool) -> None:
    """分别设置 matmul TF32 与 cudnn(conv) TF32。

    两个开关必须显式写 True/False。PyTorch 里 ``cudnn.allow_tf32`` 的默认值
    是 **True**（``cuda.matmul.allow_tf32`` 默认 False），所以"不设置"不等于
    "关闭"——只要漏掉 else 分支，卷积就一直在跑 TF32。本项目 conv 占 73.5%
    的 kernel 时间，这个疏漏会把 TF32 的表观收益从 2.4x 压到 1.12x。
    """
    torch.backends.cuda.matmul.allow_tf32 = matmul
    torch.set_float32_matmul_precision("high" if matmul else "highest")
    torch.backends.cudnn.allow_tf32 = conv


def build(cfg, device):
    from src.models.model import AEFModel
    model = AEFModel(cfg).to(device)
    model.train()
    return model


def make_batch(cfg, device):
    """从真实 dataloader 取一个 batch 并搬到 device。

    不用合成张量：模型支持单源 [B,T,C,H,W]、多源 [B,S,T,C,H,W] 和多分辨率
    list[Tensor] 三种输入布局，手写合成很容易猜错 layout，而 layout 恰好会
    改变算子构成——那正是本脚本要测的东西。用真实 loader 保证形状与训练一致。
    """
    from src.data.builder import build_dataloader
    loader = build_dataloader(cfg, training=True, distributed=False)
    batch = next(iter(loader))

    def to_dev(v):
        if isinstance(v, torch.Tensor):
            return v.to(device, non_blocking=True)
        if isinstance(v, list):
            return [to_dev(x) for x in v]
        if isinstance(v, dict):
            return {k: to_dev(x) for k, x in v.items()}
        return v

    keys = ("source_frames", "source_timestamps_ms", "source_frame_mask",
            "source_input_mask", "source_type_ids", "valid_start_ms",
            "valid_end_ms", "target_relative_time", "target_metadata")
    kwargs = {k: to_dev(batch[k]) for k in keys if k in batch}
    missing = [k for k in keys if k not in batch]
    if missing:
        raise KeyError(f"dataloader batch 缺少字段: {missing}")
    return kwargs


def run_profile(model, batch, steps: int, warmup: int, backward: bool):
    """采集 CUDA kernel 自用时间，按类别归并。

    统计 self_cuda_time_total（kernel 自身耗时，不含子调用），避免父算子
    与子 kernel 重复计数导致总和虚高。
    """
    for _ in range(warmup):
        out = model(**batch)
        if backward:
            loss = _pseudo_loss(out)
            loss.backward()
            model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()

    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(steps):
            out = model(**batch)
            if backward:
                loss = _pseudo_loss(out)
                loss.backward()
                model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()

    # 只统计 aten:: 算子事件。profiler 同时给出算子事件与底层 CUDA kernel
    # 事件（名字形如 sm80_xmma_fprop_*、cutlass::Kernel、elementwise_kernel），
    # 两者相加会把同一份时间数两遍——第一版就是这么错的：kernel total 恰好
    # 是墙钟的 2 倍，而且 conv/matmul 的底层 kernel 名不以 aten:: 开头，被
    # 归进了 elementwise_other，于是那一档看起来「被 TF32 加速了 2.24x」。
    by_cat: dict[str, float] = defaultdict(float)
    for evt in prof.key_averages():
        if not evt.key.startswith("aten::"):
            continue
        cuda_us = getattr(evt, "self_device_time_total", None)
        if cuda_us is None:
            cuda_us = getattr(evt, "self_cuda_time_total", 0.0)
        if not cuda_us:
            continue
        by_cat[categorize(evt.key)] += float(cuda_us)
    total = sum(by_cat.values())
    return {k: v / steps / 1000.0 for k, v in by_cat.items()}, total / steps / 1000.0


def _pseudo_loss(out):
    """一个覆盖主要输出的标量损失。

    只用于让 backward 走完整条反向图，不追求与真实损失数值一致——本脚本
    测的是算子耗时构成，不是损失值。
    """
    terms = []
    for name in ("embedding", "pre_norm_embedding", "embedding_map", "logits"):
        t = getattr(out, name, None)
        if isinstance(t, torch.Tensor):
            terms.append(t.float().pow(2).mean())
    recon = getattr(out, "reconstructions", None)
    if isinstance(recon, (list, tuple)):
        terms += [r.float().pow(2).mean() for r in recon if isinstance(r, torch.Tensor)]
    elif isinstance(recon, dict):
        terms += [r.float().pow(2).mean() for r in recon.values() if isinstance(r, torch.Tensor)]
    return sum(terms)


def wall_clock(model, batch, steps: int, warmup: int, backward: bool) -> float:
    """独立的墙钟计时，用来校验 profiler 的类别总和没有系统性偏差。"""
    import time
    for _ in range(warmup):
        out = model(**batch)
        if backward:
            _pseudo_loss(out).backward()
            model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        out = model(**batch)
        if backward:
            _pseudo_loss(out).backward()
            model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / steps * 1000.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/config_haidian_p10c_a800.yaml")
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--forward-only", action="store_true")
    p.add_argument("--gradient-checkpointing", choices=["on", "off", "config"],
                   default="config")
    p.add_argument("--fast-attention", choices=["on", "off", "config"],
                   default="config")
    # 四档隔离两个开关：off=全关, matmul_only / conv_only=各开一个, on=全开
    p.add_argument("--arm", required=True,
                   choices=["tf32_off", "matmul_only", "conv_only", "tf32_on"])
    p.add_argument("--output", default="")
    args = p.parse_args()

    from src.config import load_config
    cfg = load_config(args.config)
    if args.gradient_checkpointing != "config":
        cfg.model.gradient_checkpointing = args.gradient_checkpointing == "on"
    if args.fast_attention != "config":
        cfg.model.fast_attention = args.fast_attention == "on"

    device = torch.device("cuda:0")
    backward = not args.forward_only

    print(f"config           = {args.config}")
    print(f"space_dim={cfg.model.space_dim} time_dim={cfg.model.time_dim} "
          f"precision_dim={cfg.model.precision_dim} stem_dim={cfg.model.stem_dim}")
    print(f"num_blocks={cfg.model.num_blocks} num_heads={cfg.model.num_heads} "
          f"grad_ckpt={cfg.model.gradient_checkpointing} "
          f"fast_attn={cfg.model.fast_attention}")
    print(f"batch={cfg.data.batch_size} T={cfg.data.max_frames} "
          f"pass={'fwd+bwd' if backward else 'fwd'}\n")

    # 一个 arm 一个进程。TF32 是进程级全局状态，同进程内先后跑两档会互相
    # 污染：第一版把两档放在一个进程里，结果 elementwise 也「快」了 2.24x，
    # 而 TF32 根本作用不到 elementwise 算子——那是进程内的顺序效应，不是
    # TF32 的收益。这与 bench_accel_ladder 的口径一致（见文档 §2 第 1 条）。
    set_tf32(matmul=args.arm in ("tf32_on", "matmul_only"),
             conv=args.arm in ("tf32_on", "conv_only"))
    torch.manual_seed(42)
    batch = make_batch(cfg, device)
    torch.manual_seed(42)
    model = build(cfg, device)
    by_cat, total = run_profile(model, batch, args.steps, args.warmup, backward)
    wall = wall_clock(model, batch, args.steps, args.warmup, backward)

    payload = {
        "arm": args.arm,
        "config": args.config,
        "dims": {"space_dim": cfg.model.space_dim, "time_dim": cfg.model.time_dim,
                 "precision_dim": cfg.model.precision_dim,
                 "stem_dim": cfg.model.stem_dim,
                 "num_blocks": cfg.model.num_blocks,
                 "num_heads": cfg.model.num_heads,
                 "batch_size": cfg.data.batch_size,
                 "max_frames": cfg.data.max_frames,
                 "grad_ckpt": cfg.model.gradient_checkpointing,
                 "fast_attention": cfg.model.fast_attention},
        "pass": "fwd+bwd" if backward else "fwd",
        "by_cat": by_cat,
        "kernel_total_ms": total,
        "wall_ms": wall,
    }

    print(f"{'category':<20}{'ms':>10}{'share %':>10}")
    print("-" * 40)
    for c, v in sorted(by_cat.items(), key=lambda kv: -kv[1]):
        star = " *" if c in TF32_ELIGIBLE else ""
        print(f"{c + star:<20}{v:>10.2f}{v / max(total, 1e-9) * 100:>10.1f}")
    print("-" * 40)
    print(f"{'kernel total':<20}{total:>10.2f}")
    print(f"{'wall clock':<20}{wall:>10.2f}")

    if args.output:
        import json
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[saved] {args.output}")
    return


if __name__ == "__main__":
    main()
