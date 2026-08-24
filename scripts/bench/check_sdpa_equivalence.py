#!/usr/bin/env python3
"""SDPA 与手写 attention 的数值等价性检查。

替换 attention 实现属于「不应改变模型语义」的加速项，因此必须先证明
两条分支在相同权重、相同输入下输出一致，再谈性能收益。

本项目对数值比一般模型更敏感：`skip_l2_norm_training=True` 时反坍缩损失
在 pre-norm 欧氏空间计算，vMF bottleneck 的 kappa 高达 2000，都会放大
前向的微小差异。所以这里除了比对 operator 级输出，还比对整模型 forward。

重点覆盖 TimeOperator 的 frame_mask 语义：
  - 常规部分有效帧
  - 全有效帧
  - 存在「整行 key 全无效」的样本（原实现靠 -inf 行置 0 兜底，
    SDPA 分支靠 mask 构造阶段放开全部 key）

用法:
    /home/heyuhang/miniconda3/envs/hyh-dl/bin/python \
        scripts/bench/check_sdpa_equivalence.py --config configs/config_haidian_p10c_a800.yaml
"""
from __future__ import annotations

import argparse
import copy
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import load_config
from src.models.blocks import SpaceOperator, TimeOperator


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=None, help="给出时额外做整模型 forward 比对")
    p.add_argument("--tol", type=float, default=1e-5, help="fp32 下的最大允许绝对差")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def max_abs_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.double() - b.double()).abs().max().item()


def clone_with_fast(module: torch.nn.Module, fast: bool) -> torch.nn.Module:
    """深拷贝模块并切换 fast_attention，保证权重完全一致。"""
    out = copy.deepcopy(module)
    out.fast_attention = fast
    return out


def check_space_operator(device: torch.device, tol: float) -> list[tuple[str, float, bool]]:
    results = []
    torch.manual_seed(0)
    dim, heads = 512, 8
    op = SpaceOperator(dim, heads).to(device).eval()
    slow = clone_with_fast(op, False)
    fast = clone_with_fast(op, True)

    # [B, T, C, H, W]，H*W 取 64 对应 space path 的 1/16L
    x = torch.randn(2, 3, dim, 8, 8, device=device)
    with torch.no_grad():
        d = max_abs_diff(slow(x), fast(x))
    results.append(("SpaceOperator", d, d <= tol))
    return results


def check_time_operator(device: torch.device, tol: float) -> list[tuple[str, float, bool]]:
    results = []
    torch.manual_seed(0)
    dim, heads = 256, 8
    op = TimeOperator(dim, heads).to(device).eval()
    slow = clone_with_fast(op, False)
    fast = clone_with_fast(op, True)

    B, T, H, W = 2, 6, 4, 4
    x = torch.randn(B, T, dim, H, W, device=device)
    ts = torch.arange(T, device=device, dtype=torch.float32).repeat(B, 1) * 86400_000.0

    cases: dict[str, torch.Tensor | None] = {}
    cases["mask=None"] = None
    cases["mask=all_valid"] = torch.ones(B, T, dtype=torch.bool, device=device)
    partial = torch.ones(B, T, dtype=torch.bool, device=device)
    partial[:, 4:] = False  # 尾部两帧为 padding，模拟 month dropout
    cases["mask=partial"] = partial
    # 关键边界：sample 1 完全没有有效帧
    empty_row = torch.ones(B, T, dtype=torch.bool, device=device)
    empty_row[1, :] = False
    cases["mask=one_sample_all_invalid"] = empty_row

    for name, mask in cases.items():
        with torch.no_grad():
            out_slow = slow(x, ts, mask)
            out_fast = fast(x, ts, mask)
        d = max_abs_diff(out_slow, out_fast)
        finite = bool(torch.isfinite(out_fast).all())
        results.append((f"TimeOperator[{name}]", d, d <= tol and finite))
        if not finite:
            print(f"  !! SDPA 分支在 {name} 下产生了 NaN/Inf")
    return results


def check_full_model(cfg_path: str, device: torch.device, tol: float) -> list[tuple[str, float, bool]]:
    """整模型 forward 比对，包含 bottleneck 与重建头。"""
    from src.models.model import AEFModel

    results = []
    cfg = load_config(cfg_path)
    # 关掉 checkpoint 以免 eval 下路径不一致；关掉 compile 无关此处
    cfg.model.gradient_checkpointing = False

    torch.manual_seed(0)
    cfg.model.fast_attention = False
    slow = AEFModel(cfg).to(device).eval()
    fast = copy.deepcopy(slow)
    # 直接切换已构造好的 operator 开关，确保权重逐字节相同
    n_switched = 0
    for mod in fast.modules():
        if isinstance(mod, (SpaceOperator, TimeOperator)):
            mod.fast_attention = True
            n_switched += 1
    print(f"  切换 {n_switched} 个 attention operator 到 SDPA")

    m, d_cfg = cfg.model, cfg.data
    B = 2
    sizes = d_cfg.source_image_sizes or {}
    frames = []
    for src in d_cfg.input_sources:
        ch = d_cfg.source_channels[src]
        hw = sizes.get(src, d_cfg.image_size)
        frames.append(torch.randn(B, d_cfg.max_frames, ch, hw, hw, device=device))

    T = d_cfg.max_frames
    S = len(d_cfg.input_sources)
    n_tgt = d_cfg.num_target_sources
    ts = torch.arange(T, device=device, dtype=torch.float32).repeat(B, 1) * 2.6e9
    frame_mask = torch.ones(B, S, T, dtype=torch.bool, device=device)
    frame_mask[0, :, T - 1:] = False  # 引入 padding 帧
    input_mask = torch.ones(B, S, dtype=torch.bool, device=device)

    kwargs = dict(
        source_frames=frames,
        source_timestamps_ms=ts.unsqueeze(1).repeat(1, S, 1),
        source_frame_mask=frame_mask,
        source_input_mask=input_mask,
        source_type_ids=torch.arange(S, device=device).repeat(B, 1),
        valid_start_ms=torch.zeros(B, device=device),
        valid_end_ms=torch.full((B,), T * 2.6e9, device=device),
        target_relative_time=torch.zeros(B, n_tgt, device=device),
        target_metadata=torch.zeros(B, n_tgt, m.metadata_dim, device=device),
    )
    # VMFBottleneck 在 eval 下会注入 vMF 随机噪声，两次 forward 会消耗不同的
    # RNG 状态。必须在每次 forward 前重置种子，否则噪声差异会掩盖 attention
    # 的真实差异（表现为 pre_norm_* 通过、embedding/reconstructions 失败）。
    with torch.no_grad():
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        out_slow = slow(**kwargs)
        torch.manual_seed(1234)
        torch.cuda.manual_seed_all(1234)
        out_fast = fast(**kwargs)

    # forward 返回 AEFOutput dataclass；逐字段比对所有 Tensor 与 Tensor 列表
    import dataclasses

    for field in dataclasses.fields(out_slow):
        a = getattr(out_slow, field.name)
        b = getattr(out_fast, field.name)
        if isinstance(a, torch.Tensor):
            d = max_abs_diff(a, b)
            ok = d <= tol and bool(torch.isfinite(b).all())
            results.append((f"AEFOutput.{field.name}", d, ok))
        elif isinstance(a, list) and a and isinstance(a[0], torch.Tensor):
            worst = max(max_abs_diff(x, y) for x, y in zip(a, b))
            ok = worst <= tol and all(bool(torch.isfinite(y).all()) for y in b)
            results.append((f"AEFOutput.{field.name}[{len(a)}]", worst, ok))
    return results


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 才能测 SDPA kernel")
    device = torch.device("cuda:0")
    # 等价性检查必须在纯 fp32 下做：TF32 会把 mantissa 截到 10 位，
    # 掩盖或放大两条分支的真实差异。
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.manual_seed(args.seed)

    all_results: list[tuple[str, float, bool]] = []

    print("=" * 68)
    print("SDPA 等价性检查 (fp32, TF32 关闭)")
    print("=" * 68)

    print("\n[1] Operator 级")
    all_results += check_space_operator(device, args.tol)
    all_results += check_time_operator(device, args.tol)

    if args.config:
        print("\n[2] 整模型 forward")
        all_results += check_full_model(args.config, device, args.tol)

    print("\n" + "=" * 68)
    print(f"{'检查项':<44}{'max|diff|':>14}{'结果':>8}")
    print("-" * 68)
    for name, diff, ok in all_results:
        print(f"{name:<44}{diff:>14.3e}{'PASS' if ok else 'FAIL':>8}")
    print("=" * 68)

    n_fail = sum(1 for _, _, ok in all_results if not ok)
    if n_fail:
        print(f"\n{n_fail} 项超过容差 {args.tol:.1e}，不建议启用 fast_attention。")
        raise SystemExit(1)
    print(f"\n全部 {len(all_results)} 项通过，容差 {args.tol:.1e}。")


if __name__ == "__main__":
    main()
