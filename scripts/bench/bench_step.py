#!/usr/bin/env python3
"""单步训练 benchmark：模型前向/反向/优化器的精确分解.

与 bench_dataloader.py 互补——这里把数据固定在显存里反复用，
排除 I/O 干扰，测纯计算的天花板。两者对比即可定位瓶颈。

测量项:
  1. forward / loss / backward / optimizer 各阶段耗时（CUDA 同步后计时）
  2. 峰值显存，以及 gradient_checkpointing 开关的时间-显存权衡
  3. batch_size 扫描：找显存与吞吐的最优点
  4. AMP dtype 对比（bf16 / fp32）
  5. 参数量与理论算力占用

用法:
    CUDA_VISIBLE_DEVICES=1 python scripts/bench/bench_step.py \
        --config configs/config_haidian_p10c_a800.yaml \
        --steps 12 --output bench/step.json

    # batch size 扫描
    CUDA_VISIBLE_DEVICES=1 python scripts/bench/bench_step.py \
        --config configs/config_haidian_p10c_a800.yaml \
        --sweep-batch 1,2,3,4,6 --output bench/step_bs.json
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from bench_utils import (
    MemoryStats,
    PhaseTimer,
    count_parameters,
    cuda_sync,
    fmt_table,
    reset_memory_peak,
    write_report,
)
from src.config import load_config


# 行缓冲输出：benchmark 常在后台运行，需要日志实时可见
try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument(
        "--dataset-format",
        choices=("tiff", "per-file-numpy", "numpy"),
        default="tiff",
    )
    p.add_argument("--cache-root", default=None)
    p.add_argument("--steps", type=int, default=12, help="测量步数（前 2 步作预热丢弃）")
    p.add_argument("--warmup", type=int, default=3, help="预热步数")
    p.add_argument(
        "--sweep-batch",
        type=str,
        default=None,
        help="batch_size 扫描列表，逗号分隔；给出时忽略 --steps 的单点测量",
    )
    p.add_argument(
        "--sweep-checkpointing",
        action="store_true",
        help="对比 gradient_checkpointing 开/关",
    )
    p.add_argument(
        "--sweep-dtype",
        action="store_true",
        help="对比 bfloat16 / float32",
    )
    p.add_argument("--output", type=str, default=None)
    return p.parse_args()


def fetch_real_batch(cfg, device: torch.device, batch_size: int) -> dict:
    """从真实 Dataset 取一个 batch 并常驻显存。

    刻意不用手工合成张量：字段名/形状/dtype 的契约由 dataset 与
    collate_fn 保证，手写容易出现难以察觉的偏差。取一次真实数据后
    固定复用，同样达到了排除 I/O 抖动的目的。
    """
    from torch.utils.data import DataLoader

    from src.data.builder import multires_collate_fn

    if cfg.data.dataset_type == "p10c_numpy_per_file":
        from src.data.p10c_per_file_numpy_dataset import P10CPerFileNumpyDataset

        dataset = P10CPerFileNumpyDataset(
            cfg,
            cache_root=cfg.data.numpy_cache_root,
            training=False,
        )
    elif cfg.data.dataset_type == "p10c_numpy":
        from src.data.p10c_numpy_dataset import P10CNumpyDataset

        dataset = P10CNumpyDataset(
            cfg,
            cache_root=cfg.data.numpy_cache_root,
            training=False,
        )
    else:
        from src.data.p10c_dataset import P10CManifestDataset

        dataset = P10CManifestDataset(cfg, training=False)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=multires_collate_fn if cfg.data.use_multires else None,
    )
    batch = next(iter(loader))

    def to_dev(v):
        if isinstance(v, torch.Tensor):
            return v.to(device, non_blocking=True)
        if isinstance(v, list) and v and isinstance(v[0], torch.Tensor):
            return [x.to(device, non_blocking=True) for x in v]
        return v

    return {k: to_dev(v) for k, v in batch.items()}


def build_model(cfg, device: torch.device):
    from src.models.model import AEFModel

    model = AEFModel(cfg).to(device)
    model.train()
    return model


def run_steps(
    cfg,
    model,
    batch: dict,
    device: torch.device,
    steps: int,
    warmup: int,
    amp_dtype: torch.dtype | None,
) -> dict:
    """反复跑 forward/backward/step，分阶段计时。

    每阶段前后 cuda_sync，所以 fwd/bwd 的数字是真实 GPU 占用，
    不会像未同步计时那样把前向的开销记到反向头上。
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )
    timer = PhaseTimer(device_type=device.type)
    amp_enabled = amp_dtype is not None
    grad_clip = float(getattr(cfg.training, "grad_clip_norm", 1.0))

    reset_memory_peak(device)
    for i in range(steps + warmup):
        recording = i >= warmup
        with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32,
                            enabled=amp_enabled):
            with timer.phase("forward"):
                out = model(
                    source_frames=batch["source_frames"],
                    source_timestamps_ms=batch["source_timestamps_ms"],
                    source_frame_mask=batch["source_frame_mask"],
                    source_input_mask=batch["source_input_mask"],
                    source_type_ids=batch["source_type_ids"],
                    valid_start_ms=batch["valid_start_ms"],
                    valid_end_ms=batch["valid_end_ms"],
                    target_relative_time=batch["target_relative_time"],
                    target_metadata=batch["target_metadata"],
                    target_loss_type=batch.get("target_loss_type"),
                    target_source_idx=batch.get("target_source_idx"),
                    target_valid_start_ms=batch.get("target_valid_start_ms"),
                    target_valid_end_ms=batch.get("target_valid_end_ms"),
                )
            with timer.phase("loss"):
                loss = compute_bench_loss(cfg, out, batch)

        with timer.phase("backward"):
            loss.backward()

        with timer.phase("optimizer"):
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if recording:
            timer.record_step()
        else:
            timer._current = {}

    mem = MemoryStats.capture(device)
    return {
        "phases": timer.summary(skip_warmup=0),
        "memory": mem.as_dict(),
        "loss_value": float(loss.detach()),
    }


def compute_bench_loss(cfg, out, batch) -> torch.Tensor:
    """重建损失 + 语义分割损失，复用训练主路径的同一实现。

    不复刻 trainer 里全部 20 余项损失（当前配置中多数权重为 0），只保留
    真正启用的两项，避免 benchmark 因无关分支产生偏差。权重取配置的
    终值，不套 warmup 系数——benchmark 关心的是算力，不是收敛曲线。
    """
    import torch.nn.functional as F

    from src.training.loops import compute_recon_loss

    recon = compute_recon_loss(
        out.reconstructions,
        batch["target_images"],
        batch["target_mask"],
        batch.get("target_loss_type"),
        cfg.data.num_classes,
        recon_mask=batch.get("recon_mask"),
        source_recon_weights=list(getattr(cfg.training, "source_recon_weights", None) or [])
        or None,
    )
    total = float(getattr(cfg.training, "reconstruction_weight", 1.0)) * recon

    sem_w = float(getattr(cfg.training, "semantic_seg_weight", 0.0))
    sem_labels = batch.get("semantic_labels")
    if sem_w > 0 and out.semantic_seg_logits is not None and sem_labels is not None \
            and sem_labels.shape[1] > 0:
        sem_logits = out.semantic_seg_logits.float()
        task_names = list(cfg.data.semantic_seg_sources)
        pos_map = getattr(cfg.training, "semantic_seg_pos_weights", {}) or {}
        pos_weights = torch.tensor(
            [pos_map.get(name, 1.0) for name in task_names],
            device=sem_logits.device,
        ).view(1, -1, 1, 1)
        if sem_logits.shape[-2:] != sem_labels.shape[-2:]:
            sem_logits = F.interpolate(
                sem_logits, size=sem_labels.shape[-2:], mode="bilinear", align_corners=False
            )
        total = total + sem_w * F.binary_cross_entropy_with_logits(
            sem_logits, sem_labels.float(), pos_weight=pos_weights
        )
    return total


def phase_rows(phases: dict) -> list[list[str]]:
    order = ["forward", "loss", "backward", "optimizer", "total"]
    total_med = phases.get("total", {}).get("median", 0.0) or 1e-9
    rows = []
    for name in order:
        if name not in phases:
            continue
        st = phases[name]
        share = "" if name == "total" else f"{st['median'] / total_med * 100:5.1f}%"
        rows.append([
            name,
            f"{st['median']*1000:.1f}",
            f"{st['mean']*1000:.1f}",
            f"{st['p90']*1000:.1f}",
            share,
        ])
    return rows


def single_point(cfg, args, device) -> dict:
    amp_dtype = resolve_amp_dtype(cfg)
    batch = fetch_real_batch(cfg, device, cfg.data.batch_size)
    model = build_model(cfg, device)
    params = count_parameters(model)
    print(f"  参数量: total={params['total']/1e6:.2f}M "
          f"trainable={params['trainable']/1e6:.2f}M")
    print(f"  amp: {amp_dtype}  gradient_checkpointing: "
          f"{getattr(cfg.model, 'gradient_checkpointing', False)}")
    print()

    result = run_steps(cfg, model, batch, device, args.steps, args.warmup, amp_dtype)
    print(fmt_table(phase_rows(result["phases"]),
                    ["阶段", "中位数(ms)", "均值(ms)", "p90(ms)", "占比"]))
    print()
    mem = result["memory"]
    print(f"  峰值显存: allocated={mem['max_allocated_gib']:.2f} GiB  "
          f"reserved={mem['max_reserved_gib']:.2f} GiB")
    step_med = result["phases"]["total"]["median"]
    print(f"  单步耗时: {step_med*1000:.1f} ms  "
          f"→ {cfg.data.batch_size / step_med:.2f} samples/s/GPU")
    result["params"] = params
    result["batch_size"] = cfg.data.batch_size
    return result


def resolve_amp_dtype(cfg) -> torch.dtype | None:
    if not getattr(cfg.training, "amp", False):
        return None
    name = str(getattr(cfg.training, "amp_dtype", "bfloat16")).lower()
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": None,
        "fp32": None,
    }
    if name not in mapping:
        raise ValueError(f"不支持的 amp_dtype: {name}")
    return mapping[name]


def sweep_batch(cfg, args, device, sizes: list[int]) -> list[dict]:
    amp_dtype = resolve_amp_dtype(cfg)
    results = []
    for bs in sizes:
        torch.cuda.empty_cache()
        try:
            batch = fetch_real_batch(cfg, device, bs)
            model = build_model(cfg, device)
            r = run_steps(cfg, model, batch, device, args.steps, args.warmup, amp_dtype)
            step = r["phases"]["total"]["median"]
            results.append({
                "batch_size": bs,
                "step_ms": round(step * 1000, 1),
                "samples_per_s": round(bs / step, 2),
                "max_allocated_gib": r["memory"]["max_allocated_gib"],
                "phases": r["phases"],
            })
            print(f"  bs={bs:2d}  step={step*1000:7.1f} ms  "
                  f"{bs/step:6.2f} samples/s  "
                  f"peak={r['memory']['max_allocated_gib']:5.2f} GiB")
            del model, batch, r
        except torch.cuda.OutOfMemoryError:
            print(f"  bs={bs:2d}  OOM")
            results.append({"batch_size": bs, "oom": True})
            torch.cuda.empty_cache()
            break
    return results


def sweep_flag(cfg, args, device, attr: str, values: list, label: str) -> list[dict]:
    """通用开关扫描：改 cfg 上的某个属性，重测。"""
    amp_dtype_orig = resolve_amp_dtype(cfg)
    results = []
    for val in values:
        torch.cuda.empty_cache()
        cfg_v = copy.deepcopy(cfg)
        target = cfg_v.model if hasattr(cfg_v.model, attr) else cfg_v.training
        setattr(target, attr, val)
        amp_dtype = resolve_amp_dtype(cfg_v) if attr.startswith("amp") else amp_dtype_orig
        try:
            batch = fetch_real_batch(cfg_v, device, cfg_v.data.batch_size)
            model = build_model(cfg_v, device)
            r = run_steps(cfg_v, model, batch, device, args.steps, args.warmup, amp_dtype)
            step = r["phases"]["total"]["median"]
            results.append({
                label: str(val),
                "step_ms": round(step * 1000, 1),
                "max_allocated_gib": r["memory"]["max_allocated_gib"],
            })
            print(f"  {label}={str(val):>10}  step={step*1000:7.1f} ms  "
                  f"peak={r['memory']['max_allocated_gib']:5.2f} GiB")
            del model, batch, r
        except torch.cuda.OutOfMemoryError:
            print(f"  {label}={str(val):>10}  OOM")
            results.append({label: str(val), "oom": True})
            torch.cuda.empty_cache()
    return results


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.dataset_format in {"numpy", "per-file-numpy"}:
        if not args.cache_root:
            raise SystemExit("NPY 格式必须提供 --cache-root")
        cfg.data.dataset_type = (
            "p10c_numpy_per_file"
            if args.dataset_format == "per-file-numpy"
            else "p10c_numpy"
        )
        cfg.data.numpy_cache_root = args.cache_root
    torch.manual_seed(0)
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 设备")
    device = torch.device("cuda:0")

    print("=" * 72)
    print("  Single-Step Benchmark (数据常驻显存，排除 I/O)")
    print("=" * 72)
    print(f"  config : {args.config}")
    print(f"  device : {torch.cuda.get_device_name(0)}")
    print(f"  steps  : {args.steps} (+{args.warmup} warmup)")
    print()

    payload: dict = {"config": args.config, "steps": args.steps}

    if args.sweep_batch:
        sizes = [int(x) for x in args.sweep_batch.split(",") if x.strip()]
        print("[batch_size 扫描]")
        payload["sweep_batch"] = sweep_batch(cfg, args, device, sizes)
    else:
        print("[单点测量]")
        payload["single"] = single_point(cfg, args, device)

    if args.sweep_checkpointing:
        print("\n[gradient_checkpointing 对比]")
        payload["sweep_checkpointing"] = sweep_flag(
            cfg, args, device, "gradient_checkpointing", [True, False], "ckpt"
        )

    if args.sweep_dtype:
        print("\n[amp dtype 对比]")
        payload["sweep_dtype"] = sweep_flag(
            cfg, args, device, "amp_dtype", ["bfloat16", "float32"], "dtype"
        )

    if args.output:
        print(f"\n报告已写入: {write_report(payload, args.output)}")


if __name__ == "__main__":
    main()
