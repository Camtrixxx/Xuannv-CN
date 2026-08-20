#!/usr/bin/env python3
"""单 GPU 端到端训练流水 benchmark，精确拆分 loader/H2D/GPU 阶段。"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.data import DataLoader

from bench_step import compute_bench_loss, resolve_amp_dtype
from bench_utils import MemoryStats, PhaseTimer, fmt_table, reset_memory_peak, write_report
from src.config import load_config
from src.data.builder import multires_collate_fn


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dataset-format",
        choices=("tiff", "per-file-numpy", "numpy"),
        default="tiff",
    )
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def build_dataset(cfg, args: argparse.Namespace):
    if args.dataset_format in {"numpy", "per-file-numpy"} and not args.cache_root:
        raise ValueError("NPY 格式必须提供 --cache-root")
    if args.dataset_format == "per-file-numpy":
        from src.data.p10c_per_file_numpy_dataset import P10CPerFileNumpyDataset

        return P10CPerFileNumpyDataset(cfg, args.cache_root, training=False)
    if args.dataset_format == "numpy":
        from src.data.p10c_numpy_dataset import P10CNumpyDataset

        return P10CNumpyDataset(cfg, args.cache_root, training=False)
    from src.data.p10c_dataset import P10CManifestDataset

    return P10CManifestDataset(cfg, training=False)


def build_loader(cfg, dataset, args: argparse.Namespace) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": cfg.data.batch_size,
        "shuffle": False,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
        "drop_last": True,
        "collate_fn": multires_collate_fn if cfg.data.use_multires else None,
    }
    if args.workers > 0:
        kwargs["prefetch_factor"] = args.prefetch_factor
    return DataLoader(**kwargs)


def move_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
        return [item.to(device, non_blocking=True) for item in value]
    return value


def run(cfg, args: argparse.Namespace) -> dict:
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dataset = build_dataset(cfg, args)
    loader = build_loader(cfg, dataset, args)
    if len(loader) == 0:
        raise ValueError("数据集不足一个完整 batch")

    from src.models.model import AEFModel

    model = AEFModel(cfg).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )
    amp_dtype = resolve_amp_dtype(cfg)
    timer = PhaseTimer(device_type="cuda", sync=True)
    iterator = iter(loader)
    reset_memory_peak(device)

    total_iterations = args.warmup + args.steps
    for iteration in range(total_iterations):
        recording = iteration >= args.warmup
        loader_started = time.perf_counter()
        try:
            cpu_batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            cpu_batch = next(iterator)
        loader_wait = time.perf_counter() - loader_started

        with timer.phase("h2d"):
            batch = {
                key: move_to_device(value, device)
                for key, value in cpu_batch.items()
            }
        with torch.autocast(
            device_type="cuda",
            dtype=amp_dtype or torch.float32,
            enabled=amp_dtype is not None,
        ):
            with timer.phase("forward"):
                output = model(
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
                loss = compute_bench_loss(cfg, output, batch)
        with timer.phase("backward"):
            loss.backward()
        with timer.phase("optimizer"):
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                float(getattr(cfg.training, "grad_clip_norm", 1.0)),
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        timer.add("loader_wait", loader_wait)
        if recording:
            step = timer.record_step()
            print(
                f"step={iteration - args.warmup:03d} total={step['total']:.3f}s "
                f"loader={step['loader_wait']:.3f}s gpu="
                f"{step['forward'] + step['loss'] + step['backward'] + step['optimizer']:.3f}s"
            )
        else:
            timer._current = {}

    return {
        "config": args.config,
        "dataset_format": args.dataset_format,
        "cache_root": args.cache_root,
        "dataset_len": len(dataset),
        "batch_size": cfg.data.batch_size,
        "num_workers": args.workers,
        "prefetch_factor": args.prefetch_factor if args.workers > 0 else None,
        "steps": args.steps,
        "warmup": args.warmup,
        "phases": timer.summary(skip_warmup=0),
        "memory": MemoryStats.capture(device).as_dict(),
        "loss_value": float(loss.detach()),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("需要 CUDA 设备")
    cfg = load_config(args.config)
    result = run(cfg, args)
    phases = result["phases"]
    rows = []
    total = phases["total"]["median"]
    for name in ("loader_wait", "h2d", "forward", "loss", "backward", "optimizer", "total"):
        values = phases[name]
        rows.append([
            name,
            f"{values['median'] * 1000:.1f}",
            f"{values['p90'] * 1000:.1f}",
            f"{values['p99'] * 1000:.1f}",
            "" if name == "total" else f"{values['median'] / total * 100:.1f}%",
        ])
    print(fmt_table(rows, ["阶段", "p50(ms)", "p90(ms)", "p99(ms)", "占比"]))
    if args.output:
        print(f"报告已写入: {write_report(result, args.output)}")


if __name__ == "__main__":
    main()
