#!/usr/bin/env python3
"""DDP 端到端流水 benchmark，汇总每个 rank 的数据等待与 GPU 阶段。"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from bench_step import compute_bench_loss, resolve_amp_dtype
from bench_utils import MemoryStats, PhaseTimer, summarize, write_report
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
    parser.add_argument("--output", required=True)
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


def move_to_device(value, device: torch.device):
    if isinstance(value, torch.Tensor):
        return value.to(device, non_blocking=True)
    if isinstance(value, list) and value and isinstance(value[0], torch.Tensor):
        return [item.to(device, non_blocking=True) for item in value]
    return value


def run_rank(cfg, args: argparse.Namespace, local_rank: int, rank: int, world_size: int) -> dict:
    device = torch.device(f"cuda:{local_rank}")
    torch.cuda.set_device(device)
    dataset = build_dataset(cfg, args)
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=False,
        drop_last=False,
    )
    loader_kwargs = {
        "dataset": dataset,
        "batch_size": cfg.data.batch_size,
        "sampler": sampler,
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
        "drop_last": True,
        "collate_fn": multires_collate_fn if cfg.data.use_multires else None,
    }
    if args.workers > 0:
        loader_kwargs["prefetch_factor"] = args.prefetch_factor
    loader = DataLoader(**loader_kwargs)
    if len(loader) == 0:
        raise ValueError("每个 rank 的数据不足一个完整 batch")

    from src.models.model import AEFModel

    model = AEFModel(cfg).to(device).train()
    model = DistributedDataParallel(
        model,
        device_ids=[local_rank],
        find_unused_parameters=bool(cfg.training.find_unused_parameters),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.training.lr),
        weight_decay=float(cfg.training.weight_decay),
    )
    amp_dtype = resolve_amp_dtype(cfg)
    timer = PhaseTimer(device_type="cuda", sync=True)
    iterator = iter(loader)
    torch.cuda.reset_peak_memory_stats(device)

    for iteration in range(args.warmup + args.steps):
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
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        timer.add("loader_wait", loader_wait)
        if recording:
            timer.record_step()
        else:
            timer._current = {}

    return {
        "rank": rank,
        "local_rank": local_rank,
        "dataset_len": len(dataset),
        "loader_len": len(loader),
        "phases": timer.summary(skip_warmup=0),
        "steps_raw": timer.steps,
        "memory": MemoryStats.capture(device).as_dict(),
    }


def aggregate(results: list[dict]) -> dict:
    phase_names = results[0]["phases"].keys()
    rank_medians = {
        phase: [result["phases"][phase]["median"] for result in results]
        for phase in phase_names
    }
    per_step_max = {}
    for phase in phase_names:
        step_count = len(results[0]["steps_raw"])
        maxima = [
            max(result["steps_raw"][step][phase] for result in results)
            for step in range(step_count)
        ]
        per_step_max[phase] = summarize(maxima)
    return {
        "rank_medians": {
            phase: summarize(values) for phase, values in rank_medians.items()
        },
        "per_step_rank_max": per_step_max,
    }


def main() -> None:
    args = parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    dist.init_process_group("nccl")
    cfg = load_config(args.config)
    result = run_rank(cfg, args, local_rank, rank, world_size)
    gathered = [None] * world_size if rank == 0 else None
    dist.gather_object(result, gathered, dst=0)
    if rank == 0:
        payload = {
            "config": args.config,
            "dataset_format": args.dataset_format,
            "cache_root": args.cache_root,
            "world_size": world_size,
            "workers_per_rank": args.workers,
            "batch_size_per_rank": cfg.data.batch_size,
            "steps": args.steps,
            "warmup": args.warmup,
            "ranks": gathered,
            "aggregate": aggregate(gathered),
        }
        write_report(payload, args.output)
        loader = payload["aggregate"]["per_step_rank_max"]["loader_wait"]
        total = payload["aggregate"]["per_step_rank_max"]["total"]
        print(
            f"DDP benchmark 完成: loader_wait p50={loader['median']:.3f}s "
            f"p99={loader['p99']:.3f}s, step p50={total['median']:.3f}s"
        )
        print(f"报告已写入: {args.output}")
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
