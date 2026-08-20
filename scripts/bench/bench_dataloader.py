#!/usr/bin/env python3
"""可复现的数据集与 DataLoader 吞吐 benchmark。"""
from __future__ import annotations

import argparse
import copy
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch
from torch.utils.data import DataLoader

from bench_utils import fmt_table, summarize, write_report
from src.config import load_config
from src.data.builder import multires_collate_fn


try:
    sys.stdout.reconfigure(line_buffering=True)
except AttributeError:
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--dataset-format",
        choices=("tiff", "per-file-numpy", "numpy"),
        default="tiff",
    )
    parser.add_argument("--cache-root", default=None)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--workers", default="0,1,2,4,8")
    parser.add_argument("--batches", type=int, default=12)
    parser.add_argument("--warmup-batches", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--loader-timeout", type=float, default=120.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def build_dataset(cfg, dataset_format: str, cache_root: str | None):
    if dataset_format in {"numpy", "per-file-numpy"}:
        if not cache_root:
            raise ValueError("NPY 格式必须提供 --cache-root")
    if dataset_format == "per-file-numpy":
        from src.data.p10c_per_file_numpy_dataset import P10CPerFileNumpyDataset

        return P10CPerFileNumpyDataset(cfg, cache_root=cache_root, training=False)
    if dataset_format == "numpy":
        from src.data.p10c_numpy_dataset import P10CNumpyDataset

        return P10CNumpyDataset(cfg, cache_root=cache_root, training=False)

    from src.data.p10c_dataset import P10CManifestDataset

    return P10CManifestDataset(cfg, training=False)


def count_io_per_sample(dataset) -> dict[str, int]:
    """按首样本实际内容估算文件打开次数。"""
    record = dataset.records[0]
    detail: dict[str, int] = {}
    total = 0
    if dataset.__class__.__name__ == "P10CNumpyDataset":
        for source in dataset.input_sources:
            reads = 2 if record.get(source) else 0
            detail[f"input:{source}"] = reads
            total += reads
        detail["landcover"] = 1
        detail["semantic_labels"] = 1
        total += 2
    else:
        for source in dataset.input_sources:
            available = sum(
                bool(paths)
                for paths in dataset._files_by_month(record.get(source, [])).values()
            )
            reads = available * 2
            detail[f"input:{source}"] = reads
            total += reads
        detail["targets_reused"] = 0
        detail["landcover"] = 1
        detail["semantic_labels"] = len(dataset.semantic_tasks)
        total += 1 + len(dataset.semantic_tasks)
    detail["_total_file_opens"] = total
    return detail


def _timed_samples(dataset, indices: list[int]) -> list[float]:
    durations: list[float] = []
    for index in indices:
        started = time.perf_counter()
        dataset[index]
        durations.append(time.perf_counter() - started)
    return durations


def measure_single_sample(dataset, sample_count: int) -> dict:
    """非训练模式固定候选帧，确保两轮访问相同文件。"""
    indices = list(range(min(sample_count, len(dataset))))
    return {
        "first_pass": summarize(_timed_samples(dataset, indices)),
        "repeat_same_files": summarize(_timed_samples(dataset, indices)),
    }


def _build_loader(
    cfg,
    dataset,
    num_workers: int,
    prefetch_factor: int,
    seed: int,
    loader_timeout: float,
) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": cfg.data.batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": True,
        "drop_last": False,
        "persistent_workers": num_workers > 0,
        "collate_fn": multires_collate_fn if cfg.data.use_multires else None,
        "generator": torch.Generator().manual_seed(seed),
        "timeout": loader_timeout if num_workers > 0 else 0,
    }
    if num_workers > 0:
        kwargs["prefetch_factor"] = prefetch_factor
    return DataLoader(**kwargs)


def measure_loader_once(
    cfg,
    dataset,
    num_workers: int,
    batches: int,
    warmup_batches: int,
    prefetch_factor: int,
    seed: int,
    loader_timeout: float,
) -> dict:
    end_to_end_started = time.perf_counter()
    loader = _build_loader(
        cfg,
        dataset,
        num_workers,
        prefetch_factor,
        seed,
        loader_timeout,
    )
    iterator = iter(loader)
    first_started = time.perf_counter()
    try:
        first_batch_value = next(iterator)
    except StopIteration:
        return {"error": "dataset too small"}
    except RuntimeError as error:
        return {"error": f"first batch: {error}"}
    first_batch = time.perf_counter() - first_started

    warmup_samples = (
        len(first_batch_value["patch_id"]) if warmup_batches > 0 else 0
    )
    for _ in range(max(0, warmup_batches - 1)):
        try:
            warmup_batch = next(iterator)
            warmup_samples += len(warmup_batch["patch_id"])
        except StopIteration:
            break
        except RuntimeError as error:
            return {"error": f"warmup batch: {error}"}

    durations: list[float] = [first_batch] if warmup_batches == 0 else []
    samples = len(first_batch_value["patch_id"]) if warmup_batches == 0 else 0
    for _ in range(batches):
        started = time.perf_counter()
        try:
            batch = next(iterator)
        except StopIteration:
            break
        except RuntimeError as error:
            return {"error": f"measured batch: {error}"}
        durations.append(time.perf_counter() - started)
        samples += len(batch["patch_id"])
    total_seconds = sum(durations)
    end_to_end_seconds = time.perf_counter() - end_to_end_started
    end_to_end_samples = warmup_samples + samples
    del iterator, loader

    if not durations:
        return {"error": "no measured batches"}
    return {
        "first_batch_s": first_batch,
        "batch_latency_s": summarize(durations),
        "total_seconds": total_seconds,
        "samples": samples,
        "batches": len(durations),
        "samples_per_s": samples / total_seconds if total_seconds > 0 else 0.0,
        "startup_inclusive_seconds": end_to_end_seconds,
        "startup_inclusive_samples": end_to_end_samples,
        "startup_inclusive_samples_per_s": (
            end_to_end_samples / end_to_end_seconds
            if end_to_end_seconds > 0
            else 0.0
        ),
    }


def measure_loader(
    cfg,
    dataset,
    num_workers: int,
    batches: int,
    warmup_batches: int,
    repeats: int,
    prefetch_factor: int,
    seed: int,
    loader_timeout: float,
) -> dict:
    runs = [
        measure_loader_once(
            cfg,
            dataset,
            num_workers,
            batches,
            warmup_batches,
            prefetch_factor,
            seed + repeat,
            loader_timeout,
        )
        for repeat in range(repeats)
    ]
    valid = [run for run in runs if "error" not in run]
    if not valid:
        return {"num_workers": num_workers, "error": runs[0].get("error", "unknown")}
    return {
        "num_workers": num_workers,
        "prefetch_factor": prefetch_factor if num_workers > 0 else None,
        "runs": runs,
        "throughput_samples_per_s": summarize(
            [run["samples_per_s"] for run in valid]
        ),
        "startup_inclusive_samples_per_s": summarize(
            [run["startup_inclusive_samples_per_s"] for run in valid]
        ),
        "first_batch_s": summarize([run["first_batch_s"] for run in valid]),
        "run_median_batch_s": summarize(
            [run["batch_latency_s"]["median"] for run in valid]
        ),
    }


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dataset = build_dataset(cfg, args.dataset_format, args.cache_root)

    print("=" * 76)
    print("  Reproducible DataLoader Benchmark")
    print("=" * 76)
    print(f"  config       : {args.config}")
    print(f"  format       : {args.dataset_format}")
    print(f"  dataset len  : {len(dataset)}")
    print(f"  batch size   : {cfg.data.batch_size}")
    print(f"  repeats      : {args.repeats}")

    io_detail = count_io_per_sample(dataset)
    print("\n[1/3] 单样本文件打开规模")
    print(fmt_table(
        [[key, str(value)] for key, value in io_detail.items() if not key.startswith("_")],
        ["项目", "估算 open 次数"],
    ))
    print(f"  合计: {io_detail['_total_file_opens']} 次/sample")

    print(f"\n[2/3] 固定文件单样本延迟（{args.samples} samples）")
    sample_latency = measure_single_sample(dataset, args.samples)
    sample_rows = []
    for name, values in sample_latency.items():
        sample_rows.append([
            name,
            f"{values['median']:.3f}",
            f"{values['p90']:.3f}",
            f"{values['p99']:.3f}",
            f"{values['cv']:.2f}",
        ])
    print(fmt_table(sample_rows, ["轮次", "p50(s)", "p90(s)", "p99(s)", "CV"]))

    print("\n[3/3] worker 扫描")
    worker_results = []
    worker_rows = []
    payload = {
        "config": args.config,
        "dataset_format": args.dataset_format,
        "cache_root": args.cache_root,
        "batch_size": cfg.data.batch_size,
        "dataset_len": len(dataset),
        "settings": {
            "samples": args.samples,
            "batches": args.batches,
            "warmup_batches": args.warmup_batches,
            "repeats": args.repeats,
            "prefetch_factor": args.prefetch_factor,
            "loader_timeout": args.loader_timeout,
            "seed": args.seed,
        },
        "io_per_sample": io_detail,
        "sample_latency": sample_latency,
        "loader_scan": worker_results,
        "best": None,
    }
    for num_workers in [int(value) for value in args.workers.split(",") if value.strip()]:
        dataset_for_run = build_dataset(copy.deepcopy(cfg), args.dataset_format, args.cache_root)
        result = measure_loader(
            cfg,
            dataset_for_run,
            num_workers,
            args.batches,
            args.warmup_batches,
            args.repeats,
            args.prefetch_factor,
            args.seed,
            args.loader_timeout,
        )
        worker_results.append(result)
        if args.output:
            write_report(payload, args.output)
        if "error" in result:
            worker_rows.append([str(num_workers), "ERR", result["error"], "", ""])
            continue
        throughput = result["throughput_samples_per_s"]
        inclusive_throughput = result["startup_inclusive_samples_per_s"]
        latency = result["run_median_batch_s"]
        worker_rows.append([
            str(num_workers),
            f"{throughput['median']:.3f}",
            f"{inclusive_throughput['median']:.3f}",
            f"{latency['median']:.3f}",
            f"{throughput['cv']:.2f}",
        ])
        print(
            f"  workers={num_workers:<2} throughput={throughput['median']:.3f} "
            f"samples/s, inclusive={inclusive_throughput['median']:.3f} "
            f"samples/s, run-CV={throughput['cv']:.2f}"
        )
    print(fmt_table(
        worker_rows,
        ["workers", "稳态吞吐", "含启动吞吐", "batch p50(s)", "稳态CV"],
    ))

    valid = [result for result in worker_results if "error" not in result]
    best = max(
        valid,
        key=lambda result: result["startup_inclusive_samples_per_s"]["median"],
        default=None,
    )
    payload["best"] = best
    if args.output:
        print(f"\n报告已写入: {write_report(payload, args.output)}")


if __name__ == "__main__":
    main()
