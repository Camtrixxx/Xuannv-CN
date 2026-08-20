#!/usr/bin/env python3
"""将选定 P10C patch 原样暂存到本地文件系统，隔离 FUSE 影响。"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import yaml

from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-patches", type=int, default=None)
    parser.add_argument("--patch-list", default=None)
    return parser.parse_args()


def atomic_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size == source.stat().st_size:
        return
    temporary = target.with_suffix(target.suffix + f".part-{os.getpid()}")
    shutil.copy2(source, temporary)
    os.replace(temporary, target)


def select_records(records: list[dict], args: argparse.Namespace) -> list[dict]:
    if args.patch_list:
        requested = {value.strip() for value in args.patch_list.split(",") if value.strip()}
        records = [record for record in records if record["patch_id"] in requested]
        missing = requested - {record["patch_id"] for record in records}
        if missing:
            raise ValueError(f"manifest 中缺少 patch: {sorted(missing)}")
    if args.max_patches is not None:
        records = records[: args.max_patches]
    return records


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    source_root = Path(cfg.data.data_root)
    output_root = Path(args.output).resolve()
    local_data_root = output_root / "processed" / "haidian"
    local_stats_root = output_root / "statistics" / "haidian"
    with Path(cfg.data.manifest_path).open("r", encoding="utf-8") as file:
        records = select_records(json.load(file), args)
    if not args.patch_list and args.max_patches is None:
        if cfg.data.patch_list:
            configured = set(cfg.data.patch_list)
            records = [record for record in records if record["patch_id"] in configured]
        elif cfg.data.max_patches:
            records = records[: cfg.data.max_patches]

    paths: set[tuple[Path, Path]] = set()
    for record in records:
        for source in cfg.data.input_sources:
            for relative_path in record.get(source) or []:
                source_path = source_root / relative_path
                paths.add((source_path, local_data_root / relative_path))
                mask_path = source_path.with_name(
                    f"{source_path.stem}_mask{source_path.suffix}"
                )
                mask_relative = mask_path.relative_to(source_root)
                paths.add((mask_path, local_data_root / mask_relative))
        for relative_path in record.get("worldcover") or record.get("osm_landcover") or []:
            paths.add((source_root / relative_path, local_data_root / relative_path))
        patch_id = record["patch_id"]
        for task in cfg.data.semantic_seg_sources:
            source_path = (
                Path(cfg.data.supervised_label_roots[task])
                / "masks"
                / f"{patch_id}.tif"
            )
            relative_path = source_path.relative_to(source_root)
            paths.add((source_path, local_data_root / relative_path))

    started = time.perf_counter()
    copied_bytes = 0
    for index, (source, target) in enumerate(sorted(paths), start=1):
        atomic_copy(source, target)
        copied_bytes += source.stat().st_size
        if index % 1000 == 0 or index == len(paths):
            print(f"[{index:5d}/{len(paths)}] copied={copied_bytes / 1024**3:.2f} GiB")

    source_stats = Path(cfg.data.stats_dir)
    for source_path in source_stats.glob("*.json"):
        atomic_copy(source_path, local_stats_root / source_path.name)

    manifest_path = local_data_root / "manifest_subset.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    local_label_roots = {
        task: str(local_data_root / Path(path).relative_to(source_root))
        for task, path in cfg.data.supervised_label_roots.items()
    }
    local_config = {
        "_base_": str(Path(args.config).resolve()),
        "experiment": {"name": "bench_local_tiff"},
        "data": {
            "data_root": str(local_data_root),
            "manifest_path": str(manifest_path),
            "stats_dir": str(local_stats_root),
            "num_samples": len(records),
            "max_patches": None,
            "patch_list": None,
            "supervised_label_roots": local_label_roots,
        },
    }
    config_path = output_root / "config_local_tiff.yaml"
    config_path.write_text(
        yaml.safe_dump(local_config, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    report = {
        "patch_count": len(records),
        "file_count": len(paths),
        "copied_bytes": copied_bytes,
        "elapsed_seconds": time.perf_counter() - started,
        "config": str(config_path),
    }
    (output_root / "stage_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
