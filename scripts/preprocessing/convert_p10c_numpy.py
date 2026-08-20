#!/usr/bin/env python3
"""将 P10C GeoTIFF 转为可回退、可校验的聚合 NPY 训练缓存。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import rasterio

from src.config import load_config
from src.data.p10c_dataset import P10C_INPUT_SOURCES


FORMAT_VERSION = "p10c_numpy_cache_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-patches", type=int, default=None)
    parser.add_argument("--patch-list", default=None, help="逗号分隔 patch id")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--source-sha256", action="store_true")
    parser.add_argument(
        "--checkpoint-every",
        type=int,
        default=10,
        help="每处理多少个 patch 原子更新一次中间 manifest",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_save(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with temporary_path.open("wb") as file:
        np.save(file, array, allow_pickle=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, path)


def json_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


def raster_metadata(dataset: rasterio.DatasetReader) -> dict:
    return {
        "driver": dataset.driver,
        "dtype": list(dataset.dtypes),
        "width": dataset.width,
        "height": dataset.height,
        "count": dataset.count,
        "crs_wkt": dataset.crs.to_wkt() if dataset.crs else None,
        "transform": list(dataset.transform)[:6],
        "bounds": list(dataset.bounds),
        "nodata": dataset.nodata,
        "nodatavals": list(dataset.nodatavals),
        "descriptions": list(dataset.descriptions),
        "scales": list(dataset.scales),
        "offsets": list(dataset.offsets),
        "units": list(dataset.units),
        "colorinterp": [str(value) for value in dataset.colorinterp],
        "mask_flags": [
            [str(value) for value in flags] for flags in dataset.mask_flag_enums
        ],
        "tags": dataset.tags(),
        "block_shapes": [list(shape) for shape in dataset.block_shapes],
    }


def read_raster(
    path: Path,
    output_size: int | None = None,
    nearest: bool = False,
) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as dataset:
        metadata = raster_metadata(dataset)
        if output_size is None or (dataset.height, dataset.width) == (output_size, output_size):
            values = dataset.read()
        else:
            resampling = (
                rasterio.enums.Resampling.nearest
                if nearest
                else rasterio.enums.Resampling.bilinear
            )
            values = dataset.read(
                out_shape=(dataset.count, output_size, output_size),
                resampling=resampling,
            )
        return values, metadata


def frame_record(
    data_root: Path,
    relative_path: str,
    source_sha256: bool,
) -> tuple[np.ndarray, np.ndarray, dict]:
    source_path = data_root / relative_path
    mask_path = source_path.with_name(f"{source_path.stem}_mask{source_path.suffix}")
    values, metadata = read_raster(source_path)
    mask_values, mask_metadata = read_raster(mask_path)
    mask = mask_values[0] > 0
    record = {
        "relative_path": relative_path,
        "source_size": source_path.stat().st_size,
        "source_mtime_ns": source_path.stat().st_mtime_ns,
        "mask_relative_path": str(mask_path.relative_to(data_root)),
        "mask_size": mask_path.stat().st_size,
        "metadata": metadata,
        "mask_metadata": mask_metadata,
    }
    if source_sha256:
        record["source_sha256"] = sha256_file(source_path)
        record["mask_sha256"] = sha256_file(mask_path)
    return values, mask, record


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=PROJECT_ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result.stdout.strip() if result.returncode == 0 else None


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


def convert_patch(
    record: dict,
    cfg,
    output_root: Path,
    overwrite: bool,
    source_sha256: bool,
) -> tuple[dict, dict]:
    patch_id = record["patch_id"]
    patch_dir = output_root / "patches" / patch_id
    patch_payload: dict[str, Any] = {"sources": {}}
    metadata_payload: dict[str, Any] = {"sources": {}}
    written_files: list[Path] = []

    for source in list(cfg.data.input_sources or P10C_INPUT_SOURCES):
        relative_paths = record.get(source) or []
        if not relative_paths:
            continue
        frame_values: list[np.ndarray] = []
        frame_masks: list[np.ndarray] = []
        frame_metadata: list[dict] = []
        for relative_path in relative_paths:
            values, mask, metadata = frame_record(
                Path(cfg.data.data_root),
                relative_path,
                source_sha256,
            )
            frame_values.append(values)
            frame_masks.append(mask)
            frame_metadata.append(metadata)

        values_path = patch_dir / f"{source}_values.npy"
        masks_path = patch_dir / f"{source}_masks.npy"
        if overwrite or not values_path.exists():
            atomic_save(np.stack(frame_values), values_path)
        if overwrite or not masks_path.exists():
            atomic_save(np.stack(frame_masks).astype(np.bool_), masks_path)
        written_files.extend((values_path, masks_path))
        patch_payload["sources"][source] = {
            "relative_paths": relative_paths,
            "values": str(values_path.relative_to(output_root)),
            "masks": str(masks_path.relative_to(output_root)),
        }
        metadata_payload["sources"][source] = frame_metadata

    landcover_paths = record.get("worldcover") or record.get("osm_landcover") or []
    if landcover_paths:
        landcover_path = Path(cfg.data.data_root) / landcover_paths[0]
        landcover, landcover_metadata = read_raster(landcover_path)
        cache_path = patch_dir / "landcover.npy"
        if overwrite or not cache_path.exists():
            atomic_save(landcover[0], cache_path)
        written_files.append(cache_path)
        patch_payload["landcover"] = str(cache_path.relative_to(output_root))
        metadata_payload["landcover"] = {
            "relative_path": landcover_paths[0],
            "source_size": landcover_path.stat().st_size,
            "metadata": landcover_metadata,
        }

    semantic_arrays: list[np.ndarray] = []
    semantic_metadata: list[dict] = []
    for task in cfg.data.semantic_seg_sources:
        root = Path(cfg.data.supervised_label_roots[task])
        path = root / "masks" / f"{patch_id}.tif"
        values, metadata = read_raster(
            path,
            output_size=int(cfg.model.common_spatial_size[0]),
            nearest=True,
        )
        semantic_arrays.append((values[0] > 0).astype(np.uint8))
        semantic_metadata.append({
            "task": task,
            "source_path": str(path),
            "source_size": path.stat().st_size,
            "metadata": metadata,
        })
    if semantic_arrays:
        cache_path = patch_dir / "semantic_labels.npy"
        if overwrite or not cache_path.exists():
            atomic_save(np.stack(semantic_arrays), cache_path)
        written_files.append(cache_path)
        patch_payload["semantic_labels"] = str(cache_path.relative_to(output_root))
        patch_payload["semantic_tasks"] = list(cfg.data.semantic_seg_sources)
        metadata_payload["semantic_labels"] = semantic_metadata

    patch_payload["files"] = {
        str(path.relative_to(output_root)): {
            "size": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in written_files
    }
    return patch_payload, metadata_payload


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    output_root = Path(args.output).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(cfg.data.manifest_path)
    with manifest_path.open("r", encoding="utf-8") as file:
        records = select_records(json.load(file), args)
    if not records:
        raise SystemExit("没有需要转换的 patch")

    cache_manifest = {
        "format_version": FORMAT_VERSION,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_manifest": str(manifest_path),
        "data_root": str(cfg.data.data_root),
        "git_commit": git_commit(),
        "semantic_tasks": list(cfg.data.semantic_seg_sources),
        "patches": {},
    }
    geospatial_metadata = {
        "format_version": FORMAT_VERSION,
        "patches": {},
    }
    started = time.perf_counter()
    for index, record in enumerate(records, start=1):
        patch_id = record["patch_id"]
        patch_started = time.perf_counter()
        patch_payload, metadata_payload = convert_patch(
            record,
            cfg,
            output_root,
            args.overwrite,
            args.source_sha256,
        )
        cache_manifest["patches"][patch_id] = patch_payload
        geospatial_metadata["patches"][patch_id] = metadata_payload
        should_checkpoint = (
            index % max(1, args.checkpoint_every) == 0
            or index == len(records)
        )
        if should_checkpoint:
            atomic_json(cache_manifest, output_root / "cache_manifest.json")
            atomic_json(geospatial_metadata, output_root / "geospatial_metadata.json")
        print(
            f"[{index:3d}/{len(records)}] {patch_id} "
            f"{time.perf_counter() - patch_started:.2f}s"
        )

    report = {
        "format_version": FORMAT_VERSION,
        "patch_count": len(records),
        "elapsed_seconds": time.perf_counter() - started,
        "cache_bytes": sum(
            path.stat().st_size for path in output_root.rglob("*.npy")
        ),
        "source_sha256_enabled": args.source_sha256,
    }
    atomic_json(json_value(report), output_root / "conversion_report.json")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
