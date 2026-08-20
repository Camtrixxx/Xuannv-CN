#!/usr/bin/env python3
"""生成保持 TIFF 文件粒度的 NPY 对照缓存。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import rasterio

from scripts.preprocessing.convert_p10c_numpy import atomic_json, atomic_save, raster_metadata
from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read(path: Path, output_size: int | None = None) -> tuple[np.ndarray, dict]:
    with rasterio.open(path) as dataset:
        metadata = raster_metadata(dataset)
        if output_size is None or (dataset.height, dataset.width) == (output_size, output_size):
            values = dataset.read()
        else:
            values = dataset.read(
                out_shape=(dataset.count, output_size, output_size),
                resampling=rasterio.enums.Resampling.nearest,
            )
        return values, metadata


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    source_root = Path(cfg.data.data_root)
    output_root = Path(args.output).resolve()
    with Path(cfg.data.manifest_path).open("r", encoding="utf-8") as file:
        records: list[dict] = json.load(file)
    if cfg.data.patch_list:
        selected = set(cfg.data.patch_list)
        records = [record for record in records if record["patch_id"] in selected]
    elif cfg.data.max_patches:
        records = records[: cfg.data.max_patches]

    data_paths: set[str] = set()
    for record in records:
        for source in cfg.data.input_sources:
            for relative_path in record.get(source) or []:
                data_paths.add(relative_path)
                path = Path(relative_path)
                data_paths.add(str(path.with_name(f"{path.stem}_mask{path.suffix}")))
        data_paths.update(record.get("worldcover") or record.get("osm_landcover") or [])

    metadata_payload: dict[str, dict] = {}
    started = time.perf_counter()
    for index, relative_path in enumerate(sorted(data_paths), start=1):
        source_path = source_root / relative_path
        values, metadata = read(source_path)
        if source_path.stem.endswith("_mask"):
            values = (values[0] > 0).astype(np.bool_)
        elif "labels/osm_landcover" in relative_path:
            values = values[0]
        target_path = output_root / "data" / Path(relative_path).with_suffix(".npy")
        if args.overwrite or not target_path.exists():
            atomic_save(values, target_path)
        metadata_payload[f"data:{relative_path}"] = metadata
        if index % 100 == 0 or index == len(data_paths):
            print(f"[data {index:5d}/{len(data_paths)}]")

    semantic_count = 0
    for record in records:
        patch_id = record["patch_id"]
        for task in cfg.data.semantic_seg_sources:
            source_path = (
                Path(cfg.data.supervised_label_roots[task])
                / "masks"
                / f"{patch_id}.tif"
            )
            values, metadata = read(
                source_path,
                output_size=int(cfg.model.common_spatial_size[0]),
            )
            target_path = output_root / "semantic" / task / f"{patch_id}.npy"
            if args.overwrite or not target_path.exists():
                atomic_save((values[0] > 0).astype(np.uint8), target_path)
            metadata_payload[f"semantic:{task}:{patch_id}"] = metadata
            semantic_count += 1

    cache_manifest = {
        "format_version": "p10c_per_file_numpy_v1",
        "source_config": str(Path(args.config).resolve()),
        "patch_ids": [record["patch_id"] for record in records],
        "data_file_count": len(data_paths),
        "semantic_file_count": semantic_count,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json(cache_manifest, output_root / "cache_manifest.json")
    atomic_json(
        {"format_version": "p10c_per_file_numpy_v1", "files": metadata_payload},
        output_root / "geospatial_metadata.json",
    )
    print(json.dumps(cache_manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
