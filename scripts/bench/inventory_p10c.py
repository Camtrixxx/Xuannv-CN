#!/usr/bin/env python3
"""审计 P10C manifest 引用文件与 GeoTIFF 元数据。"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import rasterio

from bench_utils import write_report
from src.config import load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--metadata-limit",
        type=int,
        default=0,
        help="0 表示扫描全部引用文件，正数表示每类最多扫描数量",
    )
    parser.add_argument("--output", required=True)
    return parser.parse_args()


def referenced_paths(cfg) -> tuple[dict[str, set[Path]], list[dict]]:
    with Path(cfg.data.manifest_path).open("r", encoding="utf-8") as file:
        records: list[dict] = json.load(file)
    data_root = Path(cfg.data.data_root)
    grouped: dict[str, set[Path]] = defaultdict(set)
    for record in records:
        for source in cfg.data.input_sources:
            for relative_path in record.get(source) or []:
                source_path = data_root / relative_path
                grouped[source].add(source_path)
                grouped[f"{source}_mask"].add(
                    source_path.with_name(f"{source_path.stem}_mask{source_path.suffix}")
                )
        for relative_path in record.get("worldcover") or record.get("osm_landcover") or []:
            grouped["landcover"].add(data_root / relative_path)
        patch_id = record["patch_id"]
        for task in cfg.data.semantic_seg_sources:
            grouped[f"semantic:{task}"].add(
                Path(cfg.data.supervised_label_roots[task]) / "masks" / f"{patch_id}.tif"
            )
    return grouped, records


def metadata_signature(path: Path) -> dict:
    started = time.perf_counter()
    try:
        stat = path.stat()
        with rasterio.open(path) as dataset:
            signature = {
                "driver": dataset.driver,
                "dtypes": list(dataset.dtypes),
                "shape": [dataset.count, dataset.height, dataset.width],
                "crs": dataset.crs.to_string() if dataset.crs else None,
                "transform": list(dataset.transform)[:6],
                "nodata": dataset.nodata,
                "descriptions": list(dataset.descriptions),
                "scales": list(dataset.scales),
                "offsets": list(dataset.offsets),
                "units": list(dataset.units),
                "tags": dataset.tags(),
                "block_shapes": [list(shape) for shape in dataset.block_shapes],
                "compression": str(dataset.compression),
                "interleaving": str(dataset.interleaving),
            }
        return {
            "path": str(path),
            "size": stat.st_size,
            "metadata": signature,
            "elapsed_seconds": time.perf_counter() - started,
        }
    except Exception as error:
        return {
            "path": str(path),
            "error": f"{type(error).__name__}: {error}",
            "elapsed_seconds": time.perf_counter() - started,
        }


def stable_signature(metadata: dict) -> str:
    return json.dumps(metadata, ensure_ascii=False, sort_keys=True)


def layout_signature(metadata: dict) -> str:
    """排除空间位置字段，识别真正影响读取与转换的存储布局差异。"""
    ignored = {"transform", "tags"}
    layout = {
        key: value
        for key, value in metadata.items()
        if key not in ignored
    }
    return stable_signature(layout)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    grouped, records = referenced_paths(cfg)
    selected: list[tuple[str, Path]] = []
    counts = {}
    for category, paths in sorted(grouped.items()):
        ordered = sorted(paths)
        counts[category] = len(ordered)
        if args.metadata_limit > 0:
            ordered = ordered[: args.metadata_limit]
        selected.extend((category, path) for path in ordered)

    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = list(executor.map(lambda item: metadata_signature(item[1]), selected))

    signatures: dict[str, Counter] = defaultdict(Counter)
    layout_signatures: dict[str, Counter] = defaultdict(Counter)
    examples: dict[str, dict[str, str]] = defaultdict(dict)
    layout_examples: dict[str, dict[str, str]] = defaultdict(dict)
    errors: list[dict] = []
    bytes_by_category: Counter = Counter()
    latency_by_category: dict[str, list[float]] = defaultdict(list)
    for (category, _), result in zip(selected, results):
        latency_by_category[category].append(result["elapsed_seconds"])
        if "error" in result:
            errors.append({"category": category, **result})
            continue
        bytes_by_category[category] += result["size"]
        signature = stable_signature(result["metadata"])
        layout = layout_signature(result["metadata"])
        signatures[category][signature] += 1
        layout_signatures[category][layout] += 1
        examples[category].setdefault(signature, result["path"])
        layout_examples[category].setdefault(layout, result["path"])

    categories = {}
    for category in sorted(grouped):
        category_signatures = []
        for signature, count in signatures[category].most_common(3):
            category_signatures.append({
                "count": count,
                "example": examples[category][signature],
                "metadata": json.loads(signature),
            })
        category_layouts = []
        for signature, count in layout_signatures[category].most_common():
            category_layouts.append({
                "count": count,
                "example": layout_examples[category][signature],
                "metadata": json.loads(signature),
            })
        latencies = latency_by_category[category]
        categories[category] = {
            "referenced_files": counts[category],
            "scanned_files": len(latencies),
            "scanned_bytes": bytes_by_category[category],
            "metadata_variant_count": len(signatures[category]),
            "metadata_variant_examples": category_signatures,
            "layout_variants": category_layouts,
            "read_latency_seconds": {
                "mean": sum(latencies) / len(latencies) if latencies else None,
                "max": max(latencies) if latencies else None,
            },
        }

    payload = {
        "config": args.config,
        "manifest": cfg.data.manifest_path,
        "patch_count": len(records),
        "metadata_limit_per_category": args.metadata_limit,
        "workers": args.workers,
        "elapsed_seconds": time.perf_counter() - started,
        "total_unique_references": sum(counts.values()),
        "categories": categories,
        "errors": errors,
    }
    output_path = write_report(payload, args.output)
    print(f"patches={len(records)} unique_files={sum(counts.values())}")
    print(f"scanned={len(selected)} errors={len(errors)} elapsed={payload['elapsed_seconds']:.1f}s")
    print(f"report={output_path}")


if __name__ == "__main__":
    main()
