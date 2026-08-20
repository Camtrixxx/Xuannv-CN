#!/usr/bin/env python3
"""逐字段验证 TIFF 与聚合 NPY Dataset 输出完全一致。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.config import load_config
from src.data.p10c_dataset import P10CManifestDataset
from src.data.p10c_numpy_dataset import P10CNumpyDataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--cache-root", required=True)
    parser.add_argument("--layout", choices=("aggregate", "per-file"), default="aggregate")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def compare(left, right, path: str, differences: list[dict]) -> None:
    if isinstance(left, torch.Tensor):
        if left.dtype != right.dtype or left.shape != right.shape:
            differences.append({
                "path": path,
                "left_dtype": str(left.dtype),
                "right_dtype": str(right.dtype),
                "left_shape": list(left.shape),
                "right_shape": list(right.shape),
            })
            return
        if left.is_floating_point():
            equal_mask = torch.isclose(
                left,
                right,
                rtol=0.0,
                atol=0.0,
                equal_nan=True,
            )
            tensors_equal = bool(equal_mask.all())
        else:
            equal_mask = left == right
            tensors_equal = torch.equal(left, right)
        if not tensors_equal:
            finite = torch.isfinite(left) & torch.isfinite(right)
            max_absolute_error = (
                (left[finite] - right[finite]).abs().max().item()
                if finite.any()
                else None
            )
            differences.append({
                "path": path,
                "max_absolute_error": max_absolute_error,
                "different_values": int((~equal_mask).sum()),
            })
        return
    if isinstance(left, list):
        if len(left) != len(right):
            differences.append({"path": path, "left_len": len(left), "right_len": len(right)})
            return
        for index, (left_value, right_value) in enumerate(zip(left, right)):
            compare(left_value, right_value, f"{path}[{index}]", differences)
        return
    if left != right:
        differences.append({"path": path, "left": left, "right": right})


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    with (Path(args.cache_root) / "cache_manifest.json").open(
        "r", encoding="utf-8"
    ) as file:
        cache_manifest = json.load(file)
    patch_ids = (
        list(cache_manifest["patches"])
        if args.layout == "aggregate"
        else list(cache_manifest["patch_ids"])
    )
    cfg.data.patch_list = patch_ids
    cfg.data.max_patches = None
    tiff_dataset = P10CManifestDataset(cfg, training=False)
    if args.layout == "aggregate":
        numpy_dataset = P10CNumpyDataset(cfg, args.cache_root, training=False)
    else:
        from src.data.p10c_per_file_numpy_dataset import P10CPerFileNumpyDataset

        numpy_dataset = P10CPerFileNumpyDataset(cfg, args.cache_root, training=False)
    count = len(numpy_dataset) if args.samples is None else min(args.samples, len(numpy_dataset))
    differences: list[dict] = []
    checked = []
    for index in range(count):
        tiff_sample = tiff_dataset[index]
        numpy_sample = numpy_dataset[index]
        if tiff_sample.keys() != numpy_sample.keys():
            differences.append({
                "path": f"sample[{index}].keys",
                "left": sorted(tiff_sample),
                "right": sorted(numpy_sample),
            })
            continue
        for key in tiff_sample:
            compare(
                tiff_sample[key],
                numpy_sample[key],
                f"sample[{index}].{key}",
                differences,
            )
        checked.append(tiff_sample["patch_id"])
        print(f"[{index + 1:3d}/{count}] {tiff_sample['patch_id']}")

    payload = {
        "config": args.config,
        "cache_root": args.cache_root,
        "layout": args.layout,
        "checked_patches": checked,
        "difference_count": len(differences),
        "differences": differences,
        "passed": not differences,
    }
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    if differences:
        print(json.dumps(differences[:10], ensure_ascii=False, indent=2))
        raise SystemExit(f"保真校验失败，共 {len(differences)} 处差异")
    print(f"DATASET_EQUIVALENCE_OK patches={len(checked)}")


if __name__ == "__main__":
    main()
