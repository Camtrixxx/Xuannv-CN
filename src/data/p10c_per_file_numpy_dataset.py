"""保持原文件粒度的 P10C NPY benchmark reader。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import Config
from src.data.p10c_dataset import P10CManifestDataset


class P10CPerFileNumpyDataset(P10CManifestDataset):
    """用于隔离 GeoTIFF 解码成本，不作为推荐生产格式。"""

    def __init__(
        self,
        cfg: Config,
        cache_root: str | Path,
        training: bool = True,
    ) -> None:
        super().__init__(cfg, training=training)
        self.cache_root = Path(cache_root)
        manifest_path = self.cache_root / "cache_manifest.json"
        with manifest_path.open("r", encoding="utf-8") as file:
            cache_manifest = json.load(file)
        if cache_manifest.get("format_version") != "p10c_per_file_numpy_v1":
            raise ValueError(f"不支持的逐文件 NPY 版本: {cache_manifest.get('format_version')}")
        patch_ids = set(cache_manifest["patch_ids"])
        self.records = [record for record in self.records if record["patch_id"] in patch_ids]
        self.num_samples = len(self.records)

    def _cache_data_path(self, relative_path: str) -> Path:
        return self.cache_root / "data" / Path(relative_path).with_suffix(".npy")

    def _load_continuous(
        self,
        source: str,
        relative_path: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = (source, relative_path)
        cached = self._sample_continuous_cache.get(cache_key)
        if cached is not None:
            return cached
        values = np.load(self._cache_data_path(relative_path), allow_pickle=False)
        original_path = Path(relative_path)
        mask_relative = original_path.with_name(
            f"{original_path.stem}_mask{original_path.suffix}"
        )
        mask = np.load(
            self._cache_data_path(str(mask_relative)),
            allow_pickle=False,
        ).astype(np.bool_, copy=True)
        data = np.asarray(values, dtype=np.float32)
        mask &= np.isfinite(data).all(axis=0)
        mean, std = self.statistics[source]
        normalized = np.clip((data - mean) / std, -6.0, 6.0)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=6.0, neginf=-6.0)
        normalized[:, ~mask] = 0.0
        result = torch.from_numpy(normalized), torch.from_numpy(mask)
        self._sample_continuous_cache[cache_key] = result
        return result

    def _load_worldcover(self, record: dict) -> tuple[torch.Tensor, int]:
        paths = record.get("worldcover") or record.get("osm_landcover") or []
        if not paths:
            empty = torch.zeros(
                self.cfg.data.num_classes,
                self.cfg.data.image_size,
                self.cfg.data.image_size,
            )
            return empty, 0
        raw = np.load(self._cache_data_path(paths[0]), allow_pickle=False).astype(np.int64)
        raw = np.clip(raw, 0, self.cfg.data.num_classes - 1)
        one_hot = F.one_hot(
            torch.from_numpy(raw),
            num_classes=self.cfg.data.num_classes,
        ).permute(2, 0, 1).float()
        counts = np.bincount(raw.reshape(-1), minlength=self.cfg.data.num_classes)
        return one_hot, int(counts.argmax())

    def _load_semantic_labels(self, patch_id: str) -> torch.Tensor:
        arrays = [
            np.load(
                self.cache_root / "semantic" / task / f"{patch_id}.npy",
                allow_pickle=False,
            )
            for task in self.semantic_tasks
        ]
        if not arrays:
            return torch.empty((0, *self.common_size), dtype=torch.float32)
        return torch.from_numpy(np.stack(arrays).astype(np.float32))
