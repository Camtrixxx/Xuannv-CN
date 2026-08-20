"""P10C 聚合 NPY 训练缓存读取器。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from src.config import Config
from src.data.p10c_dataset import P10CManifestDataset


class P10CNumpyDataset(P10CManifestDataset):
    """保持 P10CManifestDataset 输出契约的聚合 NPY reader。"""

    def __init__(
        self,
        cfg: Config,
        cache_root: str | Path,
        training: bool = True,
    ) -> None:
        super().__init__(cfg, training=training)
        self.cache_root = Path(cache_root)
        manifest_path = self.cache_root / "cache_manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"NPY cache manifest 不存在: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as file:
            cache_manifest = json.load(file)
        if cache_manifest.get("format_version") != "p10c_numpy_cache_v1":
            raise ValueError(f"不支持的 NPY cache 版本: {cache_manifest.get('format_version')}")

        self.cache_patches: dict[str, dict] = cache_manifest["patches"]
        self.records = [
            record for record in self.records if record["patch_id"] in self.cache_patches
        ]
        self.num_samples = len(self.records)
        if not self.records:
            raise ValueError("配置 manifest 与 NPY cache 没有重叠 patch")
        self._active_patch: dict | None = None
        self._active_arrays: dict[str, np.ndarray] = {}
        self._active_tensors: dict[
            tuple[str, str], tuple[torch.Tensor, torch.Tensor]
        ] = {}

    def _cached_array(self, relative_path: str) -> np.ndarray:
        array = self._active_arrays.get(relative_path)
        if array is None:
            array = np.load(
                self.cache_root / relative_path,
                mmap_mode="r",
                allow_pickle=False,
            )
            self._active_arrays[relative_path] = array
        return array

    def _load_continuous(
        self,
        source: str,
        relative_path: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._active_patch is None:
            raise RuntimeError("NPY reader 未设置 active patch")
        cache_key = (source, relative_path)
        cached = self._active_tensors.get(cache_key)
        if cached is not None:
            return cached
        source_info = self._active_patch["sources"][source]
        try:
            frame_index = source_info["relative_paths"].index(relative_path)
        except ValueError as error:
            raise KeyError(f"缓存中缺少帧: {relative_path}") from error
        values = self._cached_array(source_info["values"])
        masks = self._cached_array(source_info["masks"])
        data = np.asarray(values[frame_index], dtype=np.float32)
        mask = np.array(masks[frame_index], dtype=np.bool_, copy=True)
        mask &= np.isfinite(data).all(axis=0)
        mean, std = self.statistics[source]
        normalized = np.clip((data - mean) / std, -6.0, 6.0)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=6.0, neginf=-6.0)
        normalized[:, ~mask] = 0.0
        result = torch.from_numpy(normalized), torch.from_numpy(mask)
        self._active_tensors[cache_key] = result
        return result

    def _load_worldcover(self, record: dict) -> tuple[torch.Tensor, int]:
        if self._active_patch is None:
            raise RuntimeError("NPY reader 未设置 active patch")
        relative_path = self._active_patch.get("landcover")
        if relative_path is None:
            empty = torch.zeros(
                self.cfg.data.num_classes,
                self.cfg.data.image_size,
                self.cfg.data.image_size,
            )
            return empty, 0
        raw = np.asarray(self._cached_array(relative_path), dtype=np.int64)
        raw = np.clip(raw, 0, self.cfg.data.num_classes - 1)
        one_hot = F.one_hot(
            torch.from_numpy(raw),
            num_classes=self.cfg.data.num_classes,
        ).permute(2, 0, 1).float()
        counts = np.bincount(raw.reshape(-1), minlength=self.cfg.data.num_classes)
        return one_hot, int(counts.argmax())

    def _load_semantic_labels(self, patch_id: str) -> torch.Tensor:
        if self._active_patch is None:
            raise RuntimeError("NPY reader 未设置 active patch")
        relative_path = self._active_patch.get("semantic_labels")
        if relative_path is None:
            return torch.empty((0, *self.common_size), dtype=torch.float32)
        labels = np.asarray(self._cached_array(relative_path), dtype=np.float32)
        return torch.from_numpy(labels.copy())

    def __getitem__(self, index: int) -> dict:
        patch_id = self.records[index]["patch_id"]
        self._active_patch = self.cache_patches[patch_id]
        self._active_arrays = {}
        self._active_tensors = {}
        try:
            return super().__getitem__(index)
        finally:
            self._active_patch = None
            self._active_arrays = {}
            self._active_tensors = {}
