"""海淀 P10C 生产数据包读取器。"""
from __future__ import annotations

import json
import random
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from src.config import Config
from src.data.transforms import SOURCE_TYPE_MAP


P10C_INPUT_SOURCES = [
    "s2",
    "s1",
    "landsat",
    "highres_optical_haidian",
    "highres_sar_haidian",
]
P10C_TARGET_SOURCES = [
    "s2",
    "s1",
    "landsat",
    "worldcover",
    "highres_optical_haidian",
    "highres_sar_haidian",
]
_DATE_PATTERN = re.compile(r"_(\d{8})_")


def _timestamp_ms(date_text: str) -> int:
    value = datetime.strptime(date_text, "%Y%m%d").replace(tzinfo=timezone.utc)
    return int(value.timestamp() * 1000)


class P10CManifestDataset(Dataset):
    """按 manifest 流式读取 320 个海淀 P10C patch。"""

    def __init__(self, cfg: Config, training: bool = True) -> None:
        self.cfg = cfg
        self.training = training
        self.root = Path(cfg.data.data_root)
        manifest_path = Path(cfg.data.manifest_path)
        if not manifest_path.is_file():
            raise FileNotFoundError(f"P10C manifest 不存在: {manifest_path}")
        with manifest_path.open("r", encoding="utf-8") as file:
            self.records: list[dict] = json.load(file)

        patch_list = cfg.data.patch_list
        if patch_list:
            allowed = set(patch_list)
            self.records = [record for record in self.records if record["patch_id"] in allowed]
        elif cfg.data.max_patches:
            self.records = self.records[: cfg.data.max_patches]
        self.num_samples = len(self.records)
        if not self.records:
            raise ValueError("P10C manifest 没有可用 patch")

        self.months = cfg.data.months or [
            "2025-12",
            "2026-01",
            "2026-02",
            "2026-03",
            "2026-04",
            "2026-05",
        ]
        self.input_sources = list(cfg.data.input_sources or P10C_INPUT_SOURCES)
        self.target_sources = [
            item["name"] if isinstance(item, dict) else str(item)
            for item in (cfg.data.target_sources or P10C_TARGET_SOURCES)
        ]
        self.source_channels = dict(cfg.data.source_channels)
        self.source_sizes = dict(cfg.data.source_image_sizes or {})
        self.common_size = tuple(cfg.model.common_spatial_size)
        self.semantic_tasks = list(cfg.data.semantic_seg_sources)
        self.semantic_roots = {
            name: Path(path) for name, path in cfg.data.supervised_label_roots.items()
        }
        self.statistics = self._load_statistics(Path(cfg.data.stats_dir))
        self._sample_continuous_cache: dict[
            tuple[str, str], tuple[torch.Tensor, torch.Tensor]
        ] = {}

        start_date = self.months[0].replace("-", "") + "01"
        end_year, end_month = map(int, self.months[-1].split("-"))
        if end_month == 12:
            next_month = datetime(end_year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            next_month = datetime(end_year, end_month + 1, 1, tzinfo=timezone.utc)
        self.valid_start_ms = _timestamp_ms(start_date)
        self.valid_end_ms = int(next_month.timestamp() * 1000) - 1

    @staticmethod
    def _load_statistics(stats_dir: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        file_names = {
            "s2": "s2_stats.json",
            "s1": "s1_stats.json",
            "landsat": "landsat_stats.json",
            "highres_optical_haidian": "highres_optical_stats.json",
            "highres_sar_haidian": "highres_sar_stats.json",
        }
        result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for source, file_name in file_names.items():
            path = stats_dir / file_name
            if not path.is_file():
                raise FileNotFoundError(f"P10C 统计文件不存在: {path}")
            with path.open("r", encoding="utf-8") as file:
                values = json.load(file)
            mean = np.asarray(values["mean"], dtype=np.float32)[:, None, None]
            std = np.asarray(values["std"], dtype=np.float32)[:, None, None]
            result[source] = (mean, np.maximum(std, 1e-6))
        return result

    def __len__(self) -> int:
        return len(self.records)

    def _absolute_path(self, relative_path: str) -> Path:
        return self.root / relative_path

    @staticmethod
    def _date_from_path(path: str) -> str:
        match = _DATE_PATTERN.search(Path(path).name)
        if match is None:
            raise ValueError(f"无法从文件名解析日期: {path}")
        return match.group(1)

    def _files_by_month(self, paths: list[str] | None) -> dict[str, list[str]]:
        grouped = {month: [] for month in self.months}
        # manifest 中某些 patch 的源可能是 null（该源无可用影像），
        # 此时按空列表处理：下游会把该源整体标记为 invalid。
        for path in paths or []:
            date_text = self._date_from_path(path)
            month = f"{date_text[:4]}-{date_text[4:6]}"
            if month in grouped:
                grouped[month].append(path)
        return grouped

    @staticmethod
    def _read(path: Path, size: int, nearest: bool = False) -> np.ndarray:
        with rasterio.open(path) as src:
            if (src.height, src.width) == (size, size):
                data = src.read()
            else:
                resampling = (
                    rasterio.enums.Resampling.nearest
                    if nearest
                    else rasterio.enums.Resampling.bilinear
                )
                data = src.read(out_shape=(src.count, size, size), resampling=resampling)
        return np.asarray(data, dtype=np.float32)

    def _size_for_source(self, source: str) -> int:
        value = self.source_sizes.get(source, self.cfg.data.image_size)
        if isinstance(value, (list, tuple)):
            if value[0] != value[1]:
                raise ValueError(f"当前 P10C reader 只支持方形输入: {source}={value}")
            return int(value[0])
        return int(value)

    def _load_continuous(self, source: str, relative_path: str) -> tuple[torch.Tensor, torch.Tensor]:
        cache_key = (source, relative_path)
        cached = self._sample_continuous_cache.get(cache_key)
        if cached is not None:
            return cached
        size = self._size_for_source(source)
        path = self._absolute_path(relative_path)
        data = self._read(path, size)
        mask_path = path.with_name(f"{path.stem}_mask{path.suffix}")
        mask = self._read(mask_path, size, nearest=True)[0] > 0
        mask &= np.isfinite(data).all(axis=0)
        mean, std = self.statistics[source]
        normalized = np.clip((data - mean) / std, -6.0, 6.0)
        normalized = np.nan_to_num(normalized, nan=0.0, posinf=6.0, neginf=-6.0)
        normalized[:, ~mask] = 0.0
        result = torch.from_numpy(normalized), torch.from_numpy(mask)
        self._sample_continuous_cache[cache_key] = result
        return result

    def _load_monthly_source(
        self,
        source: str,
        paths: list[str],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[str | None]]:
        channels = int(self.source_channels[source])
        size = self._size_for_source(source)
        frames = torch.zeros(len(self.months), channels, size, size, dtype=torch.float32)
        timestamps = torch.zeros(len(self.months), dtype=torch.long)
        valid = torch.zeros(len(self.months), dtype=torch.bool)
        selected: list[str | None] = [None] * len(self.months)
        grouped = self._files_by_month(paths)
        for month_index, month in enumerate(self.months):
            candidates = grouped[month]
            if not candidates:
                continue
            relative_path = random.choice(candidates) if self.training else candidates[0]
            image, _ = self._load_continuous(source, relative_path)
            frames[month_index] = image
            timestamps[month_index] = _timestamp_ms(self._date_from_path(relative_path))
            valid[month_index] = True
            selected[month_index] = relative_path
        return frames, timestamps, valid, selected

    def _load_worldcover(self, record: dict) -> tuple[torch.Tensor, int]:
        paths = record.get("worldcover") or record.get("osm_landcover") or []
        if not paths:
            empty = torch.zeros(self.cfg.data.num_classes, self.cfg.data.image_size, self.cfg.data.image_size)
            return empty, 0
        raw = self._read(
            self._absolute_path(paths[0]),
            self.cfg.data.image_size,
            nearest=True,
        )[0].astype(np.int64)
        raw = np.clip(raw, 0, self.cfg.data.num_classes - 1)
        one_hot = F.one_hot(
            torch.from_numpy(raw),
            num_classes=self.cfg.data.num_classes,
        ).permute(2, 0, 1).float()
        counts = np.bincount(raw.reshape(-1), minlength=self.cfg.data.num_classes)
        return one_hot, int(counts.argmax())

    def _load_semantic_labels(self, patch_id: str) -> torch.Tensor:
        labels: list[torch.Tensor] = []
        for task in self.semantic_tasks:
            root = self.semantic_roots.get(task)
            if root is None:
                labels.append(torch.zeros(self.common_size, dtype=torch.float32))
                continue
            path = root / "masks" / f"{patch_id}.tif"
            raw = self._read(path, self.common_size[0], nearest=True)[0]
            labels.append(torch.from_numpy((raw > 0).astype(np.float32)))
        if not labels:
            return torch.empty((0, *self.common_size), dtype=torch.float32)
        return torch.stack(labels)

    def __getitem__(self, index: int) -> dict:
        self._sample_continuous_cache = {}
        record = self.records[index]
        patch_id = record["patch_id"]
        source_frames: list[torch.Tensor] = []
        source_timestamps: list[torch.Tensor] = []
        source_frame_masks: list[torch.Tensor] = []
        selected_by_source: dict[str, list[str | None]] = {}

        for source in self.input_sources:
            frames, timestamps, valid, selected = self._load_monthly_source(
                source,
                record.get(source, []),
            )
            source_frames.append(frames)
            source_timestamps.append(timestamps)
            source_frame_masks.append(valid)
            selected_by_source[source] = selected

        worldcover, patch_label = self._load_worldcover(record)
        target_images: list[torch.Tensor] = []
        target_mask: list[bool] = []
        target_relative_time: list[float] = []
        target_loss_types: list[int] = []

        for source in self.target_sources:
            if source == "worldcover":
                target_images.append(worldcover)
                target_mask.append(True)
                target_relative_time.append(0.5)
                target_loss_types.append(1)
                continue
            candidates = [path for path in selected_by_source[source] if path is not None]
            if candidates:
                relative_path = random.choice(candidates) if self.training else candidates[-1]
                target, valid_pixels = self._load_continuous(source, relative_path)
                target = target.clone()
                target[:, ~valid_pixels] = float("nan")
                date_text = self._date_from_path(relative_path)
                target_month = f"{date_text[:4]}-{date_text[4:6]}"
                month_index = self.months.index(target_month)
                target_images.append(target)
                target_mask.append(True)
                target_relative_time.append(month_index / max(len(self.months) - 1, 1))
            else:
                size = self._size_for_source(source)
                channels = int(self.source_channels[source])
                target_images.append(torch.zeros(channels, size, size))
                target_mask.append(False)
                target_relative_time.append(0.5)
            target_loss_types.append(0)

        frame_mask = torch.stack(source_frame_masks)
        return {
            "patch_id": patch_id,
            "patch_index": torch.tensor(index, dtype=torch.long),
            "year_month": torch.tensor([2025, 12], dtype=torch.long),
            "source_frames": source_frames,
            "source_timestamps_ms": torch.stack(source_timestamps),
            "source_frame_mask": frame_mask,
            "source_input_mask": frame_mask.any(dim=1),
            "source_type_ids": torch.tensor(
                [SOURCE_TYPE_MAP[source] for source in self.input_sources],
                dtype=torch.long,
            ),
            "valid_start_ms": torch.tensor(self.valid_start_ms, dtype=torch.long),
            "valid_end_ms": torch.tensor(self.valid_end_ms, dtype=torch.long),
            "target_valid_start_ms": torch.tensor(self.valid_start_ms, dtype=torch.long),
            "target_valid_end_ms": torch.tensor(self.valid_end_ms, dtype=torch.long),
            "target_images": target_images,
            "target_mask": torch.tensor(target_mask, dtype=torch.bool),
            "target_relative_time": torch.tensor(target_relative_time, dtype=torch.float32),
            "target_metadata": torch.zeros(len(self.target_sources), self.cfg.data.metadata_dim),
            "target_loss_type": torch.tensor(target_loss_types, dtype=torch.long),
            "target_source_idx": torch.arange(len(self.target_sources), dtype=torch.long),
            "label": torch.tensor(patch_label, dtype=torch.long),
            "semantic_labels": self._load_semantic_labels(patch_id),
        }
