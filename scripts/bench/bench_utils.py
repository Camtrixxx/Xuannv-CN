"""训练性能测量工具库.

提供 CUDA 感知的精确计时、显存追踪和数据加载吞吐测量。

设计原则:
  - 所有 GPU 计时前后强制 torch.cuda.synchronize()，否则异步执行导致数字失真
  - 区分 wall time 与 GPU time，前者含 CPU 等待，后者是纯算力占用
  - 统计量取中位数而非均值，避免首步编译/预热污染
"""
from __future__ import annotations

import json
import os
import platform
import statistics
import time
from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


def percentile(values: list[float], fraction: float) -> float:
    """使用最近秩定义计算分位数，避免引入额外依赖。"""
    if not values:
        raise ValueError("分位数输入不能为空")
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(fraction * len(ordered))))
    return ordered[index]


def summarize(values: list[float]) -> dict[str, float | int]:
    """生成统一延迟统计，所有 benchmark 共用同一口径。"""
    if not values:
        return {}
    mean = statistics.fmean(values)
    standard_deviation = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "median": statistics.median(values),
        "mean": mean,
        "min": min(values),
        "max": max(values),
        "p90": percentile(values, 0.90),
        "p99": percentile(values, 0.99),
        "stddev": standard_deviation,
        "cv": standard_deviation / mean if mean > 0 else 0.0,
        "n": len(values),
    }


def cuda_sync(device_type: str = "cuda") -> None:
    """同步设备，确保之前排队的 kernel 全部完成。"""
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
    elif device_type == "npu":
        try:
            torch.npu.synchronize()
        except (AttributeError, RuntimeError):
            pass


class PhaseTimer:
    """分阶段计时器，每个阶段前后同步设备。

    用法:
        timer = PhaseTimer()
        with timer.phase("data"):
            batch = next(loader)
        with timer.phase("forward"):
            out = model(batch)
        timer.record_step()          # 收束当前 step
        print(timer.summary())
    """

    def __init__(self, device_type: str = "cuda", sync: bool = True) -> None:
        self.device_type = device_type
        self.sync = sync
        self._current: dict[str, float] = {}
        self.steps: list[dict[str, float]] = []

    @contextmanager
    def phase(self, name: str):
        if self.sync:
            cuda_sync(self.device_type)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            if self.sync:
                cuda_sync(self.device_type)
            self._current[name] = self._current.get(name, 0.0) + (
                time.perf_counter() - t0
            )

    def add(self, name: str, seconds: float) -> None:
        self._current[name] = self._current.get(name, 0.0) + seconds

    def record_step(self) -> dict[str, float]:
        step = dict(self._current)
        step["total"] = sum(
            v for k, v in self._current.items() if not k.startswith("_")
        )
        self.steps.append(step)
        self._current = {}
        return step

    def summary(self, skip_warmup: int = 2) -> dict[str, dict[str, float]]:
        """返回各阶段的中位数/均值/p90，跳过前 skip_warmup 步。"""
        useful = self.steps[skip_warmup:] if len(self.steps) > skip_warmup else self.steps
        if not useful:
            return {}
        by_phase: dict[str, list[float]] = defaultdict(list)
        for step in useful:
            for name, value in step.items():
                by_phase[name].append(value)
        out: dict[str, dict[str, float]] = {}
        for name, values in by_phase.items():
            out[name] = summarize(values)
        return out


@dataclass
class MemoryStats:
    """显存快照，单位 GiB。"""

    allocated: float = 0.0
    reserved: float = 0.0
    max_allocated: float = 0.0
    max_reserved: float = 0.0

    @classmethod
    def capture(cls, device: Any = None) -> "MemoryStats":
        if not torch.cuda.is_available():
            return cls()
        gib = 1024**3
        return cls(
            allocated=torch.cuda.memory_allocated(device) / gib,
            reserved=torch.cuda.memory_reserved(device) / gib,
            max_allocated=torch.cuda.max_memory_allocated(device) / gib,
            max_reserved=torch.cuda.max_memory_reserved(device) / gib,
        )

    def as_dict(self) -> dict[str, float]:
        return {
            "allocated_gib": round(self.allocated, 3),
            "reserved_gib": round(self.reserved, 3),
            "max_allocated_gib": round(self.max_allocated, 3),
            "max_reserved_gib": round(self.max_reserved, 3),
        }


def reset_memory_peak(device: Any = None) -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def count_parameters(model: torch.nn.Module) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def write_report(payload: dict, path: str | Path) -> Path:
    """把结果写成 JSON，附带环境指纹便于跨次比较。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(payload)
    payload["_env"] = environment_fingerprint()
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, ensure_ascii=False)
    return path


def environment_fingerprint() -> dict[str, Any]:
    info: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "hostname": platform.node(),
        "pid": os.getpid(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    if torch.cuda.is_available():
        info["cuda"] = torch.version.cuda
        info["device_count"] = torch.cuda.device_count()
        info["device_name"] = torch.cuda.get_device_name(0)
        info["bf16_supported"] = torch.cuda.is_bf16_supported()
    return info


def fmt_table(rows: list[list[str]], headers: list[str]) -> str:
    """渲染等宽表格，用于终端输出。"""
    all_rows = [headers, *rows]
    widths = [max(len(str(r[i])) for r in all_rows) for i in range(len(headers))]
    sep = "  ".join("-" * w for w in widths)
    lines = ["  ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)), sep]
    lines.extend("  ".join(str(c).ljust(widths[i]) for i, c in enumerate(row)) for row in rows)
    return "\n".join(lines)
