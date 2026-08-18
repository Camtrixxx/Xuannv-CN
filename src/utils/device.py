"""设备与分布式后端管理。

同一份训练代码同时支持同事原来的 Ascend NPU/HCCL 环境和本服务器的
NVIDIA CUDA/NCCL 环境。调用方不要直接访问 ``torch.npu``。
"""
from __future__ import annotations

import torch

try:  # CUDA 环境不安装 torch_npu 时仍可正常 import
    import torch_npu  # noqa: F401
except ImportError:  # pragma: no cover - 仅在 CUDA 环境触发
    torch_npu = None


def has_npu() -> bool:
    """返回当前 Python 环境是否提供可用 NPU。"""
    return hasattr(torch, "npu") and bool(torch.npu.is_available())


def has_cuda() -> bool:
    """返回当前 Python 环境是否提供可用 CUDA。"""
    return bool(torch.cuda.is_available())


def resolve_device_type(requested: str = "auto") -> str:
    """解析 ``auto``/``cuda``/``npu``/``cpu`` 设备后端。"""
    requested = (requested or "auto").lower()
    if requested == "auto":
        if has_npu():
            return "npu"
        if has_cuda():
            return "cuda"
        return "cpu"
    if requested == "npu" and not has_npu():
        raise RuntimeError("请求使用 NPU，但当前环境没有可用 torch_npu/NPU")
    if requested == "cuda" and not has_cuda():
        raise RuntimeError("请求使用 CUDA，但当前环境没有可用 CUDA")
    if requested not in {"npu", "cuda", "cpu"}:
        raise ValueError(f"不支持的 device backend: {requested}")
    return requested


def get_device(
    prefer_npu: bool = True,
    device_str: str | None = None,
    device_type: str = "auto",
) -> torch.device:
    """获取设备。

    ``device_str`` 优先级最高；否则根据 ``device_type`` 自动选择 NPU/CUDA/CPU。
    """
    if device_str is not None:
        return torch.device(device_str)
    if device_type == "auto" and not prefer_npu:
        device_type = "cuda" if has_cuda() else "cpu"
    resolved = resolve_device_type(device_type)
    return torch.device(f"{resolved}:0" if resolved in {"npu", "cuda"} else resolved)


def set_device(device_type: str, index: int) -> torch.device:
    """设置当前进程设备并返回对应 ``torch.device``。"""
    device = torch.device(f"{device_type}:{index}" if device_type != "cpu" else "cpu")
    if device_type == "npu":
        torch.npu.set_device(index)
    elif device_type == "cuda":
        torch.cuda.set_device(index)
    return device


def distributed_backend(device_type: str) -> str:
    """返回设备对应的 torch.distributed backend。"""
    if device_type == "npu":
        return "hccl"
    if device_type == "cuda":
        return "nccl"
    return "gloo"


def empty_cache(device_type: str) -> None:
    """清理对应加速器缓存。"""
    if device_type == "npu" and hasattr(torch, "npu"):
        torch.npu.empty_cache()
    elif device_type == "cuda":
        torch.cuda.empty_cache()


def get_device_index(device: torch.device) -> int:
    """从设备对象提取索引，CPU 返回 0。"""
    return int(device.index or 0)
