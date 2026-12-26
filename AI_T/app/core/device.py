"""Compute device detection (CUDA, Apple Silicon MPS, CPU) and memory diagnostics."""

from __future__ import annotations

import logging
import os
from typing import Any

import torch

logger = logging.getLogger(__name__)


def is_cuda_available() -> bool:
    """Return True when PyTorch CUDA backend is available."""
    return bool(torch.cuda.is_available())


def is_mps_available() -> bool:
    """Return True when PyTorch MPS backend is built and available."""
    return bool(torch.backends.mps.is_built() and torch.backends.mps.is_available())


def resolve_device(preferred: str = "auto") -> torch.device:
    """Resolve the compute device from preference ('auto', 'cuda', 'mps', 'cpu')."""
    normalized = (preferred or "auto").strip().lower()
    if normalized == "cpu":
        return torch.device("cpu")

    if normalized == "cuda":
        if is_cuda_available():
            return torch.device("cuda")
        logger.warning("CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")

    if normalized == "mps":
        if is_mps_available():
            return torch.device("mps")
        logger.warning("MPS requested but unavailable; falling back to CPU.")
        return torch.device("cpu")

    if normalized == "auto":
        if is_cuda_available():
            return torch.device("cuda")
        if is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    logger.warning("Unknown device preference '%s'; falling back to CPU.", preferred)
    return torch.device("cpu")


def get_memory_stats(device: torch.device | None = None) -> dict[str, Any]:
    """Return process RSS and GPU memory usage in megabytes."""
    stats: dict[str, Any] = {}
    try:
        import psutil

        proc = psutil.Process(os.getpid())
        stats["process_rss_mb"] = round(proc.memory_info().rss / (1024 * 1024), 2)
    except Exception:
        stats["process_rss_mb"] = None

    resolved = device if device is not None else resolve_device("auto")
    if resolved.type == "cuda" and is_cuda_available():
        stats["cuda_allocated_mb"] = round(torch.cuda.memory_allocated(resolved) / (1024 * 1024), 2)
        stats["cuda_reserved_mb"] = round(torch.cuda.memory_reserved(resolved) / (1024 * 1024), 2)
        stats["cuda_max_allocated_mb"] = round(torch.cuda.max_memory_allocated(resolved) / (1024 * 1024), 2)
    elif resolved.type == "mps" and is_mps_available():
        try:
            stats["mps_allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024 * 1024), 2)
        except Exception:
            stats["mps_allocated_mb"] = None
    return stats


def empty_device_cache(device: torch.device | None = None) -> None:
    """Best-effort release of unused GPU cache memory."""
    target_type = device.type if device is not None else None
    if target_type in (None, "cuda") and is_cuda_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass
    if target_type in (None, "mps") and is_mps_available():
        try:
            torch.mps.empty_cache()
        except Exception:
            pass


def get_device_info(device: torch.device | None = None) -> dict[str, Any]:
    """Return structured device capabilities for diagnostics and health checks."""
    resolved = device if device is not None else resolve_device("auto")
    info: dict[str, Any] = {
        "active_device": resolved.type,
        "cuda_available": is_cuda_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if is_cuda_available() else None,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
    }
    info["memory"] = get_memory_stats(resolved)
    return info
