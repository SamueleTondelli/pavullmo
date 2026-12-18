"""Opt-in NVTX range annotations and CUDA profiler capture-window helpers."""

from __future__ import annotations

import os
from contextlib import AbstractContextManager, nullcontext

import torch


def nvtx_enabled() -> bool:
    """Return True when PAVULLMO_NVTX is enabled and CUDA is available."""
    raw = os.environ.get("PAVULLMO_NVTX", "").strip().lower()
    return raw in {"1", "true", "yes"} and torch.cuda.is_available()


def nvtx_range(name: str, *, enabled: bool) -> AbstractContextManager[None]:
    """Return a CUDA NVTX range context when enabled, or a zero-cost no-op."""
    if enabled:
        return torch.cuda.nvtx.range(name)
    return nullcontext()


def parse_profile_step_window() -> tuple[int, int] | None:
    """Parse optional 1-indexed [start, stop] optimizer steps for cudaProfilerApi."""
    raw_start = os.environ.get("PAVULLMO_PROFILE_START_STEP", "").strip()
    raw_stop = os.environ.get("PAVULLMO_PROFILE_STOP_STEP", "").strip()
    if not raw_start and not raw_stop:
        return None
    if not raw_start or not raw_stop:
        raise ValueError(
            "both PAVULLMO_PROFILE_START_STEP and PAVULLMO_PROFILE_STOP_STEP must be set"
        )
    try:
        start = int(raw_start)
        stop = int(raw_stop)
    except ValueError as error:
        raise ValueError(
            "PAVULLMO_PROFILE_START_STEP and PAVULLMO_PROFILE_STOP_STEP must be integers"
        ) from error
    if start < 1 or stop < start:
        raise ValueError(
            f"invalid profiling step window [{start}, {stop}]; expected 1 <= start <= stop"
        )
    return start, stop


def cuda_profiler_start(device: torch.device) -> None:
    """Synchronize CUDA and trigger cudaProfilerStart for Nsight Systems."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    torch.cuda.cudart().cudaProfilerStart()


def cuda_profiler_stop(device: torch.device) -> None:
    """Synchronize CUDA and trigger cudaProfilerStop for Nsight Systems."""
    if device.type != "cuda":
        return
    torch.cuda.synchronize(device)
    torch.cuda.cudart().cudaProfilerStop()
