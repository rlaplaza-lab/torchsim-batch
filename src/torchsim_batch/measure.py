"""Device-wide GPU peak measurement via allocator and ``cudaMemGetInfo``."""

from __future__ import annotations

import math
import sys
from typing import Any

import torch
import torch_sim as ts

from .oom import is_cuda_oom_error, release_gpu_memory

DEFAULT_SAFETY = 0.9


class ProbeOomError(RuntimeError):
    """Raised when a confirming ``model(state)`` call runs out of GPU memory."""


def free_bytes() -> int:
    """Return current driver-reported free GPU memory in bytes."""
    free, _total = torch.cuda.mem_get_info()
    return int(free)


def budget_bytes(safety: float = DEFAULT_SAFETY, *, release: bool = True) -> int:
    """Return ``safety * free`` after optionally releasing both GPU pools."""
    if safety <= 0 or safety > 1.0 or not math.isfinite(safety):
        raise ValueError(f"safety must be in (0, 1], got {safety!r}")
    if release:
        release_gpu_memory()
    return int(safety * free_bytes())


def measure_peak_bytes(model: Any, states: list[Any]) -> int:
    """Run ``model`` on concatenated ``states`` and return device-byte peak.

    Releases unused pool blocks, runs one forward, synchronizes without
    emptying caches, then returns the max of the free-byte drop and the
    growth in PyTorch reserved memory plus Warp mempool high water.
    """
    if not states:
        raise ValueError("states must be non-empty")

    release_gpu_memory()
    torch.cuda.reset_peak_memory_stats()

    free_before = free_bytes()
    reserved_before = int(torch.cuda.memory_reserved())
    warp_before = _warp_mempool_high()

    concat = states[0] if len(states) == 1 else ts.concatenate_states(states)
    try:
        model(concat)
        torch.cuda.synchronize()
    except Exception as exc:
        if is_cuda_oom_error(exc):
            release_gpu_memory()
            raise ProbeOomError(
                f"confirming forward of {len(states)} system(s) ran out of GPU memory"
            ) from exc
        raise

    free_delta = max(0, free_before - free_bytes())
    torch_delta = max(0, int(torch.cuda.max_memory_reserved()) - reserved_before)
    warp_delta = max(0, _warp_mempool_high() - warp_before)
    return max(free_delta, torch_delta + warp_delta)


def _warp_mempool_high() -> int:
    """Return Warp CUDA-pool high water in bytes, or 0 if unavailable."""
    warp = sys.modules.get("warp")
    if warp is None:
        return 0
    try:
        device = warp.get_device()
        if not device.is_cuda or not warp.is_mempool_enabled(device):
            return 0
        return int(warp.get_mempool_used_mem_high(device))
    except Exception:
        return 0
