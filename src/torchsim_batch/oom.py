"""CUDA OOM classification and GPU memory release."""

from __future__ import annotations

import contextlib
import gc
import sys

import torch


def is_cuda_oom_error(exc: BaseException) -> bool:
    """Return whether ``exc`` is a CUDA OOM (type or message).

    Warp's CUDA memory pool reports a failed ``cudaMallocAsync`` as
    ``Failed to allocate N bytes on device 'cuda:0'``. The message must name
    CUDA or a GPU: CPU and CUDA share ``OutOfMemoryError``.
    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if _is_torch_cuda_oom_type(current) or _exception_text_is_cuda_oom(current):
            return True
        current = _next_exception(current)
    return False


def _is_torch_cuda_oom_type(exc: BaseException) -> bool:
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
    return oom_type is not None and isinstance(exc, oom_type)


def _next_exception(exc: BaseException) -> BaseException | None:
    if exc.__cause__ is not None:
        return exc.__cause__
    if exc.__context__ is not None and not exc.__suppress_context__:
        return exc.__context__
    return None


def _exception_text_is_cuda_oom(exc: BaseException) -> bool:
    text = str(exc).lower()
    if "cuda oom" in text:
        return True
    if ("cuda" in text or "gpu" in text) and (
        "out of memory" in text or "out of gpu memory" in text
    ):
        return True
    return "failed to allocate" in text and "device 'cuda" in text


def _cuda_memory_snapshot() -> str:
    """One line of PyTorch and Warp allocator stats."""
    parts: list[str] = []
    torch_line = _torch_memory_line()
    if torch_line is not None:
        parts.append(torch_line)
    warp_line = _warp_memory_line()
    if warp_line is not None:
        parts.append(warp_line)
    return "; ".join(parts) if parts else "cuda memory stats unavailable"


def _torch_memory_line() -> str | None:
    try:
        if not torch.cuda.is_available():
            return None
        free, total = torch.cuda.mem_get_info()
        allocated = torch.cuda.memory_allocated()
        reserved = torch.cuda.memory_reserved()
    except Exception:
        return None
    return f"torch allocated={allocated} reserved={reserved} free={free} total={total}"


def _warp_memory_line() -> str | None:
    warp = sys.modules.get("warp")
    if warp is None:
        return None
    try:
        device = warp.get_device()
        if not device.is_cuda or not warp.is_mempool_enabled(device):
            return None
        return (
            "warp pool used="
            f"{warp.get_mempool_used_mem_current(device)} "
            f"high={warp.get_mempool_used_mem_high(device)} "
            f"release_threshold={warp.get_mempool_release_threshold(device)}"
        )
    except Exception:
        return None


def _release_warp_mempool() -> None:
    """Return unused Warp CUDA-pool blocks to the driver."""
    warp = sys.modules.get("warp")
    if warp is None:
        return
    try:
        device = warp.get_device()
        if not device.is_cuda or not warp.is_mempool_enabled(device):
            return
        previous = warp.get_mempool_release_threshold(device)
    except (RuntimeError, ValueError):
        return
    try:
        if previous != 0:
            warp.set_mempool_release_threshold(device, 0)
        warp.synchronize()
    except (RuntimeError, ValueError):
        return
    finally:
        if previous != 0:
            with contextlib.suppress(RuntimeError, ValueError):
                warp.set_mempool_release_threshold(device, previous)


def _release_torch_cache() -> None:
    """Drop PyTorch's caching allocator, then collect Python garbage."""
    if torch.cuda.is_available():
        with contextlib.suppress(RuntimeError):
            torch.cuda.synchronize()
        with contextlib.suppress(RuntimeError):
            torch.cuda.empty_cache()
        ipc = getattr(torch.cuda, "ipc_collect", None)
        if callable(ipc):
            with contextlib.suppress(RuntimeError):
                ipc()
    gc.collect()


def release_gpu_memory() -> str:
    """Release the Warp pool and the PyTorch cache. Return ``before -> after``."""
    before = _cuda_memory_snapshot()
    _release_warp_mempool()
    _release_torch_cache()
    after = _cuda_memory_snapshot()
    return f"{before} -> {after}"
