"""Shared TorchSim autobatch probe and OOM shrink ladder.

Used by scgo and metalsurfer. Shrink ladder is the durable local value;
probe workarounds for pre-#643 TorchSim are retired (see ``UPSTREAM.md``).
"""

from .oom import is_cuda_oom_error, is_max_metric_error, release_gpu_memory
from .policy import (
    DEFAULT_MAX_MEMORY_PADDING,
    DEFAULT_MEMORY_SCALES_WITH,
    OOM_ERROR_MESSAGES,
    MemoryScalesWith,
    binning_batcher,
    compute_explicit_scaler,
    halve_scaler,
    inflight_batcher,
    probe_scaler,
    resolve_probe_cap,
)
from .shrink import ShrinkExhaustedError, call_with_shrink

__all__ = [
    "DEFAULT_MAX_MEMORY_PADDING",
    "DEFAULT_MEMORY_SCALES_WITH",
    "OOM_ERROR_MESSAGES",
    "MemoryScalesWith",
    "ShrinkExhaustedError",
    "binning_batcher",
    "call_with_shrink",
    "compute_explicit_scaler",
    "halve_scaler",
    "inflight_batcher",
    "is_cuda_oom_error",
    "is_max_metric_error",
    "probe_scaler",
    "release_gpu_memory",
    "resolve_probe_cap",
]

__version__ = "0.1.0"
