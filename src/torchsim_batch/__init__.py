"""Pack TorchSim batches by confirmed device-byte peaks.

Confirming ``model(state)`` calls measure free-byte drops; only prefixes that
already fit are passed to the caller's ``run``. Used by scgo and metalsurfer.
"""

from .measure import DEFAULT_SAFETY, ProbeOomError, budget_bytes, measure_peak_bytes
from .oom import is_cuda_oom_error, release_gpu_memory
from .pack import DoesNotFitError, call_packed
from .policy import admit_all_batcher, admit_all_binning_batcher

__all__ = [
    "DEFAULT_SAFETY",
    "DoesNotFitError",
    "ProbeOomError",
    "admit_all_batcher",
    "admit_all_binning_batcher",
    "budget_bytes",
    "call_packed",
    "is_cuda_oom_error",
    "measure_peak_bytes",
    "release_gpu_memory",
]

__version__ = "0.2.0"
