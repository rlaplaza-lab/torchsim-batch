"""Probe caps, explicit memory scalers, and batcher constructors.

Never construct an InFlight or Binning autobatcher with
``max_memory_scaler=None``: TorchSim 0.6.2's provisional ``n_fit * metric * 0.8``
path can reject a peer system that just fit. Always probe once and pass an
explicit scaler. See ``UPSTREAM.md``.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch_sim as ts
from torch_sim.autobatching import calculate_memory_scalers, determine_max_batch_size

# Shared OOM substrings for TorchSim's memory probe. Broader than the
# torch-sim 0.6.2 default so "out of gpu memory" stops the geometric climb.
OOM_ERROR_MESSAGES: tuple[str, ...] = (
    "CUDA out of memory",
    "out of gpu memory",
    "Failed to allocate",
)

MemoryScalesWith = Literal["n_atoms_x_density", "n_atoms", "n_edges"]

DEFAULT_MEMORY_SCALES_WITH: MemoryScalesWith = "n_atoms"
DEFAULT_MAX_MEMORY_PADDING = 1.0

_DYNAMIC_CAP_MULTIPLIER = 2.0
_DYNAMIC_CAP_MIN = 5_000
_DYNAMIC_CAP_MAX = 200_000
_DYNAMIC_CAP_BUCKET = 5_000


def resolve_probe_cap(
    max_n_atoms: int,
    n_systems: int,
    override: int | None = None,
) -> int:
    """Resolve ``max_atoms_to_try`` for TorchSim memory estimation.

    Parameters
    ----------
    max_n_atoms
        Largest system size in the workload.
    n_systems
        Number of systems that may share one probe / batch.
    override
        Explicit cap; when set, returned unchanged.
    """
    if override is not None:
        return int(override)
    estimated = _DYNAMIC_CAP_MULTIPLIER * int(max_n_atoms) * max(1, int(n_systems))
    bucketed = int(math.ceil(estimated / _DYNAMIC_CAP_BUCKET) * _DYNAMIC_CAP_BUCKET)
    return max(_DYNAMIC_CAP_MIN, min(_DYNAMIC_CAP_MAX, bucketed))


def compute_explicit_scaler(
    *,
    n_fit: int,
    metric: float,
    padding: float,
    max_metric_in_batch: float,
) -> float:
    """Build an explicit ``max_memory_scaler`` that always admits one system.

    ``n_fit * metric * padding`` is the admitted capacity from the geometric
    probe. The floor at ``max_metric_in_batch`` prevents the TorchSim 0.8
    provisional-scaler bug from rejecting a peer of the probed system.
    """
    if padding <= 0 or padding > 1.0:
        raise ValueError(f"padding must be in (0, 1], got {padding!r}")
    if metric <= 0 or not math.isfinite(metric):
        raise ValueError(f"metric must be a positive finite float, got {metric!r}")
    if max_metric_in_batch <= 0 or not math.isfinite(max_metric_in_batch):
        raise ValueError(
            "max_metric_in_batch must be a positive finite float, "
            f"got {max_metric_in_batch!r}"
        )
    # TorchSim 0.6.2 can return n_fit=1 when the size-1 probe itself OOMs
    # (see UPSTREAM.md). Clamping with max(1, n_fit) keeps that unsafe floor;
    # a true single-system failure is still caught by ShrinkExhaustedError.
    # When upstream returns 0 on size-1 OOM, revisit whether to raise here.
    probed = max(1, int(n_fit)) * float(metric) * float(padding)
    return max(probed, float(max_metric_in_batch))


def probe_scaler(
    state: Any,
    model: Any,
    *,
    memory_scales_with: MemoryScalesWith = DEFAULT_MEMORY_SCALES_WITH,
    padding: float = DEFAULT_MAX_MEMORY_PADDING,
    max_atoms_to_try: int,
    max_metric_in_batch: float | None = None,
    cutoff: float = 6.0,
) -> float:
    """Probe GPU capacity and return an explicit ``max_memory_scaler``.

    Calls ``torch_sim.autobatching.determine_max_batch_size`` on ``state`` and
    never returns a path that leaves the batcher's scaler as ``None``.
    """
    metric_kwargs: dict[str, Any] = {}
    if memory_scales_with == "n_edges":
        metric_kwargs["cutoff"] = cutoff
    metrics = calculate_memory_scalers(state, memory_scales_with, **metric_kwargs)
    first_metric = float(metrics[0])
    floor = (
        float(max_metric_in_batch) if max_metric_in_batch is not None else first_metric
    )
    n_fit = int(
        determine_max_batch_size(
            state,
            model,
            max_atoms=int(max_atoms_to_try),
            oom_error_message=OOM_ERROR_MESSAGES,
        )
    )
    return compute_explicit_scaler(
        n_fit=n_fit,
        metric=first_metric,
        padding=padding,
        max_metric_in_batch=floor,
    )


def _require_explicit_scaler(max_memory_scaler: float | None) -> float:
    """Reject ``None`` so TorchSim never takes the provisional 0.8 scaler path."""
    if max_memory_scaler is None:
        raise ValueError(
            "max_memory_scaler must be set explicitly; None triggers TorchSim's "
            "provisional 0.8 scaler path (see UPSTREAM.md)"
        )
    return float(max_memory_scaler)


def _batcher_kwargs(
    model: Any,
    *,
    max_memory_scaler: float | None,
    memory_scales_with: MemoryScalesWith,
    max_atoms_to_try: int,
    max_memory_padding: float,
    cutoff: float,
) -> dict[str, Any]:
    scaler = _require_explicit_scaler(max_memory_scaler)
    kw: dict[str, Any] = {
        "model": model,
        "memory_scales_with": memory_scales_with,
        "max_memory_scaler": scaler,
        "max_atoms_to_try": int(max_atoms_to_try),
        # TorchSim only multiplies padding when the scaler is None; keep 1.0
        # so a future torch-sim change cannot double-apply our padding.
        "max_memory_padding": 1.0,
        "oom_error_message": OOM_ERROR_MESSAGES,
    }
    if memory_scales_with == "n_edges":
        kw["cutoff"] = cutoff
    # max_memory_padding is accepted for API symmetry with callers that still
    # pass it; the value is applied once in probe_scaler / compute_explicit_scaler.
    _ = max_memory_padding
    return kw


def inflight_batcher(
    model: Any,
    *,
    max_memory_scaler: float | None,
    memory_scales_with: MemoryScalesWith = DEFAULT_MEMORY_SCALES_WITH,
    max_atoms_to_try: int = 50_000,
    max_memory_padding: float = DEFAULT_MAX_MEMORY_PADDING,
    cutoff: float = 6.0,
) -> Any:
    """Construct an ``InFlightAutoBatcher`` with an explicit scaler."""
    return ts.InFlightAutoBatcher(
        **_batcher_kwargs(
            model,
            max_memory_scaler=max_memory_scaler,
            memory_scales_with=memory_scales_with,
            max_atoms_to_try=max_atoms_to_try,
            max_memory_padding=max_memory_padding,
            cutoff=cutoff,
        )
    )


def binning_batcher(
    model: Any,
    *,
    max_memory_scaler: float | None,
    memory_scales_with: MemoryScalesWith = DEFAULT_MEMORY_SCALES_WITH,
    max_atoms_to_try: int = 50_000,
    max_memory_padding: float = DEFAULT_MAX_MEMORY_PADDING,
    cutoff: float = 6.0,
) -> Any:
    """Construct a ``BinningAutoBatcher`` with an explicit scaler."""
    return ts.BinningAutoBatcher(
        **_batcher_kwargs(
            model,
            max_memory_scaler=max_memory_scaler,
            memory_scales_with=memory_scales_with,
            max_atoms_to_try=max_atoms_to_try,
            max_memory_padding=max_memory_padding,
            cutoff=cutoff,
        )
    )


def halve_scaler(scaler: float, floor: float) -> float:
    """Halve ``scaler``, never below ``floor`` (largest single-system metric)."""
    if floor <= 0 or not math.isfinite(floor):
        raise ValueError(f"floor must be a positive finite float, got {floor!r}")
    if scaler <= 0 or not math.isfinite(scaler):
        raise ValueError(f"scaler must be a positive finite float, got {scaler!r}")
    return max(float(floor), float(scaler) / 2.0)
