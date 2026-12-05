"""Runtime shrink ladder around a batched TorchSim call."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any, Literal, assert_never

from torch_sim.autobatching import calculate_memory_scalers

from .oom import is_cuda_oom_error, is_max_metric_error, release_gpu_memory
from .policy import (
    DEFAULT_MAX_MEMORY_PADDING,
    DEFAULT_MEMORY_SCALES_WITH,
    MemoryScalesWith,
    halve_scaler,
    probe_scaler,
    resolve_probe_cap,
)

logger = logging.getLogger(__name__)

type RunFn[T, R] = Callable[[Sequence[T], float], Sequence[R]]

CapacityFailureKind = Literal["oom", "max_metric"]


class ShrinkExhaustedError(RuntimeError):
    """Raised when a single item still OOMs at the single-system floor."""


def call_with_shrink[T, R](
    items: Sequence[T],
    run: RunFn[T, R],
    *,
    probe_state: Any | None = None,
    model: Any | None = None,
    scaler: float | None = None,
    floor: float | None = None,
    memory_scales_with: MemoryScalesWith = DEFAULT_MEMORY_SCALES_WITH,
    padding: float = DEFAULT_MAX_MEMORY_PADDING,
    max_atoms_to_try: int | None = None,
    max_n_atoms: int | None = None,
    cutoff: float = 6.0,
    same_batch_retry: bool = True,
    logger_: logging.Logger | None = None,
) -> list[R]:
    """Run ``run(items, scaler)`` with OOM / max_metric shrink recovery.

    ``run`` must return a sequence the same length as the items it received.
    Results are concatenated in input order after a split.

    Recovery order:
    1. On CUDA OOM, release GPU memory and retry the same batch once.
    2. On a second OOM or a ``max_metric`` ValueError, halve the scaler
       (floored at the largest single-system metric) and retry.
    3. If already at the floor and more than one item, split in half.
    4. If one item still fails, raise ``ShrinkExhaustedError``.

    Parameters
    ----------
    items
        Structures / states to process.
    run
        Callable ``(subset, scaler) -> results``.
    probe_state
        One real system used to probe capacity when ``scaler`` is omitted.
    model
        TorchSim model; required with ``probe_state`` when probing.
    scaler
        Known ``max_memory_scaler``. Skips the GPU probe when set.
    floor
        Largest single-system metric. Defaults to ``scaler`` when probing is
        skipped with an explicit scaler and no floor is given; when probing,
        defaults to the probe state's metric.
    """
    log = logger_ or logger
    item_list = list(items)
    if not item_list:
        return []

    resolved_scaler, resolved_floor = _resolve_scaler_and_floor(
        item_list,
        probe_state=probe_state,
        model=model,
        scaler=scaler,
        floor=floor,
        memory_scales_with=memory_scales_with,
        padding=padding,
        max_atoms_to_try=max_atoms_to_try,
        max_n_atoms=max_n_atoms,
        cutoff=cutoff,
    )
    return _call_with_shrink_inner(
        item_list,
        run,
        scaler=resolved_scaler,
        floor=resolved_floor,
        same_batch_retry=same_batch_retry,
        log=log,
    )


def _resolve_scaler_and_floor[T](
    item_list: list[T],
    *,
    probe_state: Any | None,
    model: Any | None,
    scaler: float | None,
    floor: float | None,
    memory_scales_with: MemoryScalesWith,
    padding: float,
    max_atoms_to_try: int | None,
    max_n_atoms: int | None,
    cutoff: float,
) -> tuple[float, float]:
    if scaler is not None:
        resolved_floor = float(floor) if floor is not None else float(scaler)
        return float(scaler), resolved_floor

    if probe_state is None or model is None:
        raise ValueError(
            "call_with_shrink requires either an explicit scaler or both "
            "probe_state and model"
        )

    n_atoms = (
        int(max_n_atoms)
        if max_n_atoms is not None
        else int(getattr(probe_state, "n_atoms", 0) or 0)
    )
    if n_atoms <= 0:
        n_atoms = 1
    cap = resolve_probe_cap(
        max_n_atoms=n_atoms,
        n_systems=len(item_list),
        override=max_atoms_to_try,
    )
    resolved = probe_scaler(
        probe_state,
        model,
        memory_scales_with=memory_scales_with,
        padding=padding,
        max_atoms_to_try=cap,
        max_metric_in_batch=floor,
        cutoff=cutoff,
    )
    # Floor is the largest single-system metric; when the caller did not pass
    # one, recompute from the probe so halving stops at one system.
    if floor is not None:
        resolved_floor = float(floor)
    else:
        metric_kwargs: dict[str, Any] = {}
        if memory_scales_with == "n_edges":
            metric_kwargs["cutoff"] = cutoff
        metrics = calculate_memory_scalers(
            probe_state, memory_scales_with, **metric_kwargs
        )
        resolved_floor = float(metrics[0])
    return resolved, resolved_floor


def _call_with_shrink_inner[T, R](
    items: list[T],
    run: RunFn[T, R],
    *,
    scaler: float,
    floor: float,
    same_batch_retry: bool,
    log: logging.Logger,
) -> list[R]:
    try:
        results = run(items, scaler)
    except (MemoryError, RuntimeError, ValueError) as exc:
        if is_max_metric_error(exc):
            return _on_capacity_failure(
                items,
                run,
                scaler=scaler,
                floor=floor,
                same_batch_retry=False,
                log=log,
                exc=exc,
                kind="max_metric",
            )
        if isinstance(exc, MemoryError | RuntimeError) and is_cuda_oom_error(exc):
            return _on_capacity_failure(
                items,
                run,
                scaler=scaler,
                floor=floor,
                same_batch_retry=same_batch_retry,
                log=log,
                exc=exc,
                kind="oom",
            )
        raise

    if len(results) != len(items):
        raise RuntimeError(
            f"run() returned {len(results)} results for {len(items)} items"
        )
    return list(results)


def _on_capacity_failure[T, R](
    items: list[T],
    run: RunFn[T, R],
    *,
    scaler: float,
    floor: float,
    same_batch_retry: bool,
    log: logging.Logger,
    exc: BaseException,
    kind: CapacityFailureKind,
) -> list[R]:
    report = release_gpu_memory(logger=log)

    match kind:
        case "oom" if same_batch_retry:
            log.warning(
                "TorchSim batch of %d item(s) ran out of GPU memory (%s). "
                "%s. Retrying the same batch.",
                len(items),
                exc,
                report,
            )
            return _call_with_shrink_inner(
                items,
                run,
                scaler=scaler,
                floor=floor,
                same_batch_retry=False,
                log=log,
            )
        case "oom" | "max_metric":
            pass
        case _:
            assert_never(kind)

    new_scaler = halve_scaler(scaler, floor)
    if new_scaler < scaler - 1e-12:
        log.warning(
            "TorchSim batch of %d item(s) failed (%s: %s). %s. "
            "Halving max_memory_scaler %.4g -> %.4g (floor %.4g).",
            len(items),
            kind,
            exc,
            report,
            scaler,
            new_scaler,
            floor,
        )
        return _call_with_shrink_inner(
            items,
            run,
            scaler=new_scaler,
            floor=floor,
            same_batch_retry=True,
            log=log,
        )

    if len(items) == 1:
        raise ShrinkExhaustedError(
            f"TorchSim ran out of GPU capacity on one item ({exc}). {report}."
        ) from exc

    mid = len(items) // 2
    log.warning(
        "TorchSim batch of %d item(s) still does not fit at single-system "
        "floor %.4g (%s: %s). %s. Retrying as %d and %d.",
        len(items),
        floor,
        kind,
        exc,
        report,
        mid,
        len(items) - mid,
    )
    left = _call_with_shrink_inner(
        items[:mid],
        run,
        scaler=scaler,
        floor=floor,
        same_batch_retry=True,
        log=log,
    )
    right = _call_with_shrink_inner(
        items[mid:],
        run,
        scaler=scaler,
        floor=floor,
        same_batch_retry=True,
        log=log,
    )
    return left + right


__all__ = [
    "ShrinkExhaustedError",
    "call_with_shrink",
]
