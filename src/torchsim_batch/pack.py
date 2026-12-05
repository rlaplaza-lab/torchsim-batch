"""Pack confirmed batches by measured device bytes."""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

from .measure import DEFAULT_SAFETY, ProbeOomError, budget_bytes, measure_peak_bytes

logger = logging.getLogger(__name__)

type RunFn[T, R] = Callable[[Sequence[T]], Sequence[R]]


class DoesNotFitError(RuntimeError):
    """Raised when a single system exceeds the GPU safety budget."""


def call_packed[T, R](
    items: Sequence[T],
    run: RunFn[T, R],
    model: Any,
    *,
    safety: float = DEFAULT_SAFETY,
) -> list[R]:
    """Confirm real prefixes against free GPU bytes, then call ``run`` once each.

    Chunks are prefixes of ``items``. Growth doubles while the measured peak
    stays under budget and ``2 * peak`` still fits; an over-budget or OOM
    probe binary-searches between the last confirmed size and the failure.
    """
    item_list = list(items)
    if not item_list:
        return []

    budget = budget_bytes(safety)
    results: list[R] = []
    offset = 0
    last_good_count = 1
    n = len(item_list)

    while offset < n:
        remaining = n - offset
        count = _confirm_prefix_count(
            item_list,
            offset=offset,
            remaining=remaining,
            start_count=min(last_good_count, remaining),
            model=model,
            budget=budget,
        )
        chunk = item_list[offset : offset + count]
        chunk_results = run(chunk)
        if len(chunk_results) != len(chunk):
            raise RuntimeError(
                f"run() returned {len(chunk_results)} results for {len(chunk)} items"
            )
        results.extend(chunk_results)
        last_good_count = count
        offset += count
        budget = budget_bytes(safety)

    return results


def _confirm_prefix_count[T](
    items: list[T],
    *,
    offset: int,
    remaining: int,
    start_count: int,
    model: Any,
    budget: int,
) -> int:
    """Return the largest confirmed prefix length starting at ``offset``."""
    start_count = min(max(1, start_count), remaining)
    peak = _try_measure(model, items[offset : offset + start_count])

    if peak is None or peak > budget:
        if start_count == 1:
            raise DoesNotFitError(
                f"single system does not fit in GPU safety budget {budget} bytes "
                f"(peak={peak}); item={items[offset]!r}"
            )
        return _binary_search_fit(
            items, offset=offset, lo=1, hi=start_count, model=model, budget=budget
        )

    confirmed = start_count
    confirmed_peak = peak

    while confirmed < remaining and (2 * confirmed_peak) <= budget:
        proposal = min(confirmed * 2, remaining)
        proposal_peak = _try_measure(model, items[offset : offset + proposal])
        if proposal_peak is not None and proposal_peak <= budget:
            confirmed = proposal
            confirmed_peak = proposal_peak
            continue
        return _binary_search_fit(
            items,
            offset=offset,
            lo=confirmed,
            hi=proposal,
            model=model,
            budget=budget,
        )

    return confirmed


def _binary_search_fit[T](
    items: list[T],
    *,
    offset: int,
    lo: int,
    hi: int,
    model: Any,
    budget: int,
) -> int:
    """Largest size in ``[lo, hi)`` that fits. ``hi`` already failed."""
    peak = _try_measure(model, items[offset : offset + lo])
    if peak is None or peak > budget:
        if lo == 1:
            raise DoesNotFitError(
                f"single system does not fit in GPU safety budget {budget} bytes; "
                f"item={items[offset]!r}"
            )
        return _binary_search_fit(
            items, offset=offset, lo=1, hi=lo, model=model, budget=budget
        )

    while lo + 1 < hi:
        mid = (lo + hi) // 2
        mid_peak = _try_measure(model, items[offset : offset + mid])
        if mid_peak is not None and mid_peak <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def _try_measure[T](model: Any, states: list[T]) -> int | None:
    """Return peak bytes, or ``None`` when the probe OOMs."""
    try:
        return measure_peak_bytes(model, states)
    except ProbeOomError:
        logger.debug("Probe of %d system(s) OOM; treating as over budget", len(states))
        return None


__all__ = [
    "DoesNotFitError",
    "call_packed",
]
