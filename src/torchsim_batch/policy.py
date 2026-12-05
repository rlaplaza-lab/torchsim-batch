"""Batcher constructors that keep a pre-sized chunk together."""

from __future__ import annotations

from typing import Any, Literal

import torch_sim as ts

_ADMIT_ALL_SCALER = float("inf")
_ADMIT_ALL_SCALES_WITH: Literal["n_atoms"] = "n_atoms"


def admit_all_batcher(model: Any) -> Any:
    """``InFlightAutoBatcher`` that keeps a byte-confirmed chunk together."""
    return ts.InFlightAutoBatcher(
        model=model,
        memory_scales_with=_ADMIT_ALL_SCALES_WITH,
        max_memory_scaler=_ADMIT_ALL_SCALER,
        max_memory_padding=1.0,
    )


def admit_all_binning_batcher(model: Any) -> Any:
    """``BinningAutoBatcher`` that keeps a byte-confirmed chunk together."""
    return ts.BinningAutoBatcher(
        model=model,
        memory_scales_with=_ADMIT_ALL_SCALES_WITH,
        max_memory_scaler=_ADMIT_ALL_SCALER,
        max_memory_padding=1.0,
    )
