"""Unit tests for admit-all batcher constructors (no GPU)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from torchsim_batch.policy import admit_all_batcher, admit_all_binning_batcher


def test_admit_all_batcher_sets_infinite_scaler():
    fake_cls = MagicMock(return_value=SimpleNamespace(max_memory_scaler=float("inf")))
    with patch("torchsim_batch.policy.ts.InFlightAutoBatcher", fake_cls):
        batcher = admit_all_batcher(model=object())
    assert math.isinf(batcher.max_memory_scaler)
    kwargs = fake_cls.call_args.kwargs
    assert math.isinf(kwargs["max_memory_scaler"])
    assert kwargs["memory_scales_with"] == "n_atoms"
    assert kwargs["max_memory_padding"] == 1.0


def test_admit_all_binning_batcher_sets_infinite_scaler():
    fake_cls = MagicMock(return_value=SimpleNamespace(max_memory_scaler=float("inf")))
    with patch("torchsim_batch.policy.ts.BinningAutoBatcher", fake_cls):
        batcher = admit_all_binning_batcher(model=object())
    assert math.isinf(batcher.max_memory_scaler)
    kwargs = fake_cls.call_args.kwargs
    assert math.isinf(kwargs["max_memory_scaler"])
    assert kwargs["memory_scales_with"] == "n_atoms"
    assert kwargs["max_memory_padding"] == 1.0
