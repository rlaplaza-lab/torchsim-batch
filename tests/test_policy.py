"""Unit tests for probe caps and explicit scalers (no GPU)."""

from __future__ import annotations

import math
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from torch_sim.autobatching import DEFAULT_OOM_ERROR_MESSAGES

from torchsim_batch.policy import (
    OOM_ERROR_MESSAGES,
    binning_batcher,
    compute_explicit_scaler,
    halve_scaler,
    inflight_batcher,
    probe_scaler,
    resolve_probe_cap,
)


def test_oom_error_messages_match_upstream():
    assert tuple(DEFAULT_OOM_ERROR_MESSAGES) == OOM_ERROR_MESSAGES


def test_resolve_probe_cap_override():
    assert resolve_probe_cap(100, 10, override=12_345) == 12_345


def test_resolve_probe_cap_floor():
    # 2 * 10 * 1 = 20 -> bucketed to 5000, then floor at 5000
    assert resolve_probe_cap(10, 1) == 5_000


def test_resolve_probe_cap_ceiling():
    # 2 * 100_000 * 10 = 2_000_000 -> clamped to 200_000
    assert resolve_probe_cap(100_000, 10) == 200_000


def test_resolve_probe_cap_buckets():
    # 2 * 100 * 4 = 800 -> ceil to 5000
    assert resolve_probe_cap(100, 4) == 5_000
    # 2 * 2500 * 2 = 10_000 -> exactly on a 5000 boundary
    assert resolve_probe_cap(2500, 2) == 10_000
    # 2 * 2501 * 2 = 10_004 -> ceil to 15_000
    assert resolve_probe_cap(2501, 2) == 15_000


def test_compute_explicit_scaler_floors_at_max_metric():
    # n_fit=1, metric=866, padding=0.8 -> 692.8, but floor at 866
    scaler = compute_explicit_scaler(
        n_fit=1, metric=866.0, padding=0.8, max_metric_in_batch=866.0
    )
    assert scaler == pytest.approx(866.0)


def test_compute_explicit_scaler_uses_probe_when_larger():
    scaler = compute_explicit_scaler(
        n_fit=4, metric=100.0, padding=1.0, max_metric_in_batch=100.0
    )
    assert scaler == pytest.approx(400.0)


def test_compute_explicit_scaler_rejects_bad_padding():
    with pytest.raises(ValueError, match="padding"):
        compute_explicit_scaler(
            n_fit=1, metric=10.0, padding=1.05, max_metric_in_batch=10.0
        )
    with pytest.raises(ValueError, match="padding"):
        compute_explicit_scaler(
            n_fit=1, metric=10.0, padding=0.0, max_metric_in_batch=10.0
        )


def test_compute_explicit_scaler_rejects_n_fit_below_one():
    with pytest.raises(ValueError, match="n_fit"):
        compute_explicit_scaler(
            n_fit=0, metric=50.0, padding=1.0, max_metric_in_batch=50.0
        )


def test_compute_explicit_scaler_rejects_bad_metric():
    with pytest.raises(ValueError, match="metric"):
        compute_explicit_scaler(
            n_fit=1, metric=-1.0, padding=1.0, max_metric_in_batch=10.0
        )
    with pytest.raises(ValueError, match="max_metric_in_batch"):
        compute_explicit_scaler(
            n_fit=1, metric=10.0, padding=1.0, max_metric_in_batch=float("nan")
        )


def test_halve_scaler_floors():
    assert halve_scaler(400.0, 100.0) == pytest.approx(200.0)
    assert halve_scaler(150.0, 100.0) == pytest.approx(100.0)
    assert halve_scaler(100.0, 100.0) == pytest.approx(100.0)


def test_halve_scaler_rejects_bad_inputs():
    with pytest.raises(ValueError, match="floor"):
        halve_scaler(100.0, 0.0)
    with pytest.raises(ValueError, match="scaler"):
        halve_scaler(-1.0, 10.0)


def test_probe_scaler_omits_oom_message_uses_upstream_default():
    state = SimpleNamespace(n_atoms=50)
    model = object()

    with (
        patch(
            "torchsim_batch.policy.calculate_memory_scalers",
            return_value=[50.0],
        ) as calc,
        patch(
            "torchsim_batch.policy.determine_max_batch_size",
            return_value=3,
        ) as det,
    ):
        scaler = probe_scaler(
            state,
            model,
            memory_scales_with="n_atoms",
            padding=1.0,
            max_atoms_to_try=10_000,
            max_metric_in_batch=50.0,
        )

    calc.assert_called_once()
    assert "oom_error_message" not in det.call_args.kwargs
    assert det.call_args.kwargs["max_atoms"] == 10_000
    assert scaler == pytest.approx(150.0)  # 3 * 50 * 1.0
    assert math.isfinite(scaler)


def test_inflight_batcher_sets_explicit_scaler():
    fake_cls = MagicMock(return_value=SimpleNamespace(max_memory_scaler=200.0))
    with patch("torchsim_batch.policy.ts.InFlightAutoBatcher", fake_cls):
        batcher = inflight_batcher(
            model=object(),
            max_memory_scaler=200.0,
            max_atoms_to_try=5_000,
        )
    assert batcher.max_memory_scaler == 200.0
    kwargs = fake_cls.call_args.kwargs
    assert kwargs["max_memory_scaler"] == 200.0
    assert kwargs["max_memory_scaler"] is not None
    assert kwargs["memory_scales_with"] == "n_atoms"
    assert kwargs["max_memory_padding"] == 1.0
    assert "oom_error_message" not in kwargs


def test_binning_batcher_sets_explicit_scaler():
    fake_cls = MagicMock(return_value=SimpleNamespace(max_memory_scaler=150.0))
    with patch("torchsim_batch.policy.ts.BinningAutoBatcher", fake_cls):
        batcher = binning_batcher(
            model=object(),
            max_memory_scaler=150.0,
            max_atoms_to_try=5_000,
        )
    assert batcher.max_memory_scaler == 150.0
    kwargs = fake_cls.call_args.kwargs
    assert kwargs["max_memory_scaler"] == 150.0
    assert kwargs["max_memory_padding"] == 1.0
    assert "oom_error_message" not in kwargs


def test_inflight_batcher_rejects_none_scaler():
    with pytest.raises(ValueError, match="max_memory_scaler must be set explicitly"):
        inflight_batcher(model=object(), max_memory_scaler=None)
