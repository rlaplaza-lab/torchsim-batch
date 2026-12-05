"""Unit tests for call_with_shrink (no GPU)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from torchsim_batch.shrink import ShrinkExhaustedError, call_with_shrink


def _ok(items, scaler):
    return [(scaler, item) for item in items]


def test_call_with_shrink_success_passthrough():
    items = ["a", "b", "c"]
    out = call_with_shrink(items, _ok, scaler=400.0, floor=100.0)
    assert out == [(400.0, "a"), (400.0, "b"), (400.0, "c")]


def test_first_oom_retries_same_scaler():
    calls: list[tuple[tuple, float]] = []

    def run(items, scaler):
        calls.append((tuple(items), scaler))
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return list(items)

    with patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"):
        out = call_with_shrink(["x", "y"], run, scaler=400.0, floor=100.0)
    assert out == ["x", "y"]
    assert len(calls) == 2
    assert calls[0][1] == 400.0
    assert calls[1][1] == 400.0


def test_second_oom_halves_scaler():
    calls: list[float] = []

    def run(items, scaler):
        calls.append(scaler)
        if len(calls) <= 2:
            raise RuntimeError("CUDA out of memory")
        return list(items)

    with patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"):
        out = call_with_shrink(["x", "y"], run, scaler=400.0, floor=100.0)
    assert out == ["x", "y"]
    assert calls[0] == 400.0
    assert calls[1] == 400.0  # same-batch retry
    assert calls[2] == 200.0  # halved


def test_max_metric_halves_without_same_batch_retry():
    calls: list[float] = []

    def run(items, scaler):
        calls.append(scaler)
        if len(calls) == 1:
            raise ValueError("State metric=500 is greater than max_metric 400")
        return list(items)

    with patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"):
        out = call_with_shrink(["x"], run, scaler=400.0, floor=100.0)
    assert out == ["x"]
    assert calls == [400.0, 200.0]


def test_at_floor_splits_multi_item():
    calls: list[tuple[tuple, float]] = []

    def run(items, scaler):
        key = (tuple(items), scaler)
        calls.append(key)
        if len(items) > 1:
            raise RuntimeError("CUDA out of memory")
        return list(items)

    with patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"):
        # scaler already at floor -> after same-batch retry, split
        out = call_with_shrink(["a", "b"], run, scaler=100.0, floor=100.0)
    assert out == ["a", "b"]
    # first attempt + same-batch retry on ["a","b"], then each singleton
    assert ("a", "b") in {c[0] for c in calls}
    assert ("a",) in {c[0] for c in calls}
    assert ("b",) in {c[0] for c in calls}


def test_single_item_at_floor_raises():
    def run(items, scaler):
        raise RuntimeError("CUDA out of memory")

    with (
        patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"),
        pytest.raises(ShrinkExhaustedError, match="one item"),
    ):
        call_with_shrink(["only"], run, scaler=100.0, floor=100.0)


def test_non_oom_runtime_error_propagates():
    def run(items, scaler):
        raise RuntimeError("something else")

    with pytest.raises(RuntimeError, match="something else"):
        call_with_shrink(["x"], run, scaler=100.0, floor=100.0)


def test_empty_items():
    assert call_with_shrink([], _ok, scaler=100.0, floor=100.0) == []


def test_requires_scaler_or_probe():
    with pytest.raises(ValueError, match="explicit scaler"):
        call_with_shrink(["x"], _ok)


def test_result_length_mismatch_raises():
    def run(items, scaler):
        return list(items)[:-1]

    with pytest.raises(RuntimeError, match=r"returned .* results"):
        call_with_shrink(["a", "b"], run, scaler=100.0, floor=100.0)


def test_explicit_scaler_without_floor_defaults_floor_to_scaler():
    calls: list[float] = []

    def run(items, scaler):
        calls.append(scaler)
        raise RuntimeError("CUDA out of memory")

    with (
        patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"),
        pytest.raises(ShrinkExhaustedError),
    ):
        # floor defaults to scaler, so halving is a no-op and a single item
        # exhausts after the same-batch retry.
        call_with_shrink(["x"], run, scaler=200.0)
    assert calls == [200.0, 200.0]


def test_multi_step_halve_to_floor():
    calls: list[float] = []

    def run(items, scaler):
        calls.append(scaler)
        if scaler > 100.0:
            raise RuntimeError("CUDA out of memory")
        return list(items)

    with patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"):
        out = call_with_shrink(["x"], run, scaler=400.0, floor=100.0)
    assert out == ["x"]
    # 400 (fail) -> 400 retry (fail) -> 200 (fail) -> 200 retry (fail) -> 100
    assert calls[0] == 400.0
    assert calls[1] == 400.0
    assert calls[2] == 200.0
    assert calls[3] == 200.0
    assert calls[4] == 100.0


def test_same_batch_retry_disabled():
    calls: list[float] = []

    def run(items, scaler):
        calls.append(scaler)
        if len(calls) == 1:
            raise RuntimeError("CUDA out of memory")
        return list(items)

    with patch("torchsim_batch.shrink.release_gpu_memory", return_value="freed"):
        out = call_with_shrink(
            ["x"], run, scaler=400.0, floor=100.0, same_batch_retry=False
        )
    assert out == ["x"]
    assert calls == [400.0, 200.0]


def test_probe_path_resolves_scaler_and_floor():
    items = ["a", "b"]
    model = object()
    probe_state = object()

    with (
        patch(
            "torchsim_batch.shrink.resolve_probe_cap",
            return_value=10_000,
        ) as cap,
        patch(
            "torchsim_batch.shrink.probe_scaler",
            return_value=250.0,
        ) as probe,
        patch(
            "torchsim_batch.shrink.calculate_memory_scalers",
            return_value=[50.0],
        ),
    ):
        out = call_with_shrink(
            items,
            _ok,
            probe_state=probe_state,
            model=model,
            max_n_atoms=25,
        )

    cap.assert_called_once()
    probe.assert_called_once()
    assert out == [(250.0, "a"), (250.0, "b")]
