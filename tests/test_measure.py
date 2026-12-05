"""Unit tests for device-byte peak measurement (no GPU required)."""

from __future__ import annotations

from contextlib import ExitStack
from unittest.mock import MagicMock, patch

import pytest

from torchsim_batch.measure import (
    DEFAULT_SAFETY,
    ProbeOomError,
    budget_bytes,
    free_bytes,
    measure_peak_bytes,
)


def _enter_cuda_measure_patches(
    stack: ExitStack,
    *,
    free_side_effect: list[int],
    reserved_before: int = 0,
    max_reserved: int = 0,
) -> None:
    stack.enter_context(patch("torchsim_batch.measure.release_gpu_memory"))
    stack.enter_context(
        patch("torchsim_batch.measure.free_bytes", side_effect=free_side_effect)
    )
    stack.enter_context(
        patch("torchsim_batch.measure.torch.cuda.reset_peak_memory_stats")
    )
    stack.enter_context(
        patch(
            "torchsim_batch.measure.torch.cuda.memory_reserved",
            return_value=reserved_before,
        )
    )
    stack.enter_context(
        patch(
            "torchsim_batch.measure.torch.cuda.max_memory_reserved",
            return_value=max_reserved,
        )
    )
    stack.enter_context(patch("torchsim_batch.measure.torch.cuda.synchronize"))
    stack.enter_context(
        patch("torchsim_batch.measure._warp_mempool_high", return_value=0)
    )


def test_budget_bytes_applies_safety_after_release():
    with (
        patch("torchsim_batch.measure.release_gpu_memory") as release,
        patch("torchsim_batch.measure.free_bytes", return_value=1_000),
    ):
        assert budget_bytes(0.9) == 900
    release.assert_called_once()


def test_budget_bytes_can_skip_release():
    with (
        patch("torchsim_batch.measure.release_gpu_memory") as release,
        patch("torchsim_batch.measure.free_bytes", return_value=1_000),
    ):
        assert budget_bytes(0.5, release=False) == 500
    release.assert_not_called()


def test_budget_bytes_rejects_bad_safety():
    with pytest.raises(ValueError, match="safety"):
        budget_bytes(0.0)


def test_default_safety_is_point_nine():
    assert pytest.approx(0.9) == DEFAULT_SAFETY


def test_free_bytes_reads_mem_get_info():
    with patch(
        "torchsim_batch.measure.torch.cuda.mem_get_info",
        return_value=(123, 456),
    ):
        assert free_bytes() == 123


def test_measure_peak_bytes_returns_free_drop():
    model = MagicMock()
    state = object()

    with ExitStack() as stack:
        _enter_cuda_measure_patches(stack, free_side_effect=[2_000, 1_200])
        concat = stack.enter_context(
            patch("torchsim_batch.measure.ts.concatenate_states")
        )
        peak = measure_peak_bytes(model, [state])

    assert peak == 800
    model.assert_called_once_with(state)
    concat.assert_not_called()


def test_measure_peak_bytes_uses_reserved_growth_when_free_unchanged():
    model = MagicMock()

    with ExitStack() as stack:
        _enter_cuda_measure_patches(
            stack,
            free_side_effect=[5_000, 5_000],
            reserved_before=1_000,
            max_reserved=4_000,
        )
        assert measure_peak_bytes(model, [object()]) == 3_000


def test_measure_peak_bytes_takes_max_of_free_and_reserved():
    model = MagicMock()

    with ExitStack() as stack:
        _enter_cuda_measure_patches(
            stack,
            free_side_effect=[10_000, 7_000],
            reserved_before=0,
            max_reserved=1_000,
        )
        assert measure_peak_bytes(model, [object()]) == 3_000


def test_measure_peak_bytes_concatenates_multiple_states():
    model = MagicMock()
    states = [object(), object()]
    concat_state = object()

    with ExitStack() as stack:
        _enter_cuda_measure_patches(stack, free_side_effect=[5_000, 4_000])
        concat = stack.enter_context(
            patch(
                "torchsim_batch.measure.ts.concatenate_states",
                return_value=concat_state,
            )
        )
        peak = measure_peak_bytes(model, states)

    assert peak == 1_000
    concat.assert_called_once_with(states)
    model.assert_called_once_with(concat_state)


def test_measure_peak_bytes_clamps_negative_drop():
    model = MagicMock()

    with ExitStack() as stack:
        _enter_cuda_measure_patches(stack, free_side_effect=[1_000, 1_500])
        assert measure_peak_bytes(model, [object()]) == 0


def test_measure_peak_bytes_rejects_empty():
    with pytest.raises(ValueError, match="non-empty"):
        measure_peak_bytes(object(), [])


def test_measure_peak_bytes_wraps_cuda_oom():
    model = MagicMock(side_effect=RuntimeError("CUDA out of memory"))

    with (
        patch("torchsim_batch.measure.release_gpu_memory") as release,
        patch("torchsim_batch.measure.free_bytes", return_value=1_000),
        patch("torchsim_batch.measure.torch.cuda.reset_peak_memory_stats"),
        patch("torchsim_batch.measure.torch.cuda.memory_reserved", return_value=0),
        patch("torchsim_batch.measure._warp_mempool_high", return_value=0),
        patch("torchsim_batch.measure.is_cuda_oom_error", return_value=True),
        pytest.raises(ProbeOomError, match="ran out of GPU memory"),
    ):
        measure_peak_bytes(model, [object()])

    assert release.call_count >= 2


def test_measure_peak_bytes_propagates_non_oom():
    model = MagicMock(side_effect=RuntimeError("kernel failed"))

    with (
        patch("torchsim_batch.measure.release_gpu_memory"),
        patch("torchsim_batch.measure.free_bytes", return_value=1_000),
        patch("torchsim_batch.measure.torch.cuda.reset_peak_memory_stats"),
        patch("torchsim_batch.measure.torch.cuda.memory_reserved", return_value=0),
        patch("torchsim_batch.measure._warp_mempool_high", return_value=0),
        patch("torchsim_batch.measure.is_cuda_oom_error", return_value=False),
        pytest.raises(RuntimeError, match="kernel failed"),
    ):
        measure_peak_bytes(model, [object()])
