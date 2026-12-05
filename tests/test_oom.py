"""Unit tests for CUDA OOM classification and release (no GPU required)."""

from __future__ import annotations

import pytest

from torchsim_batch.oom import (
    is_cuda_oom_error,
    is_max_metric_error,
    release_gpu_memory,
)


@pytest.mark.parametrize(
    "msg",
    [
        "CUDA out of memory. Tried to allocate 2.00 GiB",
        "cuda out of memory",
        "CUDA OOM",
        "RuntimeError: out of gpu memory",
        "Failed to allocate 108 bytes on device 'cuda:0'",
        "failed to allocate 64 bytes on device 'cuda'",
    ],
)
def test_is_cuda_oom_error_true(msg):
    assert is_cuda_oom_error(RuntimeError(msg)) is True


@pytest.mark.parametrize(
    "msg",
    [
        "out of memory",  # bare, no CUDA/GPU
        "Failed to allocate 108 bytes on device 'cpu'",
        "ValueError: bad input",
        "CUDA kernel launch failed",
    ],
)
def test_is_cuda_oom_error_false(msg):
    assert is_cuda_oom_error(RuntimeError(msg)) is False


def test_is_cuda_oom_error_walks_cause():
    inner = RuntimeError("CUDA out of memory")
    outer = RuntimeError("wrapper")
    outer.__cause__ = inner
    assert is_cuda_oom_error(outer) is True


def test_is_cuda_oom_error_walks_context():
    inner = RuntimeError("CUDA out of memory")
    outer = RuntimeError("wrapper")
    outer.__context__ = inner
    outer.__cause__ = None
    outer.__suppress_context__ = False
    assert is_cuda_oom_error(outer) is True


def test_is_cuda_oom_error_ignores_suppressed_context():
    inner = RuntimeError("CUDA out of memory")
    outer = RuntimeError("wrapper")
    outer.__context__ = inner
    outer.__cause__ = None
    outer.__suppress_context__ = True
    assert is_cuda_oom_error(outer) is False


def test_is_max_metric_error():
    assert is_max_metric_error(
        ValueError("State metric=12 is greater than max_metric 10")
    )
    assert not is_max_metric_error(ValueError("unrelated"))
    assert not is_max_metric_error(RuntimeError("greater than max_metric 10"))


def test_release_gpu_memory_returns_snapshot_without_torch_cuda():
    report = release_gpu_memory()
    assert "->" in report
