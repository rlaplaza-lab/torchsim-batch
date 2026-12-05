"""Stringent CUDA integration tests (requires NVIDIA GPU)."""

from __future__ import annotations

import gc
from typing import Any
from unittest.mock import patch

import pytest
import torch

from torchsim_batch import (
    DoesNotFitError,
    call_packed,
    is_cuda_oom_error,
    measure_peak_bytes,
    release_gpu_memory,
)
from torchsim_batch.measure import budget_bytes, free_bytes

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="NVIDIA CUDA required",
    ),
]

_SCRATCH_PER_SYSTEM = 32 * 1024 * 1024


class _ScalingScratchModel:
    """MLIP wrapper that allocates ``bytes_per_system * n_systems`` per forward."""

    def __init__(self, inner: Any, bytes_per_system: int = _SCRATCH_PER_SYSTEM) -> None:
        self.inner = inner
        self.bytes_per_system = bytes_per_system
        self.device = inner.device

    def __call__(self, state: Any) -> Any:
        scratch = torch.empty(
            int(state.n_systems) * self.bytes_per_system,
            dtype=torch.uint8,
            device=self.device,
        )
        scratch.fill_(7)
        try:
            return self.inner(state)
        finally:
            del scratch


class _OomModel:
    """Model that always asks for more memory than the device has."""

    def __call__(self, state: Any) -> Any:
        total = int(torch.cuda.mem_get_info()[1])
        _ = torch.empty(total + (256 * 1024 * 1024), dtype=torch.uint8, device="cuda")
        return {"energy": torch.zeros(int(state.n_systems), device="cuda")}


def _lj_states(n: int) -> tuple[_ScalingScratchModel, list[Any]]:
    pytest.importorskip("ase")
    import torch_sim as ts
    from ase import Atoms
    from torch_sim.models.lennard_jones import LennardJonesModel

    device = torch.device("cuda")
    dtype = torch.float64
    atoms = Atoms(
        "Ar4",
        positions=[[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 2.0, 0.0]],
        cell=[6.0, 6.0, 6.0],
        pbc=True,
    )
    inner = LennardJonesModel(device=device, dtype=dtype)
    template = ts.initialize_state(atoms, device=device, dtype=dtype)
    return _ScalingScratchModel(inner), [template[0] for _ in range(n)]


def test_release_gpu_memory_reports_torch_stats():
    _ = torch.zeros(1024, device="cuda")
    report = release_gpu_memory()
    assert "torch allocated=" in report
    assert "free=" in report


def test_is_cuda_oom_error_recognizes_torch_type():
    exc = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB")
    assert is_cuda_oom_error(exc) is True


def test_measure_peak_bytes_positive_and_scales_with_batch():
    model, states = _lj_states(4)
    release_gpu_memory()
    measure_peak_bytes(model, states[:1])  # warm CUDA / LJ buffers
    release_gpu_memory()

    peak1 = measure_peak_bytes(model, states[:1])
    peak2 = measure_peak_bytes(model, states[:2])
    peak4 = measure_peak_bytes(model, states[:4])

    assert peak1 >= _SCRATCH_PER_SYSTEM * 0.5
    assert peak2 > peak1
    assert peak4 > peak2
    assert peak4 >= 3 * peak1 * 0.5


def test_call_packed_preserves_order_and_runs_once_per_chunk():
    model, states = _lj_states(6)
    runs: list[tuple[int, ...]] = []

    def run(chunk: list[Any]) -> list[int]:
        runs.append(tuple(id(s) for s in chunk))
        peak = measure_peak_bytes(model, list(chunk))
        assert peak <= budget_bytes(0.9, release=True)
        return list(range(len(chunk)))

    out = call_packed(states, run, model, safety=0.9)
    assert out == list(range(6))
    assert [i for chunk_ids in runs for i in chunk_ids] == [id(s) for s in states]


def test_call_packed_splits_under_tight_real_peaks():
    model, states = _lj_states(8)
    release_gpu_memory()
    peak1 = measure_peak_bytes(model, states[:1])
    peak2 = measure_peak_bytes(model, states[:2])
    assert peak2 > peak1 > 0

    tight_budget = int(2.3 * peak1)
    runs: list[int] = []
    probes: list[int] = []

    def counting_measure(model_: Any, states_: list[Any]) -> int:
        probes.append(len(states_))
        return real_measure(model_, states_)

    def run(chunk: list[Any]) -> list[int]:
        runs.append(len(chunk))
        assert real_measure(model, list(chunk)) <= tight_budget
        return [id(s) for s in chunk]

    import torchsim_batch.pack as pack_mod

    real_measure = pack_mod.measure_peak_bytes
    with (
        patch.object(pack_mod, "measure_peak_bytes", counting_measure),
        patch("torchsim_batch.pack.budget_bytes", return_value=tight_budget),
    ):
        out = call_packed(states, run, model, safety=0.9)
    release_gpu_memory()

    assert out == [id(s) for s in states]
    assert sum(runs) == 8
    assert len(runs) >= 3
    assert max(runs) <= 2
    assert len(probes) >= len(runs)


def test_call_packed_raises_on_hard_oom():
    pytest.importorskip("ase")
    import torch_sim as ts
    from ase import Atoms

    atoms = Atoms(
        "Ar2",
        positions=[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]],
        cell=[4.0, 4.0, 4.0],
        pbc=True,
    )
    state = ts.initialize_state(atoms, device=torch.device("cuda"), dtype=torch.float64)

    with pytest.raises(DoesNotFitError, match="single system"):
        call_packed([state], lambda chunk: list(chunk), _OomModel(), safety=0.9)

    release_gpu_memory()
    assert torch.ones(1024, device="cuda").sum().item() == 1024
    gc.collect()
    release_gpu_memory()


def test_call_packed_commits_one_under_tight_budget():
    model, states = _lj_states(4)
    release_gpu_memory()
    peak1 = measure_peak_bytes(model, states[:1])
    runs: list[int] = []

    def run(chunk: list[Any]) -> list[Any]:
        runs.append(len(chunk))
        return list(chunk)

    with patch("torchsim_batch.pack.budget_bytes", return_value=int(1.3 * peak1)):
        out = call_packed(states, run, model, safety=0.9)

    assert len(out) == 4
    assert runs == [1, 1, 1, 1]


def test_budget_bytes_respects_safety_on_live_device():
    release_gpu_memory()
    free = free_bytes()
    assert budget_bytes(1.0, release=False) == free
    assert budget_bytes(0.5, release=False) == free // 2
