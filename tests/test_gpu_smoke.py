"""CUDA smoke and light TorchSim integration (requires NVIDIA GPU)."""

from __future__ import annotations

import math

import pytest
import torch

from torchsim_batch import (
    call_with_shrink,
    is_cuda_oom_error,
    probe_scaler,
    release_gpu_memory,
)

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not torch.cuda.is_available(),
        reason="NVIDIA CUDA required",
    ),
]


def test_release_gpu_memory_reports_torch_stats():
    _ = torch.zeros(1024, device="cuda")
    report = release_gpu_memory()
    assert "->" in report
    assert "torch allocated=" in report
    assert "free=" in report


def test_is_cuda_oom_error_recognizes_torch_type():
    exc = torch.cuda.OutOfMemoryError("CUDA out of memory. Tried to allocate 1.00 GiB")
    assert is_cuda_oom_error(exc) is True


def test_probe_scaler_and_call_with_shrink_lj():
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
    model = LennardJonesModel(device=device, dtype=dtype)
    state = ts.initialize_state(atoms, device=device, dtype=dtype)
    metric = float(state.n_atoms)

    scaler = probe_scaler(
        state,
        model,
        memory_scales_with="n_atoms",
        max_atoms_to_try=500,
        max_metric_in_batch=metric,
    )
    assert math.isfinite(scaler)
    assert scaler >= metric

    def run(items, used_scaler):
        assert used_scaler == scaler
        return [(used_scaler, item) for item in items]

    items = ["a", "b", "c"]
    out = call_with_shrink(items, run, scaler=scaler, floor=metric)
    assert out == [(scaler, "a"), (scaler, "b"), (scaler, "c")]
