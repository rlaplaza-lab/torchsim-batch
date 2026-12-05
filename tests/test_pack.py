"""Unit tests for device-byte packing (no GPU required)."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from torchsim_batch.measure import ProbeOomError
from torchsim_batch.pack import DoesNotFitError, call_packed


def _ok(items):
    return list(items)


def test_empty_items():
    assert call_packed([], _ok, model=object()) == []


def test_single_chunk_passthrough():
    peaks = {1: 100, 2: 200, 4: 400}

    def measure(model, states):
        return peaks[len(states)]

    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=1_000),
        patch("torchsim_batch.pack.measure_peak_bytes", side_effect=measure),
    ):
        assert call_packed(["a", "b", "c", "d"], _ok, model=object()) == [
            "a",
            "b",
            "c",
            "d",
        ]


def test_doubling_stops_and_binary_search_commits_largest_fit():
    peaks = {1: 100, 2: 200, 3: 300, 4: 900}
    measured: list[int] = []
    runs: list[tuple] = []

    def measure(model, states):
        measured.append(len(states))
        return peaks[len(states)]

    def run(items):
        runs.append(tuple(items))
        return list(items)

    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=500),
        patch("torchsim_batch.pack.measure_peak_bytes", side_effect=measure),
    ):
        out = call_packed(["a", "b", "c", "d"], run, model=object())

    assert out == ["a", "b", "c", "d"]
    assert runs == [("a", "b", "c"), ("d",)]
    assert 3 in measured and 4 in measured


def test_probe_oom_treated_as_over_budget():
    measured: list[int] = []
    runs: list[tuple] = []

    def measure(model, states):
        measured.append(len(states))
        if len(states) >= 2:
            raise ProbeOomError("oom")
        return 100

    def run(items):
        runs.append(tuple(items))
        return list(items)

    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=1_000),
        patch("torchsim_batch.pack.measure_peak_bytes", side_effect=measure),
    ):
        out = call_packed(["a", "b", "c"], run, model=object())

    assert out == ["a", "b", "c"]
    assert all(len(r) == 1 for r in runs)
    assert 2 in measured


def test_single_system_over_budget_raises():
    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=50),
        patch("torchsim_batch.pack.measure_peak_bytes", return_value=100),
        pytest.raises(DoesNotFitError, match="does not fit"),
    ):
        call_packed(["only"], _ok, model=object())


def test_single_system_oom_raises():
    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=1_000),
        patch(
            "torchsim_batch.pack.measure_peak_bytes",
            side_effect=ProbeOomError("oom"),
        ),
        pytest.raises(DoesNotFitError, match="does not fit"),
    ):
        call_packed(["only"], _ok, model=object())


def test_second_chunk_reuses_count():
    runs: list[tuple] = []
    measured: list[tuple[int, int]] = []
    chunk_idx = {"n": 0}

    def measure(model, states):
        measured.append((chunk_idx["n"], len(states)))
        return 100 * len(states)

    def run(items):
        runs.append(tuple(items))
        chunk_idx["n"] += 1
        return list(items)

    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=250),
        patch("torchsim_batch.pack.measure_peak_bytes", side_effect=measure),
    ):
        out = call_packed(["a", "b", "c", "d"], run, model=object())

    assert out == ["a", "b", "c", "d"]
    assert runs == [("a", "b"), ("c", "d")]
    assert next(m for m in measured if m[0] == 1)[1] == 2


def test_run_called_once_per_chunk():
    runs: list[int] = []

    def run(items):
        runs.append(len(items))
        return list(items)

    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=25),
        patch(
            "torchsim_batch.pack.measure_peak_bytes",
            side_effect=lambda model, states: 10 * len(states),
        ),
    ):
        call_packed(["a", "b", "c"], run, model=object())

    assert runs == [2, 1]


def test_result_length_mismatch_raises():
    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=1_000),
        patch("torchsim_batch.pack.measure_peak_bytes", return_value=10),
        pytest.raises(RuntimeError, match=r"returned .* results"),
    ):
        call_packed(["a", "b"], lambda items: list(items)[:-1], model=object())


def test_two_peak_stops_doubling_without_search():
    measured: list[int] = []

    def measure(model, states):
        measured.append(len(states))
        return 100 * len(states)

    with (
        patch("torchsim_batch.pack.budget_bytes", return_value=350),
        patch("torchsim_batch.pack.measure_peak_bytes", side_effect=measure),
    ):
        out = call_packed(
            ["a", "b", "c"],
            lambda items: list(items),
            model=object(),
        )

    assert out == ["a", "b", "c"]
    assert 3 not in measured
