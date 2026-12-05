# torchsim-batch

Pack TorchSim batches by confirmed device-byte peaks. Used by
[scgo](https://github.com/rlaplaza-lab/scgo) and metalsurfer.

A confirming `model(state)` on a real prefix measures the drop in
`cudaMemGetInfo` free memory. Only prefixes whose peak already fits under
`safety * free` are passed to the caller's `run`. No atom/edge/density
scaler, no geometric OOM climb, no shrink ladder. See
[UPSTREAM.md](UPSTREAM.md).

Requires TorchSim **main** after [#643](https://github.com/TorchSim/torch-sim/pull/643).
PyPI `0.6.2` is not enough; `pyproject.toml` pins a git commit until the
next release.

## Install

```bash
pip install -e /path/to/torchsim-batch
```

Requires `torch` and TorchSim from the pinned git revision in
`pyproject.toml` (or a newer release that includes #643 / #631).
TorchSim `main` still reports version `0.6.2`, so if a PyPI wheel is
already installed, uninstall it first:

```bash
pip uninstall -y torch-sim-atomistic
pip install -e ".[dev]"
```

## Tests and lint

Use the **`scgo`** conda env (Python 3.12, CUDA). Install this package so
pip pulls the pinned TorchSim commit (or install TorchSim from a local
checkout first):

```bash
conda activate scgo
cd /path/to/torchsim-batch
pip install -e ".[dev]"

ruff format --check src tests
ruff check src tests
mypy
vulture

pytest -m "not gpu" -q    # CPU / mocked suite
pytest -m gpu -q          # CUDA smoke + LJ packing (needs NVIDIA GPU)
```

CI runs ruff, mypy, and vulture on every PR, then the CPU test matrix on
Python 3.12/3.13. GPU tests stay local.

## Usage

```python
from torchsim_batch import admit_all_batcher, call_packed

def run(chunk):
    batcher = admit_all_batcher(model)
    # ... call ts.optimize / ts.static with that batcher on chunk ...
    return results  # same length as chunk

results = call_packed(states, run, model, safety=0.9)
```

`admit_all_batcher` hands TorchSim an infinite `max_memory_scaler` so it
keeps the already-confirmed chunk together. Lower `safety` when the real
`run` allocates much more than one forward (heavy FIRE / LBFGS history).

## License

MIT
