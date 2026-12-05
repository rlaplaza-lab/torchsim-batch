# torchsim-batch

Shared TorchSim autobatch probe and OOM shrink ladder used by
[scgo](https://github.com/rlaplaza-lab/scgo) and metalsurfer.

TorchSim probes GPU capacity with a geometric climb
(`determine_max_batch_size`). This package always sets an explicit scaler and
retries / halves / splits when a real OOM still happens after the probe.
See [UPSTREAM.md](UPSTREAM.md).

Requires TorchSim **main** after [#643](https://github.com/TorchSim/torch-sim/pull/643)
(probe fixes). PyPI `0.6.2` is not enough; `pyproject.toml` pins a git commit
until the next release.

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
pytest -m gpu -q          # CUDA smoke + LJ probe/shrink (needs NVIDIA GPU)
```

CI runs ruff, mypy, and vulture on every PR, then the CPU test matrix on
Python 3.12/3.13. GPU tests stay local.

## Usage

```python
from torchsim_batch import call_with_shrink, inflight_batcher, probe_scaler

scaler = probe_scaler(state, model, max_atoms_to_try=10_000)

def run(items, scaler):
    batcher = inflight_batcher(model, max_memory_scaler=scaler)
    # ... call ts.optimize / ts.static with that batcher ...
    return results  # same length as items

results = call_with_shrink(
    items,
    run,
    scaler=scaler,
    floor=max_n_atoms,  # under memory_scales_with="n_atoms"
)
```

## License

MIT
