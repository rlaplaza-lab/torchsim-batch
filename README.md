# torchsim-batch

Shared TorchSim autobatch probe and OOM shrink ladder used by
[scgo](https://github.com/rlaplaza-lab/scgo) and metalsurfer.

TorchSim 0.6.2 already probes GPU capacity with a geometric climb
(`determine_max_batch_size`), but leaving `max_memory_scaler=None` can reject a
batch that just fit, and a real OOM after the probe has no shrink path. This
package always sets an explicit scaler and retries / halves / splits on failure.
See [UPSTREAM.md](UPSTREAM.md) for the torch-sim bugs this works around.

## Install

```bash
pip install -e /path/to/torchsim-batch
```

Requires `torch` and `torch-sim-atomistic>=0.6.2`.

## Tests and lint

Use the **`scgo`** conda env (Python 3.12, torch-sim 0.6.2, CUDA):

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
