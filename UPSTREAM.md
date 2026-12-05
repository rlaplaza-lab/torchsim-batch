# Upstream notes for torch-sim

This package targets TorchSim **main** after the autobatch probe fixes in
[#643](https://github.com/TorchSim/torch-sim/pull/643) and
[#631](https://github.com/TorchSim/torch-sim/pull/631). PyPI **0.6.2** does
not include them yet; pin a post-#643 commit (see `pyproject.toml`) until the
next release.

## What this package does instead of TorchSim's probe

TorchSim still estimates capacity with a geometric climb
(`determine_max_batch_size`) and packs with a `memory_scales_with` metric.
That is a scaling law: it cannot cover every MLIP backend.

This package sizes batches by measuring the free-byte drop of a confirming
`model(state)` on real prefixes (`call_packed`). TorchSim's batcher is only
asked to keep that chunk together (`admit_all_batcher` with an infinite
scaler).

## Still out of scope upstream (keep here)

- Device-byte packing (`call_packed`) and the admit-all batcher helpers.
- Dropping reliance on `memory_scales_with` for capacity decisions.
