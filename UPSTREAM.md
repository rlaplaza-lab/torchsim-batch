# Upstream notes for torch-sim

This package targets TorchSim **main** after the autobatch probe fixes in
[#643](https://github.com/TorchSim/torch-sim/pull/643) and
[#631](https://github.com/TorchSim/torch-sim/pull/631). PyPI **0.6.2** does
not include them yet; pin a post-#643 commit (see `pyproject.toml`) until the
next release.

## Probe issues (done upstream)

| Issue | Status |
|-------|--------|
| Provisional `0.8` scaler rejects a peer | Fixed in #643 (floors at `first_metric`) |
| Size-1 probe OOM returns `1` | Fixed in #643 (raises instead) |
| Narrow OOM message matching | Broadened in #631 (`DEFAULT_OOM_ERROR_MESSAGES`) |

No further probe PR is needed. This package reuses upstream OOM defaults and
still always passes an **explicit** `max_memory_scaler` so the shrink ladder
has a numeric value to halve.

## Still out of scope upstream (keep here)

- Changing TorchSim's default `memory_scales_with` from `n_atoms_x_density` to
  `n_atoms`. Vacuum slabs make the density metric overpack; this package
  defaults to `n_atoms` on its own.
- The runtime shrink ladder (`call_with_shrink`: cache release, halve scaler,
  binary split). Still not in TorchSim; this is the durable value of this
  package.
