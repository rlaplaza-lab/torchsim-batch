# Upstream notes for torch-sim

This package works around issues in `torch-sim-atomistic` **0.6.2**
(`torch_sim.autobatching`). Several probe fixes have already landed on
TorchSim `main` (not yet in 0.6.2). Once a release includes them, the matching
workarounds here can be retired; the shrink ladder remains useful either way.

## Status vs TorchSim `main` (post-0.6.2)

| Issue | 0.6.2 | Upstream `main` |
|-------|-------|-----------------|
| Provisional `0.8` scaler rejects a peer | buggy | Fixed in [#643](https://github.com/TorchSim/torch-sim/pull/643): floors at `first_metric` |
| Size-1 probe OOM returns `1` | buggy | Fixed in [#643](https://github.com/TorchSim/torch-sim/pull/643): raises instead |
| Narrow OOM message matching | limited | Broadened in [#631](https://github.com/TorchSim/torch-sim/pull/631) / related: `DEFAULT_OOM_ERROR_MESSAGES` |

**No additional probe PR is needed** while those commits remain on `main`. Track the next torch-sim release that includes them, then drop redundant workarounds in this package.

## 1. Provisional `0.8` scaler rejects a peer system (0.6.2)

`InFlightAutoBatcher._get_first_batch` (when `max_memory_scaler` is `None`):

1. Calls `determine_max_batch_size` on the first state.
2. Sets a **provisional** scaler of `n_systems * first_metric * 0.8`.
3. Pulls more states with `_get_next_states` against that provisional value.
4. Only then runs `estimate_max_memory_scaler` on the collected batch.

If only one copy fits (`n_fit == 1`), the provisional value is below a peer
system's metric (`1 * 866 * 0.8 = 692.8 < 866`), and `_get_next_states` raises:

```text
ValueError: State metric=... is greater than max_metric ...
```

before the real estimate runs. A scaler-free re-probe hits the same bug.

**This package:** always passes an explicit `max_memory_scaler` via
`compute_explicit_scaler`, which floors at `max_metric_in_batch`.

## 2. Single-system probe OOM returns `1` (0.6.2)

`determine_max_batch_size` returns `sizes[max(0, sys_idx - 2)]` on OOM. When
the **first** forward pass (one system) OOMs, that index is `0` and the
function returns `1`. A scaler of one system is therefore not proof that one
system fits.

**This package:** `compute_explicit_scaler` still uses `max(1, n_fit)` (mirrors
the unsafe floor); a true single-system failure surfaces as
`ShrinkExhaustedError` in `call_with_shrink`.

## 3. Narrow OOM message matching (0.6.2)

The probe's default `oom_error_message` in 0.6.2 is effectively
`"CUDA out of memory"` (callers can pass more). Other CUDA wording
(for example `"out of gpu memory"`) can abort the geometric climb as a hard
error instead of stopping at a safe batch size.

**This package:** passes
`("CUDA out of memory", "out of gpu memory", "Failed to allocate")`.

## Still out of scope upstream (keep here)

- Changing TorchSim's default `memory_scales_with` from `n_atoms_x_density` to
  `n_atoms`. Vacuum slabs make the density metric overpack; this package
  defaults to `n_atoms` on its own.
- The runtime shrink ladder (`call_with_shrink`: cache release, halve scaler,
  binary split). Still not in TorchSim; this is the durable value of this
  package even after the probe bugs ship.
