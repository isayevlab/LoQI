# Changelog

## Unreleased

- BF16 CUDA inference fuses dense message passing, normalization and gated
  updates. Use [`--throughput`](docs/inference.md#gpu-batching) or
  `throughput=True` to combine small batches and capture CUDA graphs on
  first use. Changing batch shapes can change seeded samples.

## 1.2.0rc1

This release candidate keeps the default `loqi_flow_v1.1.0` checkpoint. The
package version and model identifier are independent.

### Migrating from 1.1

- Registered models use their packaged configuration. Pass `config=` or
  `--config` explicitly for local YAML. Seeded sampling preserves caller RNG
  state and matches a preloaded checkpoint on the same device and batch layout.
  Previously seeded calls that loaded the weights internally can change.
- FIRE applies the step cap to each conformer and checks its initial and final
  forces. Relaxation energies and convergence counts may change. Check
  `n_converged`, `n_capped`, `n_failed` and `n_skipped` before interpreting results.
  Invalid step counts and incomplete or degenerate input geometries raise errors.
- Provide one energy and quality flag per conformer when writing annotations.
  Invalid array lengths and multiline titles are rejected. Explicit hydrogens
  in SMILES survive `--no-add-hs`.
- Batch tools report rejected input rows. Use `sample --strict` to detect partial
  failures. A malformed declared stereo reference requires correction or
  `check --ref-smiles`. Unscored stereo is excluded from rates. Automation
  reading `sampling_time_s` should account for the separate `model_load_time_s`.
- MiDi now batches the full requested training population and evaluates
  deterministic records. Check training step counts and scheduler settings
  before continuing a 1.1 run. Global checkpoint medians and 3D distribution
  distances can differ from earlier values. Compare runs with the same
  evaluation protocol. See the [training guide](scripts/README.md#validation-and-checkpoint-selection).

### New capabilities

- Optional nonbonded clash screening, separate strict and reflection-tolerant
  stereo statistics, and effective sampling settings in the JSON summary.
- Terminal batch navigation and skipped-record warnings. Browser controls
  reflect supported solvers.
- CUDA graphs reuse static inputs and defer capture for uncommon shapes.
  Dense inference checks the pair budget before allocation. Model caches can
  be released using `LoadedModel.clear_sampler_cache()`.
- A [public API benchmark](scripts/README.md#benchmark-the-inference-api)
  and release checks for built packages, multiple devices and real weights.
