# Generating and checking conformers

[Install LoQI](../README.md#quick-start) · [Web app](../app/README.md) · [Training and evaluation](../scripts/README.md)

Use `loqi sample` when you have a molecular graph and want new coordinates.
Use `loqi relax`, `loqi dedup` or `loqi check` when you already have 3D
coordinates. Run `loqi --help` to list commands and `loqi sample --help`
to see generation options.

- [Batch input](#batch-input-and-output) · [Selection and checks](#selection-and-quality-checks) · [Output fields](#reading-the-results)
- [Python API](#python-workflows) · [Checkpoints and caching](#models-and-performance) · [GPU batching](#gpu-batching) · [Terminal interface](#terminal-interface)

## Molecular inputs

- Specify protonation, formal charges and stereochemistry in the input. The
  [inference vocabulary](../src/megalodon/data/chemistry.py) accepts H, B, C,
  N, O, F, Si, P, S, Cl, As, Se, Br and I. Per-atom formal charges range from
  −2 to +3. AIMNet2 uses the molecule's total formal charge. Radical electrons
  are unsupported.
- Prefer a single connected molecule. Sampling warns about disconnected
  fragments. AIMNet2 skips them. Split salts or select the intended component
  before sampling if you need energies.
- Leave hydrogen addition enabled for most workflows. `--no-add-hs` preserves
  the input hydrogen representation. Relaxation requires explicit hydrogen
  atoms with 3D coordinates.
- Tetrahedral conditioning and scoring require four explicit neighbors,
  including hydrogen. Three-neighbor sulfoxide centers are excluded. Non-carbon
  chirality control is limited. `--c-chirality` restricts R/S conditioning to
  carbon and leaves E/Z conditioning unchanged.
- Prefer stereospecified SMILES. A 2D SDF with atom parity alone can lose
  chirality when read by RDKit. Verify wedge and hash bonds or compare the
  output with an independent reference SMILES.

## Batch input and output

Give each molecule a stable name. This example requests five conformers in
total and records how many were actually written.

```bash
printf 'smiles,name,count\nCCO,ethanol,2\nC[C@H](O)F,fluoroethanol,3\n' > library.csv
loqi sample -i library.csv --n-confs-col count --seed 42 \
  --topology-check --stereo-check --clash-check --summary-json run.json -o library.sdf.gz
loqi check -i library.sdf.gz --clash-check --json
```

For this unfiltered example, compare the requested and written counts.

```python
import json
from pathlib import Path

run = json.loads(Path("run.json").read_text())
if run["n_skipped_inputs"] or run["n_confs_written"] != run["n_confs_requested"]:
    raise RuntimeError("Incomplete batch. Inspect skipped_inputs and molecules in run.json")
print(run["n_confs_written"], run["settings"]["engine"])
```

| Source | How LoQI reads it |
| --- | --- |
| Command line | Quote positional SMILES or repeat `--smiles`. Inline entries precede file entries. |
| `.smi`, `.smiles` or `-i -` | One SMILES per line followed by an optional name. Blank lines and lines starting with `#` are skipped. |
| CSV or TSV | Use a header. Set `--smiles-col`, `--name-col` and `--n-confs-col` for custom fields. A blank count falls back to `-n`, which defaults to 10. For tabular stdin, pass a column option or `--delimiter`. The default separator for tabular stdin is a comma. Use `--delimiter '\t'` for tabs. |
| JSON | Supply a list such as `["CCO", {"smiles":"CCN","name":"ethylamine","n_confs":2}]`. |
| SDF or gzipped SDF | `sample` treats each record as a separate input, including 2D structures. New conformers replace the original coordinates. |

LoQI trims headers and matches them case-insensitively. It looks for `smiles`,
`canonical_smiles` or `smi`, falling back to the first column. It looks for
`name`, `id`, `mol_id`, `chembl_id`, `inchikey` or `title` for names.
**Specify `--n-confs-col` to read a count column.** Use positive
integers and keep titles on one line.

`n_input_records` includes rejected records. Check `skipped_inputs` for source
rows. `n_confs_requested` sums counts for accepted inputs only. When every
record is rejected, `sample` exits unsuccessfully and the summary contains
`n_confs_written: 0` and an empty `molecules` list without sampling statistics.

Choose `-o FILE` or `--output-dir DIR`. File extensions select SDF, gzipped SDF,
XYZ or multi-model PDB. Use SDF to keep bonds, stereochemistry and properties.
Split output uses sanitized names with suffixes to resolve collisions within
the run. Keep structure and summary destinations distinct. Choose a fresh
directory to protect earlier runs.

```bash
printf 'CCO ethanol\nCCN ethylamine\n' | loqi sample -i - -n 2 --output-dir structures
loqi sample 'c1cc[nH]c1' -n 2 --format xyz -o - > pyrrole.xyz
```

## Selection and quality checks

Run these commands on the library above. Relaxation uses the bundled AIMNet2
ωB97M/CPCM potential. Deduplication needs iRMSD, available with
`python -m pip install -e ".[postprocess]"` from the repository root.

```bash
loqi relax -i library.sdf.gz --fmax 0.05 --steps 250 -o optimized.sdf
loqi dedup -i optimized.sdf --rthr 0.125 -o unique.sdf
loqi check -i unique.sdf --clash-check --json > checks.json
```

All three commands require 3D SDF records. They group records by title,
`loqi_smiles` and isomeric graph, align atom order, and keep custom SDF
properties with their source conformer. Assign distinct titles to separate
ensembles of the same species. The `relax` and `dedup` writers renumber
`loqi_conformer_id`, refresh energy annotations and clear previous
`loqi_*_ok` flags. Run `check` on the final coordinates.

### Order of operations

The following command combines generation and selection.

```bash
loqi sample 'C[C@H](O)CC' -n 6 --relax --irmsd --energy-window 5 \
  --top-k 3 --filter-topology --filter-stereo --strict -o selected.sdf
```

1. **Sample.** `sample --steps` controls neural sampling. Nonfinite results are
   omitted and counted in `loqi_failed`.
2. **Relax.** `sample --relax-steps` and `relax --steps` cap the FIRE optimizer
   at 250 steps by default. The default force threshold is 0.05 eV/Å. Reaching
   the step limit does not establish convergence. A capped result can have a
   finite energy. Review convergence separately. To retain the original
   coordinates of skipped or failed conformers without a finite energy, pass
   `--keep-invalid` to `relax` or `sample --relax`.
3. **Deduplicate.** iRMSD uses a default threshold of 0.125 Å. The first member
   of each cluster survives. Finite energies are considered in ascending order,
   with input order breaking ties. Without energies, input order decides.
   `dedup --energy-prop FIELD` uses a custom ranking field in its original
   units. Each molecule needs at least one finite value for that field.
4. **Select.** Relaxed conformers are sorted by increasing energy by default.
   `--energy-window` is in kcal/mol above each molecule's minimum and excludes
   nonfinite energies. Then `--top-k` caps the count per molecule. Either
   option forces energy sorting even with `--no-sort-by-energy`. Without
   relaxation, `sample --top-k` keeps the first K and `--energy-window` is unavailable.
5. **Check.** `--topology-check`, `--stereo-check` and `--clash-check` annotate
   the output. Use `--filter-topology`, `--filter-stereo` or `--filter-clashes`
   to discard failures after selection. Fewer than K conformers may remain.

The topology screen tests bonded distances within 40% of the expected
covalent lengths. It cannot detect coincident nonbonded atoms. The optional
clash screen flags nonbonded pairs closer than 0.6 times the sum of their
RDKit van der Waals radii. It includes explicit hydrogens and excludes directly
bonded pairs. Treat both screens as geometric heuristics.

### Reading the results

- `loqi_model`, `loqi_smiles` and `loqi_conformer_id` identify the model,
  reference and conformer in a sampled SDF. For SMILES inputs,
  `--summary-json` keeps the input text in `smiles` and reports the validated
  graph in `reference_smiles`. This reference matches the SDF's `loqi_smiles`.
  `loqi_topology_ok`, `loqi_stereo_ok` and `loqi_clash_ok` record the requested
  checks. Unscored stereo has no SDF flag.
- `Energy_kcal_mol` is the AIMNet2 energy. `Relative_Energy_kcal_mol` and
  `Is_Lowest_Energy` use the lowest finite energy in each output ensemble.
  Compare conformers of the same molecular species. A relative energy of zero
  identifies the best energy observed in this set.
- `sample --strict` returns status 1 for invalid inputs, failed samples, skipped
  or failed relaxations, or failed requested checks, including failures removed by filters.
  Output can still be written. The per-molecule counts in `--summary-json`
  include `n_confs_generated` before postprocessing and `n_confs_written`
  after selection. `n_confs_filtered_qc` counts only the final check filters.
  The run totals split relaxation outcomes into `n_relax_converged`,
  `n_relax_capped`, `n_relax_failed` and `n_relax_skipped`.
  A step cap alone does not trigger strict failure. The `settings` object records
  effective model settings. Loading, sampling, relaxation and export are timed separately.
- `loqi check` reports pass counts. Inspect `topology_rate` and `stereo_rate` in
  its JSON output when automating acceptance. A successful command can report
  failed conformers. A null stereo rate means no scored stereochemistry.

For a single species, pass `--ref-smiles` to check against the intended graph.
For example, run `loqi check -i pentene.sdf --ref-smiles 'CC/C=C/C'` on the
[quick-start output](../README.md#quick-start). Otherwise LoQI looks for
`loqi_smiles`, then a title it can parse as SMILES, and falls back to the
structure's own stereo labels. A malformed declared `loqi_smiles` raises an
error unless you provide an explicit override. Inspect `reference_source` for
each molecule. Use an external reference for an independent check. The
`stereo_strict_rate` requires absolute stereochemistry. The
`stereo_reflection_tolerant_rate` also accepts a global inversion.
`--allow-enantiomer` selects the latter for `stereo_rate`. `check --clash-check`
adds `clash_free_rate`. A different molecular graph raises an error. The checker expands
implicit hydrogens on a copy and compares E/Z bonds by aligned atom endpoints.

## Python workflows

Reuse one checkpoint for repeated requests. This example requires the
`postprocess` extra. Indexing by `keep` aligns the energies with the
conformers returned by iRMSD.

```python
from loqi import (
    generate_conformers, load_model, relax_conformers,
    select_unique_irmsd, write_conformers,
)

model = load_model()
smiles = ["C[C@H](O)CC"]
mols = generate_conformers(smiles, model=model, n_conformers=6, seed=42)
relaxed, energies, stats = relax_conformers(mols, device=model.device, return_stats=True)
unique, keep = select_unique_irmsd(relaxed[0], energies=energies[0])
selected = [energies[0][i] for i in keep]
count = write_conformers(
    [unique], "ranked.sdf", smiles=smiles, model_name=model.name, energies=[selected]
)
print(stats.n_relaxed, stats.n_skipped, count)
```

- `generate_conformers` accepts SMILES, RDKit molecules or a mixture. It
  validates copies of RDKit inputs, preserves existing atom order and raises
  `ValueError` on invalid input. Supply one positive count or one per input.
- `relax_conformers` returns molecules and a nested list of kcal/mol energies.
  Set `keep_unrelaxed_invalid=True` to retain skipped or failed structures with
  NaN energies. Pass `return_stats=True` for a third result. Its `n_relaxed`
  counts both `n_converged` and `n_capped`. Supply finite coordinates, including
  real positions for explicit H atoms. Avoid adding H atoms at the origin.
- `sort_conformers_by_energy(mol, energies, energy_window=5, top_k=3)` returns
  the selected molecule, its energies and original indices.
- `write_conformers` expects per-molecule metadata and per-conformer arrays
  matching the input ensemble lengths. Duplicate conformer IDs are handled on
  a private copy so geometries and energy annotations stay aligned.
- `check_mol_topology(mol)` returns one **pass** flag per conformer.
  `check_mol_clashes(mol, vdw_scale=0.6)` returns True for a **clash**.
  Invert those flags before supplying `clash_ok` to `write_conformers`.
  `check_mol_stereochemistry(mol, ref_mol)` returns a stereo-presence flag,
  per-conformer results and details. For stereo rates, count only details
  with `has_rs` or `has_ez`. A molecule without scored stereo can return
  all `True` results.

## Models and performance

| Registry name | Sampling | Bundled config |
| --- | --- | --- |
| `loqi_flow_v1.1.0` (default) | Flow matching, 25 steps by default | `loqi_flow.yaml` |
| `loqi_flow` | Legacy flow matching, 25 steps by default | `loqi_flow.yaml` |
| `loqi` | Legacy diffusion, exactly 25 steps | `loqi.yaml` |

Use `--model NAME` or `load_model(NAME)`. Implicit configurations always come
from the package. Use `--config PATH` or `config=PATH` to override a model's
configuration. Inspect `LoadedModel.config_path` to verify the selected file.
Use `loqi info` (alias `loqi doctor`) to inspect the environment.
`loqi models --verify` fails on a corrupt cached file. A missing checkpoint
has status `not downloaded` and does not cause failure. Before working
offline, confirm that the model you need has status `verified`.

For the legacy models, enable `--c-chirality` to match carbon-only R/S
conditioning. Flow models support
variable step counts. Euler is the default. Heun requires the fast flow
sampler. Compare settings on representative molecules before reducing steps.

```bash
loqi info --json
loqi download
loqi models --verify --json
```

The [registry](../src/loqi/registry.py) defines the URLs and SHA-256 digests.
Run `loqi download --all` to cache all three checkpoints before going offline.
Set `LOQI_CACHE_DIR` to share a cache across commands. The default is
`~/.cache/loqi`. A forced refresh replaces the previous file only after
verification. Local paths bypass registry verification. Load only trusted
checkpoints, for example `load_model("my-flow.ckpt", config="loqi_flow.yaml")`.

- **Device and memory.** CUDA is selected when available. Use `--device cpu`
  to force CPU inference. Lower `--batch-atoms` for sampling and
  `--relax-batch-size` for relaxation if memory is tight. The dense sampler
  budgets padded atom pairs, so the atom budget is a reference value at
  50 atoms per molecule. A dense batch with B conformers padded to N atoms
  costs B × N² pairs. The default budget is 3,750 × 50 = 187,500 pairs.
  If one padded graph exceeds the budget, increase it only if memory allows.
- **Precision and compilation.** `--precision auto` uses BF16 where supported
  on CUDA and FP32 on CPU. The BF16 CUDA path uses Triton when available
  to fuse distance features, masked normalization, messages and updates.
  Use `--no-triton` for PyTorch operations or `--no-fast` for the legacy
  sampler. `--compile` takes precedence over `--cuda-graphs`. Evaluate
  precision and speed on representative inputs.
- **Repeatability.** The default seed is 42. `--random-seed` or `seed=None`
  allows the random streams to advance. Seeded API requests preserve caller
  RNG state, including on failure. Loading the model inside the call or
  supplying a preloaded model gives the same sampling start. Keep model, device, precision,
  batch layout and software versions fixed when comparing seeded runs.
  `--deterministic` requests deterministic PyTorch algorithms with warnings.
- **Serving.** A loaded model caches the two most recent dense sampler
  configurations. Generation and AIMNet2 evaluation run serially in one process
  to protect random seeds, graph buffers and precision settings. Batch molecules
  in one call for throughput. Use `loaded.clear_cuda_graphs()` to release
  captures or `loaded.clear_sampler_cache()` to also release the dense model
  copies. Both keep the original checkpoint in memory.

### GPU batching

Use one request for many molecules. The CLI example reuses
[the CSV above](#batch-input-and-output). The Python example runs independently.
Both use the default checkpoint and 25 Euler steps.

```bash
loqi sample -i library.csv --n-confs-col count --device cuda --throughput \
  --summary-json timings.json -o gpu-library.sdf
```

```python
from loqi import generate_conformers, load_model

loaded = load_model(device="cuda", throughput=True)
mols = generate_conformers(["CCO", "C[C@H](O)F", "CC(=O)Oc1ccccc1C(=O)O"],
                           n_conformers=[2, 4, 2], model=loaded, seed=42)
print(mols[0].GetBoolProp("loqi_throughput"), loaded.get_fast_sampler().graph_stats)
```

| Mode | Packing and CUDA graph behavior |
| --- | --- |
| Default | Groups similar sizes and pads each batch to its largest molecule. Runs eagerly. |
| `--cuda-graphs` | Uses fixed size buckets. A new shape runs eagerly first. Repeat shapes can be captured, and occasional shapes can fall back to eager execution when the cache is busy. |
| `--throughput` | Combines adjacent groups when expected launch savings outweigh the extra padding. Captures each new shape immediately and evicts the least recently used graph when full. |

Both graph modes reuse one denoising step across the trajectory. Capture
and kernel compilation take time on the first call. A few sampling steps
or many changing shapes can favor eager execution. `--max-cuda-graphs`
defaults to eight. The graph pool can retain reserved GPU memory. Compact
batches respect the same padded pair budget and can use more pairs per
batch. Keep the default mode if fixed seeded coordinates matter.

Set `throughput=True` on `load_model` or a single `generate_conformers`
call. An explicit `use_cuda_graphs=False` keeps compact packing and disables
capture. The option requires the fast sampler and is incompatible with
`--compile`. CPU inference and unsupported backbones use their usual paths.
Check `settings.throughput` in the CLI summary or
`mol.GetBoolProp("loqi_throughput")` in Python for the active mode.
`settings.engine` identifies the implementation, such as `dense_triton`.
It does not tell you whether a graph was captured. For the default CUDA
model above, `graph_stats` counts captures, cache hits and fallbacks. Compare
`sampling_time_s` separately from `model_load_time_s` in the CLI summary.
Use repeated calls with the same loaded model to measure warm performance.

Changing batch shapes changes the noise drawn for a fixed seed. Compare
coordinates with matching layouts, and check stereo, geometry and ensemble
coverage when changing layouts. The [GPU benchmark](../scripts/README.md#benchmark-the-inference-api)
includes both short mixed requests and large single-batch ensembles.

## Terminal interface

Start with `loqi tui --smiles 'C[C@H](O)F'` or load the earlier CSV with
`loqi tui -i library.csv`.
Use `loqi tui --classic` to force the Rich interface over SSH.

| Action | Rich | Textual (`tui` extra) |
| --- | --- | --- |
| Enter SMILES or load a file | `s` or `f` | Edit the form or start with `-i` |
| Configure sampling | `c` then enter settings such as `n_confs=4 seed=42` | Edit the controls |
| Generate | `r` | Ctrl+R |
| Print the sampling command | `p` | Ctrl+K |
| Export the last result | `e` and a filename, including `.json` for a summary | Ctrl+S writes `conformers.sdf` |
| Quit | `q` | `q` |

Textual accepts comma-separated SMILES in the form. Editing the loaded list
switches to inline molecules. Keep file input unchanged to retain its names
and JSON per-molecule counts. The terminal interfaces ignore the `count`
column in the example CSV. Use `loqi sample --n-confs-col count` to honor it.

Rich accepts `cuda_graphs=true` under `c`. Neither terminal interface nor
the [browser app](../app/README.md) exposes compact `--throughput` batching
or clash filters. Use the CLI or Python for those workflows.

Use the Textual molecule selector to browse the whole batch. The log lists
skipped inputs and relaxation warnings. The printed CLI command includes
`--keep-invalid` when relaxation retains unoptimized records.
