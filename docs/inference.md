# Generating and checking conformers

[Install LoQI](../README.md#quick-start) · [Web app](../app/README.md) · [Training and evaluation](../scripts/README.md)

Use `loqi sample` when you have a molecular graph and want new coordinates.
Use `loqi relax`, `loqi dedup` or `loqi check` when you already have 3D
coordinates. Run `loqi sample --help` for the full option list.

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
  --topology-check --stereo-check --summary-json run.json -o library.sdf.gz
loqi check -i library.sdf.gz --json
```

| Source | How LoQI reads it |
| --- | --- |
| Command line | Quote positional SMILES or repeat `--smiles`. Inline entries precede file entries. |
| `.smi`, `.smiles` or `-i -` | One SMILES per line followed by an optional name. Blank lines and lines starting with `#` are skipped. |
| CSV or TSV | Use a header. Set `--smiles-col`, `--name-col` and `--n-confs-col` for custom fields. A blank count falls back to `-n`, which defaults to 10. For delimited stdin, supply `--delimiter` or `--smiles-col`. |
| JSON | Supply a list such as `["CCO", {"smiles":"CCN","name":"ethylamine","n_confs":2}]`. |
| SDF or gzipped SDF | `sample` treats each record as a separate input, including 2D structures. New conformers replace the original coordinates. |

Choose `-o FILE` or `--output-dir DIR`. File extensions select SDF, gzipped SDF,
XYZ or multi-model PDB. Use SDF to keep bonds, stereochemistry and properties.
Split output uses sanitized names with suffixes to resolve collisions within
the run. Choose a fresh directory to protect earlier runs.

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
loqi check -i unique.sdf --json > checks.json
```

All three commands require 3D SDF records. They group records by title,
`loqi_smiles` and isomeric graph, align atom order, and keep custom SDF
properties with their source conformer. Assign distinct titles to separate
ensembles of the same species.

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
   the step limit does not establish convergence. Skipped conformers are dropped
   unless you use `relax --keep-invalid`, which keeps them without an energy.
3. **Deduplicate.** iRMSD uses a default threshold of 0.125 Å. The first member
   of each cluster survives. Finite energies are considered in ascending order,
   with input order breaking ties. Without energies, input order decides.
   `dedup --energy-prop FIELD` changes the ranking field and preserves its units.
4. **Select.** Relaxed conformers are sorted by increasing energy by default.
   `--energy-window` is in kcal/mol above each molecule's minimum and excludes
   nonfinite energies. Then `--top-k` caps the count per molecule. Without
   relaxation, `sample --top-k` keeps the first K and `--energy-window` is unavailable.
5. **Check.** `--topology-check` and `--stereo-check` annotate the output.
   `--filter-topology` and `--filter-stereo` also discard failures. These filters
   run after selection, so fewer than K conformers may remain.

### Reading the results

- `loqi_model`, `loqi_smiles` and `loqi_conformer_id` identify the model,
  reference and conformer in a sampled SDF. `loqi_topology_ok` and
  `loqi_stereo_ok` appear when requested.
- `Energy_kcal_mol` is the AIMNet2 energy. `Relative_Energy_kcal_mol` and
  `Is_Lowest_Energy` use the lowest finite energy in each output ensemble.
  Compare conformers of the same molecular species. A relative energy of zero
  identifies the best energy observed in this set.
- `sample --strict` returns status 1 for invalid inputs, failed samples, skipped
  relaxations or failed requested checks, including failures removed by filters.
  Output can still be written. The per-molecule counts in `--summary-json`
  reflect the retained structures.
- `loqi check` reports pass counts. Inspect `topology_rate` and `stereo_rate` in
  its JSON output when automating acceptance. A successful command can report
  failed conformers. A null stereo rate means no scored stereochemistry.

For a single species, pass `--ref-smiles` to check against the intended graph.
For example, run `loqi check -i pentene.sdf --ref-smiles 'CC/C=C/C'` on the
[quick-start output](../README.md#quick-start). Otherwise LoQI looks for
`loqi_smiles`, then a title it can parse as SMILES, and falls back to the
structure's own stereo labels. An external reference gives an independent
check. A different molecular graph raises an error. The checker expands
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
  Set `keep_unrelaxed_invalid=True` to retain skipped structures with NaN energies.
- `sort_conformers_by_energy(mol, energies, energy_window=5, top_k=3)` returns
  the selected molecule, its energies and original indices.
- `check_mol_topology(mol)` returns one flag per conformer.
  `check_mol_stereochemistry(mol, ref_mol)` returns a stereo-presence flag,
  per-conformer results and details.

## Models and performance

| Registry name | Sampling | Bundled config |
| --- | --- | --- |
| `loqi_flow_v1.1.0` (default) | Flow matching, 25 steps by default | `loqi_flow.yaml` |
| `loqi_flow` | Legacy flow matching, 25 steps by default | `loqi_flow.yaml` |
| `loqi` | Legacy diffusion, exactly 25 steps | `loqi.yaml` |

Use `--model NAME` or `load_model(NAME)`. For the legacy models, enable
`--c-chirality` to match carbon-only R/S conditioning. Flow models support
variable step counts. Euler is the default. Heun requires the fast flow
sampler. Compare settings on representative molecules before reducing steps.

```bash
loqi info --json
loqi download
loqi models --verify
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
  50 atoms per molecule. Its default corresponds to 3,750 atoms at that size.
- **Precision and compilation.** `--precision auto` uses BF16 where supported
  on CUDA and FP32 on CPU. Choose `--compile` or `--cuda-graphs` for repeated
  GPU workloads. Compilation takes precedence if both are set. `--no-fast`
  selects the legacy sampler.
- **Repeatability.** The default seed is 42. `--random-seed` or `seed=None`
  leaves the random generators unseeded by LoQI. Keep model, device, precision,
  batch layout and software versions fixed when comparing seeded runs.
  `--deterministic` requests deterministic PyTorch algorithms with warnings.
- **Serving.** A loaded model caches the two most recent dense sampler
  configurations. Generation and AIMNet2 evaluation run serially in one process
  to protect random seeds, graph buffers and precision settings. Batch molecules
  in one call for throughput.

## Terminal interface

Start with `loqi tui --smiles 'C[C@H](O)F'` or `loqi tui -i library.smi`.
Use `loqi tui --classic` to force the Rich interface over SSH.

| Action | Rich | Textual (`tui` extra) |
| --- | --- | --- |
| Generate | `r` | Ctrl+R |
| Print the sampling command | `p` | Ctrl+K |
| Export the last result | `e` and a filename, including `.json` for a summary | Ctrl+S writes `conformers.sdf` |
| Quit | `q` | `q` |

Textual accepts comma-separated SMILES in the form. Editing the loaded list
switches to inline molecules. Keep file input unchanged to retain its names
and JSON per-molecule counts. Use the CLI for custom CSV column mappings.
