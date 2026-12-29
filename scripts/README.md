# Training, evaluation and timing

[LoQI](../README.md) · [Prepare data](../data_processing/README.md) · [CLI and Python](../docs/inference.md)

Use [`loqi sample`](../docs/inference.md) for routine conformer generation.
This guide covers the research scripts in the source checkout. Run commands
from the repository root so that relative paths in the configurations resolve.

```bash
python -m pip install -e ".[train,postprocess]"
```

## Train a model

[train.py](train.py) uses Hydra and Lightning with the GPU accelerator.
Prepare the [processed dataset](../data_processing/README.md#processed-release)
first. The data module loads train, validation and test files from the
`processed/` subdirectory of `data.dataset_root`.

| Hydra name | Configuration |
| --- | --- |
| `loqi_flow` | [Flow matching](conf/loqi/loqi_flow.yaml), with additional sampling of small and large molecules |
| `loqi` | [Diffusion](conf/loqi/loqi.yaml) |
| `nextmol` | [Alternative NextMol configuration](conf/loqi/nextmol.yaml) |

Inspect the resolved configuration without launching training.

```bash
python scripts/train.py --config-name=loqi_flow --cfg job --resolve \
  outdir=outputs train.gpus=1 data.dataset_root=data/chembl3d_stereo \
  wandb_params.mode=disabled
```

For a one-batch GPU check, run the following command. The examples turn off
Weights & Biases logging because the supplied configs select online logging.

```bash
python scripts/train.py --config-name=loqi_flow \
  outdir=outputs run_name=flow_smoke train.gpus=1 +train.fast_dev_run=true \
  data.dataset_root=data/chembl3d_stereo wandb_params.mode=disabled
```

Start a full run with a separate run name. For diffusion, change the config
name to `loqi` and choose another `run_name`.

```bash
python scripts/train.py --config-name=loqi_flow \
  outdir=outputs run_name=flow_train train.gpus=1 train.seed=42 \
  data.dataset_root=data/chembl3d_stereo wandb_params.mode=disabled
```

Checkpoints are saved in `outputs/flow_train/checkpoints/`. Override
`train.n_epochs`, `data.batch_size` or `optimizer.lr` as needed. Setting
`train.gpus` above one selects distributed data parallel training. Record the
config, split provenance, seed, hardware and checkpoint for comparisons.

## Fine-tune or resume

To initialize a new run with existing weights, prepare the
[custom SDF dataset](../data_processing/README.md#generic-3d-sdf-processing)
and select the matching model architecture. The command below resolves the
verified flow checkpoint and passes its path to Hydra.

```bash
checkpoint=$(loqi download --model loqi_flow_v1.1.0 --quiet)
python scripts/train.py --config-name=loqi_flow \
  outdir=outputs run_name=flow_finetune train.gpus=1 \
  data.dataset_root=data/finetuning "+init_from_ckpt=$checkpoint" \
  wandb_params.mode=disabled
```

To continue an interrupted training run with its Lightning state, use
`resume=outputs/flow_train/checkpoints/last.ckpt` with the original run's
settings. A directory passed to `resume` must contain `last.ckpt`.
`resume` takes precedence over `init_from_ckpt`.

## Generate and evaluate against references

[sample_conformers.py](sample_conformers.py) uses the adaptive PyTorch
Geometric loader. It accepts a registered checkpoint name or a local path.
Its argument names differ from the CLI, for example `--n_confs` and `--n_steps`.
For dense GPU inference and compact batching, use the
[CLI or Python API](../docs/inference.md#gpu-batching).

```bash
python scripts/sample_conformers.py --ckpt loqi_flow_v1.1.0 \
  --input 'CCO' --output outputs/ethanol.sdf --n_confs 3 --batch_size 3
```

### Verify the references first

Supply an uncompressed `data/references.sdf` containing one independent,
finite 3D geometry per record, including explicit hydrogen positions. Use
a matching training config with statistics under `data.dataset_root/processed`.
The bundled inference configs omit that path.

**The research script can score 2D records.** It checks for an RDKit
conformer, which can also hold a 2D drawing. Run this check first and stop
if it fails. Review the rates and verify the structures and their provenance
before running the evaluation.

```bash
loqi check -i data/references.sdf --clash-check --json
```

```bash
python scripts/sample_conformers.py --ckpt loqi_flow_v1.1.0 \
  --config scripts/conf/loqi/loqi_flow.yaml --input data/references.sdf \
  --output outputs/evaluated.sdf --n_confs 10 --batch_size 10 --eval
```

Check the exit status **and** look for `Evaluation Results:` and the expected
metrics in stdout. With a SMILES input, `--eval` can exit successfully after
generation without computing metrics. The script writes structures before
loading evaluation statistics, so an SDF can exist after a failed evaluation.
Keep held-out references separate from any data used to select settings.

For optimization and iRMSD pruning, add
`--postprocess optimization+irmsd --opt_fmax 0.05 --opt_max_nstep 250 --irmsd_rthr 0.125`.
The script otherwise takes optimizer settings from the config. The flow
training config uses 0.002 eV/Å and 3,000 steps, a tighter limit than the CLI.

Use an output name ending in `.sdf` for structure records with optimized
energies in kcal/mol. Other suffixes select a Python pickle, including raw
energies in eV when optimization ran. For compressed SDF output use
`loqi sample -o output.sdf.gz`.

## Measure runtime by molecular size

[performance_test.py](performance_test.py) selects the first available records
of each requested atom count in dataset order. Counts include explicit
hydrogens. Start with a small selection and inspect `selected_manifest.csv`
and the per-size SDFs before timing a larger run.

```bash
python scripts/performance_test.py \
  --dataset_pt data/chembl3d_stereo/processed/train_h.pt \
  --sizes 10,25,50,100 --n_per_size 2 --outdir outputs/timing --prepare_only
```

Repeat the same selection without `--prepare_only` to collect measurements.

```bash
python scripts/performance_test.py \
  --dataset_pt data/chembl3d_stereo/processed/train_h.pt \
  --sizes 10,25,50,100 --n_per_size 2 --outdir outputs/timing \
  --n_confs 10 --generation_batch_size 1 --no-run_optimization
```

Review `status`, `error` and generated counts in `timings_per_molecule.csv`.
Remove `--no-run_optimization` to include AIMNet2 timing. This script measures
the research sampler. To measure the CLI's dense sampler, use `loqi sample
--summary-json run.json` on the same molecules. Separate sampling time from
relaxation and report hardware, precision, batch size and warm-up policy.

## Other entry points

[loqi_inference_shim.py](loqi_inference_shim.py) accepts a JSON list with a
unique `inchikey` and a `smiles` string for each molecule. It defaults to
`loqi_flow_v1.1.0` and seed 0. Use a fresh output directory for each run.

```bash
mkdir -p outputs
printf '[{"inchikey":"LFQSCWFLJHTTHZ-UHFFFAOYSA-N","smiles":"CCO"}]\n' > outputs/request.json
python scripts/loqi_inference_shim.py --input outputs/request.json \
  --output_dir outputs/shim --n_confs 2
```

Inspect `ok` and `n_confs_written` in `outputs/shim/loqi_inference_summary.json`.
Each successful entry gives the path to `<inchikey>.conformers.sdf`. A partial
run can leave usable files even when the script exits with status 1.

[sample.py](sample.py) runs Megalodon molecule generation with a matching
checkpoint, configuration and dataset statistics.

## Validation and checkpoint selection

The LoQI configurations use MiDi. It computes the number of records that fit
the pair budget before loading each batch. Training shuffles within capacity
groups and applies the configured size factors. Inspect the MiDi log for
record, batch, padding and rank counts. Recheck epoch length and learning-rate
schedules when continuing a run that previously dropped examples during
collation. If using your own Lightning trainer with MiDi, set
`use_distributed_sampler=False`. MiDi shards the complete batches itself.

Validation and test preserve input order before sharding and omit training
repetitions. The conformer callback selects the first `evaluation.max_molecules`
dataset positions globally. It pools the selected molecule pairs on rank zero
and broadcasts the computed metrics. Keep the validation set at least as large
as the worker count. Fixed positions define coverage. Generated geometries
can still depend on seed, batch layout and device.

- `opt_median_relative_energy` remains the checkpoint criterion. For each
  eligible structure, subtract its reference geometry's AIMNet2 energy
  from its optimized energy, in kcal/mol. The score uses the lower median
  over finite pairs passing the bonded-distance screen, including capped
  optimizations. Compare like protocols and inspect `opt_relative_energy_count`.
- `opt_median_relative_energy_converged` restricts the same comparison to
  converged pairs. Its denominator is `opt_relative_energy_converged_count`.
- `rs_score` defaults to strict absolute configuration for scored molecules.
  `rs_score_reflection_tolerant` also accepts a global inversion. Check
  `rs_count` and `ez_count` before interpreting rates.
- Bond-length, angle and dihedral distribution distances use shared
  geometry classes with multiple generated observations. Each `_coverage`
  value gives the fraction of reference observations in comparable classes.
  An unavailable score is NaN. Use a fixed parent-disjoint holdout for model
  comparisons and retain the original split identifiers.

Only resume from trusted Lightning checkpoints. Resumption restores optimizer
state and configuration objects as well as model parameters.

## Benchmark the inference API

Run [benchmark_inference.py](benchmark_inference.py) on a CUDA system with
Triton and BF16 support. The default pilot includes repeated and changing
shapes, the default flow checkpoint, and a graph cache under pressure.

```bash
python scripts/benchmark_inference.py --output outputs/inference.json --profile
python scripts/benchmark_inference.py --throughput-panel --repeats 5 \
  --engines bf16-triton graphs throughput --output outputs/throughput.json
python scripts/benchmark_inference.py --matrix --panels small macrocycles \
  --layouts uniform --counts 1 4 --steps 8 25 --solvers euler heun \
  --engines fp32-triton bf16-triton graphs throughput --output outputs/subset.json
```

The script limits PyTorch to 9% of the selected GPU's memory by default.
Use `--memory-fraction` to select a suitable budget. The unrestricted
`--matrix` sweep includes compilation, large ensembles and multiple solvers.
To include compact batching in a matrix, list `throughput` explicitly in
`--engines`. Only `--matrix` and `--throughput-panel` accept `--engines`.
Check available memory with a small subset first. Add `--relax-steps 250` to
time a separate AIMNet2 run. Set `--repeats` above the pilot default of three
before drawing conclusions about tail latency.

The JSON separates model loading, sampler setup, first invocation, warm
sampling and export. GPU timings use synchronization. Compare peak allocated
and reserved memory and inspect graph hits, captures and fallbacks. First
invocations in one process can share kernel caches. Use fresh processes and
compiler caches for independent cold-start comparisons.

### Batched GPU results

`--throughput-panel` tests six fixed workloads. The command above measures
the installed code, one engine at a time. The comparison below used an
alternating order across revisions. To compare revisions, run this script
with each revision's `src` on `PYTHONPATH`. Use `--engines bf16-triton graphs` for revisions
without the [throughput option](../docs/inference.md#gpu-batching).

The table reports **conformers per second** on one shared NVIDIA L40S with
PyTorch 2.9.1+cu128 and Triton 3.5.1. Both reference columns use `50fda7e`.
The throughput column includes the new BF16 kernels, compact batching and
first-use graph capture. All runs used the same preloaded `loqi_flow_v1.1.0`
weights, seed 42, 25 Euler steps and 187,500-pair budget. Requests alternated
between implementations, reversing order each round. Rates use the median
of five synchronized calls to `generate_conformers` after two warmups.
These timings exclude loading, relaxation and export.

| Workload | Reference eager | Reference graphs | Throughput | vs. eager | vs. graphs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Small, 16 conformers | 15.03 | 80.22 | 138.58 | 9.22× | 1.73× |
| Medium, 16 conformers | 16.62 | 33.75 | 60.98 | 3.67× | 1.81× |
| Mixed, 4 conformers | 2.11 | 9.49 | 17.73 | 8.39× | 1.87× |
| Diverse, 8 conformers | 2.09 | 12.86 | 52.19 | 24.98× | 4.06× |
| Library, 44 conformers | 15.02 | 28.39 | 53.77 | 3.58× | 1.89× |
| Large ensemble, 256 conformers | 107.09 | 104.47 | 248.54 | 2.32× | 2.38× |

The diverse request went from four denoising batches to one. The 256-conformer
request already fit in one batch. Across one of each workload, summed median
times were 13.07, 5.72 and 2.61 seconds respectively. GPU contention, kernel
compilation and graph capture can substantially change timings, especially
for one-off calls.

Read `batch_shapes` as a list of `[conformers, padded atoms]` pairs from
the first dense call. Use `coordinates_sha256` to compare matching layouts.
All four unchanged layouts matched reference coordinates exactly on this
panel. The mixed and diverse layouts changed the seeded noise. Check energy,
stereo and coverage on your own molecules before adopting a new layout.
