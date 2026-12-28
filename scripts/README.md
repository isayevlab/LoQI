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

```bash
python scripts/sample_conformers.py --ckpt loqi_flow_v1.1.0 \
  --input 'CCO' --output outputs/ethanol.sdf --n_confs 3 --batch_size 3
```

For reference evaluation, supply a trusted 3D SDF with complete hydrogens
and a matching training config. In this example, place your independent
reference geometries in `data/references.sdf`. The config must point to
training statistics under `data.dataset_root/processed`. The bundled
inference-only configs omit that dataset path.

```bash
python scripts/sample_conformers.py --ckpt loqi_flow_v1.1.0 \
  --config scripts/conf/loqi/loqi_flow.yaml --input data/references.sdf \
  --output outputs/evaluated.sdf --n_confs 10 --batch_size 10 --eval
```

Check the printed evaluation metrics. Keep held-out references separate from
any data used to select settings. For optimization and iRMSD pruning, add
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

- [loqi_inference_shim.py](loqi_inference_shim.py) maintains the JSON batch
  interface for downstream consumers. It uses seed 0 by default and writes
  per-InChIKey SDF files plus `loqi_inference_summary.json`.
- [sample.py](sample.py) runs Megalodon molecule generation with a matching
  checkpoint, configuration and dataset statistics.
