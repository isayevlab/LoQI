# LoQI

**Generate 3D molecular conformers from SMILES or RDKit molecules.** LoQI
(Low-energy QM Informed) uses a stereochemistry-aware model to sample
coordinates. Relax structures with AIMNet2, remove duplicates with iRMSD,
and check bond lengths, nonbonded clashes and stereochemistry.

**1.2 release candidate** · [Changes and migration guide](CHANGELOG.md) ·
[GPU batching](#batched-gpu-inference) · [Benchmark results](scripts/README.md#batched-gpu-results)

The package still uses the verified `loqi_flow_v1.1.0` weights.

[Paper](https://doi.org/10.1038/s43588-026-01072-z) ·
[Quick start](#quick-start) ·
[CLI and Python](docs/inference.md) ·
[Web app](app/README.md) ·
[Training](scripts/README.md) ·
[Citation](#citation)

<p align="center">
  <img src="assets/macrocycles.svg" width="740" alt="Conformer overlays for six macrocycles and paclitaxel, with RMSD values in angstroms">
</p>

## Quick start

Use Python **3.11+** in a fresh environment. For GPU inference, install a
CUDA-enabled PyTorch build compatible with your system first. LoQI requires
`torch>=2.8,<2.14` and `rdkit>=2026.3.1`. CPU inference works with the same commands.

```bash
python -m pip install "loqi @ git+https://github.com/isayevlab/LoQI.git"
loqi doctor --json
loqi sample 'CC/C=C/C' -n 3 --seed 42 --topology-check --stereo-check \
  --summary-json pentene-run.json -o pentene.sdf
loqi check -i pentene.sdf --clash-check --json
```

The Git installation follows the default branch. The current checkout reports
`1.2.0rc1`. For reproducible runs, record the Git revision as well as
`loqi --version`. Use `loqi sample --help` to see which options are installed.

The example requests three conformers of (E)-2-pentene. The first run downloads and
verifies the default `loqi_flow_v1.1.0` checkpoint (about 350 MiB). The SDF
contains one record per successful sample. Look for `n_confs_written` in
`pentene-run.json` and review the pass rates from `loqi check`. The check
command can succeed even if some conformers fail. Sampling requires no
ChEMBL3D download.

To relax those coordinates and keep up to two conformers within 5 kcal/mol
of the lowest energy, run the following command. The package includes the
AIMNet2 ωB97M/CPCM model.

```bash
loqi relax -i pentene.sdf --energy-window 5 --top-k 2 -o relaxed.sdf
```

### Python

```python
from loqi import generate_conformers, write_conformers

smiles = ["CCO", "C[C@H](O)F"]
mols = generate_conformers(smiles, n_conformers=[2, 4], seed=42)
for smi, mol in zip(smiles, mols, strict=True):
    print(smi, mol.GetNumConformers(), mol.GetIntProp("loqi_failed"))
write_conformers(mols, "batch.sdf", names=smiles, smiles=smiles)
```

Each result is one RDKit molecule with multiple conformers. Inputs stay in
order and hydrogens are explicit by default. See the [Python guide](docs/inference.md#python-workflows)
for checkpoint reuse, relaxation and energy-ranked selection.

### Batched GPU inference

Send multiple molecules in one request. On CUDA, `--throughput` packs
small batches together and reuses CUDA graphs across sampling steps.

```bash
loqi sample 'CCO' 'C[C@H](O)F' 'CC(=O)Oc1ccccc1C(=O)O' -n 4 \
  --device cuda --throughput --summary-json timings.json -o gpu.sdf
```

For repeated calls, [reuse a loaded model](docs/inference.md#gpu-batching)
with `load_model(device="cuda", throughput=True)`. Changing batch shapes
can change coordinates for the same seed. On a shared L40S, the summed
median sampling time for [six warm workloads](scripts/README.md#batched-gpu-results)
fell from 13.07 s with the earlier eager implementation to 2.61 s with
throughput mode. A single CLI invocation also pays for startup and model loading.

## Choose a workflow

| Goal | Start here |
| --- | --- |
| Generate a named library or read a CSV | [Batch input and output](docs/inference.md#batch-input-and-output) |
| Filter structures or interpret SDF tags | [Selection and quality checks](docs/inference.md#selection-and-quality-checks) |
| Choose a checkpoint, tune GPU memory or work offline | [Models and performance](docs/inference.md#models-and-performance) |
| Inspect conformers in a terminal | [`loqi tui`](docs/inference.md#terminal-interface) |
| Explore structures in a browser | [Streamlit setup and downloads](app/README.md) |
| Prepare ChEMBL3D or your own SDF | [Data processing](data_processing/README.md) |
| Train, fine-tune, evaluate or benchmark | [Research scripts](scripts/README.md) |

## Install from source

Clone the repository to run the web app, research scripts or tests. Run the
remaining commands from the repository root in your Python environment.

```bash
git clone https://github.com/isayevlab/LoQI.git
cd LoQI
python -m pip install -e .
loqi info
```

Choose only the extras you need. For example, `python -m pip install -e ".[app,postprocess]"`
installs the web app dependencies and iRMSD.

| Extra | Adds |
| --- | --- |
| `postprocess` | iRMSD for `loqi dedup` and `--irmsd` |
| `tui` | Full-screen Textual interface. The base installation includes Rich. |
| `app` | Streamlit, py3Dmol and pandas |
| `train` | Training and data processing dependencies |
| `dev` | pytest and Ruff |
| `aimnet` | Optional external AIMNet package. The bundled relaxation path works without it. |

### Tests

```bash
python -m pip install -e ".[dev,app,tui,postprocess]"
ruff check .
ruff check --isolated --select E9,F821,F822,F823 src scripts data_processing app tests
python -m pytest
loqi download
python -m pytest -m slow
```

The default suite excludes checkpoint tests. Use `python -m pytest -o addopts=""`
to run both groups together. CUDA tests require a compatible GPU.

## Scientific scope

LoQI learns from [ChEMBL3D](https://doi.org/10.1184/R1/31428449). The
[paper](https://doi.org/10.1038/s43588-026-01072-z) describes 280 million
geometries for 1.8 million drug-like compounds. The [processed data and legacy
checkpoints](https://doi.org/10.1184/R1/31441570) are available separately.

Specify the protonation state and stereochemistry you want. Check non-carbon
stereocenters carefully. A generated structure can fail a geometry check, and
AIMNet2 energies are model predictions. Compare relative energies within the
same molecular species and computational setup. See the
[input limits and stereo conventions](docs/inference.md#molecular-inputs).

## Citation

Filipp Nikitin, Dylan M. Anstine, Roman Zubatyuk, Saee Gopal Paliwal and
Olexandr Isayev. [Scalable low-energy molecular conformer generation with quantum mechanical accuracy](https://doi.org/10.1038/s43588-026-01072-z).
*Nature Computational Science* (2026).

```bibtex
@article{nikitin2026scalable,
  title   = {Scalable low-energy molecular conformer generation with quantum mechanical accuracy},
  author  = {Nikitin, Filipp and Anstine, Dylan M. and Zubatyuk, Roman and
             Paliwal, Saee Gopal and Isayev, Olexandr},
  journal = {Nature Computational Science},
  year    = {2026},
  doi     = {10.1038/s43588-026-01072-z}
}
```

LoQI builds on [Megalodon](https://arxiv.org/abs/2505.18392). If you use the
underlying architecture, please also cite its authors.

```bibtex
@article{reidenbach2025applications,
  title   = {Applications of Modular Co-Design for De Novo 3D Molecule Generation},
  author  = {Reidenbach, Danny and Nikitin, Filipp and Isayev, Olexandr and Paliwal, Saee},
  journal = {arXiv preprint arXiv:2505.18392},
  year    = {2025}
}
```

## License and contact

LoQI uses the [MIT license](LICENSE.md). Bundled Megalodon code retains its
[Apache 2.0 license](megalodon_licence/license_code.txt) and
[third-party notices](megalodon_licence/third_party.txt).
Contact [Olexandr Isayev](mailto:olexandr@olexandrisayev.com) for correspondence.
