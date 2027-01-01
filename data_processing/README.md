# Preparing LoQI training data

[LoQI](../README.md) · [Training and evaluation](../scripts/README.md) · [Inference](../docs/inference.md)

Sampling only needs a checkpoint. For training, choose the **processed
release** to use the published files, **ChEMBL3D** to rebuild the standard
splits, or **your own SDF** to prepare a new dataset.

Run the commands below from the repository root in a Python 3.11+ environment.

```bash
python -m pip install -e ".[train]"
```

## Processed release

Download the [processed data from KiltHub](https://doi.org/10.1184/R1/31441570).
Follow the paths in the release's `sha256sums.txt` if the browser downloads
individual files without their directories. Put the graph files and statistics
together under `data/chembl3d_stereo/processed/`.

```text
data/
└── chembl3d_stereo/
    └── processed/
        ├── train_h.pt
        ├── train_n_h.pickle
        ├── val_h.pt
        ├── test_h.pt
        └── … remaining split statistics and metadata
```

Point `data.dataset_root` at `data/chembl3d_stereo`. The loader appends
`processed`. The release also contains the legacy `loqi.ckpt` and
`loqi_flow.ckpt` files. The [model registry](../docs/inference.md#models-and-performance)
handles checkpoint downloads separately.

## ChEMBL3D stereo processing

Obtain the [raw ChEMBL3D release](https://doi.org/10.1184/R1/31428449).
Follow the release README to verify and extract the archives. The example
below assumes this layout, including the release's own Zarr loader.

```text
data/ChEMBL3D/
├── scripts/sgdataset.py
├── topologies/010.sdf
└── zarr_database/
```

[process_chembl3d.py](process_chembl3d.py) reads size groups and chooses the
row with the smallest numerical `energy` for each `mol_id` across its observed
stereo classes. For example, the processor selects −10 over −8. Ties select the first row.
Rows for each ID must be contiguous within the group. The processor combines
the selected coordinates with the matching SDF topology and encodes
stereochemistry from that geometry.

Start with up to 30 molecules from group `010`. A smoke run writes the full
set of file types, so keep it separate from the training dataset.

```bash
python data_processing/process_chembl3d.py \
  --dataset_dir data/ChEMBL3D --save_data_folder outputs/chembl_smoke --test_mode
```

Check `outputs/chembl_smoke/processed/preprocessing_manifest.json` for
`missing_topologies`, `failed_conversions` and graph counts. For a larger
pilot, use `--groups 10,12-15` and `--limit_molecules 500`. For the full
release, omit the limits and choose an unused destination.

```bash
python data_processing/process_chembl3d.py \
  --dataset_dir data/ChEMBL3D --save_data_folder data/chembl3d_stereo
```

The processor writes two additional files under `processed/`.

- `split_manifest.csv` records the selected source rows, IDs, energies,
  stereo classes and split assignments **before** graph conversion.
- `preprocessing_manifest.json` records selection and conversion counts,
  split settings, RDKit version, stereo encoding and provenance hashes.

The standard build covers train, validation and test. Use the processed
release for its additional small-molecule, CREMP and rotatable-bond test sets.

## Generic 3D SDF processing

[process_sdf.py](process_sdf.py) reads an uncompressed SDF containing one
finite 3D conformer per record. Supply explicit hydrogen coordinates for
all-atom training. Each successful record contributes one graph, even when
several records describe the same molecule.

**Choose identifiers before splitting.** The SDF title becomes the molecule
ID. Give all conformers of one molecule the same title and different molecules
distinct titles. Blank titles become `sdf_<record index>`. The splitter groups
by ID, so it cannot detect the same structure under unrelated names.

Before comparing models, check that no parent molecule appears in multiple
splits. Compare canonical structures as well as titles. Preserve the split
files and their order. The [validation callback](../scripts/README.md#validation-and-checkpoint-selection)
uses the first records in the processed split, so changing their order can
change the checkpoint comparison. Multiple conformers of one parent still
count as separate records.

```bash
python data_processing/process_sdf.py \
  --sdf_path molecules.sdf --save_data_folder outputs/sdf_smoke --test_mode
```

The smoke test stops after 30 successful conversions or the end of the file.
A positive `--limit_molecules` overrides 30 and counts converted records,
including repeated conformers. If the first records contain fewer than three
distinct parents, raise the limit or choose a more diverse pilot file.

Review conversion warnings and confirm that `outputs/sdf_smoke/processed/`
contains all three graph files and their statistics. To inspect examples
before training, follow the [runtime guide](../scripts/README.md#measure-runtime-by-molecular-size)
with `--dataset_pt outputs/sdf_smoke/processed/train_h.pt`, `--prepare_only`
and atom counts present in your split. Run the full conversion separately.

```bash
python data_processing/process_sdf.py \
  --sdf_path molecules.sdf --save_data_folder data/finetuning
```

Use `data.dataset_root=data/finetuning` in the
[fine-tuning example](../scripts/README.md#fine-tune-or-resume).

## Split rules and output checks

Both LoQI processors use deterministic parent-ID assignments. The default
target proportions are 80% train, 10% validation and 10% test with seed 42.
For 95%, 2.5% and 2.5%, pass `--train_ratio 0.95 --val_ratio 0.025`. The test
set receives the remainder.

- ChEMBL variants such as `CHEMBL123_0` and `CHEMBL123_1` share the parent
  `CHEMBL123`. Other IDs are matched literally. Each run needs at least three
  distinct parents. Small sets may need the deterministic fallback to keep
  all three splits nonempty. Exact record counts can differ from the targets.
- Both paths Kekulize the topology and use [shared stereo encoding](../src/megalodon/data/stereo.py).
  Modern CIP ordering covers R/S and lowercase r/s centers with four explicit
  neighbors. The lowest-priority neighbor serves as the reference. If RDKit
  hits a CIP resource limit, unresolved centers lose their tetrahedral edges
  with a warning. The graph and E/Z edges are retained.
- Expect 14 standard files per split, 42 in total. Each split has a PyTorch
  Geometric graph file (`train_h.pt`, `val_h.pt` or `test_h.pt`), SMILES,
  node counts and feature and geometry statistics. The
  [standard suffix list](process_chembl3d.py) defines the exact filenames.
  Existing standard files are protected unless you supply `--overwrite`.
- Keep evaluation references independent of training data. Check parent
  overlap explicitly when combining data sources or comparing against an
  existing split. Matching split ratios alone cannot establish independence.

## Other Megalodon datasets

[process_geom.py](process_geom.py), [process_qm9.py](process_qm9.py) and
[utils_data.py](utils_data.py) originated in NVIDIA Megalodon and retain
their license headers. These are separate workflows from ChEMBL3D.

### GEOM-Drugs

Place the [MiDi split files](https://bits.csb.pitt.edu/files/geom_raw/)
`train_data.pickle`, `val_data.pickle` and `test_data.pickle` in
`data/geom/raw/`. Use trusted pickle files. The test run loads the splits
and processes up to ten molecules per split with up to five conformers each.

```bash
python data_processing/process_geom.py \
  --raw_data_dir data/geom/raw --save_data_folder outputs/geom_smoke --test_mode
```

For the complete set, remove `--test_mode` and change the output directory.

### QM9

Extract [QM9](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/molnet_publish/qm9.zip)
into `data/qm9/raw/`. The properties CSV is optional.

```bash
python data_processing/process_qm9.py \
  --qm9_sdf_path data/qm9/raw/gdb9.sdf --properties_csv data/qm9/raw/gdb9.sdf.csv \
  --save_data_folder data/qm9 --random_seed 42
```

For full QM9, the script reserves 100,000 molecules for training, 10% of
the total for testing and the remainder for validation. For fewer than
100,000 converted molecules, it uses 80% for training and 10% for testing.
Inspect `processed/split_info.pickle` and the per-split files after conversion.
