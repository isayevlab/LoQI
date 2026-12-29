# LoQI in the browser

[LoQI](../README.md) · [CLI and Python](../docs/inference.md) · [Terminal interface](../docs/inference.md#terminal-interface)

## Run locally

From the [source checkout](../README.md#install-from-source), run the following
commands in your Python environment. The Streamlit entry point lives in the
repository.

```bash
python -m pip install -e ".[app,postprocess]"
streamlit run app/app.py
```

Open the local URL printed by Streamlit. The first generation downloads and
verifies the selected checkpoint. To prepare a machine for offline sampling,
run `loqi download` for the default checkpoint beforehand. For the interactive
3D view, the browser must also be able to load the 3Dmol.js viewer.

## Generate a batch

1. Paste one SMILES per line into **Input**. The app uses the first token on
   each line and ignores blank lines and `#` comments. The 2D preview shows
   the first molecule. Use the [batch CLI](../docs/inference.md#batch-input-and-output)
   for named compounds or per-molecule counts.
2. Choose **Conformers per molecule** (1–200). To test both a tetrahedral
   center and a double bond, try the two lines below with three conformers each.
3. Leave **Flow Matching v1.1.0** selected for a first run. It defaults to
   Euler, 25 steps and seed 42. Heun is available only for flow models with the fast sampler enabled. The legacy
   diffusion checkpoint uses a fixed 25 steps.
4. Choose a postprocessing mode and click **Generate Conformers**. After
   changing inputs or settings, click again to update the results.

```text
C[C@H](O)F
CC/C=C/C
```

| Postprocessing | Result |
| --- | --- |
| `optimization` (default) | Relax with AIMNet2 and sort by energy. |
| `optimization + irmsd` | Relax and keep the lowest-energy representative per cluster. |
| `irmsd only` | Remove duplicates in sampling order without computing energies. |
| `none` | Inspect the sampled coordinates directly. |

The default force threshold is 0.05 eV/Å with a 250-step limit. The tight
preset uses 0.002 eV/Å and 3,000 steps. Both use the same AIMNet2 ωB97M/CPCM
potential. The default iRMSD threshold is 0.125 Å.

## Inspect and export

![LoQI showing a thalidomide conformer, energy table, stereo checks and SDF downloads](../assets/app.png)

- Use **Select Molecule** for batches. Review **Bond lengths** and
  **Strict stereo** for that molecule. N/A means there was no scored
  stereochemistry. Bond lengths are screened within 40% of expected bonded
  distances. The timing and relaxation statistics cover the run.
- **Select Conformer** starts at the lowest-energy structure passing both
  checks when available. The energy differences use the minimum of the
  entire selected molecule's ensemble, even if that structure failed a check.
  Inspect the table for failures and the convergence metric for incomplete
  optimizations. Disconnected structures skipped by AIMNet2 retain their
  original coordinates without a relaxation energy.
- **Download All Conformers** saves the current molecule's ensemble.
  **Download Conformer** saves just the displayed structure. A single-record
  export keeps the relative energy and minimum flag from its parent ensemble.
  The viewer numbers conformers from one. SDF `loqi_conformer_id` starts at zero.

To check nonbonded contacts, save the ensemble as `ensemble.sdf` and run
the following command. Inspect `clash_free_rate` alongside the bond and
stereo results. The browser does not filter clashes.

```bash
loqi check -i ensemble.sdf --clash-check --json
```

## GPU settings and shared sessions

Open **GPU Engine & Performance** to change precision or the batch budget.
With **Fast dense GPU engine** enabled, choose either **CUDA Graphs** for
repeated shapes or **torch.compile** for compilation. Enabling compilation
hides the graph option. Leave both off for eager execution. **Batch atoms**
defaults to zero, which selects the automatic 187,500-pair budget. Lower
the setting from 3,750 if a batch runs out of memory.

**Gen Throughput** measures conformers generated per second before pruning.
It includes sampler setup and excludes checkpoint loading and relaxation.
For [compact batching](../docs/inference.md#gpu-batching), use `--throughput`
in the CLI or `throughput=True` in Python.
The browser's CUDA Graphs option uses the standard size buckets.

**Clear Model Cache** clears Streamlit's shared in-memory resources.
The downloaded checkpoint files remain on disk.
Sessions share checkpoints and serialize generation and AIMNet2 evaluation
within a server process. See [model and device settings](../docs/inference.md#models-and-performance)
for additional options.
