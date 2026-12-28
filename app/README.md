# LoQI conformer generation app

## Run locally

Run these commands from the repository root in your Python environment.

```bash
pip install -e ".[app,postprocess]"
streamlit run app/app.py
```

For an existing editable LoQI installation, `pip install -r app/requirements.txt`
installs the additional viewer and iRMSD dependencies. The model registry verifies
and caches the selected checkpoint on first use. LoQI includes the AIMNet2
wB97M/CPCM relaxation model.

## Generate and inspect conformers

1. Enter one SMILES per line and choose 1–200 conformers per molecule. The preview
   shows the first molecule.
2. Select a model. The default flow-matching model supports Euler and Heun with
   the fast sampler. The legacy diffusion model uses 25 steps.
3. Choose whether to relax with AIMNet2, deduplicate with iRMSD, use both, or
   skip postprocessing. Relaxation skips disconnected structures and retains
   their original coordinates without assigning energies.
4. Select **Generate Conformers**. Choose a molecule and conformer to inspect
   its 3D structure, energy and topology and stereo checks. Download the selected
   conformer or the entire ensemble for that molecule as SDF.

The viewer initially selects the lowest-energy conformer that passes the checks,
when available. Relative energies and the SDF minimum flag use the absolute minimum
of the exported ensemble. Concurrent sessions share cached checkpoints. Sampling
and relaxation requests run serially in each server process.
