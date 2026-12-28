# LoQI Conformer Generation App

A Streamlit web application for generating and analyzing molecular conformers using LoQI diffusion and flow-matching models.

## Usage

```bash
# Activate environment
conda activate loqi

# Run the app
streamlit run app/app.py
```

## Input

- **SMILES string**: Molecular structure (defaults to a "good" thalidomide example)
- **Number of conformers**: 1-20 conformers to generate
- **Model type**: Flow Matching v1.1.0 (default), Diffusion, or Flow Matching
- **Sampling steps**:
  - Diffusion: fixed at 25
  - Flow Matching / Flow Matching v1.1.0: 1-100 (default 25)
- **Postprocessing mode**:
  - `none`
  - `optimization`
  - `optimization + irmsd unique set selection`

## Output

- **3D visualization** of the best conformer (topology + stereochemistry preserved)
- **Energy statistics** (relative to minimum energy)
- **Preservation metrics** (topology %, stereochemistry %)
- **Generation time per structure** (seconds)
- **Conformer table** with detailed analysis
- **Downloadable SDF files** with energy annotations

## Requirements

### Model Files
- Checkpoints (`loqi_flow_v1.1.0`, `loqi`, `loqi_flow`) are downloaded and verified automatically via `loqi.registry` (or loaded from `data/` if present locally)
- AIMNet2 model (`src/megalodon/metrics/aimnet2/cpcm_model/wb97m_cpcms_v2_0.jpt`)

### Python Packages
Additional requirements for the app. 
```bash
pip install -r app/requirements.txt
```
