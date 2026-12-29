"""Streamlit interface to the installed LoQI conformer generator."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import py3Dmol
import streamlit as st
import streamlit.components.v1 as components
from rdkit import Chem

from loqi import __version__
from loqi.analysis import (
    check_mol_stereochemistry,
    check_mol_topology,
    compute_energy_stats,
    mol_to_sdf_string,
    summarize_smiles,
)
from loqi.api import LoadedModel, generate_conformers, load_model
from loqi.featurize import legacy_stereo_perception, prepare_molecule
from loqi.postprocess import (
    RelaxationStats,
    relax_conformers,
    select_unique_irmsd,
    sort_conformers_by_energy,
)
from loqi.preview import render_molecule_svg, safe_filename_from_smiles

POSTPROCESS_NONE = "none"
POSTPROCESS_OPT = "optimization"
POSTPROCESS_IRMSD = "irmsd only"
POSTPROCESS_OPT_IRMSD = "optimization + irmsd"

MODEL_MAP = {
    "Flow Matching v1.1.0 (default)": "loqi_flow_v1.1.0",
    "Flow Matching (v1.0 legacy)": "loqi_flow",
    "Diffusion (v1.0 legacy)": "loqi",
}
MODEL_OPTIONS = list(MODEL_MAP.keys())


@dataclass
class SidebarConfig:
    model_label: str
    registry_name: str
    postprocess_mode: str
    n_steps: int
    solver: str
    c_chirality: bool
    seed: int
    fast: bool
    precision: str
    compile_model: bool
    use_cuda_graphs: bool
    batch_atoms: int | None
    opt_fmax: float
    opt_max_nstep: int
    irmsd_rthr: float


def is_optimization_enabled(postprocess_mode: str) -> bool:
    return postprocess_mode in {POSTPROCESS_OPT, POSTPROCESS_OPT_IRMSD}


def is_irmsd_enabled(postprocess_mode: str) -> bool:
    return postprocess_mode in {POSTPROCESS_IRMSD, POSTPROCESS_OPT_IRMSD}


@st.cache_resource(max_entries=len(MODEL_MAP))
def get_loaded_model(registry_name: str) -> LoadedModel:
    """Share one checkpoint per model. Engine options belong to each sampling call."""
    return load_model(registry_name, progress=False)


def render_2d_preview(smiles: str) -> None:
    st.header("Molecule Visualization")
    if not smiles:
        return
    summary = summarize_smiles(smiles)
    if summary.valid:
        st.caption(
            f"Formula: **{summary.formula}** · Heavy: **{summary.n_heavy}** · "
            f"Total (+H): **{summary.n_atoms_with_h}** · Charge: **{summary.formal_charge:+d}** · "
            f"R/S: **{summary.n_rs_specified}** · E/Z: **{summary.n_ez_specified}** · "
            f"RotBonds: **{summary.n_rotatable_bonds}**"
        )
        if summary.warning:
            st.warning(summary.warning)
    try:
        svg = render_molecule_svg(smiles)
        if svg:
            svg_clean = svg.replace("<?xml version='1.0' encoding='iso-8859-1'?>", "")
            st.markdown(
                "<div style='background:white;border:1px solid #e5e7eb;border-radius:12px;"
                "padding:0.5rem 0.75rem;'>"
                + svg_clean.replace("width='900px'", "width='100%'").replace("height='320px'", "")
                + "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.error("Invalid SMILES string")
    except Exception as exc:
        st.error(f"Error drawing 2D structure: {exc}")


def render_3d_molecule(mol: Chem.Mol, conf_id: int, title: str) -> None:
    st.subheader(title)
    mol_block = Chem.MolToMolBlock(mol, confId=conf_id)
    viewer = py3Dmol.view(width=640, height=420)
    viewer.addModel(mol_block, "mol")
    viewer.setStyle({"stick": {"radius": 0.15}, "sphere": {"scale": 0.25}})
    viewer.setBackgroundColor("white")
    viewer.zoomTo()
    components.html(viewer._make_html(), height=420, width=640, scrolling=False)


def build_sidebar_config() -> SidebarConfig:
    st.sidebar.header("Configuration")
    model_label = st.sidebar.selectbox("Model", MODEL_OPTIONS, index=0)
    registry_name = MODEL_MAP[model_label]
    is_flow = registry_name != "loqi"

    c_chirality = st.sidebar.checkbox(
        "c_chirality (carbon-only R/S conditioning)",
        value=(registry_name in {"loqi", "loqi_flow"}),
        help="Recommended for legacy v1.0 checkpoints; disable for v1.1.0 full tetrahedral stereo.",
    )
    with st.sidebar.expander("GPU Engine & Performance"):
        fast = st.checkbox("Fast dense GPU engine", value=True)
        precision = st.selectbox("Precision", ["auto", "bf16", "fp32"] if fast else ["auto"], disabled=not fast)
        compile_model = fast and st.checkbox("torch.compile (peak throughput)", value=False)
        use_cuda_graphs = fast and not compile_model and st.checkbox("CUDA Graphs (low-latency GPU)", value=False)
        batch_atoms_raw = int(st.number_input("Batch atoms (0 = auto 3750)", min_value=0, max_value=50000, value=0))
        batch_atoms = None if batch_atoms_raw == 0 else batch_atoms_raw

    if is_flow:
        solver = st.sidebar.selectbox(
            "ODE Solver",
            ["euler", "heun"] if fast else ["euler"],
            disabled=not fast,
            help="Heun requires the fast dense sampler.",
        )
        n_steps = st.sidebar.slider("Sampling Steps", min_value=1, max_value=100, value=25)
    else:
        solver = "euler"
        n_steps = 25
        st.sidebar.slider("Sampling Steps (Fixed)", min_value=1, max_value=100, value=25, disabled=True)

    seed = int(st.sidebar.number_input("Random Seed", min_value=0, max_value=2**31 - 1, value=42, step=1))

    postprocess_mode = st.sidebar.selectbox(
        "Postprocessing",
        [POSTPROCESS_OPT, POSTPROCESS_OPT_IRMSD, POSTPROCESS_IRMSD, POSTPROCESS_NONE],
        index=0,
    )

    opt_fmax = 0.05
    opt_max_nstep = 250
    if is_optimization_enabled(postprocess_mode):
        tight_qm = st.sidebar.checkbox(
            "Tight QM relaxation (fmax=0.002, 3000 steps)",
            value=False,
            help="Default (0.05 eV/A, 250 steps) is fast for interactive screening.",
        )
        default_fmax = 0.002 if tight_qm else 0.05
        default_steps = 3000 if tight_qm else 250
        opt_fmax = float(
            st.sidebar.number_input(
                "AIMNet2 fmax (eV/A)",
                min_value=1e-4,
                max_value=1.0,
                value=default_fmax,
                format="%.4f",
            )
        )
        opt_max_nstep = int(
            st.sidebar.number_input("AIMNet2 Max Steps", min_value=10, max_value=10000, value=default_steps, step=50)
        )

    irmsd_rthr = 0.125
    if is_irmsd_enabled(postprocess_mode):
        irmsd_rthr = float(
            st.sidebar.number_input(
                "iRMSD Threshold (A)",
                min_value=0.01,
                max_value=5.0,
                value=0.125,
                step=0.025,
                format="%.3f",
            )
        )

    if st.sidebar.button("Clear Model Cache"):
        st.cache_resource.clear()
        st.sidebar.success("Model cache cleared.")

    return SidebarConfig(
        model_label=model_label,
        registry_name=registry_name,
        postprocess_mode=postprocess_mode,
        n_steps=n_steps,
        solver=solver,
        c_chirality=c_chirality,
        seed=seed,
        fast=fast,
        precision=precision,
        compile_model=compile_model,
        use_cuda_graphs=use_cuda_graphs,
        batch_atoms=batch_atoms,
        opt_fmax=opt_fmax,
        opt_max_nstep=opt_max_nstep,
        irmsd_rthr=irmsd_rthr,
    )


def render_generation_results(results: dict[str, Any]) -> None:
    mol_entries: list[dict[str, Any]] = results["molecules"]
    if not mol_entries:
        st.warning("No conformers available to display.")
        return

    first = mol_entries[0]["mol"]
    solver = first.GetProp("loqi_solver") if first.HasProp("loqi_solver") else results["solver"]
    engine = first.GetProp("loqi_engine") if first.HasProp("loqi_engine") else "unknown"
    precision = first.GetProp("loqi_precision") if first.HasProp("loqi_precision") else "unknown"
    device = first.GetProp("loqi_device") if first.HasProp("loqi_device") else results["device"]
    steps = first.GetProp("loqi_steps") if first.HasProp("loqi_steps") else results["steps"]
    config = f" · {Path(first.GetProp('loqi_config')).name}" if first.HasProp("loqi_config") else ""
    st.caption(
        f"Last run · {results['model_name']}{config} · solver {solver} · {steps} steps · "
        f"{engine} ({precision}, {device}) · seed {results['seed']} · {results['n_generated']} generated"
    )
    if results["n_failed"]:
        st.warning(f"{results['n_failed']} nonfinite samples were discarded.")
    if len(mol_entries) > 1:
        mol_labels = [f"{i + 1}. {e['name']} ({e['mol'].GetNumConformers()} confs)" for i, e in enumerate(mol_entries)]
        sel_idx = st.selectbox("Select Molecule", range(len(mol_entries)), format_func=lambda i: mol_labels[i])
    else:
        sel_idx = 0

    entry = mol_entries[sel_idx]
    mol: Chem.Mol = entry["mol"]
    n_confs = mol.GetNumConformers()
    if n_confs == 0:
        st.warning(f"No valid conformers for {entry['name']}.")
        return

    energies: list[float] | None = entry["energies"]
    estats = entry["energy_stats"]
    topo_ok: list[bool] = entry["topology_ok"]
    has_stereo: bool = entry["has_stereo"]
    stereo_ok: list[bool] = entry["stereo_ok"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Conformers", str(n_confs))
    col2.metric("Gen Throughput", f"{results['throughput']:.1f} conf/s")
    topo_pct = 100.0 * sum(topo_ok) / max(len(topo_ok), 1)
    col3.metric("Bond lengths", f"{topo_pct:.1f}%", help="Bonded distances within 40% of expected lengths.")
    if has_stereo:
        stereo_pct = 100.0 * sum(stereo_ok) / max(len(stereo_ok), 1)
        col4.metric("Strict stereo", f"{stereo_pct:.1f}%")
    else:
        col4.metric("Strict stereo", "N/A")

    rstats: RelaxationStats | None = results.get("relax_stats")
    if rstats is not None:
        st.caption(
            f"AIMNet2 · {rstats.n_converged} converged · {rstats.n_capped} reached the step limit · "
            f"{rstats.n_skipped} skipped · {rstats.n_failed} failed"
        )
        if rstats.n_skipped or rstats.n_failed:
            st.warning("Skipped and failed structures retain their input coordinates without an AIMNet2 energy.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Relax Time", f"{results['relax_time_s']:.2f} s")
        if math.isfinite(rstats.avg_energy_drop_kcal):
            m2.metric("Avg Energy Drop", f"{rstats.avg_energy_drop_kcal:.2f} kcal/mol")
        if math.isfinite(rstats.converged_fraction):
            m3.metric("AIMNet2 Converged", f"{100.0 * rstats.converged_fraction:.1f}%")

    default_conf = (estats.best_idx + 1) if estats.best_idx is not None else 1
    default_conf = max(1, min(default_conf, n_confs))
    if n_confs > 1:
        conf_num = st.slider("Select Conformer", min_value=1, max_value=n_confs, value=default_conf)
    else:
        conf_num = 1
    conf_idx = conf_num - 1

    left_v, right_v = st.columns([3, 2])
    with left_v:
        title = f"{entry['name']} — Conformer {conf_num}/{n_confs}"
        if energies is not None and conf_idx < len(energies) and math.isfinite(energies[conf_idx]):
            rel_e = estats.relative_energies[conf_idx]
            title += f" (ΔE = {rel_e:.2f} kcal/mol)"
        render_3d_molecule(mol, conf_id=conf_idx, title=title)

    with right_v:
        st.subheader("Conformer Table")
        rows = []
        for i in range(n_confs):
            e_val = energies[i] if energies is not None and i < len(energies) and math.isfinite(energies[i]) else None
            rel_val = (
                estats.relative_energies[i]
                if i < len(estats.relative_energies) and math.isfinite(estats.relative_energies[i])
                else None
            )
            rows.append(
                {
                    "Conf": i + 1,
                    "Energy (kcal/mol)": round(e_val, 3) if e_val is not None else None,
                    "ΔE (kcal/mol)": round(rel_val, 3) if rel_val is not None else None,
                    "Bond lengths": "✓" if topo_ok[i] else "✗",
                    "Stereo": ("✓" if stereo_ok[i] else "✗") if has_stereo else "—",
                }
            )
        st.dataframe(pd.DataFrame(rows), hide_index=True)

        all_sdf = mol_to_sdf_string(
            mol,
            name=entry["name"],
            smiles=entry["smiles"],
            model_name=results["model_name"],
            energies=energies,
            topology_ok=topo_ok,
            stereo_ok=stereo_ok if has_stereo else None,
        )
        single_sdf = mol_to_sdf_string(
            mol,
            name=entry["name"],
            smiles=entry["smiles"],
            model_name=results["model_name"],
            energies=energies,
            topology_ok=topo_ok,
            stereo_ok=stereo_ok if has_stereo else None,
            conf_indices=[conf_idx],
        )
        st.download_button(
            label="Download All Conformers (.sdf)",
            data=all_sdf,
            file_name=safe_filename_from_smiles(entry["name"], "_conformers.sdf"),
            mime="chemical/x-mdl-sdfile",
        )
        st.download_button(
            label=f"Download Conformer #{conf_num} (.sdf)",
            data=single_sdf,
            file_name=safe_filename_from_smiles(entry["name"], f"_conf_{conf_num}.sdf"),
            mime="chemical/x-mdl-sdfile",
        )


def main() -> None:
    st.set_page_config(page_title="LoQI Conformer Generator", page_icon="🧬", layout="wide")
    st.title("🧬 LoQI: Low-Energy QM Informed Conformer Generator")
    st.markdown(f"Generate, relax, and inspect 3D molecular conformers with LoQI v{__version__} and AIMNet2.")

    sidebar_cfg = build_sidebar_config()

    left, right = st.columns([1, 2])
    with left:
        st.header("Input")
        smiles_text = st.text_area(
            "Enter SMILES (one per line for batch generation)",
            value="O=C1CCC(=O)N1[C@H]2CCC(=O)NC2=O",
            height=90,
            help="Thalidomide default. Paste multiple lines for heterogeneous GPU batching.",
        )
        n_confs = st.slider("Conformers per molecule", min_value=1, max_value=200, value=10)
        generate_button = st.button("Generate Conformers", type="primary")

    smiles_lines = [
        line.strip().split()[0]
        for line in smiles_text.splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    with right:
        if smiles_lines:
            render_2d_preview(smiles_lines[0])

    if generate_button:
        st.session_state.pop("generated_results", None)
        if not smiles_lines:
            st.error("Enter at least one SMILES.")
            st.stop()
        valid_mols: list[Chem.Mol] = []
        valid_smiles: list[tuple[str, str]] = []
        with legacy_stereo_perception():
            for smi in smiles_lines:
                try:
                    m, reference = prepare_molecule(smi, add_hs=True)
                except ValueError as exc:
                    st.error(f"Skipping {smi!r}: {exc}")
                    continue
                valid_mols.append(m)
                valid_smiles.append((smi, reference))

        if not valid_mols:
            st.stop()

        ref_mols = [Chem.Mol(m) for m in valid_mols]
        with st.spinner(f"Loading {sidebar_cfg.model_label}..."):
            loaded = get_loaded_model(sidebar_cfg.registry_name)

        t0 = time.perf_counter()
        spin_msg = f"Sampling {len(valid_mols)} molecule(s) × {n_confs} conformers ({sidebar_cfg.n_steps} steps)..."
        with st.spinner(spin_msg):
            mols = generate_conformers(
                valid_mols,
                n_confs,
                model=loaded,
                seed=sidebar_cfg.seed,
                precision=sidebar_cfg.precision,
                fast=sidebar_cfg.fast,
                compile_model=sidebar_cfg.compile_model,
                use_cuda_graphs=sidebar_cfg.use_cuda_graphs,
                steps=sidebar_cfg.n_steps,
                add_hs=True,
                batch_atoms=sidebar_cfg.batch_atoms,
                c_chirality=sidebar_cfg.c_chirality,
                solver=sidebar_cfg.solver,
            )
        gen_time = time.perf_counter() - t0
        n_generated = sum(m.GetNumConformers() for m in mols)
        n_failed = sum(m.GetIntProp("loqi_failed") for m in mols if m.HasProp("loqi_failed"))

        energies_per_mol: list[list[float]] | None = None
        relax_stats: RelaxationStats | None = None
        relax_time = 0.0
        if is_optimization_enabled(sidebar_cfg.postprocess_mode):
            t_rel = time.perf_counter()
            with st.spinner("Running AIMNet2 wB97M/CPCM relaxation..."):
                mols, energies_per_mol, relax_stats = relax_conformers(
                    mols,
                    fmax=sidebar_cfg.opt_fmax,
                    max_nstep=sidebar_cfg.opt_max_nstep,
                    device=loaded.device,
                    keep_unrelaxed_invalid=True,
                    return_stats=True,
                )
            relax_time = time.perf_counter() - t_rel

        if is_irmsd_enabled(sidebar_cfg.postprocess_mode):
            with st.spinner("Running energy-ordered iRMSD deduplication..."):
                try:
                    deduped = []
                    deduped_e: list[list[float]] | None = [] if energies_per_mol is not None else None
                    for idx, m in enumerate(mols):
                        me = energies_per_mol[idx] if energies_per_mol is not None else None
                        pruned, keep = select_unique_irmsd(m, rthr=sidebar_cfg.irmsd_rthr, energies=me)
                        deduped.append(pruned)
                        if deduped_e is not None and me is not None:
                            deduped_e.append([me[k] for k in keep])
                    mols = deduped
                    energies_per_mol = deduped_e
                except ImportError as exc:
                    st.error(str(exc))
                    st.stop()

        if energies_per_mol is not None:
            sorted_mols = []
            sorted_e = []
            for m, me in zip(mols, energies_per_mol, strict=True):
                sm, se, _ = sort_conformers_by_energy(m, me)
                sorted_mols.append(sm)
                sorted_e.append(se)
            mols = sorted_mols
            energies_per_mol = sorted_e

        mol_entries = []
        with st.spinner("Checking bonded distances and stereochemistry..."):
            for idx, (m, ref, (smi, reference)) in enumerate(zip(mols, ref_mols, valid_smiles, strict=True)):
                topo_ok = check_mol_topology(m)
                has_stereo, stereo_ok, _ = check_mol_stereochemistry(m, ref, allow_enantiomer_inversion=False)
                me = energies_per_mol[idx] if energies_per_mol is not None else None
                estats = compute_energy_stats(me, topology_ok=topo_ok, stereo_ok=stereo_ok)
                mol_entries.append(
                    {
                        "name": smi,
                        "smiles": reference,
                        "mol": m,
                        "energies": me,
                        "energy_stats": estats,
                        "topology_ok": topo_ok,
                        "has_stereo": has_stereo,
                        "stereo_ok": stereo_ok,
                    }
                )

        st.session_state.generated_results = {
            "model_name": loaded.name,
            "device": str(loaded.device),
            "molecules": mol_entries,
            "gen_time_s": gen_time,
            "relax_time_s": relax_time,
            "relax_stats": relax_stats,
            "solver": sidebar_cfg.solver if sidebar_cfg.registry_name != "loqi" else "diffusion",
            "steps": sidebar_cfg.n_steps,
            "seed": sidebar_cfg.seed,
            "n_generated": n_generated,
            "n_failed": n_failed,
            "throughput": n_generated / max(gen_time, 1e-6),
        }

    if "generated_results" in st.session_state:
        render_generation_results(st.session_state.generated_results)

    st.markdown("---")
    st.markdown("**LoQI**: Low-energy QM Informed conformer generation with stereochemistry awareness")


if __name__ == "__main__":
    main()
