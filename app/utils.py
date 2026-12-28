"""Utility helpers for the LoQI Streamlit web app, delegating core logic to ``loqi``."""

from __future__ import annotations

import io
import time
from collections.abc import Sequence

import numpy as np
import torch
from rdkit import Chem

from loqi import featurize
from loqi.analysis import (
    _check_lengths,
    _check_title,
    check_mol_stereochemistry,
    check_mol_topology,
    compute_energy_stats,
)
from loqi.api import LoadedModel, generate_conformers
from loqi.postprocess import select_unique_irmsd
from loqi.preview import _clean_spurious_stereo as _clean_spurious_stereo
from loqi.preview import render_molecule_svg, safe_filename_from_smiles
from megalodon.metrics.conformer_evaluation_callback import convert_coords_to_np, write_coords_to_mol


def mol_to_torch_geometric_simple(mol: Chem.Mol, smiles: str, *, c_chirality: bool = False):
    """Convert an RDKit molecule to a PyG Data object with stereochemistry edges."""
    use_3d = mol.GetNumConformers() > 0
    return featurize.mol_to_data(
        mol,
        smiles,
        use_3d_input=use_3d,
        use_stereo_bonds=True,
        c_chirality=c_chirality,
    )


def generate_conformers_batch(
    smiles: str,
    model,
    cfg,
    n_confs: int = 10,
    generation_batch_size: int | None = None,
    atom_aware_batching: bool | None = None,
    shuffle: bool | None = None,
    target_molecule_size: int | None = None,
    c_chirality: bool = False,
    *,
    solver: str = "euler",
    seed: int | None = None,
    fast: bool = True,
    precision: str = "auto",
):
    """Generate multiple conformers for a single SMILES.

    Accepts either a :class:`loqi.LoadedModel` (using ``FastDenseSampler``) or a raw
    ``Graph3DInterpolantModel`` (preserving legacy script compatibility).

    Returns:
        ``(generated_mols, reference_mols, seconds_per_structure, error_message)``
    """
    try:
        with featurize.legacy_stereo_perception():
            mol, _, err, validation_warning = featurize._parse_supported_smiles(smiles, add_hs=True)
        if mol is None or err is not None:
            return None, None, None, err or "SMILES validation failed."
        if validation_warning is not None:
            print(f"WARNING: {validation_warning}")

        t0 = time.perf_counter()
        if isinstance(model, LoadedModel):
            timesteps = int(getattr(cfg.interpolant, "timesteps", 25))
            batch_atoms = (
                int(generation_batch_size) * int(target_molecule_size or 50)
                if generation_batch_size is not None
                else None
            )
            multi = generate_conformers(
                [mol],
                n_confs,
                model=model,
                seed=seed,
                steps=timesteps,
                add_hs=True,
                batch_atoms=batch_atoms,
                c_chirality=c_chirality,
                fast=fast,
                precision=precision,
                solver=solver,
            )[0]
            elapsed_s = time.perf_counter() - t0
            generated_mols = []
            for conf in multi.GetConformers():
                single = Chem.Mol(multi)
                single.RemoveAllConformers()
                single.AddConformer(Chem.Conformer(conf), assignId=True)
                generated_mols.append(single)
            reference_mols = [Chem.Mol(mol) for _ in generated_mols]
            return generated_mols, reference_mols, elapsed_s / max(len(generated_mols), 1), None

        # Legacy raw Graph3DInterpolantModel path (used by scripts/loqi_inference_shim.py).
        with featurize.legacy_stereo_perception():
            base_data = mol_to_torch_geometric_simple(Chem.Mol(mol), smiles, c_chirality=c_chirality)
        data_list = [base_data]
        for _ in range(1, n_confs):
            data_list.append(base_data.clone())

        timesteps = int(getattr(cfg.interpolant, "timesteps", 25))
        scale_coords = float(getattr(cfg.data, "scale_coords", 1.0) or 1.0)

        if generation_batch_size is None:
            generation_batch_size = int(
                getattr(cfg.data, "inference_batch_size", getattr(cfg.data, "batch_size", n_confs))
            )
        generation_batch_size = max(1, int(generation_batch_size))
        loader = featurize.build_sampling_loader(
            data_list,
            generation_batch_size,
            atom_aware_batching=True if atom_aware_batching is None else bool(atom_aware_batching),
            shuffle=False if shuffle is None else bool(shuffle),
            target_molecule_size=50 if target_molecule_size is None else int(target_molecule_size),
        )

        coords_list = []
        with torch.no_grad():
            for batch in loader:
                batch = batch.to(model.device)
                sample = model.sample(batch=batch, timesteps=timesteps, pre_format=True)
                if scale_coords != 1.0:
                    sample["x"] = sample["x"] * scale_coords
                coords_list.extend(convert_coords_to_np(sample))
        elapsed_s = time.perf_counter() - t0

        generated_mols = [write_coords_to_mol(mol, c) for c in coords_list if np.isfinite(c).all()]
        reference_mols = [Chem.Mol(mol) for _ in generated_mols]
        return generated_mols, reference_mols, elapsed_s / max(len(generated_mols), 1), None
    except Exception as exc:
        return None, None, None, str(exc)


def set_cfg_timesteps(cfg, timesteps: int):
    """Set timesteps for sampling without mutating caller-owned config unexpectedly."""
    cfg.interpolant.timesteps = int(timesteps)
    if "evaluation" in cfg and "timesteps" in cfg.evaluation:
        cfg.evaluation.timesteps = int(timesteps)
    return cfg


def select_unique_with_irmsd(
    molecules: Sequence[Chem.Mol],
    rthr: float = 0.125,
    energies: Sequence[float] | None = None,
):
    """Select an iRMSD-unique subset from single-conformer molecules (energy-ordered if provided)."""
    if not molecules:
        return [], [], None
    if len(molecules) == 1:
        return [molecules[0]], [0], None
    try:
        base = Chem.Mol(molecules[0])
        base.RemoveAllConformers()
        for idx, m in enumerate(molecules):
            conf = Chem.Conformer(m.GetConformer())
            conf.SetId(idx)
            base.AddConformer(conf, assignId=False)
        _, selected_indices = select_unique_irmsd(base, rthr=float(rthr), energies=energies)
        unique_mols = [molecules[i] for i in selected_indices]
        return unique_mols, selected_indices, None
    except ImportError:
        return None, None, "iRMSD is not installed. Install with: pip install 'loqi[postprocess]'"
    except Exception as exc:
        return None, None, f"iRMSD pruning failed: {exc}"


def create_sdf_content(molecules, energies_kcal=None, min_energy=None) -> str:
    """Create SDF content from a list of single-conformer RDKit molecules."""
    _check_lengths(len(molecules), energies_kcal=energies_kcal)
    for mol in molecules:
        if mol.GetNumConformers() != 1:
            raise ValueError("Each molecule must contain exactly one conformer.")
        if mol.HasProp("_Name"):
            _check_title(mol.GetProp("_Name"))
    buf = io.StringIO()
    writer = Chem.SDWriter(buf)
    for i, mol in enumerate(molecules):
        mol_copy = Chem.Mol(mol)
        if energies_kcal is not None and np.isfinite(energies_kcal[i]):
            e_val = float(energies_kcal[i])
            mol_copy.SetProp("Energy_kcal_mol", f"{e_val:.4f}")
            if min_energy is not None and np.isfinite(min_energy):
                mol_copy.SetProp("Relative_Energy_kcal_mol", f"{e_val - float(min_energy):.4f}")
            mol_copy.SetProp("Conformer_ID", str(i + 1))
            if min_energy is not None and np.isfinite(min_energy):
                mol_copy.SetProp("Is_Lowest_Energy", str(e_val == float(min_energy)))
        writer.write(mol_copy)
    writer.close()
    return buf.getvalue()


def get_energy_statistics(energies_kcal, topology_results=None, stereo_results=None):
    """Calculate energy statistics relative to the per-molecule minimum safely."""
    arr = np.asarray(energies_kcal, dtype=float)
    finite_mask = np.isfinite(arr)
    if arr.size == 0 or not finite_mask.any():
        return {
            "min_energy": None,
            "max_relative_energy": None,
            "mean_relative_energy": None,
            "energy_range": None,
            "min_idx": None,
            "preserved_min_energy": None,
            "preserved_min_idx": None,
            "has_preserved_conformers": False,
            "has_energies": False,
        }

    topo_list = topology_results.get("topology_results", []) if topology_results else None
    stereo_list = (
        stereo_results.get("stereo_results", {}).get("preserved_stereo", [])
        if stereo_results and stereo_results.get("has_stereochemistry", False)
        else ([True] * len(arr) if topo_list is not None else None)
    )
    estats = compute_energy_stats(arr.tolist(), topology_ok=topo_list, stereo_ok=stereo_list)
    finite_indices = np.where(finite_mask)[0]
    raw_min_idx = int(finite_indices[int(np.argmin(arr[finite_mask]))])

    preserved_min_idx = None
    preserved_min_energy = None
    if topo_list is not None:
        has_stereo = bool(stereo_results and stereo_results.get("has_stereochemistry", False))
        stereo_flags = stereo_results.get("stereo_results", {}).get("preserved_stereo", []) if stereo_results else []
        preserved = [
            int(i)
            for i in finite_indices
            if i < len(topo_list) and topo_list[i] and (not has_stereo or stereo_flags[i] is None or stereo_flags[i])
        ]
        if preserved:
            preserved_min_idx = min(preserved, key=lambda i: float(arr[i]))
            preserved_min_energy = float(arr[preserved_min_idx])

    return {
        "min_energy": estats.min_energy,
        "max_relative_energy": estats.max_rel_energy,
        "mean_relative_energy": estats.avg_rel_energy,
        "energy_range": estats.max_rel_energy,
        "min_idx": raw_min_idx,
        "preserved_min_energy": preserved_min_energy,
        "preserved_min_idx": preserved_min_idx,
        "has_preserved_conformers": preserved_min_idx is not None,
        "has_energies": True,
    }


def check_topology_preservation(molecules: Sequence[Chem.Mol]) -> dict:
    """Check topology preservation for a list of single-conformer molecules."""
    if not molecules:
        return {"topology_preserved_count": 0, "topology_preserved_percentage": 0.0, "topology_results": []}
    results: list[bool] = []
    for mol in molecules:
        if mol is None or mol.GetNumConformers() == 0:
            results.append(False)
            continue
        res = check_mol_topology(mol)
        results.append(bool(res[0]) if res else False)
    preserved_count = sum(results)
    return {
        "topology_preserved_count": preserved_count,
        "topology_preserved_percentage": (preserved_count / len(results) * 100.0),
        "topology_results": results,
    }


def check_stereochemistry_preservation(generated_molecules, reference_molecules) -> dict:
    """Check index-aware stereochemistry preservation between generated and reference molecules."""
    if not reference_molecules or len(generated_molecules) != len(reference_molecules):
        return {
            "stereo_preserved_count": None,
            "stereo_preserved_percentage": None,
            "stereo_total": 0,
            "has_stereochemistry": False,
            "error": "Reference molecules not available or count mismatch",
        }
    preserved_stereo: list[bool | None] = []
    for mol, ref_mol in zip(generated_molecules, reference_molecules, strict=True):
        if mol is None or ref_mol is None:
            preserved_stereo.append(False)
            continue
        has_labels, flags, _ = check_mol_stereochemistry(mol, ref_mol)
        preserved_stereo.append(bool(flags and flags[0]) if has_labels else None)

    preserved_count = preserved_stereo.count(True)
    total_count = sum(flag is not None for flag in preserved_stereo)
    return {
        "stereo_preserved_count": preserved_count if total_count else None,
        "stereo_preserved_percentage": (preserved_count / total_count * 100.0) if total_count else None,
        "stereo_total": total_count,
        "has_stereochemistry": bool(total_count),
        "stereo_results": {"preserved_stereo": preserved_stereo},
    }


__all__ = [
    "check_mol_stereochemistry",
    "check_mol_topology",
    "check_stereochemistry_preservation",
    "check_topology_preservation",
    "create_sdf_content",
    "generate_conformers_batch",
    "get_energy_statistics",
    "mol_to_torch_geometric_simple",
    "render_molecule_svg",
    "safe_filename_from_smiles",
    "select_unique_with_irmsd",
    "set_cfg_timesteps",
]
