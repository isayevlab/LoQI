"""Cached AIMNet2 geometry relaxation, energy sorting, and optional iRMSD deduplication."""

from __future__ import annotations

import math
import threading
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from loqi.api import resolve_device
from megalodon.inference.validation import _check_mol_compatibility
from megalodon.metrics.molecule_metrics_aimnet2 import (
    Forces,
    MoleculeAIMNet2Metrics,
    is_valid,
    load_aimnet2_module,
)

EV_TO_KCAL_PER_MOL = 23.060547830619026

_AIMNET_MODEL_CACHE: dict[tuple[str, str], Forces] = {}
_CACHE_LOCK = threading.Lock()

__all__ = [
    "EV_TO_KCAL_PER_MOL",
    "RelaxationStats",
    "default_aimnet2_model_path",
    "relax_conformers",
    "select_unique_irmsd",
    "sort_conformers_by_energy",
    "validate_relaxation_inputs",
]


@dataclass(frozen=True)
class RelaxationStats:
    """Summary metrics from a batched AIMNet2 relaxation run."""

    opt_total_time: float
    avg_energy_drop_kcal: float
    median_energy_drop_kcal: float
    converged_fraction: float
    n_input: int
    n_relaxed: int
    n_skipped: int


def default_aimnet2_model_path() -> Path:
    """Locate the bundled AIMNet2 wB97M/CPCM TorchScript checkpoint."""
    path = Path(str(files("megalodon").joinpath("metrics", "aimnet2", "cpcm_model", "wb97m_cpcms_v2_0.jpt")))
    if not path.is_file():
        raise FileNotFoundError(f"Bundled AIMNet2 model not found at {path}.")
    return path


def _get_aimnet_forces(model_path: Path, device: torch.device) -> Forces:
    key = (str(model_path.resolve()), str(device))
    with _CACHE_LOCK:
        model = _AIMNET_MODEL_CACHE.get(key)
        if model is None:
            model = Forces(load_aimnet2_module(str(model_path), device=str(device))).to(device).eval()
            _AIMNET_MODEL_CACHE[key] = model
        return model


def _build_aimnet_metrics(
    model_path: Path,
    device: torch.device,
    *,
    batch_size: int,
    fmax: float,
    max_nstep: int,
) -> MoleculeAIMNet2Metrics:
    """Build a per-call MoleculeAIMNet2Metrics sharing the cached TorchScript model (thread-safe)."""
    metrics = object.__new__(MoleculeAIMNet2Metrics)
    metrics.model = _get_aimnet_forces(model_path, device)
    metrics.opt_metrics = True
    metrics.opt_params = {"fmax": float(fmax), "max_nstep": int(max_nstep)}
    metrics.device = str(device)
    metrics.batchsize = max(1, int(batch_size))
    metrics.chunked = True
    return metrics


def sort_conformers_by_energy(
    mol: Chem.Mol,
    energies: Sequence[float],
    *,
    energy_window: float | None = None,
    top_k: int | None = None,
) -> tuple[Chem.Mol, list[float], list[int]]:
    """Sort conformers of ``mol`` by ascending energy and optionally filter by window/top-K.

    Non-finite energies (``NaN``/``inf``) are placed last and excluded if ``energy_window``
    is set. Returns ``(sorted_mol, sorted_energies, original_indices)``.
    """
    if energy_window is not None and (not math.isfinite(energy_window) or energy_window < 0):
        raise ValueError("energy_window must be finite and non-negative.")
    confs = list(mol.GetConformers())
    if len(confs) != len(energies):
        raise ValueError(f"Conformer count ({len(confs)}) does not match energy count ({len(energies)}).")
    if not confs:
        return Chem.Mol(mol), [], []

    order = sorted(
        range(len(confs)),
        key=lambda i: (
            not math.isfinite(float(energies[i])),
            float(energies[i]) if math.isfinite(float(energies[i])) else 0.0,
            i,
        ),
    )

    finite_vals = [float(energies[i]) for i in order if math.isfinite(float(energies[i]))]
    min_e = finite_vals[0] if finite_vals else None

    kept: list[int] = []
    for idx in order:
        e = float(energies[idx])
        if energy_window is not None and (min_e is None or not math.isfinite(e) or (e - min_e) > energy_window):
            continue
        kept.append(idx)
    if top_k is not None:
        if top_k < 1:
            raise ValueError("top_k must be at least 1.")
        kept = kept[: int(top_k)]

    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    out_energies: list[float] = []
    for new_id, old_idx in enumerate(kept):
        conf = Chem.Conformer(confs[old_idx])
        conf.SetId(new_id)
        out.AddConformer(conf, assignId=False)
        out_energies.append(float(energies[old_idx]))
    return out, out_energies, kept


def validate_relaxation_inputs(molecules: Sequence[Chem.Mol], *, bundled: bool = True) -> None:
    """Require complete 3D structures. Never invent coordinates for missing hydrogens."""
    for idx, source in enumerate(molecules, start=1):
        mol = Chem.Mol(source)
        if not mol.GetNumConformers() or not is_valid(mol):
            continue  # The relaxation pipeline handles skipped records separately.
        if any(not conf.Is3D() for conf in mol.GetConformers()):
            raise ValueError(f"AIMNet2 requires 3D coordinates for molecule {idx}.")
        if any(atom.GetTotalNumHs() for atom in mol.GetAtoms()):
            raise ValueError(f"AIMNet2 requires explicit hydrogens with 3D coordinates for molecule {idx}.")
        if bundled and (error := _check_mol_compatibility(mol)):
            raise ValueError(f"AIMNet2 molecule {idx}: {error}")


def relax_conformers(
    molecules: Sequence[Chem.Mol],
    *,
    fmax: float = 0.05,
    max_nstep: int = 250,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    model_path: str | Path | None = None,
    sort_by_energy: bool = False,
    keep_unrelaxed_invalid: bool = False,
    return_stats: bool = False,
):
    """Relax all conformers of ``molecules`` with the bundled AIMNet2 wB97M/CPCM potential.

    Recommended for removing occasional transannular clashes in large macrocycles (N > 85)
    or when accurate relative conformer energies are needed.

    Args:
        molecules: Sequence of 3D RDKit molecules with explicit hydrogen coordinates.
        fmax: FIRE force threshold in eV/A (default: ``0.05``).
        max_nstep: Maximum FIRE steps per conformer (default: ``250``).
        batch_size: Batch size for AIMNet2 FIRE evaluation (default: ``64``).
        device: Torch device (defaults to CUDA when available).
        model_path: Optional path to a custom AIMNet2 ``.jpt`` model.
        sort_by_energy: If ``True``, sort each molecule's conformers by ascending energy.
        keep_unrelaxed_invalid: If ``True``, retain conformers skipped by AIMNet2 validity
            checks (e.g. disconnected fragments) with ``nan`` energy instead of dropping them.
        return_stats: If ``True``, return ``(relaxed_molecules, energies_kcal, stats)``.

    Returns:
        ``(relaxed_molecules, energies_kcal)`` (or 3-tuple with :class:`RelaxationStats`
        when ``return_stats=True``) in the same order as ``molecules``.
    """
    if not molecules:
        empty_stats = RelaxationStats(0.0, float("nan"), float("nan"), float("nan"), 0, 0, 0)
        return ([], [], empty_stats) if return_stats else ([], [])

    validate_relaxation_inputs(molecules, bundled=model_path is None)
    dev = resolve_device(device)
    mpath = Path(model_path) if model_path is not None else default_aimnet2_model_path()
    metrics = _build_aimnet_metrics(
        mpath,
        dev,
        batch_size=batch_size,
        fmax=fmax,
        max_nstep=max_nstep,
    )

    # Flatten multi-conformer molecules into single-conformer RDKit Mols for batched FIRE.
    flat_mols: list[Chem.Mol] = []
    owners: list[tuple[int, int]] = []
    for mol_idx, mol in enumerate(molecules):
        for conf_pos, conf in enumerate(mol.GetConformers()):
            single = Chem.Mol(mol, confId=conf.GetId())
            single.GetConformer().SetId(0)
            flat_mols.append(single)
            owners.append((mol_idx, conf_pos))

    if not flat_mols:
        out_mols = [Chem.Mol(m) for m in molecules]
        out_energies: list[list[float]] = [[] for _ in molecules]
        empty_stats = RelaxationStats(0.0, float("nan"), float("nan"), float("nan"), 0, 0, 0)
        return (out_mols, out_energies, empty_stats) if return_stats else (out_mols, out_energies)

    valid_flags = [is_valid(fm) for fm in flat_mols]
    n_skipped = sum(1 for v in valid_flags if not v)
    if n_skipped > 0:
        warnings.warn(
            f"AIMNet2 relaxation skipped {n_skipped}/{len(flat_mols)} conformer(s) that failed "
            "single-fragment RDKit validity checks (e.g. disconnected fragments/salts).",
            UserWarning,
            stacklevel=2,
        )

    raw_metrics, _, opt_mols, opt_energies = metrics(flat_mols, reference_molecules=None, return_molecules=True)
    energies_np = (
        opt_energies.detach().cpu().numpy() * EV_TO_KCAL_PER_MOL
        if hasattr(opt_energies, "detach")
        else np.asarray(opt_energies, dtype=float) * EV_TO_KCAL_PER_MOL
    )

    relaxed_out = [Chem.Mol(m) for m in molecules]
    for m in relaxed_out:
        m.RemoveAllConformers()
    energies_per_mol: list[list[float]] = [[] for _ in molecules]

    opt_iter = iter(zip(opt_mols, energies_np.tolist(), strict=True))
    for (mol_idx, _), fm, ok in zip(owners, flat_mols, valid_flags, strict=True):
        if ok:
            opt_m, e_kcal = next(opt_iter)
            # Optimizers may discard RDKit conformer properties. Carry the
            # original record forward, replacing only its coordinates.
            conf = Chem.Conformer(fm.GetConformer())
            conf.SetPositions(opt_m.GetConformer().GetPositions())
            conf.SetId(relaxed_out[mol_idx].GetNumConformers())
            relaxed_out[mol_idx].AddConformer(conf, assignId=False)
            energies_per_mol[mol_idx].append(float(e_kcal))
        elif keep_unrelaxed_invalid:
            conf = Chem.Conformer(fm.GetConformer(0))
            conf.SetId(relaxed_out[mol_idx].GetNumConformers())
            relaxed_out[mol_idx].AddConformer(conf, assignId=False)
            energies_per_mol[mol_idx].append(float("nan"))

    if sort_by_energy:
        sorted_mols: list[Chem.Mol] = []
        sorted_energies: list[list[float]] = []
        for mol, e_list in zip(relaxed_out, energies_per_mol, strict=True):
            sm, se, _ = sort_conformers_by_energy(mol, e_list)
            sorted_mols.append(sm)
            sorted_energies.append(se)
        relaxed_out = sorted_mols
        energies_per_mol = sorted_energies

    stats = RelaxationStats(
        opt_total_time=float(raw_metrics.get("opt_total_time", 0.0)),
        avg_energy_drop_kcal=float(raw_metrics.get("opt_avg_energy_drop", float("nan"))),
        median_energy_drop_kcal=float(raw_metrics.get("opt_median_energy_drop", float("nan"))),
        converged_fraction=float(raw_metrics.get("opt_converged", float("nan"))),
        n_input=len(flat_mols),
        n_relaxed=len(opt_mols),
        n_skipped=n_skipped,
    )
    if return_stats:
        return relaxed_out, energies_per_mol, stats
    return relaxed_out, energies_per_mol


def select_unique_irmsd(
    mol: Chem.Mol,
    *,
    rthr: float = 0.125,
    energies: Sequence[float] | None = None,
) -> tuple[Chem.Mol, list[int]]:
    """Prune duplicate conformers from a multi-conformer RDKit Mol using ``irmsd``.

    When ``energies`` is provided, conformers are ordered by ascending energy before
    clustering so the lowest-energy conformer in every iRMSD cluster is retained.
    Returns ``(pruned_mol, selected_original_indices)``.
    """
    try:
        from irmsd import sorter_irmsd_rdkit  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "irmsd is required for conformer deduplication; install with `pip install 'loqi[postprocess]'`."
        ) from exc

    confs = list(mol.GetConformers())
    if len(confs) <= 1:
        return Chem.Mol(mol), list(range(len(confs)))

    if energies is not None:
        if len(energies) != len(confs):
            raise ValueError(f"Conformer count ({len(confs)}) does not match energy count ({len(energies)}).")
        order = sorted(
            range(len(confs)),
            key=lambda i: (
                not math.isfinite(float(energies[i])),
                float(energies[i]) if math.isfinite(float(energies[i])) else 0.0,
                i,
            ),
        )
    else:
        order = list(range(len(confs)))

    singles = []
    for orig_idx in order:
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(Chem.Conformer(confs[orig_idx]), assignId=True)
        singles.append(m)

    groups, _ = sorter_irmsd_rdkit(singles, rthr=float(rthr), iinversion=2, allcanon=True, printlvl=0)
    groups = np.asarray(groups).reshape(-1)
    selected_indices: list[int] = []
    seen: set[int] = set()
    for pos, gid in enumerate(groups.tolist()):
        if gid not in seen:
            seen.add(gid)
            selected_indices.append(order[pos])

    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    for new_id, old_idx in enumerate(selected_indices):
        conf = Chem.Conformer(confs[old_idx])
        conf.SetId(new_id)
        out.AddConformer(conf, assignId=False)
    return out, selected_indices
