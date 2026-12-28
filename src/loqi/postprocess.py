"""Cached AIMNet2 geometry relaxation and optional iRMSD conformer deduplication."""

from __future__ import annotations

from collections.abc import Sequence
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem

from loqi.api import resolve_device
from megalodon.metrics.molecule_metrics_aimnet2 import MoleculeAIMNet2Metrics

EV_TO_KCAL_PER_MOL = 23.060547830619026

_AIMNET_CACHE: dict[tuple[str, str], MoleculeAIMNet2Metrics] = {}

__all__ = [
    "EV_TO_KCAL_PER_MOL",
    "default_aimnet2_model_path",
    "relax_conformers",
    "select_unique_irmsd",
]


def default_aimnet2_model_path() -> Path:
    """Locate the bundled AIMNet2 wB97M/CPCM TorchScript checkpoint."""
    path = Path(str(files("megalodon").joinpath("metrics", "aimnet2", "cpcm_model", "wb97m_cpcms_v2_0.jpt")))
    if not path.is_file():
        raise FileNotFoundError(f"Bundled AIMNet2 model not found at {path}.")
    return path


def _get_aimnet_metrics(model_path: Path, device: torch.device, batch_size: int) -> MoleculeAIMNet2Metrics:
    key = (str(model_path.resolve()), str(device))
    metrics = _AIMNET_CACHE.get(key)
    if metrics is None:
        metrics = MoleculeAIMNet2Metrics(
            model_path=str(model_path),
            batchsize=int(batch_size),
            opt_metrics=True,
            device=str(device),
            opt_params={},
            chunked=True,
        )
        _AIMNET_CACHE[key] = metrics
    else:
        metrics.batchsize = int(batch_size)
    return metrics


def relax_conformers(
    molecules: Sequence[Chem.Mol],
    *,
    fmax: float = 0.05,
    max_nstep: int = 250,
    batch_size: int = 64,
    device: str | torch.device | None = None,
    model_path: str | Path | None = None,
) -> tuple[list[Chem.Mol], list[list[float]]]:
    """Relax all conformers of ``molecules`` with the bundled AIMNet2 wB97M/CPCM potential.

    Recommended for removing occasional transannular clashes in large macrocycles (N > 85)
    or when accurate relative conformer energies are needed.

    Returns:
        ``(relaxed_molecules, energies_kcal)`` in the same order as ``molecules``, where
        each molecule retains its conformer IDs and ``energies_kcal[i]`` contains one
        AIMNet2 energy in kcal/mol per conformer.
    """
    if not molecules:
        return [], []
    dev = resolve_device(device)
    mpath = Path(model_path) if model_path is not None else default_aimnet2_model_path()
    metrics = _get_aimnet_metrics(mpath, dev, batch_size)
    metrics.opt_params = {"fmax": float(fmax), "max_nstep": int(max_nstep)}

    # Flatten multi-conformer molecules into single-conformer RDKit Mols for batched FIRE.
    flat_mols: list[Chem.Mol] = []
    owners: list[tuple[int, int]] = []
    for mol_idx, mol in enumerate(molecules):
        for conf in mol.GetConformers():
            single = Chem.Mol(mol)
            single.RemoveAllConformers()
            single.AddConformer(Chem.Conformer(conf), assignId=True)
            flat_mols.append(single)
            owners.append((mol_idx, conf.GetId()))

    if not flat_mols:
        return [Chem.Mol(m) for m in molecules], [[] for _ in molecules]

    _, _, opt_mols, opt_energies = metrics(flat_mols, reference_molecules=None, return_molecules=True)
    energies_np = (
        opt_energies.detach().cpu().numpy() * EV_TO_KCAL_PER_MOL
        if hasattr(opt_energies, "detach")
        else np.asarray(opt_energies, dtype=float) * EV_TO_KCAL_PER_MOL
    )

    relaxed_out = [Chem.Mol(m) for m in molecules]
    for m in relaxed_out:
        m.RemoveAllConformers()
    energies_per_mol: list[list[float]] = [[] for _ in molecules]

    # Note: MoleculeAIMNet2Metrics filters to valid molecules; map back safely.
    if len(opt_mols) == len(flat_mols):
        for (mol_idx, _), opt_m, e_kcal in zip(owners, opt_mols, energies_np.tolist(), strict=True):
            conf = Chem.Conformer(opt_m.GetConformer(0))
            conf.SetId(relaxed_out[mol_idx].GetNumConformers())
            relaxed_out[mol_idx].AddConformer(conf, assignId=False)
            energies_per_mol[mol_idx].append(float(e_kcal))
    else:
        # Fallback if any conformer failed RDKit validity inside AIMNet2 metrics.
        from megalodon.metrics.molecule_metrics_aimnet2 import is_valid

        valid_owners = [own for own, fm in zip(owners, flat_mols, strict=True) if is_valid(fm)]
        for (mol_idx, _), opt_m, e_kcal in zip(valid_owners, opt_mols, energies_np.tolist(), strict=True):
            conf = Chem.Conformer(opt_m.GetConformer(0))
            conf.SetId(relaxed_out[mol_idx].GetNumConformers())
            relaxed_out[mol_idx].AddConformer(conf, assignId=False)
            energies_per_mol[mol_idx].append(float(e_kcal))

    return relaxed_out, energies_per_mol


def select_unique_irmsd(mol: Chem.Mol, *, rthr: float = 0.125) -> tuple[Chem.Mol, list[int]]:
    """Prune duplicate conformers from a multi-conformer RDKit Mol using ``irmsd``."""
    try:
        from irmsd import sorter_irmsd_rdkit  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "irmsd is required for conformer deduplication; install with `pip install 'loqi[postprocess]'`."
        ) from exc

    confs = list(mol.GetConformers())
    if len(confs) <= 1:
        return Chem.Mol(mol), list(range(len(confs)))

    singles = []
    for conf in confs:
        m = Chem.Mol(mol)
        m.RemoveAllConformers()
        m.AddConformer(Chem.Conformer(conf), assignId=True)
        singles.append(m)

    groups, _ = sorter_irmsd_rdkit(singles, rthr=float(rthr), iinversion=2, allcanon=True, printlvl=0)
    groups = np.asarray(groups).reshape(-1)
    selected_indices: list[int] = []
    seen: set[int] = set()
    for idx, gid in enumerate(groups.tolist()):
        if gid not in seen:
            seen.add(gid)
            selected_indices.append(idx)

    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    for new_id, old_idx in enumerate(selected_indices):
        conf = Chem.Conformer(confs[old_idx])
        conf.SetId(new_id)
        out.AddConformer(conf, assignId=False)
    return out, selected_indices
