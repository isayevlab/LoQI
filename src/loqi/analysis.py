"""Shared I/O, stereochemistry/topology analysis, energy statistics, and 3D ASCII preview.

Used by the LoQI CLI, interactive TUI, and Streamlit web app so every interface shares
one single source of truth without duplicated chemistry or file-parsing logic.
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import math
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

from loqi import featurize
from megalodon.metrics.aimnet2.check_topology import check_topology
from megalodon.metrics.preserved_stereo import (
    check_stereochemistry_match,
    get_indexed_stereochemistry,
    prepare_mol_for_conformer_eval,
)

__all__ = [
    "EnergyStats",
    "InputRecord",
    "MoleculeSummary",
    "check_mol_clashes",
    "check_mol_stereochemistry",
    "check_mol_topology",
    "compute_energy_stats",
    "load_input_records",
    "mol_to_sdf_string",
    "mol_to_xyz_string",
    "render_ascii_conformer",
    "safe_filename",
    "summarize_smiles",
    "write_conformers",
]


@dataclass(frozen=True)
class InputRecord:
    """One request, including any parse error and its one-based source row."""

    smiles: str
    name: str
    mol: Chem.Mol | None = None
    n_confs: int | None = None
    source_row: int | None = None
    error: str | None = None


@dataclass(frozen=True)
class EnergyStats:
    """Relative energy statistics for a molecule's conformer ensemble."""

    min_energy: float | None
    relative_energies: list[float]
    best_idx: int | None
    max_rel_energy: float | None
    avg_rel_energy: float | None


@dataclass(frozen=True)
class MoleculeSummary:
    """Quick 2D preview summary of a SMILES string (used by CLI & TUI)."""

    valid: bool
    canonical_smiles: str = ""
    formula: str = ""
    n_heavy: int = 0
    n_atoms_with_h: int = 0
    formal_charge: int = 0
    n_rs_specified: int = 0
    n_ez_specified: int = 0
    n_rotatable_bonds: int = 0
    warning: str | None = None
    error: str | None = None


def safe_filename(text: str, max_length: int = 64) -> str:
    """Sanitize a molecule name or SMILES string into a safe filename stem."""
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", text.strip()).strip("._-")
    if not cleaned:
        cleaned = "molecule"
    return cleaned[:max_length]


def summarize_smiles(smiles: str, *, add_hs: bool = True) -> MoleculeSummary:
    """Validate and inspect a SMILES string without throwing (for interactive TUI/app)."""
    text = smiles.strip()
    if not text:
        return MoleculeSummary(valid=False, error="Empty SMILES.")
    with featurize.legacy_stereo_perception():
        mol, canonical, err, warn = featurize._parse_supported_smiles(text, add_hs=add_hs)
    if err is not None or mol is None:
        return MoleculeSummary(valid=False, error=str(err or "Invalid SMILES."))
    mol_no_h = Chem.RemoveHs(mol)
    rs_map, ez_map = get_indexed_stereochemistry(Chem.Mol(mol))
    return MoleculeSummary(
        valid=True,
        canonical_smiles=canonical or text,
        formula=rdMolDescriptors.CalcMolFormula(mol),
        n_heavy=int(mol_no_h.GetNumAtoms()),
        n_atoms_with_h=int(mol.GetNumAtoms()),
        formal_charge=int(Chem.GetFormalCharge(mol)),
        n_rs_specified=len(rs_map),
        n_ez_specified=len(ez_map),
        n_rotatable_bonds=int(rdMolDescriptors.CalcNumRotatableBonds(mol_no_h)),
        warning=warn,
    )


def _input_record(smiles: object, name: object, row: int, count: object = None) -> InputRecord:
    """Retain rejected requests so strict clients can reconcile their inputs."""
    smi = smiles.strip() if isinstance(smiles, str) else ""
    title = str(name).strip() if name is not None else ""
    title = title or smi or f"entry_{row}"
    error = None
    if not smi:
        error = "Missing or non-string SMILES."
    elif any(ch in title or ch in smi for ch in "\r\n\0"):
        error = "Names and SMILES must be single-line text without NUL characters."
    elif count is not None and (isinstance(count, bool) or not isinstance(count, int) or count < 1):
        error = "Conformer count must be a positive integer."
    return InputRecord(smi, title, n_confs=count if error is None else None, source_row=row, error=error)


def _parse_smi_lines(lines: Sequence[str]) -> list[InputRecord]:
    records: list[InputRecord] = []
    for row, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        smi = parts[0]
        name = " ".join(parts[1:]) if len(parts) > 1 else smi
        records.append(_input_record(smi, name, row))
    return records


def _parse_delimited_file(
    text_io: TextIO,
    *,
    delimiter: str,
    smiles_col: str | None = None,
    name_col: str | None = None,
    n_confs_col: str | None = None,
) -> list[InputRecord]:
    if delimiter == r"\t":
        delimiter = "\t"
    if len(delimiter) != 1:
        raise ValueError("Expected a one-character delimiter.")
    reader = csv.reader(text_io, delimiter=delimiter, strict=True)
    header = next((line for line in reader if line), None)
    if header is None:
        return []
    fields = [f.strip() for f in header]
    lower_map = {f.lower(): f for f in fields}
    if len(lower_map) != len(fields) or not all(fields):
        raise ValueError("Column headers must be unique and nonempty.")

    if smiles_col is not None:
        smi_key = smiles_col if smiles_col in fields else lower_map.get(smiles_col.lower())
        if smi_key is None:
            raise ValueError(f"SMILES column {smiles_col!r} not found in columns {fields}.")
    else:
        smi_key = next((lower_map[c] for c in ("smiles", "canonical_smiles", "smi") if c in lower_map), fields[0])

    if name_col is not None:
        name_key = name_col if name_col in fields else lower_map.get(name_col.lower())
        if name_key is None:
            raise ValueError(f"Name column {name_col!r} not found in columns {fields}.")
    else:
        name_candidates = ("name", "id", "mol_id", "chembl_id", "inchikey", "title")
        name_key = next((lower_map[c] for c in name_candidates if c in lower_map), None)

    nconfs_key: str | None = None
    if n_confs_col is not None:
        nconfs_key = n_confs_col if n_confs_col in fields else lower_map.get(n_confs_col.lower())
        if nconfs_key is None:
            raise ValueError(f"n_confs column {n_confs_col!r} not found in columns {fields}.")

    records: list[InputRecord] = []
    while True:
        line_no = reader.line_num + 1
        cells = next(reader, None)
        if cells is None:
            break
        if not cells:
            continue
        if len(cells) > len(fields):
            records.append(InputRecord("", f"entry_{line_no}", source_row=line_no, error="Extra fields in row."))
            continue
        row = dict(zip(fields, cells, strict=False))
        smi = (row.get(smi_key) or "").strip()
        name = (row.get(name_key) or "").strip() if name_key is not None else smi
        if not name:
            name = smi
        nc: int | str | None = None
        if nconfs_key is not None:
            raw_nc = (row.get(nconfs_key) or "").strip()
            if raw_nc:
                try:
                    nc = int(raw_nc)
                except ValueError:
                    nc = raw_nc
        records.append(_input_record(smi, name, line_no, nc))
    return records


def load_input_records(
    *,
    smiles: Sequence[str] = (),
    input_path: str | Path | None = None,
    smiles_col: str | None = None,
    name_col: str | None = None,
    n_confs_col: str | None = None,
    delimiter: str | None = None,
) -> list[InputRecord]:
    """Load input molecules from inline SMILES, stdin (``-``), ``.smi``, ``.sdf``, ``.csv``, ``.tsv``, or ``.json``."""
    records = [_input_record(smi, smi, idx) for idx, smi in enumerate(smiles, start=1)]

    if input_path is None:
        return records

    raw_path = str(input_path)
    if raw_path == "-":
        text = sys.stdin.read()
        if any(value is not None for value in (delimiter, smiles_col, name_col, n_confs_col)):
            records.extend(
                _parse_delimited_file(
                    io.StringIO(text),
                    delimiter=delimiter or ",",
                    smiles_col=smiles_col,
                    name_col=name_col,
                    n_confs_col=n_confs_col,
                )
            )
        else:
            records.extend(_parse_smi_lines(text.splitlines()))
        return records

    path = Path(input_path)
    if not path.is_file():
        raise FileNotFoundError(f"Input file not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".sdf" or path.name.lower().endswith(".sdf.gz"):
        if path.name.lower().endswith(".sdf.gz"):
            with gzip.open(path, "rb") as fh:
                suppl = Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=False)
                raw_mols = list(suppl)
        else:
            suppl = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=False)
            raw_mols = list(suppl)
        # The checker can restore implicit H, but it cannot recover discarded atom maps.
        remove_hs = Chem.RemoveHsParameters()
        remove_hs.removeMapped = False
        for idx, mol in enumerate(raw_mols):
            if mol is None:
                records.append(InputRecord("", f"sdf_entry_{idx}", source_row=idx + 1, error="Unreadable SDF record."))
                continue
            mol_copy = Chem.Mol(mol)
            name = mol_copy.GetProp("_Name").strip() if mol_copy.HasProp("_Name") else ""
            try:
                Chem.SanitizeMol(mol_copy)
                smi = Chem.MolToSmiles(Chem.RemoveHs(mol_copy, remove_hs), canonical=True, isomericSmiles=True)
            except Exception:
                smi = ""
            if not name:
                name = smi or f"sdf_entry_{idx}"
            records.append(InputRecord(smiles=smi, name=name, mol=mol_copy, source_row=idx + 1))
    elif suffix in {".csv", ".tsv"}:
        delim = delimiter or ("\t" if suffix == ".tsv" else ",")
        with path.open("r", encoding="utf-8-sig", newline="") as fh:
            records.extend(
                _parse_delimited_file(
                    fh,
                    delimiter=delim,
                    smiles_col=smiles_col,
                    name_col=name_col,
                    n_confs_col=n_confs_col,
                )
            )
    elif suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, list):
            raise ValueError(f"Expected JSON list of objects in {path}.")
        for idx, item in enumerate(payload, start=1):
            if isinstance(item, str):
                records.append(_input_record(item, item, idx))
            elif isinstance(item, dict):
                smi = item.get("smiles") or item.get("SMILES")
                name = item.get("name") or item.get("inchikey") or item.get("id")
                records.append(_input_record(smi, name, idx, item.get("n_confs")))
            else:
                records.append(InputRecord("", f"entry_{idx}", source_row=idx, error="Expected a SMILES or an object."))
    else:
        with path.open("r", encoding="utf-8-sig") as fh:
            records.extend(_parse_smi_lines(fh.readlines()))

    return records


def _unique_conformer_ids(mol: Chem.Mol) -> Chem.Mol:
    """Normalize duplicate RDKit IDs on a private copy before lookup by ID."""
    ids = {conf.GetId() for conf in mol.GetConformers()}
    if len(ids) == mol.GetNumConformers():
        return mol
    copy = Chem.Mol(mol)
    for index, conf in enumerate(copy.GetConformers()):
        conf.SetId(index)
    return copy


def check_mol_topology(mol: Chem.Mol) -> list[bool]:
    """Screen known bonds against sums of covalent radii (40% relative tolerance).

    True indicates a bonded-distance pass. Nonbonded contacts are assessed
    separately by :func:`check_mol_clashes`.
    """
    confs = list(mol.GetConformers())
    if not confs:
        return []
    mol_eval = prepare_mol_for_conformer_eval(mol, assign_from_3d=False)
    if mol_eval is None:
        return [False] * len(confs)
    adj = Chem.GetAdjacencyMatrix(mol_eval)
    numbers = np.array([atom.GetAtomicNum() for atom in mol_eval.GetAtoms()])
    coords = np.stack([np.asarray(c.GetPositions(), dtype=float) for c in confs], axis=0)
    try:
        res = check_topology(adj, numbers, coords)
        return [bool(x) for x in res]
    except Exception:
        return [False] * len(confs)


def check_mol_clashes(mol: Chem.Mol, *, vdw_scale: float = 0.6) -> list[bool]:
    """Flag close nonbonded contacts per conformer (True means a clash).

    A contact is closer than ``vdw_scale`` times the sum of the two RDKit
    van der Waals radii. Only directly bonded pairs are exempt. This optional
    geometric screen includes explicit H atoms and leaves bonded QC unchanged.
    """
    if not math.isfinite(vdw_scale) or vdw_scale <= 0:
        raise ValueError("vdw_scale must be finite and positive.")
    if not mol.GetNumConformers():
        return []
    table = Chem.GetPeriodicTable()
    radii = np.array([table.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    i, j = np.triu_indices(len(radii), k=1)
    nonbonded = Chem.GetAdjacencyMatrix(mol)[i, j] == 0
    i, j = i[nonbonded], j[nonbonded]
    cutoff_sq = (vdw_scale * (radii[i] + radii[j])) ** 2
    flags = []
    for conf in mol.GetConformers():
        xyz = conf.GetPositions()
        if not np.isfinite(xyz).all():
            raise ValueError("Clash checks require finite coordinates.")
        dist_sq = np.square(xyz[i] - xyz[j]).sum(axis=1)
        flags.append(bool(np.any(dist_sq < cutoff_sq)))
    return flags


def _stereo_molecule(mol: Chem.Mol) -> Chem.Mol:
    """Make implicit-H and explicit-H inputs comparable without changing the input."""
    copy = Chem.Mol(mol)
    Chem.SanitizeMol(copy)
    return Chem.AddHs(copy, addCoords=bool(copy.GetNumConformers()))


def _align_ref_atom_order(mol: Chem.Mol, ref: Chem.Mol) -> Chem.Mol:
    """Require the same molecular graph, allowing the stereo being measured to differ."""
    target, query = Chem.Mol(mol), Chem.Mol(ref)
    for graph in (target, query):
        Chem.RemoveStereochemistry(graph)
    if Chem.MolToSmiles(target) != Chem.MolToSmiles(query):
        raise ValueError("Reference and conformer have different molecular graphs.")
    # Equivalent atom orderings of symmetric graphs can exchange stereocenters.
    # Use supplied stereo to disambiguate them, but still evaluate true inversions.
    match = mol.GetSubstructMatch(ref, useChirality=True)
    order = np.argsort(match).tolist() if match else query.GetSubstructMatch(target)
    if len(order) != mol.GetNumAtoms():
        raise ValueError("Could not align reference atoms to the conformer graph.")
    return Chem.RenumberAtoms(ref, list(order))


@featurize.legacy_stereo_perception()
def check_mol_stereochemistry(
    mol: Chem.Mol,
    ref_mol: Chem.Mol | None = None,
    *,
    allow_enantiomer_inversion: bool = False,
) -> tuple[bool, list[bool], list[dict[str, object] | None]]:
    """Check index-aware 3D stereochemistry preservation for every conformer in ``mol``.

    Returns ``(has_stereo, per_conformer_preserved, raw_details)``.
    """
    if not mol.GetNumConformers():
        return False, [], []
    mol = _stereo_molecule(_unique_conformer_ids(mol))
    confs = list(mol.GetConformers())
    ref = _align_ref_atom_order(mol, _stereo_molecule(ref_mol)) if ref_mol is not None else mol
    assign_ref_3d = bool(ref_mol is not None and ref.GetNumConformers() and ref.GetConformer().Is3D())

    has_stereo = False
    preserved: list[bool] = []
    details: list[dict[str, object] | None] = []
    for conf in confs:
        single = Chem.Mol(mol, confId=conf.GetId())
        res = check_stereochemistry_match(
            single,
            ref,
            allow_enantiomer_inversion=allow_enantiomer_inversion,
            assign_mol_from_3d=True,
            assign_ref_from_3d=assign_ref_3d,
        )
        details.append(res)
        if res is None:
            preserved.append(False)
            continue
        if res["has_rs"] or res["has_ez"]:
            has_stereo = True
            preserved.append(bool(res["rs_match"] and res["ez_match"]))
        else:
            preserved.append(True)
    return has_stereo, preserved, details


def _check_lengths(expected: int, **fields: Sequence | None) -> None:
    for key, values in fields.items():
        if values is None:
            continue
        try:
            size = len(values)
        except TypeError as exc:
            raise ValueError(f"{key} must be a sequence of length {expected}.") from exc
        if isinstance(values, (str, bytes)) or size != expected:
            raise ValueError(f"{key} must contain {expected} entries, got {size}.")


def _check_title(name: str) -> None:
    if not isinstance(name, str) or any(char in name for char in "\r\n\0"):
        raise ValueError("Molecule names must be single-line strings without NUL characters.")


def compute_energy_stats(
    energies: Sequence[float] | None,
    *,
    topology_ok: Sequence[bool] | None = None,
    stereo_ok: Sequence[bool | None] | None = None,
) -> EnergyStats:
    """Use the absolute minimum for relative energies and prefer a QC-passing viewer selection."""
    if energies is None:
        return EnergyStats(None, [], None, None, None)
    _check_lengths(len(energies), topology_ok=topology_ok, stereo_ok=stereo_ok)
    if len(energies) == 0:
        return EnergyStats(None, [], None, None, None)

    vals = [float(e) for e in energies]
    finite_idxs = [i for i, e in enumerate(vals) if math.isfinite(e)]
    if not finite_idxs:
        return EnergyStats(None, [float("nan")] * len(vals), None, None, None)

    min_e = min(vals[i] for i in finite_idxs)
    rel = [e - min_e if math.isfinite(e) else float("nan") for e in vals]
    finite_rel = [rel[i] for i in finite_idxs]

    preserved = [
        i for i in finite_idxs
        if (topology_ok is None or topology_ok[i])
        and (stereo_ok is None or stereo_ok[i] is None or stereo_ok[i])
    ]
    best_idx = min(preserved or finite_idxs, key=vals.__getitem__)

    return EnergyStats(
        min_energy=float(min_e),
        relative_energies=rel,
        best_idx=best_idx,
        max_rel_energy=float(max(finite_rel)),
        avg_rel_energy=float(sum(finite_rel) / len(finite_rel)),
    )


def _set_conformer_props(
    mol: Chem.Mol,
    *,
    name: str | None,
    smiles: str | None,
    model_name: str | None,
    conf_id: int,
    energy: float | None,
    rel_energy: float | None,
    is_lowest: bool | None,
    topo_ok: bool | None,
    stereo_ok: bool | None,
    clash_ok: bool | None,
) -> Chem.Mol:
    """Return a clean copy with conformer properties set (no cross-conformer leakage)."""
    rec = Chem.Mol(mol, confId=conf_id)
    source = mol.GetConformer(conf_id)
    for key in source.GetPropNames():
        rec.SetProp(key, source.GetProp(key))
    if rec.HasProp("loqi_config"):
        # Also remove local directories from older imported records.
        rec.SetProp("loqi_config", Path(rec.GetProp("loqi_config").replace("\\", "/")).name)
    if name is not None:
        rec.SetProp("_Name", name)
    if smiles is not None:
        rec.SetProp("loqi_smiles", smiles)
    if model_name is not None:
        rec.SetProp("loqi_model", model_name)
    rec.SetIntProp("loqi_conformer_id", int(conf_id))

    for prop in (
        "Energy_kcal_mol",
        "Relative_Energy_kcal_mol",
        "Is_Lowest_Energy",
        "loqi_topology_ok",
        "loqi_stereo_ok",
        "loqi_clash_ok",
    ):
        if rec.HasProp(prop):
            rec.ClearProp(prop)

    if energy is not None and math.isfinite(energy):
        rec.SetProp("Energy_kcal_mol", f"{energy:.4f}")
    if rel_energy is not None and math.isfinite(rel_energy):
        rec.SetProp("Relative_Energy_kcal_mol", f"{rel_energy:.4f}")
    if is_lowest is not None:
        rec.SetProp("Is_Lowest_Energy", "True" if is_lowest else "False")
    if topo_ok is not None:
        rec.SetProp("loqi_topology_ok", "True" if topo_ok else "False")
    if stereo_ok is not None:
        rec.SetProp("loqi_stereo_ok", "True" if stereo_ok else "False")
    if clash_ok is not None:
        rec.SetProp("loqi_clash_ok", "True" if clash_ok else "False")
    return rec


def mol_to_sdf_string(
    mol: Chem.Mol,
    *,
    name: str | None = None,
    smiles: str | None = None,
    model_name: str | None = None,
    energies: Sequence[float] | None = None,
    topology_ok: Sequence[bool] | None = None,
    stereo_ok: Sequence[bool | None] | None = None,
    clash_ok: Sequence[bool] | None = None,
    conf_indices: Sequence[int] | None = None,
) -> str:
    """Serialize conformers of ``mol`` to an SDF string with clean per-conformer properties."""
    mol = _unique_conformer_ids(mol)
    _check_title(name if name is not None else (mol.GetProp("_Name") if mol.HasProp("_Name") else ""))
    confs = list(mol.GetConformers())
    _check_lengths(len(confs), energies=energies, topology_ok=topology_ok, stereo_ok=stereo_ok, clash_ok=clash_ok)
    buf = io.StringIO()
    writer = Chem.SDWriter(buf)
    stats = compute_energy_stats(energies, topology_ok=topology_ok, stereo_ok=stereo_ok)
    indices = list(range(len(confs))) if conf_indices is None else list(conf_indices)

    for idx in indices:
        conf = confs[idx]
        e = float(energies[idx]) if energies is not None else None
        re_val = stats.relative_energies[idx] if energies is not None else None
        is_low = (e == stats.min_energy) if stats.min_energy is not None else None
        rec = _set_conformer_props(
            mol,
            name=name,
            smiles=smiles,
            model_name=model_name,
            conf_id=conf.GetId(),
            energy=e,
            rel_energy=re_val,
            is_lowest=is_low,
            topo_ok=topology_ok[idx] if topology_ok is not None else None,
            stereo_ok=stereo_ok[idx] if stereo_ok is not None else None,
            clash_ok=clash_ok[idx] if clash_ok is not None else None,
        )
        writer.write(rec, confId=conf.GetId())
    writer.close()
    return buf.getvalue()


def mol_to_xyz_string(
    mol: Chem.Mol,
    *,
    name: str | None = None,
    energies: Sequence[float] | None = None,
    conf_indices: Sequence[int] | None = None,
) -> str:
    """Serialize conformers of ``mol`` to multi-frame XYZ format."""
    mol = _unique_conformer_ids(mol)
    _check_lengths(mol.GetNumConformers(), energies=energies)
    confs = list(mol.GetConformers())
    indices = list(range(len(confs))) if conf_indices is None else list(conf_indices)
    atoms = [atom.GetSymbol() for atom in mol.GetAtoms()]
    n_atoms = len(atoms)
    title = name if name is not None else (mol.GetProp("_Name") if mol.HasProp("_Name") else "molecule")
    _check_title(title)
    blocks: list[str] = []
    for idx in indices:
        conf = confs[idx]
        pos = conf.GetPositions()
        comment = f"{title} conf={conf.GetId()}"
        if energies is not None and math.isfinite(float(energies[idx])):
            comment += f" Energy_kcal_mol={float(energies[idx]):.4f}"
        lines = [str(n_atoms), comment]
        for sym, xyz in zip(atoms, pos, strict=True):
            lines.append(f"{sym:<2s} {xyz[0]:14.6f} {xyz[1]:14.6f} {xyz[2]:14.6f}")
        blocks.append("\n".join(lines) + "\n")
    return "".join(blocks)


def _infer_output_format(output: str | Path, fmt: str = "auto") -> str:
    if fmt != "auto":
        return fmt.lower()
    text = str(output).lower()
    if text == "-":
        return "sdf"
    if text.endswith(".sdf.gz"):
        return "sdf.gz"
    if text.endswith(".xyz"):
        return "xyz"
    if text.endswith(".pdb"):
        return "pdb"
    return "sdf"


def write_conformers(
    mols: Sequence[Chem.Mol],
    output: str | Path,
    *,
    fmt: str = "auto",
    names: Sequence[str] | None = None,
    smiles: Sequence[str] | None = None,
    model_name: str | None = None,
    energies: Sequence[Sequence[float]] | None = None,
    topology_ok: Sequence[Sequence[bool]] | None = None,
    stereo_ok: Sequence[Sequence[bool | None]] | None = None,
    clash_ok: Sequence[Sequence[bool]] | None = None,
) -> int:
    """Write conformers to ``.sdf``, ``.sdf.gz``, ``.xyz``, ``.pdb``, or stdout (``-``).

    Returns the total number of conformer records written.
    """
    resolved_fmt = _infer_output_format(output, fmt)
    if resolved_fmt not in {"sdf", "sdf.gz", "xyz", "pdb"}:
        raise ValueError(f"Unsupported output format {resolved_fmt!r}; expected sdf, sdf.gz, xyz, or pdb.")
    _check_lengths(
        len(mols), names=names, smiles=smiles, energies=energies, topology_ok=topology_ok,
        stereo_ok=stereo_ok, clash_ok=clash_ok,
    )
    chunks: list[str] = []
    n_written = 0

    for mol_idx, mol in enumerate(mols):
        n_confs = mol.GetNumConformers()
        fallback_name = mol.GetProp("_Name") if mol.HasProp("_Name") else f"mol_{mol_idx}"
        name = names[mol_idx] if names is not None else fallback_name
        smi = smiles[mol_idx] if smiles is not None else None
        mol_e = energies[mol_idx] if energies is not None else None
        mol_t = topology_ok[mol_idx] if topology_ok is not None else None
        mol_s = stereo_ok[mol_idx] if stereo_ok is not None else None
        mol_c = clash_ok[mol_idx] if clash_ok is not None else None
        _check_title(name)
        _check_lengths(n_confs, energies=mol_e, topology_ok=mol_t, stereo_ok=mol_s, clash_ok=mol_c)
        if n_confs == 0:
            continue
        if resolved_fmt in {"sdf", "sdf.gz"}:
            chunks.append(
                mol_to_sdf_string(
                    mol,
                    name=name,
                    smiles=smi,
                    model_name=model_name,
                    energies=mol_e,
                    topology_ok=mol_t,
                    stereo_ok=mol_s,
                    clash_ok=mol_c,
                )
            )
        elif resolved_fmt == "xyz":
            chunks.append(mol_to_xyz_string(mol, name=name, energies=mol_e))
        elif resolved_fmt == "pdb":
            mol = _unique_conformer_ids(mol)
            if mol.HasProp("_Name"):
                _check_title(mol.GetProp("_Name"))
            for conf in mol.GetConformers():
                block = Chem.MolToPDBBlock(mol, confId=conf.GetId()).removesuffix("END\n")
                chunks.append(f"MODEL     {len(chunks) + 1:4d}\n{block}ENDMDL\n")
        n_written += n_confs

    if resolved_fmt == "pdb" and chunks:
        chunks.append("END\n")
    payload = "".join(chunks)
    if str(output) == "-":
        if resolved_fmt == "sdf.gz":
            sys.stdout.buffer.write(gzip.compress(payload.encode("utf-8")))
        else:
            sys.stdout.write(payload)
        sys.stdout.flush()
    else:
        out_path = Path(output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if resolved_fmt == "sdf.gz":
            with gzip.open(out_path, "wt", encoding="utf-8") as fh:
                fh.write(payload)
        else:
            out_path.write_text(payload, encoding="utf-8")
    return n_written


def render_ascii_conformer(
    mol: Chem.Mol,
    conf_id: int = 0,
    *,
    width: int = 56,
    height: int = 18,
    include_hydrogens: bool = False,
) -> str:
    """Render a PCA-projected 2D ASCII view of a 3D conformer for terminal inspection."""
    if mol.GetNumConformers() == 0:
        return "(no 3D conformer)"
    mol = _unique_conformer_ids(mol)
    conf = mol.GetConformer(conf_id)
    pos = np.asarray(conf.GetPositions(), dtype=float)
    keep = [
        i
        for i, atom in enumerate(mol.GetAtoms())
        if include_hydrogens or atom.GetAtomicNum() > 1
    ]
    if not keep:
        keep = list(range(mol.GetNumAtoms()))

    pts = pos[keep]
    centered = pts - pts.mean(axis=0, keepdims=True)
    if len(keep) >= 2:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        proj = centered @ vt[:2].T
        if proj.shape[1] == 1:
            proj = np.hstack([proj, np.zeros((len(keep), 1))])
    else:
        proj = np.zeros((len(keep), 2))

    # Normalize into terminal grid (account for ~2:1 character aspect ratio).
    x = proj[:, 0]
    y = proj[:, 1]
    span_x = max(float(x.max() - x.min()), 1e-3)
    span_y = max(float(y.max() - y.min()), 1e-3)
    pad_x = 3
    pad_y = 1
    usable_w = max(width - 2 * pad_x, 4)
    usable_h = max(height - 2 * pad_y, 4)
    scale = min(usable_w / (span_x * 1.9), usable_h / span_y)

    cx = 0.5 * (x.min() + x.max())
    cy = 0.5 * (y.min() + y.max())
    grid = [[" "] * width for _ in range(height)]

    idx_to_rc: dict[int, tuple[int, int]] = {}
    for local_i, atom_i in enumerate(keep):
        col = int(round((x[local_i] - cx) * scale * 1.9 + (width - 1) / 2.0))
        row = int(round(-(y[local_i] - cy) * scale + (height - 1) / 2.0))
        col = max(1, min(width - 2, col))
        row = max(0, min(height - 1, row))
        idx_to_rc[atom_i] = (row, col)

    # Draw bonds first so atom symbols sit cleanly on top.
    for bond in mol.GetBonds():
        a1 = bond.GetBeginAtomIdx()
        a2 = bond.GetEndAtomIdx()
        if a1 not in idx_to_rc or a2 not in idx_to_rc:
            continue
        r1, c1 = idx_to_rc[a1]
        r2, c2 = idx_to_rc[a2]
        steps = max(abs(r2 - r1), abs(c2 - c1), 1)
        dr = r2 - r1
        dc = c2 - c1
        if abs(dr) <= abs(dc) * 0.4:
            ch = "=" if bond.GetBondTypeAsDouble() >= 2.0 else "-"
        elif abs(dc) <= abs(dr) * 0.4:
            ch = "|"
        elif (dr > 0 and dc > 0) or (dr < 0 and dc < 0):
            ch = "\\"
        else:
            ch = "/"
        for s in range(1, steps):
            rr = int(round(r1 + dr * s / steps))
            cc = int(round(c1 + dc * s / steps))
            if 0 <= rr < height and 0 <= cc < width and grid[rr][cc] == " ":
                grid[rr][cc] = ch

    # Overlay atom symbols.
    for atom_i, (r, c) in idx_to_rc.items():
        sym = mol.GetAtomWithIdx(atom_i).GetSymbol()
        for k, ch in enumerate(sym):
            if 0 <= c + k < width:
                grid[r][c + k] = ch

    return "\n".join("".join(row).rstrip() for row in grid)
