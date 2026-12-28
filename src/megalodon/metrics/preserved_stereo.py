from typing import Dict, List, Optional, Tuple

from rdkit import Chem
from megalodon.data.stereo import assign_modern_cip, is_supported_tetrahedral_center

_REFLECT_CIP = {"R": "S", "S": "R"}


def prepare_mol_for_conformer_eval(mol: Chem.Mol, assign_from_3d: bool = False) -> Optional[Chem.Mol]:
    """Return a sanitized Kekule-form molecule for conformer-level evaluation."""
    if mol is None:
        return None

    mol = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(mol)
        Chem.Kekulize(mol, clearAromaticFlags=True)
        if assign_from_3d and mol.GetNumConformers() > 0:
            Chem.AssignStereochemistryFrom3D(mol, replaceExistingTags=True)
        else:
            Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    except Exception:
        return None
    return mol


def get_indexed_stereochemistry(mol: Chem.Mol) -> Tuple[Dict[int, str], Dict[int, str]]:
    """Return atom-indexed R/S/r/s and bond-indexed E/Z stereochemistry maps.

    Indexing by atom/bond ID prevents false negatives when an input SMILES leaves
    some stereocenters unspecified/racemic (which receive 3D labels after embedding).
    """
    assign_modern_cip(mol)
    rs_map: Dict[int, str] = {}
    for atom in mol.GetAtoms():
        if is_supported_tetrahedral_center(atom) and atom.HasProp("_CIPCode"):
            rs_map[atom.GetIdx()] = atom.GetProp("_CIPCode")

    ez_map: Dict[int, str] = {}
    for bond in mol.GetBonds():
        stereo = bond.GetStereo()
        if stereo == Chem.BondStereo.STEREOE:
            ez_map[bond.GetIdx()] = "E"
        elif stereo == Chem.BondStereo.STEREOZ:
            ez_map[bond.GetIdx()] = "Z"

    return rs_map, ez_map


def get_stereochemistry_descriptor(mol: Chem.Mol) -> Tuple[str, str, str]:
    """Generate concatenated stereochemistry descriptor strings for a molecule."""
    rs_map, ez_map = get_indexed_stereochemistry(mol)
    rs_list = [rs_map[idx] for idx in sorted(rs_map)]
    # Reflection swaps absolute R/S, not pseudoasymmetric r/s.
    inv_rs_descriptor = "".join(_REFLECT_CIP.get(code, code) for code in rs_list)
    rs_descriptor = "".join(rs_list)
    ez_descriptor = "".join(ez_map[idx] for idx in sorted(ez_map))
    return rs_descriptor, inv_rs_descriptor, ez_descriptor


def check_stereochemistry_match(
    mol: Chem.Mol,
    ref_mol: Chem.Mol,
    *,
    allow_enantiomer_inversion: bool = True,
    assign_mol_from_3d: bool = True,
    assign_ref_from_3d: bool = False,
) -> Optional[Dict[str, object]]:
    """Compare generated 3D stereochemistry against only the reference-specified centers/bonds.

    Returns ``None`` if either molecule fails sanitization, otherwise a dict with:
    ``has_rs``, ``rs_match``, ``rs_matched_centers``, ``rs_total_centers``,
    ``has_ez``, ``ez_match``, ``ez_matched_bonds``, ``ez_total_bonds``.
    """
    mol_eval = prepare_mol_for_conformer_eval(mol, assign_from_3d=assign_mol_from_3d)
    ref_eval = prepare_mol_for_conformer_eval(ref_mol, assign_from_3d=assign_ref_from_3d)
    if mol_eval is None or ref_eval is None:
        return None

    gen_rs, gen_ez = get_indexed_stereochemistry(mol_eval)
    ref_rs, ref_ez = get_indexed_stereochemistry(ref_eval)

    rs_total = len(ref_rs)
    if rs_total > 0:
        exact_hits = sum(1 for idx, code in ref_rs.items() if gen_rs.get(idx) == code)
        if allow_enantiomer_inversion:
            inv_hits = sum(
                1 for idx, code in ref_rs.items() if gen_rs.get(idx) == _REFLECT_CIP.get(code, code)
            )
            rs_matched = max(exact_hits, inv_hits)
        else:
            rs_matched = exact_hits
        rs_match = rs_matched == rs_total
    else:
        rs_matched = 0
        rs_match = True

    ez_total = len(ref_ez)
    if ez_total > 0:
        # Atom alignment does not reorder RDKit's bond table.
        ez_matched = 0
        for idx, code in ref_ez.items():
            bond = ref_eval.GetBondWithIdx(idx)
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if max(a, b) < mol_eval.GetNumAtoms():
                generated = mol_eval.GetBondBetweenAtoms(a, b)
                if generated is not None and gen_ez.get(generated.GetIdx()) == code:
                    ez_matched += 1
        ez_match = ez_matched == ez_total
    else:
        ez_matched = 0
        ez_match = True

    return {
        "has_rs": rs_total > 0,
        "rs_match": rs_match,
        "rs_matched_centers": rs_matched,
        "rs_total_centers": rs_total,
        "has_ez": ez_total > 0,
        "ez_match": ez_match,
        "ez_matched_bonds": ez_matched,
        "ez_total_bonds": ez_total,
    }


class StereoMetrics:
    """Compute 3D stereochemistry metrics (RS Score & EZ Score) using index-aware matching."""

    def __init__(self, allow_enantiomer_inversion: bool = True):
        self.allow_enantiomer_inversion = allow_enantiomer_inversion

    def __call__(self, molecules: List[Chem.Mol], reference_molecules: List[Chem.Mol]) -> Dict[str, float]:
        assert len(molecules) == len(reference_molecules), "Molecule lists must have the same length."

        correct_rs = 0
        total_rs = 0
        correct_ez = 0
        total_ez = 0

        for mol, ref_mol in zip(molecules, reference_molecules):
            res = check_stereochemistry_match(
                mol,
                ref_mol,
                allow_enantiomer_inversion=self.allow_enantiomer_inversion,
                assign_mol_from_3d=True,
                assign_ref_from_3d=True,
            )
            if res is None:
                continue

            if res["has_rs"]:
                total_rs += 1
                if res["rs_match"]:
                    correct_rs += 1

            if res["has_ez"]:
                total_ez += 1
                if res["ez_match"]:
                    correct_ez += 1

        rs_score = correct_rs / total_rs if total_rs > 0 else 0.0
        ez_score = correct_ez / total_ez if total_ez > 0 else 0.0
        return {"rs_score": rs_score, "ez_score": ez_score}
