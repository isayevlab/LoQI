from typing import Optional, Tuple

from rdkit import Chem

from megalodon.data.chemistry import MAX_FORMAL_CHARGE, MIN_FORMAL_CHARGE, SUPPORTED_ELEMENTS


def _check_mol_compatibility(mol_h: Chem.Mol) -> Optional[str]:
    for atom in mol_h.GetAtoms():
        symbol = atom.GetSymbol()
        if symbol not in SUPPORTED_ELEMENTS:
            return (
                f"Unsupported element: '{symbol}'. Supported: "
                f"{', '.join(sorted(SUPPORTED_ELEMENTS))}."
            )
        if atom.GetNumRadicalElectrons() > 0:
            return (
                f"Radical electrons are not supported "
                f"(atom {atom.GetIdx()} {atom.GetSymbol()})."
            )
        charge = atom.GetFormalCharge()
        if charge < MIN_FORMAL_CHARGE or charge > MAX_FORMAL_CHARGE:
            return (
                f"Unsupported formal charge {charge:+d} on atom {atom.GetIdx()} ({symbol}). "
                f"Supported range: [{MIN_FORMAL_CHARGE}, {MAX_FORMAL_CHARGE}]."
            )
    return None


def validate_smiles(
        smiles: str,
        add_hs: bool = True,
        *, allow_fragments: bool = False,
) -> Tuple[Optional[Chem.Mol], Optional[str], Optional[str]]:
    """Validate and revalidate SMILES for LoQI inference."""
    if smiles is None or not str(smiles).strip():
        return None, None, "Empty SMILES string."

    smiles = str(smiles).strip()
    params = Chem.SmilesParserParams()
    params.removeHs = add_hs
    mol = Chem.MolFromSmiles(smiles, params)
    if mol is None:
        return None, None, f"RDKit failed to parse SMILES: {smiles!r}."

    if not allow_fragments and len(Chem.GetMolFrags(mol)) > 1:
        return None, None, "Disconnected fragments are not supported."

    canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mol_roundtrip = Chem.MolFromSmiles(canonical, params)
    if mol_roundtrip is None:
        return None, None, f"Revalidation failed after canonicalization: {canonical!r}."

    mol_checked = Chem.AddHs(mol_roundtrip) if add_hs else mol_roundtrip
    compatibility_error = _check_mol_compatibility(mol_checked)
    if compatibility_error is not None:
        return None, None, compatibility_error

    return mol_checked, canonical, None


def validate_rdkit_mol(mol: Chem.Mol, add_hs: bool = True) -> Tuple[Optional[str], Optional[str]]:
    """Validate an RDKit molecule by SMILES roundtrip + LoQI compatibility checks."""
    if mol is None:
        return None, "Empty RDKit molecule."
    if mol.GetNumAtoms() == 0:
        return None, "RDKit molecule has zero atoms."

    try:
        smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception as exc:
        return None, f"Could not convert molecule to SMILES: {exc}"

    _, canonical, error = validate_smiles(smiles, add_hs=add_hs)
    if error is not None:
        return None, error
    return canonical, None
