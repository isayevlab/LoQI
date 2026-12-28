"""RDKit structure drawings and filenames for the interactive viewer."""

from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from loqi.analysis import safe_filename
from megalodon.data.stereo import is_supported_tetrahedral_center


def _clean_spurious_stereo(mol: Chem.Mol) -> Chem.Mol:
    """Keep supported tetrahedral stereocenters (C, N, P, S, Si, etc.) and E/Z stereo."""
    mol = Chem.RWMol(mol)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    # The model's four-neighbor rule counts hydrogen atoms too. RDKit
    # appends them without changing the heavy atom indices used for drawing.
    expanded = Chem.AddHs(mol)
    true_centers = {
        idx
        for idx, _ in Chem.FindMolChiralCenters(expanded, includeUnassigned=False)
        if is_supported_tetrahedral_center(expanded.GetAtomWithIdx(idx))
    }
    for atom in mol.GetAtoms():
        if atom.GetIdx() not in true_centers:
            atom.SetChiralTag(Chem.ChiralType.CHI_UNSPECIFIED)
            atom.ClearProp("_CIPCode")
    return Chem.Mol(mol)


def render_molecule_svg(smiles: str, width: int = 900, height: int = 320) -> str | None:
    """Render a molecule as a styled RDKit SVG."""
    ps = Chem.SmilesParserParams()
    ps.removeHs = False
    mol = Chem.MolFromSmiles(smiles, ps)
    if mol is None:
        return None

    Chem.SanitizeMol(mol)
    Chem.Kekulize(mol, clearAromaticFlags=True)
    mol = Chem.RemoveAllHs(mol)
    mol = _clean_spurious_stereo(mol)
    rdDepictor.Compute2DCoords(mol)
    num_atoms = mol.GetNumAtoms()

    bond_line_width = 3.0
    if num_atoms > 140:
        bond_line_width /= 4.0
    elif num_atoms > 70:
        bond_line_width /= 2.0

    drawer = rdMolDraw2D.MolDraw2DSVG(width, height)
    opts = drawer.drawOptions()
    opts.bondLineWidth = bond_line_width
    opts.baseFontSize = 0.9
    opts.minFontSize = 14
    opts.maxFontSize = 32
    opts.padding = 0.05
    opts.addStereoAnnotation = True
    opts.clearBackground = True
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    return drawer.GetDrawingText()


def safe_filename_from_smiles(smiles: str, suffix: str = "") -> str:
    """Create a safe filename from a SMILES string."""
    return f"{safe_filename(smiles, max_length=50)}{suffix}"
