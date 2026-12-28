"""End-to-end checks for SDF identity, stereo, provenance and energy selection."""

import gzip
import importlib.util
import io
import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from loqi.analysis import check_mol_stereochemistry, load_input_records, mol_to_sdf_string, write_conformers
from loqi.cli import _group_sdf_records, main
from loqi.postprocess import relax_conformers, sort_conformers_by_energy


def embedded(smiles, count=1):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert len(AllChem.EmbedMultipleConfs(mol, count, randomSeed=42)) == count
    return mol


def test_sdf_stereo_round_trip_and_ref_graph(tmp_path, capsys):
    sdf = tmp_path / "alkene.sdf"
    mol = embedded("C/C=C/CC", 3)
    write_conformers([mol], sdf, smiles=["CC/C=C/C"])
    assert main(["check", "-i", str(sdf), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["n_conformers"] == 3 and report["stereo_rate"] == 1.0
    assert main(["check", "-i", str(sdf), "--ref-smiles", r"CC/C=C\C", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["stereo_rate"] == 0.0
    assert main(["check", "-i", str(sdf), "--ref-smiles", "C(C"]) == 2

    bromide = embedded("F[C@H](Cl)Br")
    assert check_mol_stereochemistry(Chem.RemoveHs(bromide), bromide)[1] == [True]
    with pytest.raises(ValueError, match="different molecular graphs"):
        check_mol_stereochemistry(bromide, Chem.MolFromSmiles("F[C@H](Cl)I"))


def test_2d_reference_keeps_alkene_stereo(tmp_path, monkeypatch):
    source = tmp_path / "reference.sdf"
    ref = Chem.MolFromSmiles("C/C=C/CC")
    AllChem.Compute2DCoords(ref)
    with Chem.SDWriter(str(source)) as writer:
        writer.write(ref)
    ref = load_input_records(input_path=source)[0].mol
    assert not ref.GetConformer().Is3D()
    wrong = embedded(r"C/C=C\CC")
    assert check_mol_stereochemistry(wrong, ref)[:2] == (True, [False])
    assert check_mol_stereochemistry(embedded("C/C=C/CC"), ref)[:2] == (True, [True])
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: SimpleNamespace(name="test", device="cpu"))
    monkeypatch.setattr("loqi.api.generate_conformers", lambda *a, **kw: [wrong])
    out = tmp_path / "filtered.sdf"
    assert main(["sample", "-i", str(source), "-o", str(out), "--filter-stereo", "--strict"]) == 1
    assert out.read_bytes() == b""


def test_grouping_preserves_molecule_and_coordinate_identity(tmp_path):
    path = tmp_path / "mixture.sdf"
    ethanol, ether = embedded("CCO"), embedded("COC")
    permuted = Chem.RenumberAtoms(ethanol, list(reversed(range(ethanol.GetNumAtoms()))))
    with Chem.SDWriter(str(path)) as writer:
        for idx, mol in enumerate([ethanol, ether, permuted, embedded("F[C@H](Cl)Br"), embedded("F[C@@H](Cl)Br")]):
            mol.SetProp("Source", str(idx))
            writer.write(mol)
    mols, _ = _group_sdf_records(path)
    assert [m.GetNumConformers() for m in mols] == [2, 1, 1, 1]
    assert [Chem.MolToSmiles(Chem.RemoveHs(m)) for m in mols[:2]] == ["CCO", "COC"]
    a, b = mols[0].GetConformers()
    np.testing.assert_allclose(a.GetPositions()[:3], b.GetPositions()[:3])
    assert [c.GetProp("Source") for c in (a, b)] == ["0", "2"]


def test_custom_dedup_ranking_and_per_record_properties(tmp_path, monkeypatch):
    path = tmp_path / "dups.sdf"
    out = tmp_path / "selected.sdf"
    mol = embedded("CCO")
    with Chem.SDWriter(str(path)) as writer:
        for rank, energy in [(5.5, -10), (1.0, -5)]:
            mol.SetProp("MMFF_E", str(rank))
            mol.SetProp("Energy_kcal_mol", str(energy))
            mol.SetProp("Source", f"rank {rank}")
            mol.GetConformer().SetPositions(mol.GetConformer().GetPositions() + 2)
            writer.write(mol)
    # Exercise the real library when installed. CI without the extra uses a single known cluster.
    if importlib.util.find_spec("irmsd") is None:
        from importlib.machinery import ModuleSpec

        stub = SimpleNamespace(__spec__=ModuleSpec("irmsd", None), sorter_irmsd_rdkit=lambda *a, **kw: ([1, 1], None))
        monkeypatch.setitem(sys.modules, "irmsd", stub)
    assert main(["dedup", "-i", str(path), "--energy-prop", "MMFF_E", "-o", str(out)]) == 0
    (selected,) = Chem.SDMolSupplier(str(out), removeHs=False)
    assert selected.GetProp("Source") == "rank 1.0"
    assert selected.GetProp("MMFF_E") == "1.0"
    assert selected.GetDoubleProp("Energy_kcal_mol") == -5.0
    np.testing.assert_allclose(selected.GetConformer().GetPositions(), mol.GetConformer().GetPositions(), atol=1e-4)
    assert main(["dedup", "-i", str(path), "--energy-prop", "missing", "-o", str(out)]) == 1


def test_relaxation_requires_all_atoms_and_3d(tmp_path):
    mol = embedded("CCO")
    with pytest.raises(ValueError, match="explicit hydrogens"):
        relax_conformers([Chem.RemoveHs(mol)], device="cpu")
    AllChem.Compute2DCoords(mol)
    with pytest.raises(ValueError, match="3D"):
        relax_conformers([mol], device="cpu")
    path = tmp_path / "flat.sdf"
    with Chem.SDWriter(str(path)) as writer:
        writer.write(mol)
    assert main(["relax", "-i", str(path), "-o", str(tmp_path / "bad.sdf")]) == 1


def test_energy_labels_and_all_nonfinite_window():
    mol = embedded("CCO", 2)
    text = mol_to_sdf_string(mol, energies=[-5, -2], topology_ok=[False, True], stereo_ok=[True, True])
    records = list(Chem.ForwardSDMolSupplier(io.BytesIO(text.encode())))
    assert [m.GetProp("Is_Lowest_Energy") for m in records] == ["True", "False"]
    assert [m.GetDoubleProp("Relative_Energy_kcal_mol") for m in records] == [0, 3]
    assert sort_conformers_by_energy(mol, [math.nan, math.inf], energy_window=1.0)[2] == []


def test_pdb_and_compressed_stdout(tmp_path, monkeypatch):
    mol = embedded("CCO", 2)
    path = tmp_path / "ensemble.pdb"
    assert write_conformers([mol], path) == 2
    assert Chem.MolFromPDBFile(str(path), removeHs=False).GetNumConformers() == 2
    stream = io.BytesIO()
    with monkeypatch.context() as mp:
        mp.setattr(sys, "stdout", io.TextIOWrapper(stream))
        write_conformers([mol], "-", fmt="sdf.gz")
        assert gzip.decompress(stream.getvalue()).count(b"$$$$") == 2


def test_split_name_collisions(tmp_path, monkeypatch):
    source = tmp_path / "names.smi"
    source.write_text("CCO mol\nCCC mol\nCCN mol_1\n")
    dest = tmp_path / "per_mol"
    monkeypatch.setattr("loqi.api.load_model", lambda *a, **kw: SimpleNamespace(name="test", device="cpu"))

    def generate(mols, *args, **kwargs):
        for mol in mols:
            AllChem.EmbedMolecule(mol, randomSeed=42)
        return mols

    monkeypatch.setattr("loqi.api.generate_conformers", generate)
    assert main(["sample", "-i", str(source), "--output-dir", str(dest)]) == 0
    assert {Chem.SDMolSupplier(str(p))[0].GetProp("loqi_smiles") for p in dest.glob("*.sdf")} == {"CCO", "CCC", "CCN"}


def test_symmetric_stereo_mapping_and_distinct_record_references(tmp_path, capsys):
    meso = embedded("C[C@@H](O)[C@@H](O)C")
    reversed_mol = Chem.RenumberAtoms(meso, list(reversed(range(meso.GetNumAtoms()))))
    assert check_mol_stereochemistry(reversed_mol, meso)[1] == [True]

    mol = embedded("F[C@H](Cl)Br")
    path = tmp_path / "opposite.sdf"
    write_conformers([mol, mol], path, names=["same", "same"], smiles=["F[C@H](Cl)Br", "F[C@@H](Cl)Br"])
    assert main(["check", "-i", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["stereo_rate"] == 0.5
