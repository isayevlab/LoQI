"""Conformer identity and QC controls, independent of model predictions."""

import math
import sys

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from loqi import analysis, postprocess
from megalodon.metrics.preserved_stereo import StereoMetrics, get_stereochemistry_descriptor


def embedded(smiles):
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return mol


def reflected_pair():
    mol = embedded("F[C@H](Cl)Br")
    mirror = Chem.Conformer(mol.GetConformer())
    coords = mirror.GetPositions()
    coords[:, 0] *= -1
    mirror.SetPositions(coords)
    mirror.SetProp("source", "mirror")
    mol.AddConformer(mirror)
    assert [c.GetId() for c in mol.GetConformers()] == [0, 0]
    return mol


def test_duplicate_ids_across_checks_sorting_and_writers(tmp_path):
    mol = reflected_pair()
    expected = [c.GetPositions() for c in mol.GetConformers()]
    assert analysis.check_mol_stereochemistry(mol)[1] == [True, False]
    assert analysis.render_ascii_conformer(mol, conf_id=1)
    ordered, energies, indices = postprocess.sort_conformers_by_energy(mol, [2, 1])
    assert indices == [1, 0] and energies == [1, 2]
    assert analysis.check_mol_stereochemistry(ordered)[1] == [False, True]
    sdf = tmp_path / "control.sdf"
    analysis.write_conformers([mol], sdf, energies=[[2, 1]], stereo_ok=[[True, False]], clash_ok=[[True, True]])
    records = list(Chem.SDMolSupplier(str(sdf), removeHs=False))
    assert [m.GetProp("loqi_stereo_ok") for m in records] == ["True", "False"]
    assert [m.GetProp("loqi_clash_ok") for m in records] == ["True", "True"]
    assert [m.GetDoubleProp("Energy_kcal_mol") for m in records] == [2, 1]
    assert records[1].GetProp("source") == "mirror" and not records[0].HasProp("source")
    np.testing.assert_allclose([m.GetConformer().GetPositions() for m in records], expected, atol=1e-4)
    pdb = tmp_path / "control.pdb"
    analysis.write_conformers([mol], pdb)
    reread = Chem.MolFromPDBFile(str(pdb), removeHs=False)
    np.testing.assert_allclose([c.GetPositions() for c in reread.GetConformers()], expected, atol=1e-3)
    assert [c.GetId() for c in mol.GetConformers()] == [0, 0]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"energies": [[0.0, 1.0, -10.0]]},
        {"energies": []},
        {"topology_ok": [[True]]},
        {"stereo_ok": [[True], []]},
        {"names": []},
        {"smiles": ["C", "C"]},
        {"names": ["broken\nname"]},
        {"names": ["broken\rname"]},
    ],
)
def test_misaligned_metadata_is_rejected_before_output(tmp_path, kwargs):
    output = tmp_path / "result.sdf"
    output.write_text("untouched")
    with pytest.raises(ValueError):
        analysis.write_conformers([reflected_pair()], output, **kwargs)
    assert output.read_text() == "untouched"


@pytest.mark.parametrize("fmt", ["sdf", "pdb", "xyz"])
def test_reject_invalid_inherited_title(tmp_path, fmt):
    mol = embedded("CCO")
    mol.SetProp("_Name", "a\nb")
    with pytest.raises(ValueError):
        analysis.write_conformers([mol], tmp_path / f"result.{fmt}")


def test_energy_stats_arrays_and_qc_support():
    assert analysis.compute_energy_stats(np.array([0.0])).min_energy == 0.0
    assert analysis.compute_energy_stats(np.array([])).min_energy is None
    stats = analysis.compute_energy_stats(np.array([-3.0, -1.0]), topology_ok=np.array([False, True]))
    assert stats.best_idx == 1 and stats.relative_energies == [0.0, 2.0]
    with pytest.raises(ValueError):
        analysis.compute_energy_stats([0.0, 1.0], stereo_ok=[True])


@pytest.mark.parametrize("mode", [False, True])
def test_alkene_scoring_is_independent_of_caller_mode(mode):
    before = Chem.GetUseLegacyStereoPerception()
    try:
        Chem.SetUseLegacyStereoPerception(mode)
        ref = Chem.MolFromSmiles("C/C=C/CC")
        wrong = embedded(r"C/C=C\CC")
        assert analysis.check_mol_stereochemistry(wrong, ref)[:2] == (True, [False])
        assert StereoMetrics()([wrong], [ref])["ez_score"] == 0
        assert Chem.GetUseLegacyStereoPerception() == mode
        with pytest.raises(ValueError):
            analysis.check_mol_stereochemistry(embedded("CCO"), ref)
        assert Chem.GetUseLegacyStereoPerception() == mode
    finally:
        Chem.SetUseLegacyStereoPerception(before)


def test_strict_and_reflection_tolerant_support():
    ref, inverted = embedded("F[C@H](Cl)Br"), embedded("F[C@@H](Cl)Br")
    achiral = embedded("CCO")
    scores = StereoMetrics()([inverted, achiral], [ref, achiral])
    assert scores["rs_count"] == 1 and scores["ez_count"] == 0
    assert scores["rs_score"] == scores["rs_score_strict"] == 0
    assert scores["rs_score_reflection_tolerant"] == 1 and math.isnan(scores["ez_score"])
    empty = StereoMetrics()([], [])
    assert empty["rs_count"] == empty["ez_count"] == 0
    assert math.isnan(empty["rs_score_strict"]) and math.isnan(empty["rs_score_reflection_tolerant"])


@pytest.mark.parametrize("mode", [False, True])
def test_substituted_alkenes_with_bond_tags_only(mode):
    before = Chem.GetUseLegacyStereoPerception()
    try:
        Chem.SetUseLegacyStereoPerception(mode)
        # Both can have the same RDKit CIS tag on different pairs of
        # substituents. The E/Z assignment depends on ligand priorities.
        ref = Chem.MolFromSmiles("F/C(Cl)=C(Br)/I")
        for bond in ref.GetBonds():
            bond.SetBondDir(Chem.BondDir.NONE)
        assert get_stereochemistry_descriptor(ref)[-1] == "Z"
        wrong = embedded("F/C(Cl)=C(I)/Br")
        assert analysis.check_mol_stereochemistry(wrong, ref)[:2] == (True, [False])
        assert Chem.GetUseLegacyStereoPerception() == mode
    finally:
        Chem.SetUseLegacyStereoPerception(before)


def test_partial_inversion_is_not_a_global_reflection():
    ref = embedded("C[C@H](F)[C@H](Cl)Br")
    changed = embedded("C[C@@H](F)[C@H](Cl)Br")
    scores = StereoMetrics(allow_enantiomer_inversion=True)([changed], [ref])
    assert scores["rs_score"] == scores["rs_score_strict"] == scores["rs_score_reflection_tolerant"] == 0
    assert scores["rs_count"] == 1


def test_clash_screen_is_independent_of_bonded_distances():
    mol = embedded("CCC")
    bad = Chem.Conformer(mol.GetConformer())
    xyz = bad.GetPositions()
    # Translate one entire terminal methyl onto the other, preserving bond lengths.
    moving = [2] + [a.GetIdx() for a in mol.GetAtomWithIdx(2).GetNeighbors() if a.GetAtomicNum() == 1]
    xyz[moving] += xyz[0] - xyz[2]
    bad.SetPositions(xyz)
    mol.AddConformer(bad, assignId=True)
    assert analysis.check_mol_topology(mol) == [True, True]
    assert analysis.check_mol_clashes(mol) == [False, True]
    assert analysis.check_mol_clashes(Chem.MolFromSmiles("CCO")) == []
    for smiles in ("C1CC1", "CCO", "c1ccccc1", "CC(=O)O", "[NH4+]"):
        assert analysis.check_mol_clashes(embedded(smiles)) == [False]
    with pytest.raises(ValueError):
        analysis.check_mol_clashes(mol, vdw_scale=math.nan)


def test_clash_boundary_includes_hydrogens():
    water = embedded("O")
    radius = Chem.GetPeriodicTable().GetRvdw(1)
    for distance in (1.21, 1.19):
        conf = Chem.Conformer(water.GetConformer())
        conf.SetAtomPosition(1, (0, 0, 0))
        conf.SetAtomPosition(2, (distance * radius, 0, 0))
        water.AddConformer(conf, assignId=True)
    assert analysis.check_mol_clashes(water)[1:] == [False, True]
    assert analysis.check_mol_clashes(water, vdw_scale=0.5)[1:] == [False, False]


@pytest.mark.parametrize("rthr", [0, -1, math.inf, math.nan])
def test_invalid_irmsd_thresholds_on_single_conformer(rthr):
    with pytest.raises(ValueError, match="rthr"):
        postprocess.select_unique_irmsd(embedded("CCO"), rthr=rthr)


def test_trivial_irmsd_does_not_require_optional_dependency(monkeypatch):
    monkeypatch.setitem(sys.modules, "irmsd", None)
    for mol, expected in ((Chem.MolFromSmiles("C"), []), (embedded("C"), [0])):
        _, kept = postprocess.select_unique_irmsd(mol)
        assert kept == expected
