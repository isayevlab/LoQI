"""Sampling preconditions for device selection, precision, and RDKit graph labels."""

import numpy as np
import pytest
import torch
from rdkit import Chem

from loqi import api, featurize
from loqi.analysis import mol_to_sdf_string
from loqi.registry import DEFAULT_MODEL, MODELS, default_cache_dir, sha256sum


def test_implicit_cuda_index_is_fixed_when_device_is_resolved(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    chosen = api.resolve_device()
    assert chosen == api.resolve_device("cuda") == torch.device("cuda:2")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    assert api.resolve_device(chosen) == torch.device("cuda:2")
    assert api.resolve_device("cuda:0") == torch.device("cuda:0")


def test_imported_configs_export_only_the_filename():
    mol = Chem.MolFromSmiles("C")
    conf = Chem.Conformer(1)
    conf.SetProp("loqi_config", "/home/private/model.yaml")
    mol.AddConformer(conf, assignId=True)
    sdf = mol_to_sdf_string(mol)
    assert "/home/private/" not in sdf
    assert "model.yaml" in sdf
    assert mol.GetConformer().GetProp("loqi_config") == "/home/private/model.yaml"


@pytest.mark.parametrize("mode", [False, True])
@pytest.mark.parametrize("smiles", ["C/C=C/CC", "F/C(Cl)=C(Br)/I"])
def test_tagged_double_bonds_keep_conditioning_without_directional_bonds(mode, smiles):
    with featurize.legacy_stereo_perception(mode):
        normal = Chem.MolFromSmiles(smiles)
        tagged = Chem.Mol(normal)
        for bond in tagged.GetBonds():
            bond.SetBondDir(Chem.BondDir.NONE)
    with featurize.legacy_stereo_perception():
        first, second = [featurize.prepare_rdkit_molecule(mol) for mol in (normal, tagged)]
        graphs = featurize.mols_to_data_list([first, second])
        assert Chem.MolToSmiles(first) == Chem.MolToSmiles(second)
        assert (graphs[0].edge_attr >= 5).any()
        torch.testing.assert_close(graphs[0].edge_index, graphs[1].edge_index)
        torch.testing.assert_close(graphs[0].edge_attr, graphs[1].edge_attr)
    assert all(b.GetBondDir() == Chem.BondDir.NONE for b in tagged.GetBonds())


@pytest.mark.slow
def test_checkpoint_precision_independent_of_outer_autocast_and_default_dtype():
    path = default_cache_dir() / f"{DEFAULT_MODEL}.ckpt"
    if not path.is_file() or sha256sum(path) != MODELS[DEFAULT_MODEL].sha256:
        pytest.skip(f"No verified local checkpoint at {path}")

    def sample(loaded, fast):
        return api.generate_conformers("CCCO", 1, model=loaded, fast=fast, precision="fp32", seed=42, steps=3)[0]

    loaded = api.load_model(device="cpu")
    reference = {fast: sample(loaded, fast) for fast in (True, False)}
    original = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            cold = api.load_model(device="cpu")
            for model in (loaded, cold):
                for fast in (True, False):
                    mol = sample(model, fast)
                    assert mol.GetProp("loqi_precision") == "fp32"
                    np.testing.assert_allclose(
                        mol.GetConformer().GetPositions(), reference[fast].GetConformer().GetPositions(), atol=1e-6
                    )
                    assert torch.is_autocast_enabled("cpu")
                    assert torch.get_default_dtype() == torch.float64
        sdf = mol_to_sdf_string(reference[True])
        assert str(loaded.config_path.parent) not in sdf
        assert loaded.config_path.name in sdf
    finally:
        torch.set_default_dtype(original)
