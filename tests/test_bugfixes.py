"""Regression tests for Stage 1 bug fixes across validation, featurization, metrics, and data."""

from __future__ import annotations

import argparse
import math

import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Data

from app.utils import create_sdf_content
from data_processing import process_sdf
from loqi import featurize
from megalodon.data.adaptive_dataloader import AdaptiveBatchSampler
from megalodon.inference.validation import validate_smiles
from megalodon.metrics.aimnet2.check_topology import check_topology, covalent_radii
from megalodon.metrics.aimnet2.dsopt import FIRE, group_opt
from megalodon.metrics.molecule_metrics_3d import is_valid, wasserstein
from megalodon.metrics.molecule_metrics_aimnet2 import MoleculeAIMNet2Metrics
from megalodon.models.self_conditioning import BaseSelfConditioningModule


def test_formal_charge_out_of_range_rejected():
    mol, canon, err = validate_smiles("[C+4]")
    assert mol is None and canon is None
    assert err is not None and "formal charge" in err.lower()

    mol_ok, canon_ok, err_ok = validate_smiles("[NH4+]")
    assert err_ok is None and mol_ok is not None and canon_ok is not None


def test_load_molecules_sdf_adds_hydrogens_when_requested(tmp_path):
    sdf = tmp_path / "heavy_only.sdf"
    mol = Chem.MolFromSmiles("CCO")
    writer = Chem.SDWriter(str(sdf))
    writer.write(mol)
    writer.close()

    mols_h, errors = featurize.load_molecules(str(sdf), add_hs=True)
    assert errors == []
    assert len(mols_h) == 1
    assert mols_h[0].GetNumAtoms() == 9  # ethanol with explicit Hs

    mols_no_h, errors_no_h = featurize.load_molecules(str(sdf), add_hs=False)
    assert errors_no_h == []
    assert mols_no_h[0].GetNumAtoms() == 3


def test_load_molecules_smi_skips_comments(tmp_path):
    smi = tmp_path / "mols.smi"
    smi.write_text("# header comment\n\nCCO ethanol\n  # indented comment\nc1ccccc1 benzene\n")
    mols, errors = featurize.load_molecules(str(smi), add_hs=True)
    assert errors == []
    assert len(mols) == 2


def test_create_sdf_content_preserves_energy_properties():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=7) == 0
    sdf_text = create_sdf_content([mol], energies_kcal=np.array([-100.25]), min_energy=-100.25)
    assert ">  <Energy_kcal_mol>" in sdf_text
    assert "-100.2500" in sdf_text
    assert ">  <Relative_Energy_kcal_mol>" in sdf_text
    assert ">  <Conformer_ID>" in sdf_text
    assert ">  <Is_Lowest_Energy>" in sdf_text


def test_process_sdf_end_to_end_splits_without_mol_id_error(tmp_path):
    sdf_path = tmp_path / "mols.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    for i, smi in enumerate(["CCO", "CCC", "CCN", "CC=O", "c1ccccc1", "CC(=O)O"]):
        mol = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert AllChem.EmbedMolecule(mol, randomSeed=10 + i) == 0
        mol.SetProp("_Name", f"mol_{i}")
        writer.write(mol)
    writer.close()

    out_dir = tmp_path / "dataset"
    args = argparse.Namespace(
        sdf_path=str(sdf_path),
        save_data_folder=str(out_dir),
        limit_molecules=0,
        train_ratio=0.6,
        val_ratio=0.2,
        seed=42,
        test_mode=False,
        overwrite=True,
    )
    process_sdf.process(args)
    assert (out_dir / "processed" / "train_h.pt").is_file()
    assert (out_dir / "processed" / "val_h.pt").is_file()
    assert (out_dir / "processed" / "test_h.pt").is_file()


def test_adaptive_batch_sampler_handles_oversized_trailing_graphs_and_bounds():
    graphs = [Data(num_nodes=10), Data(num_nodes=10), Data(num_nodes=50)]
    sampler = AdaptiveBatchSampler(graphs, reference_batch_size=1, shuffle=False, max_num_nodes=20, reference_size=10)
    batches = list(sampler)
    assert len(batches) == 2
    assert all(len(b) <= 1 for b in batches)
    assert sorted(i for b in batches for i in b) == [0, 1]


def test_fire_and_group_opt_converge_single_and_batched_queue():
    # Quadratic harmonic potential E = 0.5 * sum((x - target)^2), F = -(x - target)
    target = torch.tensor([[[0.0, 0.0, 0.0], [1.5, 0.0, 0.0]]], dtype=torch.float32)

    class HarmonicModel(torch.nn.Module):
        def forward(self, d):
            coord = d["coord"]
            mask = (d["numbers"] != 0).unsqueeze(-1).to(coord.dtype)
            diff = (coord - target.to(coord.device)) * mask
            e = 0.5 * (diff * diff).sum(dim=(1, 2)).double()
            f = -diff
            return {"energy": e, "forces": f}

    model = HarmonicModel()
    # Test batchsize=1 (hits w_vf.all() + queue refill)
    coord = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [2.2, 0.1, 0.0]],
            [[0.0, 0.0, 0.0], [1.9, -0.2, 0.1]],
            [[0.0, 0.0, 0.0], [1.2, 0.3, -0.1]],
        ],
        dtype=torch.float32,
    )
    numbers = torch.tensor([[6, 6], [6, 6], [6, 6]], dtype=torch.long)
    charge = torch.zeros(3, dtype=torch.long)
    conv, res_coord, res_e, _, nstep = group_opt(model, coord, numbers, charge, batchsize=1, fmax=1e-2, max_nstep=200)
    assert conv.tolist() == [1, 1, 1]
    assert torch.allclose(res_coord, target.expand_as(res_coord), atol=2e-2)
    assert torch.all(res_e < 1e-3)
    assert torch.all(nstep > 0)

    # Zero-force input must never produce NaN in FIRE
    opt = FIRE(1, 2, "cpu")
    dr = opt(torch.zeros(1, 2, 3))
    assert torch.isfinite(dr).all()


def test_aimnet_empty_topology_mask_does_not_crash(monkeypatch):
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0

    metric = object.__new__(MoleculeAIMNet2Metrics)
    metric.device = "cpu"
    metric.batchsize = 4
    metric.opt_params = {}
    metric.model = None

    import megalodon.metrics.molecule_metrics_aimnet2 as mod

    def fake_group_opt(model, coord, numbers, charge, **kwargs):
        return (
            torch.ones(coord.shape[0], dtype=torch.long),
            coord.clone(),
            torch.zeros(coord.shape[0], dtype=torch.double),
            torch.zeros_like(coord),
            torch.full((coord.shape[0],), 10, dtype=torch.long),
        )

    monkeypatch.setattr(mod, "group_opt", fake_group_opt)
    monkeypatch.setattr(mod, "check_topology_wrapper", lambda _m: False)

    idxs, chunks = mod.prepare_for_aimnet_chunked([mol], device="cpu")
    out_metrics = {}
    metric.compute_optimized_metrics(
        chunks, idxs, [mol], torch.tensor([1.0], dtype=torch.double), out_metrics,
        ref_energy=torch.tensor([0.5], dtype=torch.double),
    )
    assert out_metrics["preserved_topology"] == 0.0
    assert math.isnan(out_metrics["opt_avg_energy_drop"])
    assert math.isnan(out_metrics["opt_median_energy_drop"])
    assert math.isnan(out_metrics["opt_median_relative_energy"])


def test_dihedral_wasserstein_includes_negative_angles_and_is_valid_handles_none():
    assert is_valid(None) is False
    d = wasserstein([-120.0, -60.0, 60.0], [-115.0, -55.0, 65.0], support=(-180, 180), bins=360)
    assert np.isfinite(d) and 0.0 < d < 20.0


def test_covalent_radii_covers_hg_and_bi():
    assert 80 in covalent_radii and 83 in covalent_radii
    adj = np.array([[0, 1], [1, 0]])
    nums = np.array([80, 6])
    coords = np.array([[[0.0, 0.0, 0.0], [2.08, 0.0, 0.0]]])
    assert check_topology(adj, nums, coords).tolist() == [True]


def test_equivariant_self_conditioning_preserves_rotation():
    sc = BaseSelfConditioningModule(
        [{
            "variable_name": "x",
            "vector": True,
            "equivariant_vector": True,
            "fuse_softmax": False,
            "inp_dim": 3,
            "hidden_dims": 8,
            "clamp_min": -10.0,
            "clamp_max": 10.0,
        }]
    )
    x = torch.randn(5, 3)
    x_cond = torch.randn(5, 3) * 20.0
    # 90-degree rotation around z
    R = torch.tensor([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    out1, _ = sc({"x_t": x.clone()}, {"x_hat": x_cond.clone()})
    out2, _ = sc({"x_t": x @ R.T}, {"x_hat": x_cond @ R.T})
    assert torch.allclose(out1["x_t"] @ R.T, out2["x_t"], atol=1e-5)
