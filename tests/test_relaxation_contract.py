"""FIRE update limits, force/energy consistency, and AIMNet2 failure accounting."""

import math

import numpy as np
import pytest
import torch
from rdkit import Chem
from rdkit.Chem import AllChem

from loqi import postprocess as post
from megalodon.metrics.aimnet2.dsopt import group_opt
from megalodon.metrics.molecule_metrics_aimnet2 import MoleculeAIMNet2Metrics, prepare_for_aimnet


def ethanol():
    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    return mol


@pytest.mark.parametrize("limit", [1, 9, 10, 11])
def test_force_geometry_consistency_and_exact_update_cap(limit):
    # For this linear energy the force is exactly +1 along x. Count actual
    # independent model evaluations, including one at the final coordinates.
    calls = []

    def potential(data):
        x = data["coord"]
        calls.append(float(x[0, 0, 0].detach()))
        return {"energy": -x[:, 0, 0].double()}

    xyz = torch.zeros(1, 1, 3)
    numbers = torch.tensor([[6]])
    conv, positions, energies, forces, steps = group_opt(potential, xyz, numbers, torch.tensor([0]), max_nstep=limit)
    assert len(calls) == limit + 1
    assert steps.tolist() == [limit] and conv.tolist() == [0]
    assert positions[0, 0, 0] == calls[-1]
    torch.testing.assert_close(energies, -positions[:, 0, 0].double())
    torch.testing.assert_close(forces, torch.tensor([[[1.0, 0.0, 0.0]]]))


def test_mixed_convergence_padding_and_refill_are_independent():
    def harmonic(data):
        x = data["coord"]
        forces = -x
        forces[:, 1] = 99.0  # Padded sites must not affect convergence or motion.
        return {"energy": x[:, 0].square().sum(-1).double() / 2, "forces": forces}

    xyz = torch.zeros(5, 2, 3, dtype=torch.float64)
    xyz[:, 0, 0] = torch.tensor([0.0, 0.7, 0.01005, 0.4, 0.7])
    numbers = torch.tensor([[6, 0]] * 5)
    charge = torch.zeros(len(xyz), dtype=torch.long)
    for size in (1, 2, 5):
        result = group_opt(harmonic, xyz, numbers, charge, batchsize=size, fmax=0.01, max_nstep=7, return_runtime=True)
        conv, positions, energies, forces, steps, runtime = result
        assert conv.tolist() == [1, 0, 1, 0, 0]
        assert steps.tolist() == [0, 7, 1, 7, 7]
        assert torch.isfinite(runtime).all() and (runtime >= 0).all()
        torch.testing.assert_close(forces, -positions)
        torch.testing.assert_close(energies, positions[:, 0].square().sum(-1) / 2)
        if size == 1:
            expected = positions
        else:
            torch.testing.assert_close(positions, expected)


@pytest.mark.parametrize(
    "options",
    [
        {"fmax": math.nan},
        {"fmax": math.inf},
        {"fmax": 0.0},
        {"fmax": None},
        {"max_nstep": 0},
        {"max_nstep": -1},
        {"max_nstep": 1.5},
        {"max_nstep": True},
        {"batch_size": 0},
        {"batch_size": 0.5},
    ],
)
def test_invalid_optimizer_options_raise_before_loading(options):
    with pytest.raises(ValueError):
        post.relax_conformers([], device="cpu", **options)


def test_empty_relaxation_never_loads_model(monkeypatch):
    monkeypatch.setattr(post, "_get_aimnet_forces", lambda *args: pytest.fail("unexpected model load"))
    output, energies, stats = post.relax_conformers([], return_stats=True)
    assert output == energies == []
    assert stats.n_input == stats.n_relaxed == stats.n_failed == stats.n_skipped == 0
    assert math.isnan(stats.converged_fraction)
    metrics = MoleculeAIMNet2Metrics.empty_values(opt_metrics=True, has_reference=True)
    assert metrics["opt_attempted_count"] == metrics["opt_relative_energy_converged_count"] == 0


def test_mismatched_references_are_rejected_before_inference():
    metric = object.__new__(MoleculeAIMNet2Metrics)
    metric.device = "cpu"
    with pytest.raises(ValueError, match="same length"):
        metric([ethanol()], [])


@pytest.mark.parametrize("problem", ["nan", "coincident"])
def test_invalid_coordinates_never_get_an_energy(problem):
    mol = ethanol()
    if problem == "nan":
        mol.GetConformer().SetAtomPosition(0, (math.nan, 1, 2))
    else:
        mol = Chem.AddHs(Chem.RemoveHs(mol))  # Explicit H atoms all at the origin.
    with pytest.raises(ValueError, match="coordinates"):
        post.validate_relaxation_inputs([mol])


@pytest.mark.parametrize("failure", ["forces", "energy"])
def test_failed_rows_are_not_counted_as_relaxed(monkeypatch, failure):
    def failing_model(data):
        x = data["coord"]
        result = {"energy": x.new_zeros(len(x), dtype=torch.double), "forces": torch.zeros_like(x)}
        result[failure][x[:, 0, 0] > 2] = math.nan
        return result

    monkeypatch.setattr(post, "_get_aimnet_forces", lambda *args: failing_model)
    mol = ethanol()
    shifted = Chem.Conformer(mol.GetConformer())
    shifted.SetPositions(shifted.GetPositions() + 5)
    mol.AddConformer(shifted)  # Keep duplicate ID 0.
    for keep in (False, True):
        with pytest.warns(UserWarning, match="failed"):
            output, values, stats = post.relax_conformers(
                [mol], device="cpu", max_nstep=1, keep_unrelaxed_invalid=keep, return_stats=True
            )
        assert stats.n_input == 2
        assert (stats.n_relaxed, stats.n_converged, stats.n_capped, stats.n_failed, stats.n_skipped) == (1, 1, 0, 1, 0)
        assert output[0].GetNumConformers() == len(values[0]) == 1 + int(keep)
        if keep:
            assert math.isnan(values[0][-1])
            np.testing.assert_allclose(output[0].GetConformer(1).GetPositions(), shifted.GetPositions())
    assert [c.GetId() for c in mol.GetConformers()] == [0, 0]


def test_aimnet_first_use_in_inference_mode_and_real_refill(monkeypatch):
    monkeypatch.setattr(post, "_AIMNET_MODEL_CACHE", {})
    mol = ethanol()
    opts = dict(device="cpu", max_nstep=10, fmax=1e-6, return_stats=True)
    default = torch.get_default_dtype()
    try:
        with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
            serial, e_serial, stats = post.relax_conformers([mol, mol], batch_size=1, **opts)
            assert torch.is_inference_mode_enabled()
            assert torch.is_autocast_enabled("cpu")
        torch.set_default_dtype(torch.float64)
        parallel, e_parallel, _ = post.relax_conformers([mol, mol], batch_size=2, **opts)
    finally:
        torch.set_default_dtype(default)
    assert stats.n_capped == 2 and stats.n_converged == stats.n_failed == 0
    assert stats.n_input == stats.n_relaxed == 2
    assert np.isfinite(e_serial).all()
    np.testing.assert_allclose(e_serial, e_parallel, atol=1e-3, rtol=0)
    for other in (serial[1], *parallel):
        np.testing.assert_allclose(
            serial[0].GetConformer().GetPositions(), other.GetConformer().GetPositions(), atol=2e-5, rtol=0
        )
    model = next(iter(post._AIMNET_MODEL_CACHE.values()))
    energy = model(prepare_for_aimnet(serial))["energy"].detach().numpy() * post.EV_TO_KCAL_PER_MOL
    np.testing.assert_allclose(energy, np.ravel(e_serial), atol=1e-3, rtol=0)


def test_eligible_energy_support_and_convergence(monkeypatch):
    mols = [ethanol() for _ in range(3)]
    metric = MoleculeAIMNet2Metrics.__new__(MoleculeAIMNet2Metrics)
    metric.device, metric.model, metric.batchsize, metric.opt_params = "cpu", None, 3, {}

    def mock_opt(model, coord, *args, **kwargs):
        e = torch.tensor([0.0, 2.0, 3.0], dtype=torch.double)
        return torch.tensor([0, 1, 1]), coord, e, torch.zeros_like(coord), torch.tensor([4, 2, 2])

    monkeypatch.setattr("megalodon.metrics.molecule_metrics_aimnet2.group_opt", mock_opt)
    result = {}
    metric.compute_optimized_metrics(
        [prepare_for_aimnet(mols)],
        [[0, 1, 2]],
        mols,
        torch.ones(3),
        result,
        ref_energy=torch.tensor([0.0, 0.0, math.nan]),
    )
    assert result["opt_relative_energy_count"] == 2 and result["opt_relative_energy_converged_count"] == 1
    assert result["opt_energy_drop_count"] == 3
    assert result["opt_median_relative_energy_converged"] == pytest.approx(2 * post.EV_TO_KCAL_PER_MOL)
    assert result["opt_median_relative_energy"] == 0.0  # Historical lower median.
