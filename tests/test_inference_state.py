"""Verify input normalization, request isolation and legacy routing."""

import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from rdkit import Chem

from loqi import api
from megalodon.metrics.molecule_metrics_aimnet2 import MoleculeAIMNet2Metrics


def test_rdkit_inputs_are_normalized_without_mutation(monkeypatch):
    mol = Chem.MolFromSmiles("C[C@H](O)F")
    original = Chem.MolToSmiles(mol)
    graphs = []
    featurize = api.featurize.mols_to_data_list

    def capture(*args, **kwargs):
        graphs.extend(featurize(*args, **kwargs))
        raise RuntimeError("captured")

    monkeypatch.setattr(api.featurize, "mols_to_data_list", capture)
    sampler = SimpleNamespace(compile_model=False, use_cuda_graphs=False)
    stub = SimpleNamespace(default_batch_size=1, default_steps=1, get_fast_sampler=lambda **kw: sampler)
    monkeypatch.setattr(api, "load_model", lambda *a, **kw: stub)
    for item in (mol, Chem.AddHs(mol), original):
        with pytest.raises(RuntimeError, match="captured"):
            api.generate_conformers(item)
    assert [(g.num_nodes, int((g.edge_attr >= 7).sum())) for g in graphs] == [(9, 9)] * 3
    assert mol.GetNumAtoms() == 4 and Chem.MolToSmiles(mol) == original
    with pytest.raises(RuntimeError, match="captured"):
        api.generate_conformers(mol, add_hs=False)
    assert graphs[-1].num_nodes == 4
    for invalid in (Chem.Mol(), Chem.MolFromSmiles("[CH3]"), Chem.MolFromSmiles("[He]")):
        with pytest.raises(ValueError):
            api.generate_conformers(invalid)


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_deterministic_mode_on_exception(monkeypatch, mode):
    original = torch.get_deterministic_debug_mode()

    def fail(*args, **kwargs):
        assert torch.get_deterministic_debug_mode() == (mode or 1)
        raise RuntimeError("test failure")

    monkeypatch.setattr(api, "load_model", fail)
    try:
        torch.set_deterministic_debug_mode(mode)
        with pytest.raises(RuntimeError, match="test failure"):
            api.generate_conformers("CCO", deterministic=True)
        assert torch.get_deterministic_debug_mode() == mode
    finally:
        torch.set_deterministic_debug_mode(original)


def test_concurrent_generation_and_relaxation_are_isolated(monkeypatch):
    first_ready, second_started = Event(), Event()
    model = MoleculeAIMNet2Metrics.__new__(MoleculeAIMNet2Metrics)
    flags = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32

    def evaluate(*args):
        assert not torch.backends.cuda.matmul.allow_tf32
        assert not torch.backends.cudnn.allow_tf32
        return "relaxed"

    monkeypatch.setattr(model, "_evaluate_impl", evaluate)

    def sample(*args, **kwargs):
        before = torch.initial_seed()
        if before == 41:
            first_ready.set()
            assert second_started.wait(timeout=5)
        assert before == torch.initial_seed()
        raise RuntimeError(f"seed {before}")

    monkeypatch.setattr(api, "load_model", sample)

    def generate(seed):
        with pytest.raises(RuntimeError, match=f"seed {seed}"):
            api.generate_conformers("CCO", seed=seed)

    def second_request():
        second_started.set()
        assert model([]) == "relaxed"
        generate(49)

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(generate, 41)
        assert first_ready.wait(timeout=5)
        second = pool.submit(second_request)
        first.result(timeout=10)
        second.result(timeout=10)
    assert (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32) == flags


def test_sampler_cache_ignores_inactive_settings_and_is_bounded(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "can_use_fast_dense_engine", lambda model: True)
    monkeypatch.setattr(api, "FastDenseSampler", lambda *a, **kw: object())
    loaded = api.LoadedModel(None, SimpleNamespace(data={}), "test", tmp_path, torch.device("cpu"))
    first = loaded.get_fast_sampler()
    assert loaded.get_fast_sampler(throughput=True) is first
    assert loaded.get_fast_sampler(max_cuda_graphs=42, compile_dynamic=False, use_triton=False) is first
    loaded.device = torch.device("cuda")
    for n in range(1, 10):
        loaded.get_fast_sampler(use_cuda_graphs=True, max_cuda_graphs=n)
    assert len(loaded._fast_samplers) == api._MAX_SAMPLER_VARIANTS


def test_throughput_sampler_settings_are_isolated(monkeypatch, tmp_path):
    monkeypatch.setattr(api, "can_use_fast_dense_engine", lambda model: True)
    monkeypatch.setattr(api, "FastDenseSampler", lambda *a, **kw: SimpleNamespace(**kw))
    loaded = api.LoadedModel(None, SimpleNamespace(data={}), "test", tmp_path, torch.device("cuda"))
    standard = loaded.get_fast_sampler(use_cuda_graphs=True)
    compact = loaded.get_fast_sampler(throughput=True)
    assert standard.use_cuda_graphs and not standard.throughput
    assert compact.use_cuda_graphs and compact.throughput
    loaded.throughput = True
    assert not loaded.get_fast_sampler(throughput=False).use_cuda_graphs
    assert loaded.get_fast_sampler() is compact
    loaded.use_cuda_graphs = False
    eager = loaded.get_fast_sampler()
    assert eager.throughput and not eager.use_cuda_graphs
    assert loaded.get_fast_sampler(use_cuda_graphs=True) is compact
    with pytest.raises(ValueError, match="throughput"):
        api.generate_conformers("CCO", model=loaded, fast=False, seed=None)


@pytest.mark.parametrize("incompatible", [{"fast": False}, {"compile_model": True}])
def test_throughput_conflicts_before_download(incompatible, monkeypatch):
    monkeypatch.setattr(api, "checkpoint_path", lambda *a, **kw: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="throughput"):
        api.load_model(throughput=True, **incompatible)
    with pytest.raises(ValueError, match="throughput"):
        api.generate_conformers("CCO", throughput=True, **incompatible)


def test_legacy_discrete_timestep_validation():
    loaded = SimpleNamespace(default_steps=25, is_flow_model=False)
    with pytest.raises(ValueError, match="require steps=25"):
        list(api.iter_sampled_batches(loaded, [], steps=1))


@pytest.mark.parametrize("preloaded", [True, False])
def test_custom_backbone_fallback_ignores_dense_budget(tmp_path, monkeypatch, preloaded):
    # Explicit-H ethanol needs 81 dense pairs. A legacy batch of one still fits.
    cfg = SimpleNamespace(data={}, interpolant={"type": "flow"})
    loaded = api.LoadedModel(object(), cfg, "custom", tmp_path / "custom.ckpt", torch.device("cpu"))
    monkeypatch.setattr(api, "load_model", lambda *a, **kw: loaded)

    def legacy(loaded, loader, steps):
        for batch in loader:
            yield batch, [np.zeros((9, 3))]

    monkeypatch.setattr(api, "iter_sampled_batches", legacy)
    model = loaded if preloaded else loaded.checkpoint
    (mol,) = api.generate_conformers("CCO", 1, model=model, batch_atoms=1, steps=1, device="cpu")
    assert mol.GetProp("loqi_engine") == "legacy"
    assert mol.GetNumConformers() == 1


def test_dense_preflight_checks_padded_size_before_featurizing(tmp_path, monkeypatch):
    loaded = api.LoadedModel(object(), SimpleNamespace(data={}), "dense", tmp_path, torch.device("cpu"))
    sampler = SimpleNamespace(compile_model=False, use_cuda_graphs=True, throughput=False)
    monkeypatch.setattr(loaded, "get_fast_sampler", lambda **kw: sampler)
    monkeypatch.setattr(api.featurize, "mols_to_data_list", lambda *a, **kw: pytest.fail("premature allocation"))
    # A 9-atom graph fits in 100 pairs before padding, but its 16-atom bucket does not.
    with pytest.raises(ValueError, match="edge budget"):
        api.generate_conformers("CCO", 1, model=loaded, batch_atoms=2, steps=1)


def test_legacy_irmsd_uses_source_indices(tmp_path, monkeypatch):
    from scripts import sample_conformers as script

    path = tmp_path / "records.smi"
    path.write_text("C methane\n[13CH4] isotope\n[NH4+] ammonium\n")
    output = tmp_path / "result.sdf"
    argv = [
        "sample_conformers.py",
        "--input",
        str(path),
        "--output",
        str(output),
        "--n_confs",
        "2",
        "--postprocess",
        "optimization+irmsd",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    loaded = SimpleNamespace(config=SimpleNamespace(evaluation=SimpleNamespace()), default_batch_size=16)
    monkeypatch.setattr(script, "load_model", lambda *a, **kw: loaded)

    def batches(loaded, loader, **kwargs):
        for batch in loader:
            yield batch, [np.zeros((mol.GetNumAtoms(), 3)) for mol in batch.mol]

    monkeypatch.setattr(script, "iter_sampled_batches", batches)
    monkeypatch.setattr(script, "optimize_with_aimnet", lambda mols, *a, **kw: (mols, np.arange(len(mols)), None))
    monkeypatch.setattr(script, "select_unique_with_irmsd", lambda mols, **kw: (mols[:1], [0], None))
    script.main()
    smiles = [Chem.MolToSmiles(mol) for mol in Chem.SDMolSupplier(str(output))]
    assert sorted(smiles) == sorted(["C", "[13CH4]", "[NH4+]"])


def test_failed_seeded_generation_restores_rng():
    import random

    before = (random.getstate(), np.random.get_state(), torch.random.get_rng_state())
    with pytest.raises(ValueError, match="Unsupported element"):
        api.generate_conformers("[He]", seed=314, device="cpu")
    assert random.getstate() == before[0]
    np.testing.assert_equal(np.random.get_state(), before[1])
    assert torch.equal(torch.random.get_rng_state(), before[2])


@pytest.mark.parametrize("options", [
    {"batch_atoms": 0}, {"steps": 2.5}, {"n_conformers": [1.5]}, {"max_cuda_graphs": 0},
    {"n_conformers": True}, {"n_conformers": 0.5}, {"seed": -1}, {"seed": 2**32},
])
def test_reject_invalid_sampling_arguments_before_loading(options, monkeypatch):
    monkeypatch.setattr(api, "load_model", lambda *a, **kw: pytest.fail("should validate first"))
    with pytest.raises(ValueError):
        api.generate_conformers("CCO", **options)


def test_no_add_hs_retains_explicit_smi_hydrogens():
    mol, _ = api.featurize.prepare_molecule("[H]OC([H])([H])[H]", add_hs=False)
    assert mol.GetNumAtoms() == 6
    with pytest.warns(UserWarning, match="Disconnected"):
        salt, _ = api.featurize.prepare_molecule("[H]O[H].[Cl-]", add_hs=False)
    assert salt.GetNumAtoms() == 4


def test_release_sampler_cache_keeps_checkpoint(monkeypatch, tmp_path):
    from unittest.mock import Mock

    monkeypatch.setattr(api, "can_use_fast_dense_engine", lambda model: True)
    monkeypatch.setattr(api, "FastDenseSampler", lambda *a, **kw: Mock())
    original = object()
    loaded = api.LoadedModel(original, SimpleNamespace(data={}), "test", tmp_path, torch.device("cpu"))
    first = loaded.get_fast_sampler()
    loaded.clear_sampler_cache()
    first.clear_cuda_graphs.assert_called_once()
    assert loaded.model is original
    assert loaded.get_fast_sampler() is not first
