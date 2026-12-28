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
    assert loaded.get_fast_sampler(max_cuda_graphs=42, compile_dynamic=False, use_triton=False) is first
    loaded.device = torch.device("cuda")
    for n in range(1, 10):
        loaded.get_fast_sampler(use_cuda_graphs=True, max_cuda_graphs=n)
    assert len(loaded._fast_samplers) == api._MAX_SAMPLER_VARIANTS


def test_legacy_discrete_timestep_validation():
    loaded = SimpleNamespace(default_steps=25, is_flow_model=False)
    with pytest.raises(ValueError, match="require steps=25"):
        list(api.iter_sampled_batches(loaded, [], steps=1))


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
