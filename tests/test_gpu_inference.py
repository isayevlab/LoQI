"""Real-weight CUDA qualification with identical inputs across backends."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch_geometric.data import Batch

from loqi import DEFAULT_MODEL, MODELS, featurize, generate_conformers, load_model
from loqi.fast_inference import _unwrap_eval_module, data_to_dense_graph, pack_dense_batches
from loqi.registry import default_cache_dir, sha256sum
from megalodon.dynamics.fn_model import MegaFNV3Conf

pytestmark = [pytest.mark.slow, pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")]


@pytest.fixture(scope="module")
def loaded():
    path = default_cache_dir() / f"{DEFAULT_MODEL}.ckpt"
    if not path.is_file() or sha256sum(path) != MODELS[DEFAULT_MODEL].sha256:
        pytest.skip("No verified flow checkpoint. Run loqi download first.")
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        yield load_model(device="cuda")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


@torch.no_grad()
@pytest.mark.parametrize("precision,triton", [("fp32", False), ("fp32", True), ("bf16", True)])
def test_velocity_on_frozen_inputs(loaded, precision, triton):
    """Compare velocity at identical coordinates and times, independent of sampling RNG."""
    smiles = ("[H][H]", "CCO", "CC(=O)Oc1ccccc1C(=O)O", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1")
    data = featurize.mols_to_data_list([featurize.prepare_molecule(s)[0] for s in smiles])
    gen = torch.Generator().manual_seed(123)
    for d in data:
        d.pos = torch.randn((d.num_nodes, 3), generator=gen)
    pyg = loaded.model.batch_preprocessor(Batch.from_data_list(data)).cuda()
    t = torch.tensor([0.1, 0.4, 0.7, 0.9], device="cuda")
    h = torch.cat([F.one_hot(pyg.h, 17), F.one_hot(pyg.charges + 2, 6)], dim=-1).float()
    e = F.one_hot(pyg.edge_attr, 9).float()
    ema = _unwrap_eval_module(loaded.model.dynamics)
    reference = MegaFNV3Conf.forward(ema, pyg.batch, pyg.x, h, pyg.edge_index, e, t)["x_hat"]

    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data)]
    (db,) = pack_dense_batches(graphs, 1, bucket_sizes=(48,))
    assert db.atom_counts == [2, 9, 21, 43]
    nodes, pairs = db.node_mask.cuda(), db.pair_mask.cuda()
    x = torch.zeros((4, 48, 3), device="cuda")
    x[nodes] = pyg.x
    h = torch.cat([F.one_hot(db.h_idx, 17), F.one_hot(db.charge_idx, 6)], dim=-1).float().cuda()
    e = F.one_hot(db.edge_mat, 9).float().cuda()
    net = loaded.get_fast_sampler(precision=precision, use_triton=triton).dense_net
    if triton and not net.use_triton:
        pytest.skip("Triton is unavailable")
    if precision == "bf16" and net.compute_dtype != torch.bfloat16:
        pytest.skip("Native BF16 is unavailable")
    h, e = net.embed_static(h, e, nodes, pairs)
    velocity = net(x, h, e, t, nodes, pairs, db.n_nodes.cuda())
    assert torch.isfinite(velocity).all()
    assert torch.count_nonzero(velocity[~nodes]) == 0
    delta = velocity[nodes] - reference
    max_abs = delta.abs().max().item()
    rms = delta.square().sum(dim=-1).mean().sqrt().item()
    print(f"{precision=} {triton=} {max_abs=} {rms=}")
    if precision == "fp32":
        assert max_abs <= 5e-4


def test_throughput_api_preserves_order_and_replays_with_matching_noise(loaded):
    # Eight 21-atom rows need 3,528 pairs, just inside a 71 * 50 pair budget.
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "CCO", "C[C@H](O)F"]
    counts = [2, 4, 2]
    options = dict(model=loaded, steps=3, seed=42, throughput=True, batch_atoms=71)
    expected = generate_conformers(smiles, counts, use_cuda_graphs=False, **options)
    batches = []
    for _ in range(2):
        mols = generate_conformers(smiles, counts, on_batch=lambda *args: batches.append(args), **options)
        assert [m.GetNumAtoms() for m in mols] == [21, 9, 9]
        assert [m.GetNumConformers() for m in mols] == counts
        for mol, ref in zip(mols, expected, strict=True):
            assert mol.GetBoolProp("loqi_throughput")
            for conf, original in zip(mol.GetConformers(), ref.GetConformers(), strict=True):
                np.testing.assert_array_equal(conf.GetPositions(), original.GetPositions())
    assert batches == [(1, 1, 8), (1, 1, 8)]
    stats = loaded.get_fast_sampler(throughput=True).graph_stats
    assert (stats.captures, stats.hits, stats.fallbacks) == (1, 1, 0)
