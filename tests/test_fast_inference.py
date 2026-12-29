"""Unit tests for FastDenseMegaFNV3Conf, heterogeneous multi-SMILES batching, and AIMNet2 bucketing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.data import Batch

from loqi import featurize
from loqi.fast_inference import (
    FastDenseSampler,
    can_use_fast_dense_engine,
    data_to_dense_graph,
    pack_dense_batches,
)
from megalodon.data.batch_preprocessor import BatchPreProcessor
from megalodon.dynamics.fast_fn_model import FastDenseMegaFNV3Conf
from megalodon.dynamics.fn_model import MegaFNV3Conf
from megalodon.metrics.molecule_metrics_aimnet2 import prepare_for_aimnet_chunked
from megalodon.models.module import Graph3DInterpolantModel


def _make_tiny_megav3conf(*, scale_dist_features=4, prune_edges=False):
    torch.manual_seed(0)
    return MegaFNV3Conf(
        num_layers=2,
        equivariant_node_feature_dim=3,
        invariant_node_feat_dim=32,
        invariant_edge_feat_dim=16,
        atom_classes=23,
        edge_classes=9,
        num_heads=4,
        n_vector_features=16,
        scale_dist_features=scale_dist_features,
        dist_size=4,
        prune_edges=prune_edges,
    ).eval()


def _prepare_heterogeneous_data(smiles_list: list[str]):
    with featurize.legacy_stereo_perception():
        mols = [featurize.prepare_molecule(smi, add_hs=True)[0] for smi in smiles_list]
        return featurize.mols_to_data_list(mols, 1, use_3d_input=False, use_stereo_bonds=True)


@pytest.mark.parametrize("scale,prune", [(4, False), (1, False), (2, False), (4, True)])
def test_dense_eligibility_respects_distance_features_and_pruning(scale, prune):
    dyn = _make_tiny_megav3conf(scale_dist_features=scale, prune_edges=prune)
    model = SimpleNamespace(dynamics=dyn, interpolants={"x": object()})
    assert can_use_fast_dense_engine(model) == (scale == 4 and not prune)
    if scale != 4 or prune:
        with pytest.raises(ValueError, match="dense"):
            FastDenseSampler(model)


def test_bf16_preserves_normalization_weights_before_rounding():
    model = _make_tiny_megav3conf()
    with torch.no_grad():
        model.dit_layers[0].ffn_norm.weight.fill_(1.00025)
        model.dit_layers[0].ffn_norm.bias.fill_(-0.500025)
        model.egnn_layers[0].x_norm.weight.fill_(1.00075)
    fast = FastDenseMegaFNV3Conf(model, compute_dtype=torch.bfloat16)
    w, b, _ = fast._ln_params[0]["ffn_norm"]
    xw, _, _ = fast._ln_params[0]["x_norm"]
    assert torch.equal(w, model.dit_layers[0].ffn_norm.weight)
    assert torch.equal(b, model.dit_layers[0].ffn_norm.bias)
    assert torch.equal(xw, model.egnn_layers[0].x_norm.weight)
    assert all(t.dtype == torch.float32 for t in (w, b, xw))
    assert fast.orig.coord_pred.weight.dtype == torch.bfloat16
    assert model.coord_pred.weight.dtype == torch.float32


def test_triton_offset_limits_without_allocating_large_batches():
    model = MegaFNV3Conf(num_layers=1, invariant_node_feat_dim=256, invariant_edge_feat_dim=64, n_vector_features=64)
    fast = FastDenseMegaFNV3Conf(model)
    assert fast._fits_triton_grid(511, 128)
    assert not fast._fits_triton_grid(513, 128)  # [513, 128, 128, 256] overflows int32
    assert not fast._fits_triton_grid(2**20, 1)  # 2,048-wide SwiGLU projection
    assert not fast._fits_triton_grid(1, 65536)


@pytest.mark.parametrize("bucketed,budget", [(False, 80), (True, 255)])
def test_dense_size_guard_before_quadratic_allocation(monkeypatch, bucketed, budget):
    data = _prepare_heterogeneous_data(["CCO"])[0]  # 9 atoms, padded to 16 in graph mode
    graph = data_to_dense_graph(data, mol_idx=0)
    with pytest.raises(ValueError, match="edge budget"):
        pack_dense_batches([graph], 1, edge_budget=budget, use_buckets=bucketed)
    monkeypatch.setattr(torch, "zeros", lambda *a, **kw: pytest.fail("allocated edge matrix"))
    with pytest.raises(ValueError, match="edge budget"):
        data_to_dense_graph(data, mol_idx=0, edge_budget=budget, use_buckets=bucketed)


def test_fast_dense_matches_legacy_megav3conf_heterogeneous_batch_fp32():
    """Verify bit-level/FP32 equivalence on a single padded batch mixing N=2, 9, 21, 43 atoms."""
    smiles = [
        "[H][H]",                                        # N=2
        "CCO",                                           # N=9
        "CC(=O)Oc1ccccc1C(=O)O",                         # N=21
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",    # N=43
    ]
    data_list = _prepare_heterogeneous_data(smiles)
    model = _make_tiny_megav3conf()
    fast = FastDenseMegaFNV3Conf(model, compute_dtype=torch.float32, use_triton=False).eval()

    # Build legacy PyG batch via BatchPreProcessor
    torch.manual_seed(123)
    for d in data_list:
        d.pos = torch.randn((d.x.shape[0], 3), dtype=torch.float32)
    pyg_batch = BatchPreProcessor(aug_rotations=False, scale_coords=1.0)(Batch.from_data_list(data_list))

    h_oh_pyg = torch.cat(
        [F.one_hot(pyg_batch["h"], 17).float(), F.one_hot(pyg_batch["charges"] + 2, 6).float()],
        dim=-1,
    )
    e_oh_pyg = F.one_hot(pyg_batch["edge_attr"], 9).float()
    t_vec = torch.tensor([0.1, 0.4, 0.7, 0.9], dtype=torch.float32)

    with torch.no_grad():
        ref = model(
            batch=pyg_batch["batch"],
            X=pyg_batch["x"],
            H=h_oh_pyg,
            E_idx=pyg_batch["edge_index"],
            E=e_oh_pyg,
            t=t_vec,
        )["x_hat"]

    # Build a single heterogeneous padded DenseBatch (all 4 molecules packed into N_pad=48!)
    graphs = [data_to_dense_graph(d, mol_idx=i, charge_offset=2) for i, d in enumerate(data_list)]
    batches = pack_dense_batches(graphs, n_confs=1, edge_budget=1_000_000, use_buckets=True, bucket_sizes=(48,))
    assert len(batches) == 1
    db = batches[0]
    assert db.h_idx.shape == (4, 48)

    # Copy exact centered coordinates from pyg_batch into padded X
    X_pad = torch.zeros((4, 48, 3), dtype=torch.float32)
    t_ordered = torch.empty((4,), dtype=torch.float32)
    ref_slices = []
    for b_idx, (m_idx, n_atoms) in enumerate(zip(db.mol_indices, db.atom_counts, strict=True)):
        mask_m = pyg_batch["batch"] == m_idx
        X_pad[b_idx, :n_atoms] = pyg_batch["x"][mask_m]
        t_ordered[b_idx] = t_vec[m_idx]
        ref_slices.append(ref[mask_m])

    h_oh_dense = torch.cat(
        [F.one_hot(db.h_idx, 17).float(), F.one_hot(db.charge_idx, 6).float()],
        dim=-1,
    )
    e_oh_dense = F.one_hot(db.edge_mat, 9).float()
    with torch.no_grad():
        H_emb, E_emb = fast.embed_static(h_oh_dense, e_oh_dense, db.node_mask, db.pair_mask)
        out_dense = fast(X_pad, H_emb, E_emb, t_ordered, db.node_mask, db.pair_mask, db.n_nodes)

    for b_idx, (n_atoms, ref_mol) in enumerate(zip(db.atom_counts, ref_slices, strict=True)):
        diff = (out_dense[b_idx, :n_atoms] - ref_mol).abs().max().item()
        assert diff < 1e-4, f"Mismatch on molecule {b_idx} (N={n_atoms}): max_diff={diff}"
        # Padding positions must remain strictly zero
        if n_atoms < 48:
            assert out_dense[b_idx, n_atoms:].abs().max().item() == 0.0


def test_pack_dense_batches_heterogeneous_variable_n_confs_and_budget():
    smiles = ["CC(=O)Oc1ccccc1C(=O)O", "[H][H]", "CCO", "c1ccccc1"]
    data_list = _prepare_heterogeneous_data(smiles)
    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data_list)]
    n_confs = [3, 2, 4, 2]
    batches = pack_dense_batches(graphs, n_confs=n_confs, edge_budget=1500, use_buckets=True)

    counts = {i: 0 for i in range(len(smiles))}
    for b in batches:
        B, N_pad = b.h_idx.shape
        assert B * N_pad * N_pad <= 1500
        for m_idx, n_atoms in zip(b.mol_indices, b.atom_counts, strict=True):
            assert n_atoms == graphs[m_idx].n_atoms
            counts[m_idx] += 1
    assert [counts[i] for i in range(len(smiles))] == n_confs


def test_fast_dense_sampler_end_to_end_flow_and_diffusion_cpu():
    """Smoke-test FastDenseSampler with tiny MegaFNV3Conf for both flow (euler/heun) and diffusion."""
    from loqi.api import load_config

    for cfg_name, solver in [("loqi_flow.yaml", "euler"), ("loqi_flow.yaml", "heun"), ("loqi.yaml", "euler")]:
        cfg = load_config(cfg_name)
        cfg.dynamics.model_args.num_layers = 1
        cfg.dynamics.model_args.invariant_node_feat_dim = 32
        cfg.dynamics.model_args.invariant_edge_feat_dim = 16
        cfg.dynamics.model_args.n_vector_features = 16
        cfg.dynamics.model_args.dist_size = 4
        cfg.dynamics.model_args.num_heads = 4
        cfg.interpolant.timesteps = 5
        if cfg.dynamics.wrapper_args.get("timesteps") is not None:
            cfg.dynamics.wrapper_args.timesteps = 5
        for var in cfg.interpolant.variables:
            if var.get("timesteps") is not None:
                var.timesteps = 5
        model = Graph3DInterpolantModel(
            loss_params=cfg.loss,
            optimizer_params=cfg.optimizer,
            lr_scheduler_params=cfg.lr_scheduler,
            dynamics_params=cfg.dynamics,
            interpolant_params=cfg.interpolant,
            sampling_params=cfg.sample,
            self_cond_params=cfg.get("self_conditioning", None),
            batch_preprocessor=BatchPreProcessor(False, 1.0),
        ).eval()

        sampler = FastDenseSampler(model, precision="fp32", use_triton=False)
        data_list = _prepare_heterogeneous_data(["[H][H]", "CCO", "C[C@H](O)c1ccccc1"])
        graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data_list)]
        out = sampler.sample_graphs(graphs, n_confs=[2, 3, 1], timesteps=5, solver=solver)
        assert [len(out[i]) for i in range(3)] == [2, 3, 1]
        for i, d in enumerate(data_list):
            for arr in out[i]:
                assert arr.shape == (d.x.shape[0], 3)
                assert np.isfinite(arr).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity test")
def test_triton_xegnnk_matches_pytorch_heterogeneous_cuda():
    smiles = ["[H][H]", "CCO", "CC(=O)Oc1ccccc1C(=O)O"]
    data_list = _prepare_heterogeneous_data(smiles)
    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data_list)]
    batch = pack_dense_batches(graphs, n_confs=2, edge_budget=1_000_000, use_buckets=True, bucket_sizes=(24,))[0]

    model = _make_tiny_megav3conf().cuda()
    fast_pt = FastDenseMegaFNV3Conf(model, compute_dtype=torch.float32, use_triton=False).cuda().eval()
    fast_tr = FastDenseMegaFNV3Conf(model, compute_dtype=torch.float32, use_triton=True).cuda().eval()

    dev = torch.device("cuda")
    h_oh = torch.cat([F.one_hot(batch.h_idx, 17).float(), F.one_hot(batch.charge_idx, 6).float()], dim=-1).to(dev)
    e_oh = F.one_hot(batch.edge_mat, 9).float().to(dev)
    node_mask = batch.node_mask.to(dev)
    pair_mask = batch.pair_mask.to(dev)
    n_nodes = batch.n_nodes.to(dev)
    X = torch.randn((batch.h_idx.shape[0], batch.h_idx.shape[1], 3), device=dev) * node_mask.unsqueeze(-1).float()
    t = torch.linspace(0.1, 0.9, batch.h_idx.shape[0], device=dev)

    with torch.no_grad():
        H1, E1 = fast_pt.embed_static(h_oh, e_oh, node_mask, pair_mask)
        y_pt = fast_pt(X, H1, E1, t, node_mask, pair_mask, n_nodes)
        H2, E2 = fast_tr.embed_static(h_oh, e_oh, node_mask, pair_mask)
        y_tr = fast_tr(X, H2, E2, t, node_mask, pair_mask, n_nodes)

    assert (y_pt - y_tr).abs().max().item() < 1e-4


def test_fast_dense_sampler_uses_ema_weights_when_enabled():
    """Verify FastDenseSampler loads EMA weights (not noisy base weights) when ema=True."""
    from loqi.api import load_config

    cfg = load_config("loqi_flow.yaml")
    cfg.dynamics.model_args.num_layers = 1
    cfg.dynamics.model_args.invariant_node_feat_dim = 32
    cfg.dynamics.model_args.invariant_edge_feat_dim = 16
    cfg.dynamics.model_args.n_vector_features = 16
    cfg.dynamics.model_args.dist_size = 4
    cfg.dynamics.model_args.num_heads = 4
    model = Graph3DInterpolantModel(
        loss_params=cfg.loss,
        optimizer_params=cfg.optimizer,
        lr_scheduler_params=cfg.lr_scheduler,
        dynamics_params=cfg.dynamics,
        interpolant_params=cfg.interpolant,
        sampling_params=cfg.sample,
        ema=True,
        batch_preprocessor=BatchPreProcessor(False, 1.0),
    ).eval()

    # Corrupt base weights while keeping EMA weights finite & distinct.
    with torch.no_grad():
        for p in model.dynamics.model.parameters():
            p.fill_(99.0)
        ema_w = model.dynamics.ema_model.module.coord_pred.weight.clone()

    sampler = FastDenseSampler(model, precision="fp32", use_triton=False)
    assert torch.allclose(sampler.dense_net.orig.coord_pred.weight, ema_w)


def test_prepare_for_aimnet_chunked_respects_max_size_spread():
    mols = []
    for smi in ["[H][H]", "CCO", "CCCCCCCCCCCCCCCC"]:  # N=2, 9, 50
        m = Chem.AddHs(Chem.MolFromSmiles(smi))
        assert AllChem.EmbedMolecule(m, randomSeed=42) == 0
        mols.append(m)
    chunks, batches = prepare_for_aimnet_chunked(
        mols, device="cpu", chunked=True, min_chunk_size=64, max_size_spread=16
    )
    # N=2 and N=9 fit within spread 16; N=50 must be placed in its own chunk!
    assert len(chunks) == 2
    assert batches[0]["coord"].shape[1] == 9
    assert batches[1]["coord"].shape[1] == 50


def test_data_to_dense_graph_scatter_reduce_matches_coalesce_on_3ring_stereo():
    """Verify fast scatter_reduce_ edge builder matches legacy coalesce min/max on 3-ring stereo."""
    from torch_geometric.utils import coalesce, sort_edge_index

    data = _prepare_heterogeneous_data(["C[C@H]1O[C@@H]1C"])[0]
    for preserve in (False, True):
        g = data_to_dense_graph(data, mol_idx=0, preserve_stereo_edges=preserve)
        ei, ea = sort_edge_index(data.edge_index.long(), data.edge_attr.long(), sort_by_row=False)
        ei, ea = coalesce(ei, ea, reduce="max" if preserve else "min")
        expected = torch.zeros((g.n_atoms, g.n_atoms), dtype=torch.long)
        offdiag = ei[0] != ei[1]
        expected[ei[0, offdiag], ei[1, offdiag]] = ea[offdiag]
        assert torch.equal(g.edge_mat, expected)


def test_greedy_eager_packing_minimizes_padding_and_stores_unique_graphs():
    smiles = [
        "CCO",
        "CCCO",
        "CCCCO",
        "CC(=O)Oc1ccccc1C(=O)O",
        "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1",
    ]
    data_list = _prepare_heterogeneous_data(smiles)
    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data_list)]
    batches = pack_dense_batches(graphs, n_confs=10, edge_budget=187_500, use_buckets=False, max_size_spread=8)

    # Every batch must store only unique graphs (U << B when n_confs=10) and keep padding tiny.
    real_edges = sum(sum(n * (n - 1) for n in b.atom_counts) for b in batches)
    pad_edges = sum(b.batch_size * b.pad_size * (b.pad_size - 1) for b in batches)
    waste_pct = 100.0 * (1.0 - real_edges / pad_edges)
    assert waste_pct < 15.0
    assert any(b.unique_h_idx.shape[0] < b.batch_size for b in batches)
    assert sum(b.batch_size for b in batches) == len(smiles) * 10


def test_index_aware_stereo_handles_partially_specified_molecules():
    """Unspecified racemic centers in input SMILES must not cause false-negative stereo failures."""
    from megalodon.metrics.preserved_stereo import check_stereochemistry_match

    # 1 specified center [C@H] + 1 unspecified center C(C)Cl
    ref = Chem.AddHs(Chem.MolFromSmiles("C[C@H](O)C(C)Cl"))
    # Build two 3D conformers that both match the specified [C@H] center but differ at the unspecified center
    for smi_3d in ["C[C@H](O)[C@H](C)Cl", "C[C@H](O)[C@@H](C)Cl"]:
        gen = Chem.AddHs(Chem.MolFromSmiles(smi_3d))
        assert AllChem.EmbedMolecule(gen, randomSeed=42) == 0
        res = check_stereochemistry_match(
            gen, ref, allow_enantiomer_inversion=False, assign_mol_from_3d=True, assign_ref_from_3d=False
        )
        assert res is not None
        assert res["has_rs"] is True
        assert res["rs_total_centers"] == 1
        assert res["rs_match"] is True

    # Flipping the specified center must fail when allow_enantiomer_inversion=False
    flipped = Chem.AddHs(Chem.MolFromSmiles("C[C@@H](O)[C@H](C)Cl"))
    assert AllChem.EmbedMolecule(flipped, randomSeed=42) == 0
    res_flip = check_stereochemistry_match(
        flipped, ref, allow_enantiomer_inversion=False, assign_mol_from_3d=True, assign_ref_from_3d=False
    )
    assert res_flip is not None and res_flip["rs_match"] is False


def test_relax_conformers_cpu_smoke():
    from loqi.postprocess import relax_conformers

    mol = Chem.AddHs(Chem.MolFromSmiles("CCO"))
    assert AllChem.EmbedMolecule(mol, randomSeed=42) == 0
    relaxed, energies = relax_conformers([mol], fmax=0.1, max_nstep=15, batch_size=2, device="cpu")
    assert len(relaxed) == 1 and relaxed[0].GetNumConformers() == 1
    assert len(energies) == 1 and len(energies[0]) == 1 and np.isfinite(energies[0][0])


def _tiny_flow_model(device):
    from loqi.api import load_config

    cfg = load_config("loqi_flow.yaml")
    cfg.dynamics.model_args.num_layers = 1
    cfg.dynamics.model_args.invariant_node_feat_dim = 32
    cfg.dynamics.model_args.invariant_edge_feat_dim = 16
    cfg.dynamics.model_args.n_vector_features = 16
    cfg.dynamics.model_args.dist_size = 4
    cfg.dynamics.model_args.num_heads = 4
    return Graph3DInterpolantModel(
        loss_params=cfg.loss,
        optimizer_params=cfg.optimizer,
        lr_scheduler_params=cfg.lr_scheduler,
        dynamics_params=cfg.dynamics,
        interpolant_params=cfg.interpolant,
        sampling_params=cfg.sample,
        batch_preprocessor=BatchPreProcessor(False, 1.0),
    ).to(device).eval()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph replay")
def test_cuda_graph_shared_pool_and_lru_eviction():
    model = _tiny_flow_model("cuda")

    sampler = FastDenseSampler(model, precision="bf16", use_cuda_graphs=True, max_cuda_graphs=2)
    assert sampler._graph_pool is not None
    data = _prepare_heterogeneous_data(["CCO", "CC(=O)Oc1ccccc1C(=O)O", "COc1ccc2[nH]c(S(=O)Cc3ncc(C)c(OC)c3C)nc2c1"])
    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data)]
    for _ in range(4):
        sampler.sample_graphs(graphs, n_confs=1, timesteps=2)
    assert len(sampler._cuda_graphs) == 2
    assert sampler.graph_stats.captures == 2
    assert sampler.graph_stats.evictions == 0
    assert sampler.graph_stats.hits == 4
    assert sampler.graph_stats.fallbacks == 6
    assert sampler.graph_stats.misses == 8
    assert sampler.graph_stats.capture_seconds > 0
    for _ in range(5):
        sampler.sample_graphs(graphs[-1:], n_confs=1, timesteps=2)
    assert sampler.graph_stats.evictions == 1
    assert (1, 48) in sampler._cuda_graphs
    sampler.clear_cuda_graphs()
    assert len(sampler._cuda_graphs) == 0
    sampler.sample_graphs(graphs[-1:], n_confs=1, timesteps=2)
    assert len(sampler._cuda_graphs) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for graph replay")
def test_throughput_compacts_on_first_call_and_reuses_or_evicts_graphs():
    model = _tiny_flow_model("cuda")
    sampler = FastDenseSampler(model, throughput=True, max_cuda_graphs=1)
    eager = FastDenseSampler(model, throughput=True, use_cuda_graphs=False)
    data = _prepare_heterogeneous_data(["CCO", "C[C@H](O)F", "CC(=O)Oc1ccccc1C(=O)O"])
    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data)]
    for first, count, solver in [(0, 1, "euler"), (1, 1, "heun"), (0, 2, "euler")]:
        selected = [graphs[first], graphs[2]]
        kwargs = dict(n_confs=[count, 2], timesteps=2 + first, solver=solver)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(42)
            expected = eager.sample_graphs(selected, **kwargs)
            torch.cuda.manual_seed(42)
            actual = sampler.sample_graphs(selected, **kwargs)
        assert list(sampler._cuda_graphs) == [(count + 2, 21)]
        for idx in (first, 2):
            np.testing.assert_array_equal(actual[idx], expected[idx])
    assert sampler.graph_stats.captures == 2
    assert sampler.graph_stats.fallbacks == 0
    assert sampler.graph_stats.hits == sampler.graph_stats.evictions == 1


@pytest.mark.parametrize("index", [0, 1])
def test_replay_refreshes_static_inputs_after_molecule_change(index):
    if torch.cuda.device_count() <= index:
        pytest.skip("Requested CUDA device unavailable")
    original = torch.cuda.current_device()
    device = torch.device("cuda", index)
    model = _tiny_flow_model(device)
    sampler = FastDenseSampler(model, use_cuda_graphs=True)
    eager = FastDenseSampler(model)
    # Distinct molecules, masks and atom counts share one (B, N_pad) key.
    for i, smi in enumerate(("CCO", "CCO", "C[C@H](O)F", "CCC", "CCO")):
        g = data_to_dense_graph(_prepare_heterogeneous_data([smi])[0], mol_idx=0)
        batch = pack_dense_batches([g], 2, use_buckets=True)[0]
        torch.manual_seed(42)
        reference = eager.sample_batch(batch, timesteps=3, solver="heun")
        torch.manual_seed(42)
        with torch.inference_mode(i == 1):  # Capture under inference mode and reuse outside it.
            result = sampler.sample_batch(batch, timesteps=3, solver="heun")
        np.testing.assert_allclose(result, reference, atol=1e-5, rtol=0)
        assert torch.cuda.current_device() == original
    assert sampler.graph_stats.captures == 1
    assert sampler.graph_stats.hits == 3
