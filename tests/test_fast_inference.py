"""Unit tests for FastDenseMegaFNV3Conf, heterogeneous multi-SMILES batching, and AIMNet2 bucketing."""

from __future__ import annotations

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
    data_to_dense_graph,
    pack_dense_batches,
)
from megalodon.data.batch_preprocessor import BatchPreProcessor
from megalodon.dynamics.fast_fn_model import FastDenseMegaFNV3Conf
from megalodon.dynamics.fn_model import MegaFNV3Conf
from megalodon.metrics.molecule_metrics_aimnet2 import prepare_for_aimnet_chunked
from megalodon.models.module import Graph3DInterpolantModel


def _make_tiny_megav3conf():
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
        scale_dist_features=4,
        dist_size=4,
        prune_edges=False,
    ).eval()


def _prepare_heterogeneous_data(smiles_list: list[str]):
    with featurize.legacy_stereo_perception():
        mols = [featurize.prepare_molecule(smi, add_hs=True)[0] for smi in smiles_list]
        return featurize.mols_to_data_list(mols, 1, use_3d_input=False, use_stereo_bonds=True)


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
        assert B == 1 or B * N_pad * N_pad <= 1500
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
