"""Compare the CUDA inference kernels with the unfused BF16 operations on identical inputs."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from loqi import DEFAULT_MODEL, MODELS, featurize, load_model
from loqi.fast_inference import data_to_dense_graph, pack_dense_batches
from loqi.registry import default_cache_dir, sha256sum
from megalodon.dynamics.fast_fn_model import FastDenseMegaFNV3Conf, dense_kernels
from megalodon.dynamics.fn_model import MegaFNV3Conf

pytestmark = pytest.mark.skipif(
    dense_kernels is None
    or not torch.cuda.is_available()
    or not torch.cuda.is_bf16_supported(including_emulation=False),
    reason="Requires Triton and native CUDA BF16",
)


def test_message_activation_all_finite_bf16_values():
    # Cover both normal and subnormal SiLU inputs, including the sign of underflowed zeros.
    x = torch.arange(65536, device="cuda").to(torch.int16).view(torch.bfloat16).view(1, 16, 16, 256)
    zeros = x.new_zeros((1, 16, 256))
    ref = F.silu(x + zeros.unsqueeze(2) + zeros.unsqueeze(1))
    result = dense_kernels.message_activation(x, zeros, zeros)
    valid = torch.isfinite(x)
    assert torch.equal(result.view(torch.int16)[valid], ref.view(torch.int16)[valid])


def test_pair_operations_preserve_rounding_and_masks():
    gen = torch.Generator(device="cuda").manual_seed(123)

    def rand(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen)

    b, n, c, d = 3, 29, 64, 16
    pos = rand(b, n, 3, d)
    pos[0, 1:] = 0
    a, z = pos.unsqueeze(2), pos.unsqueeze(1)
    diff = a - z
    radial = (diff * diff).sum(dim=3)
    norm = pos.float().square().sum(dim=2).clamp(min=1e-6).sqrt().bfloat16()
    full = torch.cat(
        [radial, (a * z).sum(3), norm[:, :, None].expand_as(radial), norm[:, None].expand_as(radial)], dim=-1
    )
    assert torch.equal(dense_kernels.distances(pos, full=False), radial)
    assert torch.equal(dense_kernels.distances(pos, full=True), full)

    edge, src, tgt = rand(b, n, n, c), rand(b, n, c), rand(b, n, c)
    time = rand(1, c).expand(b, -1)
    ref = F.silu(edge + tgt[:, None] + src[:, :, None] + time[:, None, None])
    assert torch.equal(dense_kernels.message_activation(edge, src, tgt, time), ref)
    mask = torch.rand((b, n, n, 1), device="cuda", generator=gen) > 0.25
    gate = rand(b, 1, 1, c * 6).chunk(6, dim=-1)[2]
    for update, delta in [(src, src[:, :, None] + src[:, None]), (edge, edge)]:
        ref = (edge + gate * delta) * mask
        assert torch.equal(dense_kernels.gated_residual(edge, update, gate, mask.float()), ref)
    nodes = mask[:, :, 0]
    ref = (src + gate[:, 0] * tgt) * nodes
    assert torch.equal(dense_kernels.gated_residual(src, tgt, gate[:, 0], nodes.contiguous()), ref)


@pytest.mark.parametrize("n", [1, 24, 63, 64, 95, 128])
def test_neighbor_mean_matches_strided_bf16_reduction(n):
    gen = torch.Generator(device="cuda").manual_seed(19)
    # A broad dynamic range exposes even small differences in accumulation order.
    x = torch.randn((4, n, n, 256), device="cuda", generator=gen)
    x = (x * torch.exp2(torch.randn(x.shape, device="cuda", generator=gen) * 8)).bfloat16()
    mask = (torch.rand((4, n, n, 1), device="cuda", generator=gen) > 0.2).bfloat16()
    mask[0] = 0
    inv = torch.rand((4, 1, 1), device="cuda", generator=gen).bfloat16()
    assert torch.equal(dense_kernels.neighbor_mean(x, mask, inv), (x * mask).sum(2) * inv)


@pytest.mark.parametrize("shape", [(4, 37, 2048), (4, 37, 37, 128)])
def test_swiglu_matches_node_and_edge_activations_without_mutation(shape):
    gen = torch.Generator(device="cuda").manual_seed(123)
    values = torch.randn(shape, device="cuda", generator=gen, dtype=torch.bfloat16)
    original = values.clone()
    gate, x = original.chunk(2, dim=-1)
    assert torch.equal(dense_kernels.swiglu(values), F.silu(gate) * x)
    assert torch.equal(values, original)


def test_vector_norm_matches_mixed_sizes_without_mutation():
    gen = torch.Generator(device="cuda").manual_seed(123)
    counts = torch.tensor([1, 2, 15, 37], device="cuda")
    mask = (torch.arange(37, device="cuda")[None, :] < counts[:, None])[:, :, None, None].float()
    inv = counts.float().reciprocal().view(4, 1, 1, 1)
    pos = torch.randn((4, 37, 3, 64), device="cuda", generator=gen, dtype=torch.bfloat16) * mask.bfloat16()
    weight = torch.randn((1, 1, 64), device="cuda", generator=gen)
    original = pos.clone()
    x = pos.float()
    centered = (x - x.sum(1, keepdim=True) * inv) * mask
    mean = (torch.linalg.norm(centered, dim=2, keepdim=True) * mask).sum(1, keepdim=True) * inv
    ref = (weight.unsqueeze(0) * centered / (mean + 1e-5) * mask).bfloat16()
    result = dense_kernels.vector_norm(pos, mask, inv, weight, 1e-5)
    assert torch.equal(result, ref)
    assert torch.count_nonzero(result[0]) == 0
    assert torch.equal(pos, original)


def test_graph_norm_preserves_fp32_moments_and_strided_qkv():
    b, n, c = 16, 24, 256
    gen = torch.Generator(device="cuda").manual_seed(123)
    mask = (torch.arange(n, device="cuda")[None, :] <= torch.arange(b, device="cuda")[:, None]).unsqueeze(-1)
    inv = (mask.sum((1, 2), keepdim=True).float() * c).reciprocal()
    qkv = torch.randn((b, n, 3 * c), device="cuda", generator=gen).bfloat16()
    q, k, _ = qkv.chunk(3, dim=-1)
    args = (None, None, 1e-6, mask.float(), inv)
    refs = [FastDenseMegaFNV3Conf._ln_nodes(y, *args) for y in (q, k)]
    assert torch.equal(dense_kernels.graph_norm(q, *args), refs[0])
    assert torch.equal(dense_kernels.graph_norm(qkv, *args, joint_qk=True), torch.cat(refs))

    pair = (mask[:, :, None] & mask[:, None]) & ~torch.eye(n, device="cuda", dtype=torch.bool)[None, :, :, None]
    edge = torch.randn((b, n, n, 64), device="cuda", generator=gen).bfloat16()
    inv = (64 * pair.sum((1, 2, 3), keepdim=True).clamp(min=1).float()).reciprocal()
    shift, scale = torch.randn((1, 1, 1, 128), device="cuda", generator=gen).bfloat16().expand(b, 1, 1, -1).chunk(2, -1)
    args = (None, None, 1e-6, pair.float(), inv)
    ref = (FastDenseMegaFNV3Conf._ln_edges(edge, *args) * (1 + scale) + shift) * pair
    assert torch.equal(dense_kernels.graph_norm(edge, *args, scale, shift), ref)


@torch.no_grad()
def test_compiled_model_keeps_the_original_operator_path(monkeypatch):
    # Use Dynamo's eager backend to exercise full-graph tracing without an Inductor build.
    source = MegaFNV3Conf(
        num_layers=1,
        invariant_node_feat_dim=32,
        invariant_edge_feat_dim=16,
        num_heads=4,
        n_vector_features=16,
    ).cuda()
    net = FastDenseMegaFNV3Conf(source, compute_dtype=torch.bfloat16).cuda()
    gen = torch.Generator(device="cuda").manual_seed(123)
    nodes = torch.ones((2, 16), dtype=torch.bool, device="cuda")
    pairs = ~torch.eye(16, dtype=torch.bool, device="cuda")[None, :, :, None].repeat(2, 1, 1, 1)
    args = (
        torch.randn((2, 16, 3), device="cuda", generator=gen),
        torch.randn((2, 16, 32), device="cuda", generator=gen).bfloat16(),
        torch.randn((2, 16, 16, 16), device="cuda", generator=gen).bfloat16() * pairs,
        torch.tensor([0.2, 0.7], device="cuda"),
        nodes, pairs, nodes.sum(1),
    )
    net.fuse_kernels = False
    reference = net(*args)
    net.fuse_kernels = True
    monkeypatch.setattr(dense_kernels, "distances", lambda *a, **kw: pytest.fail("Traced an eager-only kernel"))
    compiled = torch.compile(net, backend="eager", fullgraph=True, dynamic=True)
    assert torch.equal(compiled(*args), reference)


@pytest.mark.slow
@torch.no_grad()
def test_real_weight_bf16_velocity_and_sampler_are_unchanged():
    path = default_cache_dir() / f"{DEFAULT_MODEL}.ckpt"
    if not path.is_file() or sha256sum(path) != MODELS[DEFAULT_MODEL].sha256:
        pytest.skip("Requires verified flow weights")
    sampler = load_model(device="cuda").get_fast_sampler(precision="bf16")
    net = sampler.dense_net
    assert net.fuse_kernels
    smiles = ["[Cl-]", "CCO", "CC(=O)Oc1ccccc1C(=O)O", "C[C@H](O)CCCCCCCCCCCCCCC"]
    data = featurize.mols_to_data_list([featurize.prepare_molecule(s)[0] for s in smiles])
    graphs = [data_to_dense_graph(d, mol_idx=i) for i, d in enumerate(data)]
    (batch,) = pack_dense_batches(graphs, 4, bucket_sizes=(56,))
    nodes, pairs = batch.node_mask.cuda(), batch.pair_mask.cuda()
    h = torch.cat([F.one_hot(batch.h_idx, 17), F.one_hot(batch.charge_idx, 6)], dim=-1).float().cuda()
    e = F.one_hot(batch.edge_mat, 9).float().cuda()
    h, e = net.embed_static(h, e, nodes, pairs)
    gen = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn((16, 56, 3), generator=gen, device="cuda") * nodes.unsqueeze(-1)
    t = torch.linspace(0.1, 0.9, 16, device="cuda")
    args = (x, h, e, t, nodes, pairs, batch.n_nodes.cuda())

    def run(fused):
        net.fuse_kernels = fused
        velocity = net(*args)
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.cuda.manual_seed(42)
            coords = sampler.sample_batch(batch, timesteps=8)
        return velocity, torch.cat([torch.from_numpy(v) for v in coords])

    reference, xyz_ref = run(False)
    velocity, xyz = run(True)
    assert torch.isfinite(velocity).all() and torch.count_nonzero(velocity[~nodes]) == 0
    assert torch.equal(velocity, reference)
    assert torch.equal(xyz, xyz_ref)
