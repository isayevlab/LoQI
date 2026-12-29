"""CPU controls for the opt-in compact GPU batch layout."""

import random

import pytest
import torch

from loqi.fast_inference import DEFAULT_EDGE_BUDGET, DenseMolGraph, pack_dense_batches


def _graphs(sizes):
    return [
        DenseMolGraph(i, n, torch.arange(n), torch.full((n,), i), torch.eye(n, dtype=torch.long) * (i + 1))
        for i, n in enumerate(sizes)
    ]


def _pairs(batches):
    return sum(b.batch_size * b.pad_size**2 for b in batches)


def _layout(batches):
    return [(b.batch_size, b.pad_size) for b in batches]


@pytest.mark.parametrize("buckets", [False, True])
def test_compact_combines_small_batches_without_losing_replicas_or_changing_order(buckets):
    graphs = _graphs([43, 9, 21, 21, 42])
    counts = [1, 2, 1, 1, 0]
    original = pack_dense_batches(graphs, counts, use_buckets=buckets)
    assert _layout(original) == ([(2, 16), (2, 24), (1, 48)] if buckets else [(2, 9), (2, 21), (1, 43)])
    state = torch.get_rng_state()
    (batch,) = pack_dense_batches(graphs, counts, use_buckets=buckets, compact=True)
    assert torch.equal(state, torch.get_rng_state())
    assert batch.mol_indices == [1, 1, 2, 3, 0]
    assert batch.replica_indices.tolist() == [0, 0, 1, 2, 3]
    assert batch.n_nodes.tolist() == batch.atom_counts == [9, 9, 21, 21, 43]
    assert batch.pad_size == (48 if buckets else 43)
    for row, idx in enumerate(batch.mol_indices):
        g = graphs[idx]
        n = g.n_atoms
        assert torch.equal(batch.h_idx[row, :n], g.h_idx)
        assert torch.equal(batch.charge_idx[row, :n], g.charge_idx)
        assert torch.equal(batch.edge_mat[row, :n, :n], g.edge_mat)
        assert batch.node_mask[row].sum() == n
        assert batch.pair_mask[row].sum() == n * (n - 1)


@pytest.mark.parametrize("buckets", [False, True])
def test_compact_preserves_efficient_and_distant_shapes(buckets):
    for sizes, counts in [
        ([18, 21, 21, 24], 4),
        ([51, 54, 54, 56], 4),
        ([48] * 14, 20),
        ([8, 192], 1),
    ]:
        graphs = _graphs(sizes)
        original = pack_dense_batches(graphs, counts, use_buckets=buckets)
        compact = pack_dense_batches(graphs, counts, use_buckets=buckets, compact=True)
        assert _layout(compact) == _layout(original)
        assert [b.mol_indices for b in compact] == [b.mol_indices for b in original]


@pytest.mark.parametrize("buckets", [False, True])
@pytest.mark.parametrize("budget", [8192, DEFAULT_EDGE_BUDGET])
def test_compact_library_honors_budget_counts_and_work_bound(buckets, budget):
    rng = random.Random(42)
    graphs = _graphs([rng.randint(2, 80) for _ in range(128)])
    counts = [rng.randint(0, 6) for _ in graphs]
    kwargs = dict(edge_budget=budget, use_buckets=buckets)
    original = pack_dense_batches(graphs, counts, **kwargs)
    compact = pack_dense_batches(graphs, counts, compact=True, **kwargs)
    assert all(b.batch_size * b.pad_size**2 <= budget for b in compact)
    expected = [g.mol_idx for g in sorted(graphs, key=lambda g: g.n_atoms) for _ in range(counts[g.mol_idx])]
    assert [i for b in compact for i in b.mol_indices] == expected
    assert len(compact) <= len(original)
    assert _pairs(compact) - _pairs(original) <= (len(original) - len(compact)) * 20_000


def test_compact_merges_small_mixed_panel_but_not_its_full_replicates():
    graphs = _graphs([54, 56, 96])
    assert _layout(pack_dense_batches(graphs, [1, 2, 1], compact=True, use_buckets=False)) == [(4, 96)]
    assert _layout(pack_dense_batches(graphs, [2, 4, 2], compact=True, use_buckets=False)) == [(6, 56), (2, 96)]


def test_compact_reduces_shape_churn_on_sparse_library():
    graphs = _graphs([11, 20, 29, 38, 47, 53, 62, 71, 77])
    assert len(pack_dense_batches(graphs, 2, use_buckets=True)) == 9
    assert _layout(pack_dense_batches(graphs, 2, compact=True, use_buckets=False)) == [(12, 53), (6, 77)]


def test_compact_custom_buckets_reject_oversize_and_obey_tight_budget():
    graphs = _graphs([5, 18])
    kwargs = dict(compact=True, bucket_sizes=(8, 20))
    with pytest.raises(ValueError, match="edge budget"):
        pack_dense_batches(graphs, 1, edge_budget=399, **kwargs)
    assert _layout(pack_dense_batches(graphs, 1, edge_budget=799, **kwargs)) == [(1, 8), (1, 20)]
    assert _layout(pack_dense_batches(graphs, 1, edge_budget=800, **kwargs)) == [(2, 20)]
