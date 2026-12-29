"""Fast dense conformer batching and GPU inference engine for LoQI.

Supports both single-molecule conformer ensembles and heterogeneous batches of
arbitrary SMILES with different atom counts via masked padded size buckets,
greedy eager window packing, GPU unique-graph replication, shared CUDA Graph
memory pools, and dynamic-batch torch.compile.
"""

from __future__ import annotations

import os
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

from loqi.defaults import DEFAULT_MAX_CUDA_GRAPHS
from megalodon.dynamics.fast_fn_model import FastDenseMegaFNV3Conf, resolve_precision
from megalodon.dynamics.fn_model import MegaFNV3Conf

# Tighter size-bucket grid (especially for N > 64 where O(N^2) padding waste hurts most).
DEFAULT_SIZE_BUCKETS: tuple[int, ...] = (
    16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 128, 144, 160, 192, 256,
)
# L2-cache-friendly default edge budget (~75 molecules at N=50 / batch_atoms=3750).
# Empirically 24%-92% faster and ~2x lower VRAM than 375k on heterogeneous libraries.
DEFAULT_EDGE_BUDGET: int = 187_500
DEFAULT_EAGER_MAX_SIZE_SPREAD: int = 8


@dataclass(frozen=True)
class DenseMolGraph:
    """Compact per-molecule graph representation built once per unique molecule."""

    mol_idx: int
    n_atoms: int
    h_idx: torch.Tensor       # [N] long
    charge_idx: torch.Tensor  # [N] long (shifted by +charge_offset)
    edge_mat: torch.Tensor    # [N, N] long (0=non-bond, 1-4=bonds, 5-8=stereo)


@dataclass(frozen=True)
class DenseBatch:
    """Padded dense batch storing only unique molecules + replica indices for GPU expansion.

    Preserves backward-compatible ``h_idx``, ``charge_idx``, ``edge_mat``, ``node_mask``,
    and ``pair_mask`` properties for callers inspecting expanded `[B, N_pad, ...]` tensors.
    """

    unique_h_idx: torch.Tensor       # [U, N_pad] long
    unique_charge_idx: torch.Tensor  # [U, N_pad] long
    unique_edge_mat: torch.Tensor    # [U, N_pad, N_pad] long
    unique_node_mask: torch.Tensor   # [U, N_pad] bool
    replica_indices: torch.Tensor    # [B] long -> indices into [0..U-1]
    n_nodes: torch.Tensor            # [B] int32
    mol_indices: list[int]           # length B: original unique molecule index
    atom_counts: list[int]           # length B: actual atom count per item

    @property
    def batch_size(self) -> int:
        return int(self.replica_indices.shape[0])

    @property
    def pad_size(self) -> int:
        return int(self.unique_h_idx.shape[1])

    @property
    def h_idx(self) -> torch.Tensor:
        return self.unique_h_idx[self.replica_indices]

    @property
    def charge_idx(self) -> torch.Tensor:
        return self.unique_charge_idx[self.replica_indices]

    @property
    def edge_mat(self) -> torch.Tensor:
        return self.unique_edge_mat[self.replica_indices]

    @property
    def node_mask(self) -> torch.Tensor:
        return self.unique_node_mask[self.replica_indices]

    @property
    def pair_mask(self) -> torch.Tensor:
        nm = self.node_mask
        n_pad = nm.shape[1]
        offdiag = ~torch.eye(n_pad, dtype=torch.bool, device=nm.device).unsqueeze(0)
        return (nm.unsqueeze(2) & nm.unsqueeze(1) & offdiag).unsqueeze(-1)


def pick_bucket_size(n_atoms: int, buckets: tuple[int, ...] = DEFAULT_SIZE_BUCKETS) -> int:
    """Select the smallest bucket >= n_atoms, rounding up to multiples of 8 above the grid."""
    for b in buckets:
        if n_atoms <= b:
            return b
    return ((n_atoms + 7) // 8) * 8


def validate_dense_size(
    n_atoms: int,
    *,
    edge_budget: int,
    use_buckets: bool,
    bucket_sizes: tuple[int, ...] = DEFAULT_SIZE_BUCKETS,
) -> None:
    """Reject even a single graph if its padded square exceeds the requested budget."""
    width = pick_bucket_size(n_atoms, bucket_sizes) if use_buckets else n_atoms
    if width * width > edge_budget:
        raise ValueError(
            f"Dense graph with {n_atoms} atoms (padded to {width}) needs {width * width} pairs, "
            f"exceeding the edge budget of {edge_budget}. Increase batch_atoms if memory permits."
        )


def data_to_dense_graph(
    data: Data,
    *,
    mol_idx: int,
    charge_offset: int = 2,
    preserve_stereo_edges: bool = False,
    edge_budget: int = DEFAULT_EDGE_BUDGET,
    use_buckets: bool = False,
) -> DenseMolGraph:
    """Convert a PyG Data object to a compact DenseMolGraph matching BatchPreProcessor coalescing.

    Uses a single vectorized ``scatter_reduce_`` op (amin/amax) instead of
    ``sort_edge_index`` + ``coalesce`` for ~10-20x faster CPU packing.
    """
    n_atoms = int(data.x.shape[0])
    validate_dense_size(n_atoms, edge_budget=edge_budget, use_buckets=use_buckets)
    h_idx = data.x.to(dtype=torch.long).contiguous()
    charge_idx = (data.charges.to(dtype=torch.long) + int(charge_offset)).contiguous()
    edge_mat = torch.zeros((n_atoms, n_atoms), dtype=torch.long)

    if data.edge_index.numel() > 0:
        src = data.edge_index[0].to(dtype=torch.long)
        tgt = data.edge_index[1].to(dtype=torch.long)
        ea = data.edge_attr.to(dtype=torch.long)
        offdiag = src != tgt
        if offdiag.any():
            flat_idx = src[offdiag] * n_atoms + tgt[offdiag]
            reduce_op = "amax" if preserve_stereo_edges else "amin"
            edge_mat.view(-1).scatter_reduce_(0, flat_idx, ea[offdiag], reduce=reduce_op, include_self=False)

    return DenseMolGraph(
        mol_idx=int(mol_idx),
        n_atoms=n_atoms,
        h_idx=h_idx,
        charge_idx=charge_idx,
        edge_mat=edge_mat,
    )


_Entries = list[tuple[DenseMolGraph, int]]
_Chunk = tuple[_Entries, int, int]  # entries, replica count, padded width


def _build_dense_batch(chunk_entries: _Entries, actual_pad: int) -> DenseBatch:
    """Assemble a DenseBatch storing only unique molecules + replica indices."""
    U = len(chunk_entries)
    # Entries are size-sorted. When even the smallest graph fills the width,
    # stack once per tensor rather than assigning every row in Python.
    if chunk_entries[0][0].n_atoms == actual_pad:
        unique_h_idx = torch.stack([g.h_idx for g, _ in chunk_entries]).long()
        unique_charge_idx = torch.stack([g.charge_idx for g, _ in chunk_entries]).long()
        unique_edge_mat = torch.stack([g.edge_mat for g, _ in chunk_entries]).long()
        unique_node_mask = torch.ones((U, actual_pad), dtype=torch.bool)
    else:
        # Pad directly into host buffers. NumPy slice copies avoid dispatching
        # several PyTorch operations per row. from_numpy shares the buffers.
        h = np.zeros((U, actual_pad), dtype=np.int64)
        charges = np.zeros_like(h)
        edges = np.zeros((U, actual_pad, actual_pad), dtype=np.int64)
        mask = np.zeros((U, actual_pad), dtype=np.bool_)
        for i, (g, _) in enumerate(chunk_entries):
            n = g.n_atoms
            h[i, :n] = g.h_idx.numpy(force=True)
            charges[i, :n] = g.charge_idx.numpy(force=True)
            edges[i, :n, :n] = g.edge_mat.numpy(force=True)
            mask[i, :n] = True
        unique_h_idx = torch.from_numpy(h)
        unique_charge_idx = torch.from_numpy(charges)
        unique_edge_mat = torch.from_numpy(edges)
        unique_node_mask = torch.from_numpy(mask)

    replica_list: list[int] = []
    mol_indices: list[int] = []
    atom_counts: list[int] = []

    for u_idx, (g, rep_count) in enumerate(chunk_entries):
        replica_list.extend([u_idx] * rep_count)
        mol_indices.extend([g.mol_idx] * rep_count)
        atom_counts.extend([g.n_atoms] * rep_count)

    return DenseBatch(
        unique_h_idx=unique_h_idx,
        unique_charge_idx=unique_charge_idx,
        unique_edge_mat=unique_edge_mat,
        unique_node_mask=unique_node_mask,
        replica_indices=torch.tensor(replica_list, dtype=torch.long),
        n_nodes=torch.tensor(atom_counts, dtype=torch.int32),
        mol_indices=mol_indices,
        atom_counts=atom_counts,
    )


def _batch_cost(pairs: int) -> int:
    # Approximate GPU latency in equivalent padded pairs. Launch overhead
    # dominates short requests. Beyond 40k pairs, work scales more steeply.
    return 20_000 + pairs + max(0, pairs - 40_000) // 2


def _compact_chunks(chunks: list[_Chunk], budget: int) -> list[_Chunk]:
    """Find the least-cost contiguous merges without changing replica order."""
    # Dynamic programming over existing batches, never over individual replicas.
    # Full batches terminate the backward search immediately.
    costs = [0]
    starts = []
    for end, (_, count, width) in enumerate(chunks):
        square = width * width
        cost = costs[-1] + _batch_cost(count * square)
        first = end
        for start in range(end - 1, -1, -1):
            count += chunks[start][1]
            pairs = count * square
            if pairs > budget:
                break
            candidate = costs[start] + _batch_cost(pairs)
            if candidate < cost:
                cost, first = candidate, start
        costs.append(cost)
        starts.append(first)

    merged = []
    stop = len(chunks)
    while stop:
        start = starts[stop - 1]
        if start == stop - 1:
            merged.append(chunks[start])
        else:
            entries = []
            count = 0
            for group, size, _ in chunks[start:stop]:
                entries.extend(group)
                count += size
            merged.append((entries, count, chunks[stop - 1][2]))
        stop = start
    merged.reverse()
    return merged


def pack_dense_batches(
    unique_graphs: Sequence[DenseMolGraph],
    n_confs: int | Sequence[int],
    *,
    edge_budget: int = DEFAULT_EDGE_BUDGET,
    use_buckets: bool = True,
    bucket_sizes: tuple[int, ...] = DEFAULT_SIZE_BUCKETS,
    max_size_spread: int = DEFAULT_EAGER_MAX_SIZE_SPREAD,
    compact: bool = False,
) -> list[DenseBatch]:
    """Pack heterogeneous molecules and their conformer replicas into tight dense batches.

    - When ``use_buckets=True`` (compiled / CUDA Graph mode), molecules are grouped into
      fixed ``bucket_sizes`` so compiled kernels and graph pools are maximally reused.
    - When ``use_buckets=False`` (eager mode), uses greedy sliding-window packing along
      the sorted molecule list bounded by ``edge_budget`` and ``max_size_spread`` for
      minimal edge padding waste (<3% on diverse ChEMBL libraries).
    - With ``compact=True`` adjacent batches can share the larger width, even across
      size windows, when the estimated launch savings outweigh extra padded work.
      This retains the pair budget and replica order but can change seeded draws
      because the sampler generates noise for the padded batch shape.
    - Replicas of the same molecule are stored once per batch and expanded on GPU.
    """
    if not unique_graphs:
        return []
    if isinstance(n_confs, int):
        counts = [int(n_confs)] * len(unique_graphs)
    else:
        counts = [int(c) for c in n_confs]
        if len(counts) != len(unique_graphs):
            raise ValueError("n_confs sequence length must match unique_graphs length.")

    sorted_pairs = sorted(
        [(g, c) for g, c in zip(unique_graphs, counts, strict=True) if c > 0 and g.n_atoms > 0],
        key=lambda pair: (pair[0].n_atoms, pair[0].mol_idx),
    )
    if not sorted_pairs:
        return []

    budget = int(edge_budget)
    validate_dense_size(
        sorted_pairs[-1][0].n_atoms, edge_budget=budget, use_buckets=use_buckets, bucket_sizes=bucket_sizes
    )
    # Widths are nondecreasing in both modes. A fixed bucket is a window
    # whose allowable width spread is zero.
    spread = 0 if use_buckets else max_size_spread
    chunks: list[_Chunk] = []
    entries: _Entries = []
    used = min_width = prev_width = 0
    for graph, remaining in sorted_pairs:
        width = pick_bucket_size(graph.n_atoms, bucket_sizes) if use_buckets else graph.n_atoms
        capacity = budget // (width * width)
        if used and (width - min_width > spread or used >= capacity):
            chunks.append((entries, used, prev_width))
            entries, used = [], 0
        while remaining:
            if not used:
                min_width = width
            take = min(remaining, capacity - used)
            entries.append((graph, take))
            used += take
            remaining -= take
            if used == capacity:
                chunks.append((entries, used, width))
                entries, used = [], 0
        prev_width = width
    if used:
        chunks.append((entries, used, prev_width))

    if compact and len(chunks) > 1:
        chunks = _compact_chunks(chunks, budget)
    return [_build_dense_batch(entries, width) for entries, _, width in chunks]


def _unwrap_eval_module(wrapper):
    """Return the active eval-mode module (EMA weights when enabled, else base model)."""
    if getattr(wrapper, "ema", False) and hasattr(wrapper, "ema_model"):
        ema_mod = wrapper.ema_model
        return ema_mod.module if hasattr(ema_mod, "module") else ema_mod
    return wrapper.model if hasattr(wrapper, "model") else wrapper


def can_use_fast_dense_engine(model) -> bool:
    """Dense kernels implement four distance features and all off-diagonal pairs."""
    if model is None or not hasattr(model, "dynamics"):
        return False
    dyn = _unwrap_eval_module(model.dynamics)
    if not isinstance(dyn, MegaFNV3Conf) or dyn.scale_dist_features != 4:
        return False
    if any(layer.prune_edges for layer in dyn.egnn_layers):
        return False
    if not hasattr(model, "interpolants") or "x" not in model.interpolants or model.interpolants["x"] is None:
        return False
    return True


@dataclass
class GraphStats:
    """Cumulative batch counts. A miss triggers either a capture or an eager fallback."""

    hits: int = 0
    misses: int = 0
    captures: int = 0
    evictions: int = 0
    fallbacks: int = 0
    capture_seconds: float = 0.0


@dataclass
class _CapturedStep:
    graph: torch.cuda.CUDAGraph
    inputs: dict[str, torch.Tensor]
    output: torch.Tensor
    last_use: int

    def replay(self, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        self.inputs["X"].copy_(x)
        self.inputs["t_norm"].copy_(t)
        self.graph.replay()
        # Heun and self-conditioning can both need the previous prediction.
        return self.output.clone()


class FastDenseSampler:
    """High-throughput dense sampler wrapping a loaded Graph3DInterpolantModel (MegaFNV3Conf)."""

    def __init__(
        self,
        model,
        *,
        precision: str = "auto",
        compile_model: bool = False,
        compile_mode: str = "default",
        compile_dynamic: bool = True,
        use_cuda_graphs: bool | None = None,
        max_cuda_graphs: int = DEFAULT_MAX_CUDA_GRAPHS,
        use_triton: bool = True,
        scale_coords: float = 1.0,
        throughput: bool = False,
    ):
        if not can_use_fast_dense_engine(model):
            raise ValueError("The dense engine requires a full-edge MegaFNV3Conf with scale_dist_features=4.")
        self.pl_model = model
        self.device = model.device
        self.scale_coords = float(scale_coords)
        self.precision = precision
        self.compute_dtype = resolve_precision(precision, self.device)
        self.compile_model = bool(compile_model and self.device.type == "cuda")
        self.throughput = bool(throughput and self.device.type == "cuda")
        if use_cuda_graphs is None:
            use_cuda_graphs = self.throughput
        if self.throughput and self.compile_model:
            raise ValueError("throughput=True is incompatible with compile_model=True.")
        self.compile_mode = compile_mode
        self.compile_dynamic = bool(compile_dynamic)
        if self.compile_model and use_cuda_graphs:
            warnings.warn(
                "compile_model=True takes precedence over use_cuda_graphs=True; disabling CUDA Graphs.",
                UserWarning,
                stacklevel=2,
            )
        self.use_cuda_graphs = bool(use_cuda_graphs and self.device.type == "cuda" and not self.compile_model)
        self.max_cuda_graphs = max(1, int(max_cuda_graphs))

        dyn = _unwrap_eval_module(model.dynamics)
        self.time_type = getattr(dyn, "time_type", "continuous")
        self.trained_timesteps = getattr(dyn, "timesteps", None)

        self.dense_net = FastDenseMegaFNV3Conf(
            dyn,
            compute_dtype=self.compute_dtype,
            use_triton=use_triton and self.device.type == "cuda",
        ).to(self.device).eval()

        # Optional self-conditioning module (EMA weights when enabled, e.g., v1.0 diffusion).
        self.sc_module = None
        if getattr(model, "self_conditioning_module", None) is not None:
            sc_src = _unwrap_eval_module(model.self_conditioning_module)
            self.sc_module = sc_src.to(self.device).eval()

        # Interpolant metadata
        self.x_interp = model.interpolants["x"]
        self.interpolant_params = model.interpolant_params
        self.sampling_params = model.sampling_params
        self.var_params = {p.variable_name: p for p in self.interpolant_params.variables}
        self.num_h_classes = int(self.var_params["h"].num_classes)
        self.num_charge_classes = int(self.var_params["charges"].num_classes)
        self.charge_offset = int(getattr(self.var_params["charges"], "offset", 2))
        self.num_edge_classes = int(self.var_params["edge_attr"].num_classes)

        # Configure persistent Inductor cache when compiling.
        # Default mode="default" + dynamic=True avoids private CUDA Graph pool leaks and
        # eliminates recompilations across arbitrary heterogeneous remainder batch sizes.
        self._compiled_fn = None
        if self.compile_model:
            cache_dir = Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", Path.home() / ".cache" / "loqi" / "inductor"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_dir))
            self._compiled_fn = torch.compile(
                self.dense_net,
                mode=self.compile_mode,
                dynamic=self.compile_dynamic,
            )

        self.graph_stats = GraphStats()
        self._cuda_graphs: OrderedDict[tuple[int, int], _CapturedStep] = OrderedDict()
        self._pending_shapes: OrderedDict[tuple[int, int], None] = OrderedDict()
        self._graph_pool = None
        self.clear_cuda_graphs()

    def clear_cuda_graphs(self) -> None:
        """Release all captured and pending shapes. Preserve lifetime statistics."""
        self._cuda_graphs.clear()
        self._pending_shapes.clear()
        if self.use_cuda_graphs:
            with torch.cuda.device(self.device):
                self._graph_pool = torch.cuda.graph_pool_handle()

    @staticmethod
    def _zero_com(x: torch.Tensor, node_mask_f: torch.Tensor, inv_n: torch.Tensor) -> torch.Tensor:
        x_m = x * node_mask_f
        return (x_m - x_m.sum(dim=1, keepdim=True) * inv_n) * node_mask_f

    def _admit_shape(self, key: tuple[int, int], now: int) -> bool:
        """Capture immediately for throughput. Otherwise protect active shapes from churn."""
        window = 2 * self.max_cuda_graphs
        if not self.throughput and key not in self._pending_shapes:
            self._pending_shapes[key] = None
            if len(self._pending_shapes) > window:
                self._pending_shapes.popitem(last=False)
            return False
        if len(self._cuda_graphs) >= self.max_cuda_graphs:
            oldest = next(iter(self._cuda_graphs.values()))
            if not self.throughput and now - oldest.last_use <= window:
                self._pending_shapes.move_to_end(key)
                return False
            self._cuda_graphs.popitem(last=False)
            self.graph_stats.evictions += 1
        self._pending_shapes.pop(key, None)
        return True

    # Cached buffers must remain writable on a later call outside inference_mode.
    @torch.inference_mode(False)
    @torch.no_grad()
    def _prepare_graph(
        self, x: torch.Tensor, t: torch.Tensor, **static: torch.Tensor
    ) -> _CapturedStep | None:
        """Bind embeddings and masks once per batch, including on a cache hit."""
        key = (int(x.shape[0]), int(x.shape[1]))
        stats = self.graph_stats
        now = stats.hits + stats.misses + 1
        entry = self._cuda_graphs.get(key)
        if entry is not None:
            stats.hits += 1
            entry.last_use = now
            self._cuda_graphs.move_to_end(key)
            for name, value in static.items():
                entry.inputs[name].copy_(value)
            return entry

        stats.misses += 1
        if not self._admit_shape(key, now):
            stats.fallbacks += 1
            return None

        started = time.perf_counter()
        inputs = {name: value.clone() for name, value in static.items()}
        inputs.update(X=x.clone(), t_norm=t.clone())
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                self.dense_net(**inputs)
        torch.cuda.current_stream(self.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, pool=self._graph_pool, stream=stream):
            output = self.dense_net(**inputs)
        stats.captures += 1
        stats.capture_seconds += time.perf_counter() - started
        entry = _CapturedStep(graph, inputs, output, now)
        self._cuda_graphs[key] = entry
        return entry

    def _apply_self_conditioning(
        self,
        x_t: torch.Tensor,
        prev_x_hat: torch.Tensor | None,
        node_mask_f: torch.Tensor,
    ) -> torch.Tensor:
        if self.sc_module is None or prev_x_hat is None:
            return x_t
        out = x_t
        for key, vec, eq_vec, clamp in zip(
            self.sc_module.keys,
            self.sc_module.vector_mask,
            getattr(self.sc_module, "equivariant_vector", [False] * len(self.sc_module.keys)),
            self.sc_module.clamps,
            strict=True,
        ):
            if key != "x" or not vec:
                continue
            x_cond = prev_x_hat
            if clamp[0] is not None or clamp[1] is not None:
                if eq_vec:
                    max_norm = max(abs(c) for c in clamp if c is not None)
                    norms = torch.linalg.norm(x_cond, dim=-1, keepdim=True).clamp(min=1e-8)
                    x_cond = x_cond * (max_norm / norms).clamp(max=1.0)
                else:
                    x_cond = torch.clamp(x_cond, min=clamp[0], max=clamp[1])
            stacked = torch.stack([out, x_cond], dim=-1)
            delta = self.sc_module.modules_dict[key](stacked)[..., 0]
            out = (out + delta) * node_mask_f
        return out

    @torch.no_grad()
    def sample_batch(
        self,
        batch: DenseBatch,
        *,
        timesteps: int = 25,
        solver: str = "euler",
    ) -> list[np.ndarray]:
        """Generate conformers for a DenseBatch and return a list of ``(N_b, 3)`` arrays."""
        if solver not in {"euler", "heun"}:
            raise ValueError(f"Unsupported solver {solver!r}; expected 'euler' or 'heun'.")
        timesteps = int(timesteps)
        if timesteps < 1:
            raise ValueError(f"timesteps must be at least 1, got {timesteps}.")
        is_diffusion = hasattr(self.x_interp, "diffusion_type")
        if is_diffusion:
            expected_steps = int(self.x_interp.timesteps)
            if timesteps != expected_steps:
                raise ValueError(
                    f"Discrete diffusion checkpoints require steps={expected_steps} (got {timesteps}); "
                    "use a flow-matching model such as 'loqi_flow_v1.1.0' for variable step counts."
                )

        # The current device selects the capture stream and the Triton launch device.
        with torch.cuda.device(self.device) if self.device.type == "cuda" else nullcontext():
            return self._sample_batch(batch, timesteps, solver, is_diffusion)

    def _sample_batch(
        self, batch: DenseBatch, timesteps: int, solver: str, is_diffusion: bool
    ) -> list[np.ndarray]:
        dev = self.device
        # Transfer only the U unique graphs to GPU, compute static embeddings once,
        # and expand replicas on GPU!
        u_h_idx = batch.unique_h_idx.to(dev, non_blocking=True)
        u_charge_idx = batch.unique_charge_idx.to(dev, non_blocking=True)
        u_edge_mat = batch.unique_edge_mat.to(dev, non_blocking=True)
        u_node_mask = batch.unique_node_mask.to(dev, non_blocking=True)
        rep_idx = batch.replica_indices.to(dev, non_blocking=True)
        n_nodes = batch.n_nodes.to(dev, non_blocking=True)

        U, N_pad = u_h_idx.shape
        B = int(rep_idx.shape[0])

        offdiag = ~torch.eye(N_pad, dtype=torch.bool, device=dev).unsqueeze(0)
        u_pair_mask = (u_node_mask.unsqueeze(2) & u_node_mask.unsqueeze(1) & offdiag).unsqueeze(-1)

        u_h_oh = torch.cat(
            [
                F.one_hot(u_h_idx, self.num_h_classes).float(),
                F.one_hot(u_charge_idx, self.num_charge_classes).float(),
            ],
            dim=-1,
        )
        u_e_oh = F.one_hot(u_edge_mat, self.num_edge_classes).float()
        u_H_emb, u_E_emb = self.dense_net.embed_static(u_h_oh, u_e_oh, u_node_mask, u_pair_mask)

        # Compare the original host indices, avoiding a blocking GPU scalar read.
        indices = batch.replica_indices
        if U == B and indices.device.type == "cpu" and torch.equal(indices, torch.arange(B, device="cpu")):
            H_emb = u_H_emb
            E_emb = u_E_emb
            node_mask = u_node_mask
            pair_mask = u_pair_mask
        else:
            H_emb = u_H_emb.index_select(0, rep_idx)
            E_emb = u_E_emb.index_select(0, rep_idx)
            node_mask = u_node_mask.index_select(0, rep_idx)
            pair_mask = u_pair_mask.index_select(0, rep_idx)

        node_mask_f = node_mask.unsqueeze(-1).float()  # [B, N_pad, 1]
        inv_n = (1.0 / n_nodes.float().clamp(min=1.0)).view(B, 1, 1)

        # Build timeline & DT matching Graph3DInterpolantModel.sample().
        interp_time_type = self.x_interp.time_type
        time_disc = self.interpolant_params.get("sample_time_discretization", "linear")
        if interp_time_type == "continuous":
            if time_disc == "linear":
                timeline = torch.linspace(
                    float(self.interpolant_params.min_t), 1.0, timesteps + 1, dtype=torch.float32
                ).tolist()
            elif time_disc == "log":
                timeline = (1.0 - torch.logspace(-2, 0, timesteps + 1, dtype=torch.float32)).flip(dims=[0]).tolist()
            else:
                raise ValueError(f"Unsupported sample_time_discretization: {time_disc!r}")
            dt_list = [t1 - t0 for t0, t1 in zip(timeline[:-1], timeline[1:], strict=True)]
        else:
            timeline = list(range(timesteps + 1))
            dt_list = [1.0 / timesteps] * timesteps

        return_step_output = getattr(self.sampling_params, "return_step_output", None)
        if return_step_output is None:
            return_step_output = getattr(self.x_interp, "prediction_type", "data") == "velocity" and (
                interp_time_type == "continuous"
            )

        com_free = bool(getattr(self.x_interp, "com_free", True))
        x0 = torch.randn((B, N_pad, 3), device=dev, dtype=torch.float32) * node_mask_f
        if com_free:
            x0 = self._zero_com(x0, node_mask_f, inv_n)
        if getattr(self.x_interp, "optimal_transport", None) == "scale_ot":
            scale = (0.2 * torch.log(n_nodes.float() + 1.0)).view(B, 1, 1)
            x0 = x0 * scale
        x_t = x0

        pred_type = getattr(self.x_interp, "prediction_type", "data")
        vf_type = getattr(self.x_interp, "vector_field_type", "standard")
        inf_noise_sigma = float(getattr(self.x_interp, "inference_noise_sigma", 0.0))
        prev_x_hat: torch.Tensor | None = None
        x_hat = x_t

        t_buf = torch.empty((B,), device=dev, dtype=torch.float32)
        graph = None
        if self.use_cuda_graphs:
            t_buf.fill_(1.0 if self.time_type == "discrete" else float(timeline[0]))
            graph = self._prepare_graph(
                x_t, t_buf, H_emb=H_emb, E_emb=E_emb, node_mask=node_mask, pair_mask=pair_mask, n_nodes=n_nodes
            )
        network = self._compiled_fn if self._compiled_fn is not None else self.dense_net

        def predict(x: torch.Tensor) -> torch.Tensor:
            if graph is not None:
                return graph.replay(x, t_buf)
            return network(x, H_emb, E_emb, t_buf, node_mask, pair_mask, n_nodes)

        for idx, dt in enumerate(dt_list):
            t_val = timeline[idx]
            if self.time_type == "discrete":
                t_norm_val = (float(timesteps) - float(t_val)) / float(timesteps)
            else:
                t_norm_val = float(t_val)
            t_buf.fill_(t_norm_val)

            x_in = self._apply_self_conditioning(x_t, prev_x_hat, node_mask_f)
            x_hat = predict(x_in)
            prev_x_hat = x_hat

            if is_diffusion:
                t_idx = int(self.x_interp.timesteps) - 1 - int(t_val)
                mean = (
                    self.x_interp.reverse_data_schedule[t_idx] * x_hat
                    + self.x_interp.reverse_noise_schedule[t_idx] * x_t
                )
                std = torch.exp(0.5 * self.x_interp.log_var[t_idx])
                noise = torch.randn_like(x_t) * node_mask_f
                if com_free:
                    noise = self._zero_com(noise, node_mask_f, inv_n)
                x_t = (mean + std * noise) * node_mask_f
                if com_free:
                    x_t = self._zero_com(x_t, node_mask_f, inv_n)
            else:
                if pred_type == "velocity":
                    if solver == "heun" and idx < len(dt_list) - 1:
                        x_pred = (x_t + dt * x_hat) * node_mask_f
                        if com_free:
                            x_pred = self._zero_com(x_pred, node_mask_f, inv_n)
                        t_next = float(timeline[idx + 1])
                        t_buf.fill_(t_next)
                        v2 = predict(x_pred)
                        x_t = (x_t + 0.5 * dt * (x_hat + v2)) * node_mask_f
                    else:
                        x_t = (x_t + dt * x_hat) * node_mask_f
                elif vf_type == "endpoint":
                    x_t = (x_t + dt * (x_hat - x0)) * node_mask_f
                else:
                    vf = (x_hat - x_t) / max(1.0 - float(t_val), 1e-6)
                    if inf_noise_sigma > 0.0:
                        vf = vf + torch.randn_like(x_t) * inf_noise_sigma
                    x_t = (x_t + dt * vf) * node_mask_f
                if com_free:
                    x_t = self._zero_com(x_t, node_mask_f, inv_n)

        final_x = x_t if return_step_output else x_hat
        if self.scale_coords != 1.0:
            final_x = final_x * self.scale_coords

        coords_np = final_x.detach().cpu().numpy()
        return [coords_np[b, :n].copy() for b, n in enumerate(batch.atom_counts)]

    @torch.no_grad()
    def sample_graphs(
        self,
        unique_graphs: Sequence[DenseMolGraph],
        n_confs: int | Sequence[int],
        *,
        timesteps: int = 25,
        edge_budget: int = DEFAULT_EDGE_BUDGET,
        use_buckets: bool | None = None,
        solver: str = "euler",
        on_batch: Callable[[int, int, int], None] | None = None,
    ) -> dict[int, list[np.ndarray]]:
        """Sample conformers for heterogeneous unique graphs and regroup by ``mol_idx``."""
        if solver not in {"euler", "heun"}:
            raise ValueError(f"Unsupported solver {solver!r}; expected 'euler' or 'heun'.")
        if use_buckets is None:
            use_buckets = (self.compile_model or self.use_cuda_graphs) and not self.throughput
        batches = pack_dense_batches(
            unique_graphs,
            n_confs,
            edge_budget=edge_budget,
            use_buckets=use_buckets,
            compact=self.throughput,
        )
        results: dict[int, list[np.ndarray]] = {g.mol_idx: [] for g in unique_graphs}
        total_batches = len(batches)
        for batch_idx, batch in enumerate(batches, start=1):
            coords_list = self.sample_batch(batch, timesteps=timesteps, solver=solver)
            for mol_idx, coords in zip(batch.mol_indices, coords_list, strict=True):
                results[mol_idx].append(coords)
            if on_batch is not None:
                on_batch(batch_idx, total_batches, batch.batch_size)
        return results
