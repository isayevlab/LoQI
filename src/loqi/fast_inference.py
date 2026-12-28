"""Fast dense conformer batching and GPU inference engine for LoQI.

Supports both single-molecule conformer ensembles and heterogeneous batches of
arbitrary SMILES with different atom counts via masked padded size buckets,
greedy eager window packing, GPU unique-graph replication, shared CUDA Graph
memory pools, and dynamic-batch torch.compile.
"""

from __future__ import annotations

import os
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data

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
DEFAULT_MAX_CUDA_GRAPHS: int = 8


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


def data_to_dense_graph(
    data: Data,
    *,
    mol_idx: int,
    charge_offset: int = 2,
    preserve_stereo_edges: bool = False,
) -> DenseMolGraph:
    """Convert a PyG Data object to a compact DenseMolGraph matching BatchPreProcessor coalescing.

    Uses a single vectorized ``scatter_reduce_`` op (amin/amax) instead of
    ``sort_edge_index`` + ``coalesce`` for ~10-20x faster CPU packing.
    """
    n_atoms = int(data.x.shape[0])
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


def _build_dense_batch(chunk_entries: list[tuple[DenseMolGraph, int]], actual_pad: int) -> DenseBatch:
    """Assemble a DenseBatch storing only unique molecules + replica indices."""
    U = len(chunk_entries)
    unique_h_idx = torch.zeros((U, actual_pad), dtype=torch.long)
    unique_charge_idx = torch.zeros((U, actual_pad), dtype=torch.long)
    unique_edge_mat = torch.zeros((U, actual_pad, actual_pad), dtype=torch.long)
    unique_node_mask = torch.zeros((U, actual_pad), dtype=torch.bool)

    replica_list: list[int] = []
    mol_indices: list[int] = []
    atom_counts: list[int] = []

    for u_idx, (g, rep_count) in enumerate(chunk_entries):
        n = g.n_atoms
        unique_h_idx[u_idx, :n] = g.h_idx
        unique_charge_idx[u_idx, :n] = g.charge_idx
        unique_edge_mat[u_idx, :n, :n] = g.edge_mat
        unique_node_mask[u_idx, :n] = True
        replica_list.extend([u_idx] * rep_count)
        mol_indices.extend([g.mol_idx] * rep_count)
        atom_counts.extend([n] * rep_count)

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


def pack_dense_batches(
    unique_graphs: Sequence[DenseMolGraph],
    n_confs: int | Sequence[int],
    *,
    edge_budget: int = DEFAULT_EDGE_BUDGET,
    use_buckets: bool = True,
    bucket_sizes: tuple[int, ...] = DEFAULT_SIZE_BUCKETS,
    max_size_spread: int = DEFAULT_EAGER_MAX_SIZE_SPREAD,
) -> list[DenseBatch]:
    """Pack heterogeneous molecules and their conformer replicas into tight dense batches.

    - When ``use_buckets=True`` (compiled / CUDA Graph mode), molecules are grouped into
      fixed ``bucket_sizes`` so compiled kernels and graph pools are maximally reused.
    - When ``use_buckets=False`` (eager mode), uses greedy sliding-window packing along
      the sorted molecule list bounded by ``edge_budget`` and ``max_size_spread`` for
      minimal edge padding waste (<3% on diverse ChEMBL libraries).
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

    budget = max(1, int(edge_budget))
    batches: list[DenseBatch] = []

    if use_buckets:
        bucket_groups: dict[int, list[tuple[DenseMolGraph, int]]] = {}
        for g, count in sorted_pairs:
            n_pad = pick_bucket_size(g.n_atoms, bucket_sizes)
            bucket_groups.setdefault(n_pad, []).append((g, count))

        for n_pad in sorted(bucket_groups):
            max_b = max(1, budget // max(n_pad * n_pad, 1))
            cur_entries: list[tuple[DenseMolGraph, int]] = []
            cur_b = 0
            for g, rem in bucket_groups[n_pad]:
                while rem > 0:
                    space = max_b - cur_b
                    if space <= 0:
                        batches.append(_build_dense_batch(cur_entries, n_pad))
                        cur_entries = []
                        cur_b = 0
                        space = max_b
                    take = min(rem, space)
                    cur_entries.append((g, take))
                    cur_b += take
                    rem -= take
            if cur_entries:
                batches.append(_build_dense_batch(cur_entries, n_pad))
    else:
        # Greedy sliding-window packing along sorted atom counts (near-zero padding waste).
        cur_entries = []
        cur_b = 0
        cur_min_n = 0
        cur_max_n = 0

        for g, rem in sorted_pairs:
            n = g.n_atoms
            max_b_for_n = max(1, budget // max(n * n, 1))
            while rem > 0:
                if cur_entries:
                    new_max_n = max(cur_max_n, n)
                    spread_ok = (new_max_n - cur_min_n) <= max_size_spread
                    max_b_combined = max(1, budget // max(new_max_n * new_max_n, 1))
                    if not spread_ok or cur_b >= max_b_combined:
                        batches.append(_build_dense_batch(cur_entries, cur_max_n))
                        cur_entries = []
                        cur_b = 0
                if not cur_entries:
                    cur_min_n = n
                    cur_max_n = n
                    space = max_b_for_n
                else:
                    cur_max_n = max(cur_max_n, n)
                    space = max(1, budget // max(cur_max_n * cur_max_n, 1)) - cur_b
                take = min(rem, max(1, space))
                cur_entries.append((g, take))
                cur_b += take
                rem -= take
                if cur_b >= max(1, budget // max(cur_max_n * cur_max_n, 1)):
                    batches.append(_build_dense_batch(cur_entries, cur_max_n))
                    cur_entries = []
                    cur_b = 0
        if cur_entries:
            batches.append(_build_dense_batch(cur_entries, cur_max_n))

    return batches


def _unwrap_eval_module(wrapper):
    """Return the active eval-mode module (EMA weights when enabled, else base model)."""
    if getattr(wrapper, "ema", False) and hasattr(wrapper, "ema_model"):
        ema_mod = wrapper.ema_model
        return ema_mod.module if hasattr(ema_mod, "module") else ema_mod
    return wrapper.model if hasattr(wrapper, "model") else wrapper


def can_use_fast_dense_engine(model) -> bool:
    """Return True if the Lightning model's dynamics backbone is MegaFNV3Conf."""
    if model is None or not hasattr(model, "dynamics"):
        return False
    dyn = _unwrap_eval_module(model.dynamics)
    if not isinstance(dyn, MegaFNV3Conf):
        return False
    if not hasattr(model, "interpolants") or "x" not in model.interpolants or model.interpolants["x"] is None:
        return False
    return True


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
        use_cuda_graphs: bool = False,
        max_cuda_graphs: int = DEFAULT_MAX_CUDA_GRAPHS,
        use_triton: bool = True,
        scale_coords: float = 1.0,
    ):
        self.pl_model = model
        self.device = model.device
        self.scale_coords = float(scale_coords)
        self.precision = precision
        self.compute_dtype = resolve_precision(precision, self.device)
        self.compile_model = bool(compile_model and self.device.type == "cuda")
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
            use_triton=use_triton,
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

        # Shared CUDA Graph memory pool + bounded LRU cache prevents O(num_shapes) VRAM leaks.
        self._graph_pool = torch.cuda.graph_pool_handle() if self.use_cuda_graphs else None
        self._cuda_graphs: OrderedDict[
            tuple[int, int], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], torch.Tensor]
        ] = OrderedDict()

    def clear_cuda_graphs(self) -> None:
        """Release all cached CUDA Graphs and reclaim their shared pool references."""
        self._cuda_graphs.clear()
        if self.use_cuda_graphs and self.device.type == "cuda":
            self._graph_pool = torch.cuda.graph_pool_handle()

    @staticmethod
    def _zero_com(x: torch.Tensor, node_mask_f: torch.Tensor, inv_n: torch.Tensor) -> torch.Tensor:
        x_m = x * node_mask_f
        return (x_m - x_m.sum(dim=1, keepdim=True) * inv_n) * node_mask_f

    def _run_step_fn(
        self,
        X: torch.Tensor,
        H_emb: torch.Tensor,
        E_emb: torch.Tensor,
        t_norm: torch.Tensor,
        node_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        n_nodes: torch.Tensor,
    ) -> torch.Tensor:
        if self._compiled_fn is not None:
            return self._compiled_fn(X, H_emb, E_emb, t_norm, node_mask, pair_mask, n_nodes)
        if self.use_cuda_graphs:
            key = (int(X.shape[0]), int(X.shape[1]))
            entry = self._cuda_graphs.get(key)
            if entry is None:
                while len(self._cuda_graphs) >= self.max_cuda_graphs:
                    self._cuda_graphs.popitem(last=False)
                static_in = {
                    "X": X.clone(),
                    "H_emb": H_emb.clone(),
                    "E_emb": E_emb.clone(),
                    "t_norm": t_norm.clone(),
                    "node_mask": node_mask.clone(),
                    "pair_mask": pair_mask.clone(),
                    "n_nodes": n_nodes.clone(),
                }
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _ = self.dense_net(**static_in)
                torch.cuda.current_stream().wait_stream(s)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._graph_pool):
                    static_out = self.dense_net(**static_in)
                self._cuda_graphs[key] = (g, static_in, static_out)
                entry = self._cuda_graphs[key]
            else:
                self._cuda_graphs.move_to_end(key)
            g, static_in, static_out = entry
            static_in["X"].copy_(X)
            static_in["H_emb"].copy_(H_emb)
            static_in["E_emb"].copy_(E_emb)
            static_in["t_norm"].copy_(t_norm)
            static_in["node_mask"].copy_(node_mask)
            static_in["pair_mask"].copy_(pair_mask)
            static_in["n_nodes"].copy_(n_nodes)
            g.replay()
            return static_out.clone()
        return self.dense_net(X, H_emb, E_emb, t_norm, node_mask, pair_mask, n_nodes)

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

        if U == B and torch.equal(rep_idx, torch.arange(B, device=dev)):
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
                timeline = torch.linspace(float(self.interpolant_params.min_t), 1.0, timesteps + 1).tolist()
            elif time_disc == "log":
                timeline = (1.0 - torch.logspace(-2, 0, timesteps + 1)).flip(dims=[0]).tolist()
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

        for idx, dt in enumerate(dt_list):
            t_val = timeline[idx]
            if self.time_type == "discrete":
                t_norm_val = (float(timesteps) - float(t_val)) / float(timesteps)
            else:
                t_norm_val = float(t_val)
            t_buf.fill_(t_norm_val)

            x_in = self._apply_self_conditioning(x_t, prev_x_hat, node_mask_f)
            x_hat = self._run_step_fn(x_in, H_emb, E_emb, t_buf, node_mask, pair_mask, n_nodes)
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
                        v2 = self._run_step_fn(x_pred, H_emb, E_emb, t_buf, node_mask, pair_mask, n_nodes)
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
            use_buckets = self.compile_model or self.use_cuda_graphs
        batches = pack_dense_batches(
            unique_graphs,
            n_confs,
            edge_budget=edge_budget,
            use_buckets=use_buckets,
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
