"""Fast dense conformer batching and GPU inference engine for LoQI.

Supports both single-molecule conformer ensembles and heterogeneous batches of
arbitrary SMILES with different atom counts via masked padded size buckets.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.utils import coalesce, sort_edge_index

from megalodon.dynamics.fast_fn_model import FastDenseMegaFNV3Conf, resolve_precision
from megalodon.dynamics.fn_model import MegaFNV3Conf

# Compact size-bucket grid minimizing padding waste (<8-12% average) and compiled shapes.
DEFAULT_SIZE_BUCKETS: tuple[int, ...] = (16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256)
DEFAULT_EDGE_BUDGET: int = 375_000  # matches reference_batch_size=150 at N=50 (150 * 50^2)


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
    """Padded dense batch of conformer replicas (possibly from heterogeneous SMILES)."""

    h_idx: torch.Tensor       # [B, N_pad] long
    charge_idx: torch.Tensor  # [B, N_pad] long
    edge_mat: torch.Tensor    # [B, N_pad, N_pad] long
    node_mask: torch.Tensor   # [B, N_pad] bool
    pair_mask: torch.Tensor   # [B, N_pad, N_pad, 1] bool
    n_nodes: torch.Tensor     # [B] int32
    mol_indices: list[int]    # length B: original unique molecule index
    atom_counts: list[int]    # length B: actual atom count per item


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
    """Convert a PyG Data object to a compact DenseMolGraph matching BatchPreProcessor coalescing."""
    n_atoms = int(data.x.shape[0])
    h_idx = data.x.to(dtype=torch.long).contiguous()
    charge_idx = (data.charges.to(dtype=torch.long) + int(charge_offset)).contiguous()
    edge_mat = torch.zeros((n_atoms, n_atoms), dtype=torch.long)

    if data.edge_index.numel() > 0:
        ei, ea = sort_edge_index(
            data.edge_index.to(dtype=torch.long),
            data.edge_attr.to(dtype=torch.long),
            sort_by_row=False,
        )
        ei, ea = coalesce(ei, ea, reduce="max" if preserve_stereo_edges else "min")
        # Exclude any accidental self-loops (BatchPreProcessor fills diagonal with 0)
        offdiag = ei[0] != ei[1]
        ei = ei[:, offdiag]
        ea = ea[offdiag]
        edge_mat[ei[0], ei[1]] = ea

    return DenseMolGraph(
        mol_idx=int(mol_idx),
        n_atoms=n_atoms,
        h_idx=h_idx,
        charge_idx=charge_idx,
        edge_mat=edge_mat,
    )


def pack_dense_batches(
    unique_graphs: Sequence[DenseMolGraph],
    n_confs: int | Sequence[int],
    *,
    edge_budget: int = DEFAULT_EDGE_BUDGET,
    use_buckets: bool = True,
    bucket_sizes: tuple[int, ...] = DEFAULT_SIZE_BUCKETS,
) -> list[DenseBatch]:
    """Pack heterogeneous molecules and their conformer replicas into tight dense batches.

    Molecules are sorted by atom count and grouped into padded size buckets so
    mixed-SMILES libraries waste minimal padding while respecting ``edge_budget``
    (``B * N_pad^2 <= edge_budget``).
    """
    if not unique_graphs:
        return []
    if isinstance(n_confs, int):
        counts = [int(n_confs)] * len(unique_graphs)
    else:
        counts = [int(c) for c in n_confs]
        if len(counts) != len(unique_graphs):
            raise ValueError("n_confs sequence length must match unique_graphs length.")

    # Group expanded molecule entries by bucket after sorting by n_atoms.
    sorted_pairs = sorted(
        [(g, c) for g, c in zip(unique_graphs, counts, strict=True) if c > 0 and g.n_atoms > 0],
        key=lambda pair: (pair[0].n_atoms, pair[0].mol_idx),
    )
    if not sorted_pairs:
        return []

    # Check if all molecules share the exact same atom count when not bucketing.
    all_same_size = all(g.n_atoms == sorted_pairs[0][0].n_atoms for g, _ in sorted_pairs)

    bucket_groups: dict[int, list[DenseMolGraph]] = {}
    for g, count in sorted_pairs:
        n_pad = g.n_atoms if (not use_buckets and all_same_size) else pick_bucket_size(g.n_atoms, bucket_sizes)
        bucket_groups.setdefault(n_pad, []).extend([g] * count)

    batches: list[DenseBatch] = []
    for n_pad in sorted(bucket_groups):
        items = bucket_groups[n_pad]
        # Cap batch size by quadratic edge budget (always at least 1).
        max_b = max(1, int(edge_budget) // max(n_pad * n_pad, 1))
        for start in range(0, len(items), max_b):
            chunk = items[start : start + max_b]
            B = len(chunk)
            # If not using fixed bucket shapes (e.g., eager mode), tighten N_pad to max in chunk.
            actual_pad = n_pad if use_buckets else max(g.n_atoms for g in chunk)
            h_idx = torch.zeros((B, actual_pad), dtype=torch.long)
            charge_idx = torch.zeros((B, actual_pad), dtype=torch.long)
            edge_mat = torch.zeros((B, actual_pad, actual_pad), dtype=torch.long)
            node_mask = torch.zeros((B, actual_pad), dtype=torch.bool)
            n_nodes = torch.empty((B,), dtype=torch.int32)
            mol_indices: list[int] = []
            atom_counts: list[int] = []

            for b, g in enumerate(chunk):
                n = g.n_atoms
                h_idx[b, :n] = g.h_idx
                charge_idx[b, :n] = g.charge_idx
                edge_mat[b, :n, :n] = g.edge_mat
                node_mask[b, :n] = True
                n_nodes[b] = n
                mol_indices.append(g.mol_idx)
                atom_counts.append(n)

            offdiag = ~torch.eye(actual_pad, dtype=torch.bool).unsqueeze(0)  # [1, N, N]
            pair_mask = (node_mask.unsqueeze(2) & node_mask.unsqueeze(1) & offdiag).unsqueeze(-1)
            batches.append(
                DenseBatch(
                    h_idx=h_idx,
                    charge_idx=charge_idx,
                    edge_mat=edge_mat,
                    node_mask=node_mask,
                    pair_mask=pair_mask,
                    n_nodes=n_nodes,
                    mol_indices=mol_indices,
                    atom_counts=atom_counts,
                )
            )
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
        compile_mode: str = "reduce-overhead",
        use_cuda_graphs: bool = False,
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
        self.use_cuda_graphs = bool(use_cuda_graphs and self.device.type == "cuda" and not self.compile_model)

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
        self._compiled_fn = None
        if self.compile_model:
            cache_dir = Path(os.environ.get("TORCHINDUCTOR_CACHE_DIR", Path.home() / ".cache" / "loqi" / "inductor"))
            cache_dir.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_dir))
            self._compiled_fn = torch.compile(self.dense_net, mode=self.compile_mode)

        # Lightweight per-(B, N_pad) CUDA graph cache when use_cuda_graphs=True.
        self._cuda_graphs: dict[
            tuple[int, int], tuple[torch.cuda.CUDAGraph, dict[str, torch.Tensor], torch.Tensor]
        ] = {}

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
                with torch.cuda.graph(g):
                    static_out = self.dense_net(**static_in)
                self._cuda_graphs[key] = (g, static_in, static_out)
                entry = self._cuda_graphs[key]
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
        # Match BaseSelfConditioningModule exactly on [B, N, 3] (masked on padded atoms).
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
        dev = self.device
        h_idx = batch.h_idx.to(dev, non_blocking=True)
        charge_idx = batch.charge_idx.to(dev, non_blocking=True)
        edge_mat = batch.edge_mat.to(dev, non_blocking=True)
        node_mask = batch.node_mask.to(dev, non_blocking=True)
        pair_mask = batch.pair_mask.to(dev, non_blocking=True)
        n_nodes = batch.n_nodes.to(dev, non_blocking=True)

        B, N_pad = h_idx.shape
        node_mask_f = node_mask.unsqueeze(-1).float()  # [B, N_pad, 1]
        inv_n = (1.0 / n_nodes.float().clamp(min=1.0)).view(B, 1, 1)

        # Hoist one-hot + static atom/edge embeddings outside the T-step loop!
        h_oh = torch.cat(
            [
                F.one_hot(h_idx, self.num_h_classes).float(),
                F.one_hot(charge_idx, self.num_charge_classes).float(),
            ],
            dim=-1,
        )
        e_oh = F.one_hot(edge_mat, self.num_edge_classes).float()
        H_emb, E_emb = self.dense_net.embed_static(h_oh, e_oh, node_mask, pair_mask)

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

        # Sample zero-CoM Gaussian prior on GPU.
        com_free = bool(getattr(self.x_interp, "com_free", True))
        x0 = torch.randn((B, N_pad, 3), device=dev, dtype=torch.float32) * node_mask_f
        if com_free:
            x0 = self._zero_com(x0, node_mask_f, inv_n)
        if getattr(self.x_interp, "optimal_transport", None) == "scale_ot":
            scale = (0.2 * torch.log(n_nodes.float() + 1.0)).view(B, 1, 1)
            x0 = x0 * scale
        x_t = x0

        is_diffusion = hasattr(self.x_interp, "diffusion_type")
        pred_type = getattr(self.x_interp, "prediction_type", "data")
        vf_type = getattr(self.x_interp, "vector_field_type", "standard")
        inf_noise_sigma = float(getattr(self.x_interp, "inference_noise_sigma", 0.0))
        prev_x_hat: torch.Tensor | None = None
        x_hat = x_t

        # Pre-allocate timestep vector once and fill in-place per step.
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
                # Continuous Euclidean Flow Matching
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

        # Single bulk D2H transfer per batch!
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
    ) -> dict[int, list[np.ndarray]]:
        """Sample conformers for heterogeneous unique graphs and regroup by ``mol_idx``."""
        if use_buckets is None:
            use_buckets = self.compile_model or self.use_cuda_graphs
        batches = pack_dense_batches(
            unique_graphs,
            n_confs,
            edge_budget=edge_budget,
            use_buckets=use_buckets,
        )
        results: dict[int, list[np.ndarray]] = {g.mol_idx: [] for g in unique_graphs}
        for batch in batches:
            coords_list = self.sample_batch(batch, timesteps=timesteps, solver=solver)
            for mol_idx, coords in zip(batch.mol_indices, coords_list, strict=True):
                results[mol_idx].append(coords)
        return results
