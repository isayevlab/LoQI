"""High-throughput dense backend for MegaFNV3Conf with exact algebraic factorization and Triton XEGNNK."""

from __future__ import annotations

import copy
import math

import torch
import torch.nn.functional as F
from torch import nn

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None
    tl = None
    _HAS_TRITON = False

if _HAS_TRITON and torch.version.cuda is not None:
    from megalodon.dynamics import dense_kernels
else:
    dense_kernels = None


if _HAS_TRITON:

    @triton.jit
    def _xegnnk_agg_kernel(
        pos_ptr,      # [B, N, 3, K] contiguous
        w_rad_ptr,    # [B, N, N, K] contiguous (src, tgt)
        w_cross_ptr,  # [B, N, N, K] contiguous (src, tgt)
        n_nodes_ptr,  # [B] int32 actual atom counts
        out_ptr,      # [B, N, 3, K] contiguous
        clamp_val: tl.constexpr,
        use_cross: tl.constexpr,
        N: tl.constexpr,
        K: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_b = tl.program_id(0)
        pid_t = tl.program_id(1)
        pid_k = tl.program_id(2)

        offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        base_t = ((pid_b * N + pid_t) * 3) * K + offs_k

        n_b = tl.load(n_nodes_ptr + pid_b)
        if pid_t >= n_b:
            zeros = tl.zeros([BLOCK_K], dtype=tl.float32)
            tl.store(out_ptr + base_t + 0 * K, zeros, mask=mask_k)
            tl.store(out_ptr + base_t + 1 * K, zeros, mask=mask_k)
            tl.store(out_ptr + base_t + 2 * K, zeros, mask=mask_k)
            return

        xt0 = tl.load(pos_ptr + base_t + 0 * K, mask=mask_k, other=0.0).to(tl.float32)
        xt1 = tl.load(pos_ptr + base_t + 1 * K, mask=mask_k, other=0.0).to(tl.float32)
        xt2 = tl.load(pos_ptr + base_t + 2 * K, mask=mask_k, other=0.0).to(tl.float32)

        acc0 = xt0
        acc1 = xt1
        acc2 = xt2

        for s in range(n_b):
            if s != pid_t:
                base_s = ((pid_b * N + s) * 3) * K + offs_k
                xs0 = tl.load(pos_ptr + base_s + 0 * K, mask=mask_k, other=0.0).to(tl.float32)
                xs1 = tl.load(pos_ptr + base_s + 1 * K, mask=mask_k, other=0.0).to(tl.float32)
                xs2 = tl.load(pos_ptr + base_s + 2 * K, mask=mask_k, other=0.0).to(tl.float32)

                w_off = ((pid_b * N + s) * N + pid_t) * K + offs_k
                wr = tl.load(w_rad_ptr + w_off, mask=mask_k, other=0.0).to(tl.float32)
                if clamp_val > 0.0:
                    wr = tl.minimum(tl.maximum(wr, -clamp_val), clamp_val)

                d0 = xs0 - xt0
                d1 = xs1 - xt1
                d2 = xs2 - xt2
                r_inv = wr / (1.0 + tl.sqrt(d0 * d0 + d1 * d1 + d2 * d2 + 1e-8))
                acc0 += d0 * r_inv
                acc1 += d1 * r_inv
                acc2 += d2 * r_inv

                if use_cross:
                    wc = tl.load(w_cross_ptr + w_off, mask=mask_k, other=0.0).to(tl.float32)
                    if clamp_val > 0.0:
                        wc = tl.minimum(tl.maximum(wc, -clamp_val), clamp_val)
                    c0 = xs1 * xt2 - xs2 * xt1
                    c1 = xs2 * xt0 - xs0 * xt2
                    c2 = xs0 * xt1 - xs1 * xt0
                    c_inv = wc / (1.0 + tl.sqrt(c0 * c0 + c1 * c1 + c2 * c2))
                    acc0 += c0 * c_inv
                    acc1 += c1 * c_inv
                    acc2 += c2 * c_inv

        tl.store(out_ptr + base_t + 0 * K, acc0, mask=mask_k)
        tl.store(out_ptr + base_t + 1 * K, acc1, mask=mask_k)
        tl.store(out_ptr + base_t + 2 * K, acc2, mask=mask_k)


@torch.library.custom_op("loqi::xegnnk_agg", mutates_args=())
def _xegnnk_agg_op(
    pos: torch.Tensor,
    w_rad: torch.Tensor,
    w_cross: torch.Tensor,
    n_nodes: torch.Tensor,
    clamp_val: float,
    use_cross: bool,
) -> torch.Tensor:
    B, N, _, K = pos.shape
    pos_c = pos.contiguous()
    w_rad_c = w_rad.contiguous()
    w_cross_c = w_cross.contiguous()
    n_nodes_i32 = n_nodes.to(dtype=torch.int32).contiguous()
    out = torch.empty_like(pos_c)
    block_k = 64 if K >= 64 else 32
    grid = (B, N, triton.cdiv(K, block_k))
    # Triton selects the launch stream from the current device.
    with torch.cuda.device(pos.device):
        _xegnnk_agg_kernel[grid](
            pos_c,
            w_rad_c,
            w_cross_c,
            n_nodes_i32,
            out,
            clamp_val=float(clamp_val),
            use_cross=bool(use_cross),
            N=N,
            K=K,
            BLOCK_K=block_k,
        )
    return out


@_xegnnk_agg_op.register_fake
def _xegnnk_agg_fake(
    pos: torch.Tensor,
    w_rad: torch.Tensor,
    w_cross: torch.Tensor,
    n_nodes: torch.Tensor,
    clamp_val: float,
    use_cross: bool,
) -> torch.Tensor:
    return torch.empty_like(pos)


def _pytorch_xegnnk_agg(
    pos: torch.Tensor,
    w_rad: torch.Tensor,
    w_cross: torch.Tensor | None,
    pair_mask_f: torch.Tensor,
    node_mask_f: torch.Tensor,
    clamp_val: float,
    use_cross: bool,
) -> torch.Tensor:
    """Exact pure-PyTorch fallback for XEGNNK radial + cross-product aggregation (CPU or no-Triton)."""
    pos_f = pos.float()
    B, N, _, _ = pos_f.shape
    rel_coors = pos_f.unsqueeze(2) - pos_f.unsqueeze(1)  # [B, N(src), N(tgt), 3, K]
    rel_dist = (rel_coors * rel_coors).sum(dim=3)
    x_rel_norm = rel_coors / (1.0 + torch.sqrt(rel_dist.unsqueeze(3) + 1e-8))
    wr = w_rad.float()
    if clamp_val > 0.0:
        wr = wr.clamp(min=-clamp_val, max=clamp_val)
    wr = wr * pair_mask_f
    pos_out = pos_f + (x_rel_norm * wr.unsqueeze(3)).sum(dim=1)
    if use_cross and w_cross is not None:
        x_s = pos_f.unsqueeze(2).expand(-1, -1, N, -1, -1)
        x_t = pos_f.unsqueeze(1).expand(-1, N, -1, -1, -1)
        cross = torch.cross(x_s, x_t, dim=3)
        cross = cross / (1.0 + torch.linalg.norm(cross, dim=3, keepdim=True))
        wc = w_cross.float()
        if clamp_val > 0.0:
            wc = wc.clamp(min=-clamp_val, max=clamp_val)
        wc = wc * pair_mask_f
        pos_out = pos_out + (cross * wc.unsqueeze(3)).sum(dim=1)
    return (pos_out * node_mask_f.unsqueeze(-1)).to(pos.dtype)


def resolve_precision(precision: str, device: torch.device) -> torch.dtype:
    """Resolve 'auto', 'bf16', or 'fp32' into a compute dtype for linear/attention ops."""
    p = str(precision).lower()
    if p == "fp32":
        return torch.float32
    if p in {"bf16", "auto"}:
        if device.type != "cuda":
            return torch.bfloat16 if p == "bf16" else torch.float32
        with torch.cuda.device(device):
            return torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float32
    raise ValueError(f"Unsupported precision {precision!r}; choose 'auto', 'bf16', or 'fp32'.")


class FastDenseMegaFNV3Conf(nn.Module):
    """Mathematically exact dense-batched MegaFNV3Conf inference engine.

    Supports both homogeneous conformer batches and heterogeneous multi-SMILES batches
    padded to ``N_pad`` via per-molecule ``node_mask`` / ``pair_mask`` / ``n_nodes``.

    Key optimizations (zero weight modification):
    1. Eliminates PyG sparse scatter/gather and O((sum N_b)^2) full-batch attention.
    2. Exact algebraic factorization of ``feature_embedder``, ``lin_edge0``, and
       ``phi_message`` (projects node/time features before pairwise broadcast).
    3. Fused Triton ``XEGNNK`` radial + cross-product aggregation skipping padded atoms.
    4. Mixed precision: BF16 GEMMs & Flash/cuDNN SDPA with FP32 norms and coordinates.
    5. Static atom/edge embeddings hoisted out of the T-step sampling loop.
    """

    def __init__(
        self,
        orig_model: nn.Module,
        *,
        compute_dtype: torch.dtype = torch.bfloat16,
        use_triton: bool = True,
    ):
        super().__init__()
        self.compute_dtype = compute_dtype
        self.use_triton = bool(use_triton and _HAS_TRITON)
        self.fuse_kernels = self.use_triton and dense_kernels is not None

        # Keep an isolated copy in compute_dtype so original EMA model stays untouched.
        model_copy = copy.deepcopy(orig_model).eval()
        if compute_dtype != torch.float32:
            model_copy = model_copy.to(dtype=compute_dtype)
        self.orig = model_copy

        half = model_copy.node_time_embedding.frequency_embedding_size // 2
        self.register_buffer(
            "_t_freqs",
            torch.exp(-math.log(10000) * torch.arange(0, half, dtype=torch.float32) / half),
            persistent=False,
        )

        # Pre-split linear weights once at init (exact algebraic equivalence).
        self._dit_splits: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, nn.Module]] = []
        self._egnn_splits: list[
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, nn.Module]
        ] = []
        self._ln_params: list[dict[str, tuple[torch.Tensor | None, torch.Tensor | None, float]]] = []

        # Triton pointer arithmetic uses signed 32-bit element offsets. Include
        # the widest temporary projections, even for custom checkpoint widths.
        node_width = 3 * model_copy.n_vector_features
        pair_width = max(4 * model_copy.dist_projection.out_features, model_copy.n_vector_features)
        for idx, (dit, egnn) in enumerate(zip(model_copy.dit_layers, model_copy.egnn_layers, strict=True)):
            h_dim = dit.hidden_size
            e_dim = dit.edge_hidden_size
            node_width = max(node_width, 6 * h_dim, 6 * e_dim, dit.ffn[0].out_features)
            pair_width = max(pair_width, h_dim, e_dim, dit.ffn_edge[0].out_features)
            fe0 = dit.feature_embedder.layers[0]
            w_src = fe0.weight[:, :h_dim].contiguous()
            w_tgt = fe0.weight[:, h_dim : 2 * h_dim].contiguous()
            w_ed = fe0.weight[:, 2 * h_dim :].contiguous()
            self.register_buffer(f"_dit_wsrc_{idx}", w_src, persistent=False)
            self.register_buffer(f"_dit_wtgt_{idx}", w_tgt, persistent=False)
            self.register_buffer(f"_dit_wed_{idx}", w_ed, persistent=False)
            self._dit_splits.append((w_src, w_tgt, w_ed, fe0.bias, dit.feature_embedder.layers[1:]))

            pm0 = egnn.phi_message.layers[0]
            d_rel = pm0.in_features - 4 * e_dim
            wt = pm0.weight[:, :e_dim].contiguous()
            ws = pm0.weight[:, e_dim : 2 * e_dim].contiguous()
            wed = pm0.weight[:, 2 * e_dim : 3 * e_dim + d_rel].contiguous()
            wte = pm0.weight[:, 3 * e_dim + d_rel :].contiguous()
            self.register_buffer(f"_egnn_wt_{idx}", wt, persistent=False)
            self.register_buffer(f"_egnn_ws_{idx}", ws, persistent=False)
            self.register_buffer(f"_egnn_wed_{idx}", wed, persistent=False)
            self.register_buffer(f"_egnn_wte_{idx}", wte, persistent=False)
            self._egnn_splits.append((wt, ws, wed, wte, pm0.bias, egnn.phi_message.layers[1:]))

            # Read the source weights directly. Casting model_copy back to FP32
            # would preserve the rounding error from the BF16 conversion.
            source_dit = orig_model.dit_layers[idx]
            source_egnn = orig_model.egnn_layers[idx]
            ln_dict = {}
            for name, ln in [
                ("norm1", source_dit.norm1),
                ("norm1_edge", source_dit.norm1_edge),
                ("norm_q", source_dit.norm_q),
                ("norm_k", source_dit.norm_k),
                ("norm2", source_dit.norm2),
                ("ffn_norm", source_dit.ffn_norm),
                ("norm2_edge", source_dit.norm2_edge),
                ("ffn_norm_edge", source_dit.ffn_norm_edge),
                ("h_norm", source_egnn.h_norm),
            ]:
                w32 = ln.weight.detach().to(dtype=torch.float32, copy=True) if ln.weight is not None else None
                b32 = ln.bias.detach().to(dtype=torch.float32, copy=True) if ln.bias is not None else None
                if w32 is not None:
                    self.register_buffer(f"_ln_{idx}_{name}_w", w32, persistent=False)
                if b32 is not None:
                    self.register_buffer(f"_ln_{idx}_{name}_b", b32, persistent=False)
                ln_dict[name] = (w32, b32, float(ln.eps))
            x_w32 = source_egnn.x_norm.weight.detach().to(dtype=torch.float32, copy=True)
            self.register_buffer(f"_xnorm_{idx}_w", x_w32, persistent=False)
            ln_dict["x_norm"] = (x_w32, None, float(egnn.x_norm.eps))
            self._ln_params.append(ln_dict)
        self._max_triton_nodes = (2**31 - 1) // node_width
        self._max_triton_pairs = (2**31 - 1) // pair_width

    def _fits_triton_grid(self, batch: int, width: int) -> bool:
        """Check CUDA grid Y limits and tensor offsets before launching any dense kernels."""
        return (
            width <= 65535
            and batch * width <= self._max_triton_nodes
            and batch * width * width <= self._max_triton_pairs
        )

    @staticmethod
    def _ln_nodes(
        x: torch.Tensor,
        w32: torch.Tensor | None,
        b32: torch.Tensor | None,
        eps: float,
        node_mask_f: torch.Tensor,
        inv_node_elems: torch.Tensor,
    ) -> torch.Tensor:
        xf = x.float() * node_mask_f
        mean = xf.sum(dim=(1, 2), keepdim=True) * inv_node_elems
        diff = (xf - mean) * node_mask_f
        var = (diff * diff).sum(dim=(1, 2), keepdim=True) * inv_node_elems
        out = diff * torch.rsqrt(var + eps)
        if w32 is not None:
            out = out * w32 + b32
        return (out * node_mask_f).to(x.dtype)

    @staticmethod
    def _ln_edges(
        e: torch.Tensor,
        w32: torch.Tensor | None,
        b32: torch.Tensor | None,
        eps: float,
        pair_mask_f: torch.Tensor,
        inv_edge_elems: torch.Tensor,
    ) -> torch.Tensor:
        ef = e.float() * pair_mask_f
        mean = ef.sum(dim=(1, 2, 3), keepdim=True) * inv_edge_elems
        diff = (ef - mean) * pair_mask_f
        var = (diff * diff).sum(dim=(1, 2, 3), keepdim=True) * inv_edge_elems
        out = diff * torch.rsqrt(var + eps)
        if w32 is not None:
            out = out * w32 + b32
        return (out * pair_mask_f).to(e.dtype)

    def embed_static(
        self,
        h_onehot: torch.Tensor,
        e_onehot: torch.Tensor,
        node_mask: torch.Tensor,
        pair_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute loop-invariant initial atom and edge embeddings once per batch."""
        dtype = self.compute_dtype
        h_emb = self.orig.atom_embedder(h_onehot.to(dtype)) * node_mask.unsqueeze(-1).to(dtype)
        e_emb = self.orig.edge_embedder(e_onehot.to(dtype)) * pair_mask.to(dtype)
        return h_emb, e_emb

    def forward(
        self,
        X: torch.Tensor,
        H_emb: torch.Tensor,
        E_emb: torch.Tensor,
        t_norm: torch.Tensor,
        node_mask: torch.Tensor,
        pair_mask: torch.Tensor,
        n_nodes: torch.Tensor,
    ) -> torch.Tensor:
        """Run one full 10-layer forward pass of MegaFNV3Conf.

        Args:
            X: Coordinates ``[B, N, 3]`` (float32 or compute_dtype, zero on padded atoms).
            H_emb: Precomputed node embeddings ``[B, N, d_node]`` (compute_dtype).
            E_emb: Precomputed edge embeddings ``[B, N, N, d_edge]`` (compute_dtype).
            t_norm: Normalized timestep ``[B]`` (float32).
            node_mask: Valid atom mask ``[B, N]`` (bool).
            pair_mask: Valid off-diagonal pair mask ``[B, N, N, 1]`` (bool).
            n_nodes: Actual atom count per molecule ``[B]`` (int32 / int64).

        Returns:
            Zero-CoM predicted coordinates/velocity ``[B, N, 3]`` in float32 (zero on padded atoms).
        """
        B, N, _ = X.shape
        o = self.orig
        dtype = self.compute_dtype
        n_f = n_nodes.to(dtype=torch.float32).clamp(min=1.0)
        node_mask_f = node_mask.unsqueeze(-1).to(dtype=torch.float32)  # [B, N, 1]
        node_mask_b = node_mask.unsqueeze(-1).to(dtype=dtype)
        pair_mask_f = pair_mask.to(dtype=torch.float32)  # [B, N, N, 1]
        pair_mask_b = pair_mask.to(dtype=dtype)

        h_dim = H_emb.shape[-1]
        e_dim = E_emb.shape[-1]
        inv_node_elems = (1.0 / (n_f * float(h_dim))).view(B, 1, 1)
        inv_node_e_elems = (1.0 / (n_f * float(e_dim))).view(B, 1, 1)
        inv_n_nodes = (1.0 / n_f).view(B, 1, 1, 1)
        inv_deg = (1.0 / (n_f - 1.0).clamp(min=1.0)).view(B, 1, 1).to(dtype=dtype)
        n_edges_f = (n_f * (n_f - 1.0)).clamp(min=1.0)
        inv_edge_elems = (1.0 / (n_edges_f * float(e_dim))).view(B, 1, 1, 1)
        # Key-padding mask [B, 1, 1, N] prevents any real atom from attending to padded keys,
        # while padded queries still attend to real keys (avoiding all-False softmax NaNs).
        attn_mask = node_mask.view(B, 1, 1, N)

        pos = o.coord_emb(X.to(dtype).unsqueeze(-1)) * node_mask_b.unsqueeze(-1)  # [B, N, 3, K]
        H = H_emb
        edge_attr = E_emb

        args = t_norm[:, None].float() * self._t_freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(dtype)
        # Every DiTe block starts both AdaLN projections with the same SiLU.
        mod_h = F.silu(o.node_time_embedding.mlp(t_freq))
        te_e = o.edge_time_embedding.mlp(t_freq)
        mod_e = F.silu(te_e)

        use_triton_now = self.use_triton and X.is_cuda and self._fits_triton_grid(B, N)
        # Keep PyTorch's autograd and compiler paths. The fused kernels address
        # one contiguous batch item per CUDA grid Y index on the current stream.
        fused = (
            use_triton_now and self.fuse_kernels and dtype == torch.bfloat16
            and not torch.compiler.is_compiling() and not torch.is_grad_enabled()
            and B <= 65535 and X.device.index == torch.cuda.current_device()
            and H_emb.is_contiguous() and E_emb.is_contiguous()
            and node_mask.is_contiguous() and pair_mask.is_contiguous()
        )
        norm_nodes = dense_kernels.graph_norm if fused else self._ln_nodes
        norm_edges = dense_kernels.graph_norm if fused else self._ln_edges

        for idx, (dit, egnn) in enumerate(zip(o.dit_layers, o.egnn_layers, strict=True)):
            lns = self._ln_params[idx]

            # 1) coord2distfn on dist_projection(pos) [B, N, 3, D]
            proj_pos = o.dist_projection(pos)
            if fused:
                dist = dense_kernels.distances(proj_pos, full=True)
            else:
                p_src = proj_pos.unsqueeze(2)
                p_tgt = proj_pos.unsqueeze(1)
                diff = p_src - p_tgt
                radial = (diff * diff).sum(dim=3)
                dotp = (p_src * p_tgt).sum(dim=3)
                norms = (proj_pos.float() ** 2).sum(dim=2).clamp(min=1e-6).sqrt().to(dtype)
                dist = torch.cat(
                    [
                        radial,
                        dotp,
                        norms.unsqueeze(2).expand(-1, -1, N, -1),
                        norms.unsqueeze(1).expand(-1, N, -1, -1),
                    ],
                    dim=-1,
                )

            # 2) DiTeBlock with factored projections
            s_msa, sc_msa, g_msa, s_mlp, sc_mlp, g_mlp = (
                dit.adaLN_modulation[1](mod_h).unsqueeze(1).chunk(6, dim=-1)
            )
            es_msa, esc_msa, eg_msa, es_mlp, esc_mlp, eg_mlp = (
                dit.adaLN_edge_modulation[1](mod_e).unsqueeze(1).unsqueeze(1).chunk(6, dim=-1)
            )
            if fused:
                x_norm = norm_nodes(H, *lns["norm1"], node_mask_f, inv_node_elems, sc_msa, s_msa)
                e_norm = norm_edges(edge_attr, *lns["norm1_edge"], pair_mask_f, inv_edge_elems, esc_msa, es_msa)
            else:
                x_norm = (
                    norm_nodes(H, *lns["norm1"], node_mask_f, inv_node_elems) * (1 + sc_msa) + s_msa
                ) * node_mask_b
                e_norm = (
                    norm_edges(edge_attr, *lns["norm1_edge"], pair_mask_f, inv_edge_elems) * (1 + esc_msa) + es_msa
                ) * pair_mask_b

            w_src, w_tgt, w_ed, b_fe, fe_rest = self._dit_splits[idx]
            h_src_p = F.linear(x_norm, w_src)
            h_tgt_p = F.linear(x_norm, w_tgt)
            ed_p = F.linear(torch.cat([e_norm, dist], dim=-1), w_ed, b_fe)
            if fused:
                msg = fe_rest[1](dense_kernels.message_activation(ed_p, h_src_p, h_tgt_p))
                x_agg = dense_kernels.neighbor_mean(msg, pair_mask_b, inv_deg)
            else:
                msg = fe_rest(ed_p + h_src_p.unsqueeze(2) + h_tgt_p.unsqueeze(1)) * pair_mask_b
                x_agg = msg.sum(dim=2) * inv_deg
            del msg

            qkv = dit.qkv_proj(x_agg)
            Q, K, V = qkv.chunk(3, dim=-1)
            # Joint reductions retain the same CUDA reduction tree once the
            # block height saturates, before a graph spans multiple blocks.
            if (
                fused and B >= 16 and 128 < N * h_dim <= 65536
                and lns["norm_q"][0] is None and lns["norm_q"] == lns["norm_k"]
            ):
                Q, K = norm_nodes(qkv, *lns["norm_q"], node_mask_f, inv_node_elems, joint_qk=True).chunk(2)
            else:
                Q = norm_nodes(Q, *lns["norm_q"], node_mask_f, inv_node_elems)
                K = norm_nodes(K, *lns["norm_k"], node_mask_f, inv_node_elems)
            Q = Q.view(B, N, dit.num_heads, dit.d_head).transpose(1, 2)
            K = K.view(B, N, dit.num_heads, dit.d_head).transpose(1, 2)
            V = V.view(B, N, dit.num_heads, dit.d_head).transpose(1, 2)
            attn_out = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask)
            attn_out = attn_out.transpose(1, 2).reshape(B, N, dit.hidden_size)
            y = dit.out_projection(attn_out) * node_mask_b

            y_e = dit.lin_edge0(y)
            if fused:
                H = dense_kernels.gated_residual(H, y, g_msa, node_mask_f)
                edge = dense_kernels.gated_residual(edge_attr, y_e, eg_msa, pair_mask_f)
                h_mod = norm_nodes(H, *lns["norm2"], node_mask_f, inv_node_elems, sc_mlp, s_mlp)
            else:
                H = (H + g_msa * y) * node_mask_b
                edge = (edge_attr + eg_msa * (y_e.unsqueeze(2) + y_e.unsqueeze(1))) * pair_mask_b
                h_mod = (
                    norm_nodes(H, *lns["norm2"], node_mask_f, inv_node_elems) * (1 + sc_mlp) + s_mlp
                ) * node_mask_b
            h_ff = norm_nodes(h_mod, *lns["ffn_norm"], node_mask_f, inv_node_elems)
            if fused:
                delta_h = dit.ffn[2](dense_kernels.swiglu(dit.ffn[0](h_ff)))
                H = dense_kernels.gated_residual(H, delta_h, g_mlp, node_mask_f)
            else:
                H = (H + g_mlp * dit.ffn(h_ff)) * node_mask_b

            # Both normalization paths mask the input before accumulating moments.
            e_in = dit.lin_edge1(torch.cat([edge, dist], dim=-1))
            if fused:
                e_mod = norm_edges(e_in, *lns["norm2_edge"], pair_mask_f, inv_edge_elems, esc_mlp, es_mlp)
            else:
                e_mod = (
                    norm_edges(e_in, *lns["norm2_edge"], pair_mask_f, inv_edge_elems) * (1 + esc_mlp) + es_mlp
                ) * pair_mask_b
            e_ff = norm_edges(e_mod, *lns["ffn_norm_edge"], pair_mask_f, inv_edge_elems)
            if fused:
                delta_e = dit.ffn_edge[2](dense_kernels.swiglu(dit.ffn_edge[0](e_ff)))
                edge_attr = dense_kernels.gated_residual(edge, delta_e, eg_mlp, pair_mask_f)
            else:
                edge_attr = (edge + eg_mlp * dit.ffn_edge(e_ff)) * pair_mask_b

            # 3) XEGNNK with factored phi_message + fused Triton aggregation
            x_w32, _, x_eps = lns["x_norm"]
            if fused:
                pos = dense_kernels.vector_norm(pos, node_mask_f, inv_n_nodes, x_w32, x_eps)
            else:
                pos_f = pos.float() * node_mask_f.unsqueeze(-1)
                pos_f = (pos_f - pos_f.sum(dim=1, keepdim=True) * inv_n_nodes) * node_mask_f.unsqueeze(-1)
                norm_p = torch.linalg.norm(pos_f, dim=2, keepdim=True) * node_mask_f.unsqueeze(-1)
                mean_norm = norm_p.sum(dim=1, keepdim=True) * inv_n_nodes
                pos_f = (x_w32.unsqueeze(0) * pos_f / (mean_norm + x_eps)) * node_mask_f.unsqueeze(-1)
                pos = pos_f.to(dtype)

            H_e = norm_nodes(egnn.h_projection(H), *lns["h_norm"], node_mask_f, inv_node_e_elems)
            dc = egnn.coord_projection(pos)
            if fused:
                rel_dist_feat = dense_kernels.distances(dc, full=False)
            else:
                dc_rel = dc.unsqueeze(2) - dc.unsqueeze(1)
                rel_dist_feat = (dc_rel * dc_rel).sum(dim=3)

            wt, ws, wed, wte, bpm, pm_rest = self._egnn_splits[idx]
            ht_p = F.linear(H_e, wt)
            hs_p = F.linear(H_e, ws)
            te_p = F.linear(te_e, wte)
            ed_m = F.linear(torch.cat([edge_attr, rel_dist_feat], dim=-1), wed, bpm)
            if fused:
                m_ij = pm_rest[1](dense_kernels.message_activation(ed_m, hs_p, ht_p, te_p))
            else:
                m_ij = pm_rest(ed_m + ht_p.unsqueeze(1) + hs_p.unsqueeze(2) + te_p.unsqueeze(1).unsqueeze(1))

            w_rad = egnn.phi_x(m_ij)
            clamp_val = float(egnn.coor_update_clamp_value or 0.0)
            use_cross = bool(egnn.use_cross_product)
            w_cross = egnn.phi_x_cross(m_ij) if use_cross else w_rad

            if use_triton_now:
                pos = _xegnnk_agg_op(pos, w_rad, w_cross, n_nodes, clamp_val, use_cross)
            else:
                pos = _pytorch_xegnnk_agg(pos, w_rad, w_cross, pair_mask_f, node_mask_f, clamp_val, use_cross)

        X_out = o.coord_pred(pos).squeeze(-1).float() * node_mask_f
        X_out = (X_out - X_out.sum(dim=1, keepdim=True) * (1.0 / n_f).view(B, 1, 1)) * node_mask_f
        return X_out
