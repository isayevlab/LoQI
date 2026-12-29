"""Triton kernels for contiguous BF16 inference in the dense conformer model.

Keep the eager model's rounding boundaries. In particular, node broadcasts
round each addition separately and distances square a BF16 difference.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _round_bf16(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _silu(x):
    # CUDA's libdevice div_rn flushes subnormals. In this range exp(-x)
    # rounds to 1 in FP32, so multiplication by 0.5 preserves tiny values.
    y = tl.math.div_rn(x, 1.0 + libdevice.exp(-x))
    return tl.where(tl.abs(x) < 1e-30, x * 0.5, y)


@triton.jit
def _message_activation_kernel(
    edge, src, tgt, time, output, n, time_stride, C: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n * n * C
    offset = b * n * n * C + i
    x = tl.load(edge + offset, valid, 0).to(tl.float32)
    a = tl.load(src + (b * n + i // C // n) * C + i % C, valid, 0).to(tl.float32)
    z = tl.load(tgt + b * n * C + i % (n * C), valid, 0).to(tl.float32)
    if time is None:
        x = _round_bf16(_round_bf16(x + a) + z)
    else:
        # XEGNNK adds target before source, then adds the time projection.
        t = tl.load(time + b * time_stride + i % C).to(tl.float32)
        x = _round_bf16(_round_bf16(_round_bf16(x + z) + a) + t)
    tl.store(output + offset, _silu(x), valid)


def message_activation(edge: torch.Tensor, src: torch.Tensor, tgt: torch.Tensor, time=None) -> torch.Tensor:
    """Fuse projected node broadcasts and SiLU before the message MLP's final linear layer."""
    b, n, _, c = edge.shape
    out = torch.empty_like(edge)
    block = 1024
    _message_activation_kernel[(triton.cdiv(n * n * c, block), b)](
        edge, src, tgt, time, out, n, time.stride(0) if time is not None else 0, c, block
    )
    return out


@triton.jit
def _masked_neighbors(x, mask, row, n, start, channels, C: tl.constexpr, LANES: tl.constexpr):
    j = start + tl.arange(0, LANES)
    keep = tl.load(mask + row * n + j, j < n, 0)
    offsets = (row * n + j[:, None]) * C + channels[None, :]
    return tl.load(x + offsets, j[:, None] < n, 0).to(tl.float32) * keep[:, None]


@triton.jit
def _neighbor_mean_kernel(x, mask, inv, out, n, C: tl.constexpr, LANES: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    channels = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    # Match PyTorch's four FP32 accumulators per thread. For >=64 neighbors
    # the strided reduction splits across four warps and combines 0+2, 1+3.
    a = tl.full((LANES, BLOCK), 0., tl.float32)
    b = a
    c = a
    d = a
    for r in tl.range(0, n, 4 * LANES):
        a += _masked_neighbors(x, mask, row, n, r, channels, C, LANES)
        b += _masked_neighbors(x, mask, row, n, r + LANES, channels, C, LANES)
        c += _masked_neighbors(x, mask, row, n, r + 2 * LANES, channels, C, LANES)
        d += _masked_neighbors(x, mask, row, n, r + 3 * LANES, channels, C, LANES)
    sums = a + b + c + d
    if LANES == 1:
        total = tl.reshape(sums, (BLOCK,))
    else:
        lo, hi = tl.split(tl.trans(tl.reshape(sums, (2, 2, BLOCK)), 1, 2, 0))
        total = tl.sum(lo + hi, 0)
    factor = tl.load(inv + row // n).to(tl.float32)
    tl.store(out + row * C + channels, _round_bf16(total) * factor)


def neighbor_mean(x, mask, inv):
    """Mask and average neighbor messages without a second [B, N, N, C] allocation."""
    b, n, _, c = x.shape
    # At ceil(n / 4) >= 256 PyTorch may split a reduction across thread blocks.
    if c != 256 or n > 1020:
        return (x * mask).sum(2) * inv
    out = x.new_empty((b, n, c))
    lanes, block = (1, 256) if n < 64 else (4, 64)
    _neighbor_mean_kernel[(b * n, c // block)](
        x, mask, inv, out, n, c, lanes, block, num_warps=2, enable_fp_fusion=False
    )
    return out


@triton.jit
def _distance_kernel(pos, out, n, D: tl.constexpr, FULL: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n * n * D
    src = (b * n + i // D // n) * 3 * D + i % D
    tgt = (b * n + i // D % n) * 3 * D + i % D
    radial = tl.full((BLOCK,), 0, tl.float32)
    dot = tl.full((BLOCK,), 0, tl.float32)
    norm_src = tl.full((BLOCK,), 0, tl.float32)
    norm_tgt = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(3):
        x = tl.load(pos + src + j * D, valid, 0).to(tl.float32)
        y = tl.load(pos + tgt + j * D, valid, 0).to(tl.float32)
        diff = _round_bf16(x - y)
        radial += _round_bf16(diff * diff)
        if FULL:
            dot += _round_bf16(x * y)
            norm_src += x * x
            norm_tgt += y * y
    if FULL:
        offset = ((b * n * n + i // D) * 4) * D + i % D
        tl.store(out + offset, radial, valid)
        tl.store(out + offset + D, dot, valid)
        tl.store(out + offset + 2 * D, tl.math.sqrt_rn(tl.maximum(norm_src, 1e-6)), valid)
        tl.store(out + offset + 3 * D, tl.math.sqrt_rn(tl.maximum(norm_tgt, 1e-6)), valid)
    else:
        tl.store(out + b * n * n * D + i, radial, valid)


def distances(pos: torch.Tensor, *, full: bool) -> torch.Tensor:
    """Generate radial features and optional dot products and norms without a [B,N,N,3,D] tensor."""
    b, n, _, d = pos.shape
    out = pos.new_empty((b, n, n, (4 if full else 1) * d))
    block = 256
    _distance_kernel[(triton.cdiv(n * n * d, block), b)](
        pos, out, n, d, full, block, enable_fp_fusion=False
    )
    return out


@triton.jit
def _moment_kernel(x, mask, inv, total, scratch, rows, stride, C: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    projection = tl.program_id(2)
    batch = b + projection * tl.num_programs(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < rows * C
    row = b * rows + i // C
    value = tl.load(x + row * stride + projection * C + i % C, valid, 0).to(tl.float32)
    keep = tl.load(mask + row, valid, 0)
    if total is not None:
        mean = tl.load(total + batch) * tl.load(inv + b)
        delta = value - mean
        value = delta * delta
    tl.store(scratch + batch * rows * C + i, value * keep, valid)


@triton.jit
def _normalize_kernel(
    x, mask, inv, total, squares, weight, bias, scale, shift, out, eps, rows, stride, cond_stride,
    C: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(1)
    projection = tl.program_id(2)
    batch = b + projection * tl.num_programs(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < rows * C
    row = b * rows + i // C
    value = tl.load(x + row * stride + projection * C + i % C, valid, 0).to(tl.float32)
    keep = tl.load(mask + row, valid, 0)
    inverse = tl.load(inv + b)
    mean = tl.load(total + batch) * inverse
    var = tl.load(squares + batch) * inverse
    value = (value - mean) * tl.rsqrt(var + eps)
    if weight is not None:
        value = value * tl.load(weight + i % C) + tl.load(bias + i % C)
    if scale is not None:
        coeff = tl.load(scale + b * cond_stride + i % C).to(tl.float32)
        offset = tl.load(shift + b * cond_stride + i % C).to(tl.float32)
        value = _round_bf16(_round_bf16(value) * _round_bf16(1.0 + coeff)) + offset
    tl.store(out + batch * rows * C + i, value * keep, valid)


def graph_norm(x, weight, bias, eps, mask, inv, scale=None, shift=None, *, joint_qk=False):
    """Normalize each graph globally with eager FP32 reductions and optional AdaLN modulation.

    Use the same PyTorch reductions as the unfused implementation to preserve
    accumulation order. The intermediate FP32 allocation is reused for both sums.
    With joint_qk, the third grid axis selects Q or K from a packed QKV tensor.
    Both use the same mask, denominator and non-affine normalization.
    """
    b, c = x.size(0), x.size(-1)
    rows = x.numel() // (b * c)
    projections = 2 if joint_qk else 1
    if joint_qk:
        c //= 3
    scratch = torch.empty((projections * b, rows * c), device=x.device, dtype=torch.float32)
    block = 1024
    grid = (triton.cdiv(rows * c, block), b, projections)
    stride = x.stride(-2)
    _moment_kernel[grid](x, mask, inv, None, scratch, rows, stride, c, block)
    total = scratch.sum(1)
    # Round the scaled mean before subtraction, matching eager FP32.
    _moment_kernel[grid](x, mask, inv, total, scratch, rows, stride, c, block, enable_fp_fusion=False)
    squares = scratch.sum(1)
    out = x.new_empty((2 * b, rows, c) if joint_qk else x.shape)
    _normalize_kernel[grid](
        x, mask, inv, total, squares, weight, bias, scale, shift, out, eps, rows, stride,
        scale.stride(0) if scale is not None else 0, c, block, enable_fp_fusion=False,
    )
    return out


@triton.jit
def _residual_kernel(
    edge, update, gate, mask, output, n, rows, stride, C: tl.constexpr, BROADCAST: tl.constexpr, BLOCK: tl.constexpr,
):
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < rows * C
    offset = b * rows * C + i
    base = tl.load(edge + offset, valid, 0).to(tl.float32)
    factor = tl.load(gate + b * stride + i % C).to(tl.float32)
    keep = tl.load(mask + offset // C, valid, 0)
    if BROADCAST:
        src = tl.load(update + (b * n + i // C // n) * C + i % C, valid, 0).to(tl.float32)
        tgt = tl.load(update + b * n * C + i % (n * C), valid, 0).to(tl.float32)
        delta = _round_bf16(src + tgt)
    else:
        delta = tl.load(update + offset, valid, 0).to(tl.float32)
    result = (base + _round_bf16(factor * delta)) * keep
    tl.store(output + offset, result, valid)


def gated_residual(edge, update, gate, mask):
    """Apply a gated node or edge update, optionally broadcasting node projections."""
    b, n, c = edge.size(0), edge.size(1), edge.size(-1)
    rows = n * n if edge.ndim == 4 else n
    out = torch.empty_like(edge)
    block = 1024
    _residual_kernel[(triton.cdiv(rows * c, block), b)](
        edge, update, gate, mask, out, n, rows, gate.stride(0), c, update.ndim < edge.ndim, block,
    )
    return out


@triton.jit
def _swiglu_kernel(x, out, numel, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    col = i + (i // WIDTH) * WIDTH
    gate = tl.load(x + col, i < numel, 0).to(tl.float32)
    value = tl.load(x + col + WIDTH, i < numel, 0).to(tl.float32)
    tl.store(out + i, _round_bf16(_silu(gate)) * value, i < numel)


def swiglu(x):
    """Gate a contiguous, double-width projection without a separate SiLU tensor."""
    width = x.size(-1) // 2
    out = x.new_empty((*x.shape[:-1], width))
    block = 1024
    _swiglu_kernel[(triton.cdiv(out.numel(), block),)](x, out, out.numel(), width, block)
    return out


@triton.jit
def _center_kernel(x, sums, inv, mask, norms, n, K: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n * K
    base = b * n * 3 * K + i // K * 3 * K + i % K
    keep = tl.load(mask + b * n + i // K, valid, 0)
    scale = tl.load(inv + b)
    total = tl.full((BLOCK,), 0., tl.float32)
    for j in tl.static_range(3):
        pos = tl.load(x + base + j * K, valid, 0)
        shift = tl.load(sums + b * 3 * K + j * K + i % K) * scale
        centered = (pos - shift) * keep
        tl.store(x + base + j * K, centered, valid)
        # Match the three FP32 squares in torch.linalg.norm. Contracting
        # the adds can shift a final BF16 channel by one representable value.
        total += centered * centered
    tl.store(norms + b * n * K + i, tl.math.sqrt_rn(total), valid)


@triton.jit
def _vector_scale_kernel(x, norm_sum, inv, w, eps, out, n, K: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < n * 3 * K
    offset = b * n * 3 * K + i
    centered = tl.load(x + offset, valid, 0)
    scale = tl.load(w + i % K)
    denominator = tl.load(norm_sum + b * K + i % K) * tl.load(inv + b) + eps
    tl.store(out + offset, tl.math.div_rn(scale * centered, denominator), valid)


def vector_norm(pos, mask, inv, weight, eps):
    """Normalize zero-padded vector channels, keeping both atom sums in FP32."""
    b, n, _, k = pos.shape
    # pos is BF16 with zero padding. Center only its private FP32 copy.
    x = pos.to(dtype=torch.float32, copy=True)
    norms = x.new_empty((b, n, k))
    block = 256
    _center_kernel[(triton.cdiv(n * k, block), b)](
        x, x.sum(1), inv, mask, norms, n, k, block, enable_fp_fusion=False
    )
    out = torch.empty_like(pos)
    _vector_scale_kernel[(triton.cdiv(n * 3 * k, block), b)](
        x, norms.sum(1), inv, weight, eps, out, n, k, block, enable_fp_fusion=False
    )
    return out
