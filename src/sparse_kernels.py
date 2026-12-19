"""Triton kernels for sparse SwiGLU FFN decode (one token): only the selected neurons' weights are read.

  h[j]  = silu(Wg[idx_j] . x) * (Wu[idx_j] . x)        j = 0..M-1   (row-gather GEMV, gate+up fused)
  y     = sum_j h[j] * WdT[idx_j, :]                                 (row-gather weighted sum; WdT = Wd^T, [I, H])

Wg, Wu: [I, H] (original nn.Linear layout), WdT: [I, H] contiguous copy of down_proj.weight.T.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _gate_up_kernel(x_ptr, wg_ptr, wu_ptr, idx_ptr, h_ptr, M, H, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < M
    rows = tl.load(idx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
    acc_g = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for h0 in range(0, H, BLOCK_H):
        offs_h = h0 + tl.arange(0, BLOCK_H)
        mask_h = offs_h < H
        x = tl.load(x_ptr + offs_h, mask=mask_h, other=0.0).to(tl.float32)
        ptr = rows[:, None] * H + offs_h[None, :]
        m2 = mask_m[:, None] & mask_h[None, :]
        wg = tl.load(wg_ptr + ptr, mask=m2, other=0.0).to(tl.float32)
        wu = tl.load(wu_ptr + ptr, mask=m2, other=0.0).to(tl.float32)
        acc_g += tl.sum(wg * x[None, :], axis=1)
        acc_u += tl.sum(wu * x[None, :], axis=1)
    h = acc_g * tl.sigmoid(acc_g) * acc_u
    tl.store(h_ptr + offs_m, h, mask=mask_m)


@triton.jit
def _down_kernel(h_ptr, wdt_ptr, idx_ptr, y_ptr, M, H, ROWS_PER_SPLIT, BLOCK_M: tl.constexpr, BLOCK_H: tl.constexpr):
    """Grid (H/BLOCK_H, splits): each program sums its slice of the selected neurons; partials are atomically added."""
    pid = tl.program_id(0)
    sid = tl.program_id(1)
    offs_h = pid * BLOCK_H + tl.arange(0, BLOCK_H)
    mask_h = offs_h < H
    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    m_lo = sid * ROWS_PER_SPLIT
    m_hi = tl.minimum(m_lo + ROWS_PER_SPLIT, M)
    for m0 in range(m_lo, m_hi, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < m_hi
        rows = tl.load(idx_ptr + offs_m, mask=mask_m, other=0).to(tl.int64)
        hv = tl.load(h_ptr + offs_m, mask=mask_m, other=0.0)
        w = tl.load(wdt_ptr + rows[:, None] * H + offs_h[None, :], mask=mask_m[:, None] & mask_h[None, :], other=0.0).to(tl.float32)
        acc += tl.sum(w * hv[:, None], axis=0)
    tl.atomic_add(y_ptr + offs_h, acc, mask=mask_h)


def sparse_swiglu(x: torch.Tensor, wg: torch.Tensor, wu: torch.Tensor, wdt: torch.Tensor, idx: torch.Tensor,
                  bm1=16, bh1=256, bm2=32, bh2=256, splits=32) -> torch.Tensor:
    """x: [H] (bf16), idx: [M] int32/int64 neuron ids. Returns y: [H] in x.dtype."""
    H, M = x.shape[-1], idx.numel()
    h = torch.empty(M, device=x.device, dtype=torch.float32)
    _gate_up_kernel[(triton.cdiv(M, bm1),)](x, wg, wu, idx, h, M, H, BLOCK_M=bm1, BLOCK_H=bh1)
    y = torch.zeros(H, device=x.device, dtype=torch.float32)
    rows = triton.cdiv(triton.cdiv(M, splits), bm2) * bm2
    _down_kernel[(triton.cdiv(H, bh2), triton.cdiv(M, rows))](h, wdt, idx, y, M, H, rows, BLOCK_M=bm2, BLOCK_H=bh2)
    return y.to(x.dtype)
