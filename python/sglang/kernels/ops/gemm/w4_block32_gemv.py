"""Decode-width GEMV against W4 weights (asymmetric int4, bf16 block-32 affine).

The dense BF16 trunk keeps its BF16 weights for prefill plus a packed uint4
copy that the bandwidth-bound decode GEMV reads instead. Each 32-element group
stores a bf16 step and bf16 zero: w ~= zero + q * step, q in [0, 15]. Two
codes share a byte (low nibble = even k, high nibble = odd k).
"""

import torch
import triton
import triton.language as tl

_MX_BLOCK = 32


@triton.jit
def _w4_block32_gemv_kernel(
    X,
    W,
    S,
    Z,
    Y,
    M,
    N,
    K,
    stride_xm,
    stride_ym,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    rows = pid * BN + tl.arange(0, BN)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    cols = tl.arange(0, BK // 2)
    gcols = tl.arange(0, BK // 32)
    mrows = tl.arange(0, BM)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    num_groups = K // 32
    for k0 in tl.range(0, K, BK):
        kb = k0 // 2 + cols
        bmask = kb < (K // 2)
        packed = tl.load(
            W + rows64[:, None] * (K // 2) + kb[None, :],
            mask=rmask[:, None] & bmask[None, :],
            other=0,
        ).to(tl.int32)
        qlo = (packed & 0xF).to(tl.float32)
        qhi = ((packed >> 4) & 0xF).to(tl.float32)
        g = k0 // 32 + gcols
        gmask = rmask[:, None] & (g[None, :] < num_groups)
        step = tl.load(
            S + rows64[:, None] * num_groups + g[None, :],
            mask=gmask,
            other=0.0,
        ).to(tl.float32)
        zero = tl.load(
            Z + rows64[:, None] * num_groups + g[None, :],
            mask=gmask,
            other=0.0,
        ).to(tl.float32)
        klo = k0 + 2 * cols
        kmask = klo < K
        kmask1 = (klo + 1) < K
        for i in tl.static_range(BM):
            xlo = tl.load(
                X + i * stride_xm + klo,
                mask=(i < M) & kmask,
                other=0.0,
            ).to(tl.float32)
            xhi = tl.load(
                X + i * stride_xm + klo + 1,
                mask=(i < M) & kmask1,
                other=0.0,
            ).to(tl.float32)
            prod = qlo * xlo[None, :] + qhi * xhi[None, :]
            sum_qx = tl.sum(tl.reshape(prod, (BN, BK // 32, 16)), axis=2)
            xsum = tl.sum(tl.reshape(xlo + xhi, (BK // 32, 16)), axis=1)
            part = tl.sum(sum_qx * step + xsum[None, :] * zero, axis=1)
            acc += tl.where(mrows[:, None] == i, part[None, :], 0.0)
    out = acc.to(Y.dtype.element_ty)
    omask = (mrows[:, None] < M) & rmask[None, :]
    tl.store(
        Y + mrows[:, None].to(tl.int64) * stride_ym + rows64[None, :],
        out,
        mask=omask,
    )


def quantize_w4_block32(weight: torch.Tensor):
    """BF16 [N, K] -> (uint8 packed [N, K // 2], bf16 step/zero [N, K // 32]).

    Per 32-element group, searches a small clip grid around [min, max] and
    keeps the affine range with the lowest squared error; step/zero are rounded
    to bf16 before quantizing so the kernel dequant matches the stored params.
    """
    if weight.dim() != 2 or weight.shape[1] % _MX_BLOCK:
        raise ValueError(f"w4 needs [N, K] with K % 32 == 0, got {tuple(weight.shape)}")
    n, k = weight.shape
    w = weight.detach().contiguous()
    packed = torch.empty((n, k // 2), dtype=torch.uint8, device=w.device)
    step_out = torch.empty((n, k // _MX_BLOCK), dtype=torch.bfloat16, device=w.device)
    zero_out = torch.empty_like(step_out)
    chunk = max(1, (8 * 1024 * 1024) // k)
    for r0 in range(0, n, chunk):
        r1 = min(r0 + chunk, n)
        rc = r1 - r0
        wf = w[r0:r1].to(torch.float32).reshape(rc, k // _MX_BLOCK, _MX_BLOCK)
        lo = wf.amin(dim=-1)
        hi = wf.amax(dim=-1)
        mid = (lo + hi) * 0.5
        half = (hi - lo) * 0.5
        best_err = torch.full_like(lo, float("inf"))
        best_step = torch.empty_like(lo, dtype=torch.bfloat16)
        best_zero = torch.empty_like(lo, dtype=torch.bfloat16)
        best_q = torch.empty_like(wf, dtype=torch.uint8)
        for alpha in (1.0, 0.95, 0.90, 0.85, 0.80, 0.75):
            a_lo = mid - half * alpha
            a_hi = mid + half * alpha
            step_b = ((a_hi - a_lo) / 15.0).clamp_min(2.0**-126).to(torch.bfloat16)
            lo_b = a_lo.to(torch.bfloat16)
            step_f = step_b.float().unsqueeze(-1)
            lo_f = lo_b.float().unsqueeze(-1)
            q = torch.round((wf - lo_f) / step_f).clamp(0, 15)
            err = ((q * step_f + lo_f - wf) ** 2).sum(dim=-1)
            mask = err < best_err
            best_err = torch.where(mask, err, best_err)
            best_step = torch.where(mask, step_b, best_step)
            best_zero = torch.where(mask, lo_b, best_zero)
            q_u8 = q.to(torch.uint8)
            best_q = torch.where(mask.unsqueeze(-1), q_u8, best_q)
        step_out[r0:r1] = best_step
        zero_out[r0:r1] = best_zero
        nib = best_q.reshape(rc, k // 2, 2)
        packed[r0:r1] = (
            nib[..., 0].to(torch.int16) | (nib[..., 1].to(torch.int16) << 4)
        ).to(torch.uint8)
    return packed, step_out, zero_out


def _tile_config(n: int, k: int):
    if k <= 1024:
        return 32, 256, 4
    if k <= 1536:
        return 16, 512, 4
    if n >= 2048 and n <= 16384:
        return 32, 1024, 8
    return 16, 1024, 8


def w4_block32_gemv(
    x: torch.Tensor,
    w_u8: torch.Tensor,
    step: torch.Tensor,
    zero: torch.Tensor,
    out: torch.Tensor | None = None,
    dtype: torch.dtype | None = None,
):
    """x [M, K] bf16 @ w4 [N, K // 2] (affine g32) -> [M, N]."""
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    m, k = x2.shape
    n = w_u8.shape[0]
    out_dtype = dtype if dtype is not None else x.dtype
    if out is None:
        y = torch.empty((m, n), dtype=out_dtype, device=x.device)
    else:
        y = out
    if m == 0 or m > 8:
        raise ValueError(f"w4_block32_gemv supports 1 <= M <= 8, got {m}")
    bm = 1 if m == 1 else triton.next_power_of_2(m)
    bn, bk, num_warps = _tile_config(n, k)
    _w4_block32_gemv_kernel[(triton.cdiv(n, bn),)](
        x2,
        w_u8,
        step,
        zero,
        y,
        m,
        n,
        k,
        x2.stride(0),
        y.stride(0),
        BM=bm,
        BN=bn,
        BK=bk,
        num_warps=num_warps,
        num_stages=2,
    )
    if out is not None:
        return out
    return y.view(*x.shape[:-1], n)
