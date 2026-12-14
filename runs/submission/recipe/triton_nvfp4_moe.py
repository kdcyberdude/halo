#!/usr/bin/env python3
"""Triton grouped NVFP4 expert matrix products for Inkling sparse layers."""
from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)


@triton.jit
def _e2m1(code):
    magnitude = code & 7
    exponent = magnitude >> 1
    mantissa = (magnitude & 1).to(tl.float32)
    value = tl.where(exponent == 0, mantissa * 0.5, (1.0 + mantissa * 0.5) * pow2(exponent - 1))
    return value * tl.where(code >= 8, -1.0, 1.0)


@triton.jit
def _find_expert(pid_m, tile_ends_ptr, E: tl.constexpr):
    """Exact binary search for smallest e in [0, E) with tile_ends[e] > pid_m (unrolled in 8 ops, supports E<=256)."""
    lo = 0
    hi = E - 1
    for _ in tl.static_range(8):
        mid = (lo + hi) >> 1
        val = tl.load(tile_ends_ptr + mid)
        go_right = val <= pid_m
        lo = tl.where(go_right, mid + 1, lo)
        hi = tl.where(go_right, hi, mid)
    return lo


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=2),
    ],
    key=["N", "K", "E"],
)
@triton.jit
def _nvfp4_grouped_fwd_bm64(
    x_ptr,
    w_data_ptr,
    w_scales_ptr,
    w_global_ptr,
    y_ptr,
    starts_ptr,
    ends_ptr,
    tile_ends_ptr,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    rows_per_scale,
    num_scale_groups,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    total_tiles = tl.load(tile_ends_ptr + (E - 1))
    if pid_m >= total_tiles:
        return

    e = _find_expert(pid_m, tile_ends_ptr, E)
    tile_start = tl.where(e == 0, 0, tl.load(tile_ends_ptr + tl.maximum(e - 1, 0)))
    local_tile = pid_m - tile_start

    m_start = tl.load(starts_ptr + e) + local_tile * BLOCK_M
    m_end = tl.load(ends_ptr + e)

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < m_end
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    e_i64 = e.to(tl.int64)
    gs_idx = e_i64 * num_scale_groups + (offs_n // rows_per_scale)
    gs = tl.load(w_global_ptr + gs_idx, mask=mask_n, other=0.0).to(tl.float32)

    w_data_base = w_data_ptr + (e_i64 * N + offs_n[:, None].to(tl.int64)) * (K // 2)
    w_scale_base = w_scales_ptr + (e_i64 * N + offs_n[:, None].to(tl.int64)) * (K // 16)

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    offs_k_packed = tl.arange(0, BLOCK_K // 2)
    offs_k_scale = tl.arange(0, BLOCK_K // 16)
    offs_k = tl.arange(0, BLOCK_K)

    for k0 in range(0, K, BLOCK_K):
        a = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + (k0 + offs_k[None, :]).to(tl.int64) * stride_xk,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)

        packed = tl.load(w_data_base + (k0 // 2 + offs_k_packed[None, :]), mask=mask_n[:, None], other=0).to(tl.int32)
        sc = tl.load(w_scale_base + (k0 // 16 + offs_k_scale[None, :]), mask=mask_n[:, None], other=0.0).to(tl.float32)
        sc = mul_rn(sc, gs[:, None])

        elems = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_N, BLOCK_K // 16, 16])
        w_bf16 = tl.reshape(mul_rn(elems, sc[:, :, None]), [BLOCK_N, BLOCK_K]).to(tl.bfloat16)

        acc = tl.dot(a, tl.trans(w_bf16), acc)

    tl.store(
        y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_K": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["N", "K", "E"],
)
@triton.jit
def _nvfp4_grouped_bwd_bm64(
    dy_ptr,
    w_data_ptr,
    w_scales_ptr,
    w_global_ptr,
    dx_ptr,
    starts_ptr,
    ends_ptr,
    tile_ends_ptr,
    stride_dym,
    stride_dyn,
    stride_dxm,
    stride_dxk,
    rows_per_scale,
    num_scale_groups,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    total_tiles = tl.load(tile_ends_ptr + (E - 1))
    if pid_m >= total_tiles:
        return

    e = _find_expert(pid_m, tile_ends_ptr, E)
    tile_start = tl.where(e == 0, 0, tl.load(tile_ends_ptr + tl.maximum(e - 1, 0)))
    local_tile = pid_m - tile_start

    m_start = tl.load(starts_ptr + e) + local_tile * BLOCK_M
    m_end = tl.load(ends_ptr + e)

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < m_end
    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K

    e_i64 = e.to(tl.int64)
    offs_k_packed = (k0 // 2) + tl.arange(0, BLOCK_K // 2)
    offs_k_scale = (k0 // 16) + tl.arange(0, BLOCK_K // 16)
    offs_n_local = tl.arange(0, BLOCK_N)

    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + offs_n_local
        mask_n = offs_n < N

        dy = tl.load(
            dy_ptr + offs_m[:, None].to(tl.int64) * stride_dym + offs_n[None, :].to(tl.int64) * stride_dyn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)

        row_base = e_i64 * N + offs_n[:, None].to(tl.int64)
        packed = tl.load(w_data_ptr + row_base * (K // 2) + offs_k_packed[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        sc = tl.load(w_scales_ptr + row_base * (K // 16) + offs_k_scale[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        gs_idx = e_i64 * num_scale_groups + (offs_n // rows_per_scale)
        gs = tl.load(w_global_ptr + gs_idx, mask=mask_n, other=0.0).to(tl.float32)
        sc = mul_rn(sc, gs[:, None])

        elems = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_N, BLOCK_K // 16, 16])
        w_bf16 = tl.reshape(mul_rn(elems, sc[:, :, None]), [BLOCK_N, BLOCK_K]).to(tl.bfloat16)

        acc = tl.dot(dy, w_bf16, acc)

    tl.store(
        dx_ptr + offs_m[:, None].to(tl.int64) * stride_dxm + offs_k[None, :].to(tl.int64) * stride_dxk,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_k[None, :],
    )


def _prepare_tile_schedule(offs: torch.Tensor, block_m: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    # 100% on-GPU sync-free schedule! (NEVER use `starts[0] = 0` which copies a pageable CPU scalar -> cudaStreamSynchronize!)
    offs_i32 = offs.to(torch.int32).contiguous()
    starts = F.pad(offs_i32[:-1], (1, 0), value=0)
    counts = offs_i32 - starts
    tiles_per_e = (counts + block_m - 1) // block_m
    tile_ends = torch.cumsum(tiles_per_e, dim=0, dtype=torch.int32)
    return starts, offs_i32, tile_ends


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_N": 64, "BLOCK_K": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_N": 128, "BLOCK_K": 128}, num_warps=8, num_stages=2),
    ],
    key=["N", "K", "E"],
)
@triton.jit
def _mxfp8_grouped_fwd_bm64(
    x_ptr,
    w_data_ptr,
    w_scales_ptr,
    y_ptr,
    starts_ptr,
    ends_ptr,
    tile_ends_ptr,
    stride_xm,
    stride_xk,
    stride_ym,
    stride_yn,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    total_tiles = tl.load(tile_ends_ptr + (E - 1))
    if pid_m >= total_tiles:
        return
    e = _find_expert(pid_m, tile_ends_ptr, E)
    tile_start = tl.where(e == 0, 0, tl.load(tile_ends_ptr + tl.maximum(e - 1, 0)))
    local_tile = pid_m - tile_start
    m_start = tl.load(starts_ptr + e) + local_tile * BLOCK_M
    m_end = tl.load(ends_ptr + e)

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < m_end
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N

    e_i64 = e.to(tl.int64)
    w_data_base = w_data_ptr + (e_i64 * N + offs_n[:, None].to(tl.int64)) * K
    w_scale_base = w_scales_ptr + (e_i64 * N + offs_n[:, None].to(tl.int64)) * (K // 32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    offs_k = tl.arange(0, BLOCK_K)
    offs_k_scale = tl.arange(0, BLOCK_K // 32)

    for k0 in range(0, K, BLOCK_K):
        a = tl.load(
            x_ptr + offs_m[:, None].to(tl.int64) * stride_xm + (k0 + offs_k[None, :]).to(tl.int64) * stride_xk,
            mask=mask_m[:, None],
            other=0.0,
        ).to(tl.bfloat16)
        elems = tl.load(w_data_base + (k0 + offs_k[None, :]), mask=mask_n[:, None], other=0.0).to(tl.float32)
        codes = tl.load(w_scale_base + (k0 // 32 + offs_k_scale[None, :]), mask=mask_n[:, None], other=0).to(tl.int32)
        sc = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        w_bf16 = tl.reshape(mul_rn(tl.reshape(elems, [BLOCK_N, BLOCK_K // 32, 32]), sc[:, :, None]), [BLOCK_N, BLOCK_K]).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w_bf16), acc)

    tl.store(
        y_ptr + offs_m[:, None].to(tl.int64) * stride_ym + offs_n[None, :].to(tl.int64) * stride_yn,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_K": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_K": 64, "BLOCK_N": 128}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_K": 128, "BLOCK_N": 128}, num_warps=8, num_stages=2),
    ],
    key=["N", "K", "E"],
)
@triton.jit
def _mxfp8_grouped_bwd_bm64(
    dy_ptr,
    w_data_ptr,
    w_scales_ptr,
    dx_ptr,
    starts_ptr,
    ends_ptr,
    tile_ends_ptr,
    stride_dym,
    stride_dyn,
    stride_dxm,
    stride_dxk,
    N: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    total_tiles = tl.load(tile_ends_ptr + (E - 1))
    if pid_m >= total_tiles:
        return
    e = _find_expert(pid_m, tile_ends_ptr, E)
    tile_start = tl.where(e == 0, 0, tl.load(tile_ends_ptr + tl.maximum(e - 1, 0)))
    local_tile = pid_m - tile_start
    m_start = tl.load(starts_ptr + e) + local_tile * BLOCK_M
    m_end = tl.load(ends_ptr + e)

    offs_m = m_start + tl.arange(0, BLOCK_M)
    mask_m = offs_m < m_end
    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    mask_k = offs_k < K
    e_i64 = e.to(tl.int64)
    offs_k_scale = (k0 // 32) + tl.arange(0, BLOCK_K // 32)
    offs_n_local = tl.arange(0, BLOCK_N)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype=tl.float32)

    for n0 in range(0, N, BLOCK_N):
        offs_n = n0 + offs_n_local
        mask_n = offs_n < N
        dy = tl.load(
            dy_ptr + offs_m[:, None].to(tl.int64) * stride_dym + offs_n[None, :].to(tl.int64) * stride_dyn,
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        ).to(tl.bfloat16)
        row_base = e_i64 * N + offs_n[:, None].to(tl.int64)
        elems = tl.load(w_data_ptr + row_base * K + offs_k[None, :], mask=mask_n[:, None], other=0.0).to(tl.float32)
        codes = tl.load(w_scales_ptr + row_base * (K // 32) + offs_k_scale[None, :], mask=mask_n[:, None], other=0).to(tl.int32)
        sc = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
        w_bf16 = tl.reshape(mul_rn(tl.reshape(elems, [BLOCK_N, BLOCK_K // 32, 32]), sc[:, :, None]), [BLOCK_N, BLOCK_K]).to(tl.bfloat16)
        acc = tl.dot(dy, w_bf16, acc)

    tl.store(
        dx_ptr + offs_m[:, None].to(tl.int64) * stride_dxm + offs_k[None, :].to(tl.int64) * stride_dxk,
        acc.to(tl.bfloat16),
        mask=mask_m[:, None] & mask_k[None, :],
    )


def nvfp4_grouped_mm_fwd(
    mat_a: torch.Tensor,
    bank: FrozenExpertBank,
    starts: torch.Tensor,
    ends: torch.Tensor,
    tile_ends: torch.Tensor,
    block_m: int = 64,
) -> torch.Tensor:
    x = mat_a.contiguous()
    M, K = x.shape
    E, N = bank.num_experts, bank.out_features
    assert K % 128 == 0 and E <= 256, f"Unsupported MoE bank shape K={K}, E={E}"
    y = torch.empty((M, N), dtype=torch.bfloat16, device=x.device)
    if M == 0:
        return y.to(mat_a.dtype)
    max_tiles = M // block_m + E

    def grid(meta):
        return (max_tiles, triton.cdiv(N, meta["BLOCK_N"]))

    if bank.quant_format == "nvfp4":
        gscale = bank.global_scale.float().contiguous()
        num_groups = gscale.shape[1] if gscale.dim() == 2 else 1
        rows_per_scale = N // num_groups
        _nvfp4_grouped_fwd_bm64[grid](
            x, bank.data.contiguous(), bank.scales.contiguous(), gscale, y,
            starts, ends, tile_ends,
            x.stride(0), x.stride(1), y.stride(0), y.stride(1),
            rows_per_scale, num_groups, N=N, K=K, E=E, BLOCK_M=block_m,
        )
    else:
        _mxfp8_grouped_fwd_bm64[grid](
            x, bank.data.contiguous(), bank.scales.contiguous(), y,
            starts, ends, tile_ends,
            x.stride(0), x.stride(1), y.stride(0), y.stride(1),
            N=N, K=K, E=E, BLOCK_M=block_m,
        )
    return y if mat_a.dtype == torch.bfloat16 else y.to(mat_a.dtype)


def nvfp4_grouped_mm_bwd(
    grad_output: torch.Tensor,
    bank: FrozenExpertBank,
    starts: torch.Tensor,
    ends: torch.Tensor,
    tile_ends: torch.Tensor,
    block_m: int = 64,
) -> torch.Tensor:
    dy = grad_output.contiguous()
    M, N = dy.shape
    E, K = bank.num_experts, bank.in_features
    assert K % 128 == 0 and E <= 256, f"Unsupported MoE bank shape K={K}, E={E}"
    dx = torch.empty((M, K), dtype=torch.bfloat16, device=dy.device)
    if M == 0:
        return dx.to(grad_output.dtype)
    max_tiles = M // block_m + E

    def grid(meta):
        return (max_tiles, triton.cdiv(K, meta["BLOCK_K"]))

    if bank.quant_format == "nvfp4":
        gscale = bank.global_scale.float().contiguous()
        num_groups = gscale.shape[1] if gscale.dim() == 2 else 1
        rows_per_scale = N // num_groups
        _nvfp4_grouped_bwd_bm64[grid](
            dy, bank.data.contiguous(), bank.scales.contiguous(), gscale, dx,
            starts, ends, tile_ends,
            dy.stride(0), dy.stride(1), dx.stride(0), dx.stride(1),
            rows_per_scale, num_groups, N=N, K=K, E=E, BLOCK_M=block_m,
        )
    else:
        _mxfp8_grouped_bwd_bm64[grid](
            dy, bank.data.contiguous(), bank.scales.contiguous(), dx,
            starts, ends, tile_ends,
            dy.stride(0), dy.stride(1), dx.stride(0), dx.stride(1),
            N=N, K=K, E=E, BLOCK_M=block_m,
        )
    return dx if grad_output.dtype == torch.bfloat16 else dx.to(grad_output.dtype)


class _TritonNVFP4GroupedMM(torch.autograd.Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor, bank: FrozenExpertBank) -> torch.Tensor:
        # Use BLOCK_M=128 when average tokens/expert >= 128 (2x weight reuse in registers -> ~1.5x faster!)
        bm = 128 if mat_a.shape[0] >= bank.num_experts * 128 else 64
        starts, ends, tile_ends = _prepare_tile_schedule(offs, bm)
        ctx.bank = bank
        ctx.in_dtype = mat_a.dtype
        ctx.bm = bm
        ctx.save_for_backward(starts, ends, tile_ends)
        return nvfp4_grouped_mm_fwd(mat_a, bank, starts, ends, tile_ends, block_m=bm)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None
        starts, ends, tile_ends = ctx.saved_tensors
        dx = nvfp4_grouped_mm_bwd(grad_output, ctx.bank, starts, ends, tile_ends, block_m=ctx.bm)
        return dx.to(ctx.in_dtype), None, None


def triton_nvfp4_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor) -> torch.Tensor:
    return _TritonNVFP4GroupedMM.apply(mat_a, offs, bank)


@triton.jit
def _softcapped_swiglu_fwd_kernel(
    gu_ptr, out_ptr, M, H: tl.constexpr, CAP_G: tl.constexpr, CAP_U: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    base = row * (2 * H) + offs
    g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + base + H, mask=mask, other=0.0).to(tl.float32)
    # exact tanh(x) = 2 * sigmoid(2*x) - 1
    tg = 2.0 * tl.sigmoid(2.0 * (g / CAP_G)) - 1.0
    tu = 2.0 * tl.sigmoid(2.0 * (u / CAP_U)) - 1.0
    sg = tl.sigmoid(g)
    out = (CAP_G * tg) * sg * (CAP_U * tu)
    tl.store(out_ptr + row * H + offs, out.to(tl.bfloat16), mask=mask)


@triton.jit
def _softcapped_swiglu_bwd_kernel(
    gu_ptr, dout_ptr, dgu_ptr, M, H: tl.constexpr, CAP_G: tl.constexpr, CAP_U: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    col_block = tl.program_id(1)
    offs = col_block * BLOCK + tl.arange(0, BLOCK)
    mask = offs < H
    base = row * (2 * H) + offs
    g = tl.load(gu_ptr + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(gu_ptr + base + H, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + row * H + offs, mask=mask, other=0.0).to(tl.float32)
    tg = 2.0 * tl.sigmoid(2.0 * (g / CAP_G)) - 1.0
    tu = 2.0 * tl.sigmoid(2.0 * (u / CAP_U)) - 1.0
    sg = tl.sigmoid(g)
    g_val = CAP_G * tg
    u_val = CAP_U * tu
    dg_val = 1.0 - tg * tg
    du_val = 1.0 - tu * tu
    dsg = sg * (1.0 - sg)
    dg = dout * u_val * (dg_val * sg + g_val * dsg)
    du = dout * (g_val * sg) * du_val
    tl.store(dgu_ptr + base, dg.to(tl.bfloat16), mask=mask)
    tl.store(dgu_ptr + base + H, du.to(tl.bfloat16), mask=mask)


class _TritonSoftcappedSwiGLUPacked(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate_up: torch.Tensor, cap_g: float, cap_u: float) -> torch.Tensor:
        gu = gate_up.contiguous()
        M, two_H = gu.shape
        H = two_H // 2
        out = torch.empty((M, H), dtype=torch.bfloat16, device=gu.device)
        ctx.save_for_backward(gu)
        ctx.cap_g = float(cap_g)
        ctx.cap_u = float(cap_u)
        ctx.in_dtype = gate_up.dtype
        if M > 0:
            BLOCK = 256
            grid = (M, triton.cdiv(H, BLOCK))
            _softcapped_swiglu_fwd_kernel[grid](gu, out, M, H=H, CAP_G=ctx.cap_g, CAP_U=ctx.cap_u, BLOCK=BLOCK)
        return out if gate_up.dtype == torch.bfloat16 else out.to(gate_up.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (gu,) = ctx.saved_tensors
        dout = grad_output.contiguous()
        M, two_H = gu.shape
        H = two_H // 2
        dgu = torch.empty_like(gu, dtype=torch.bfloat16)
        if M > 0:
            BLOCK = 256
            grid = (M, triton.cdiv(H, BLOCK))
            _softcapped_swiglu_bwd_kernel[grid](gu, dout, dgu, M, H=H, CAP_G=ctx.cap_g, CAP_U=ctx.cap_u, BLOCK=BLOCK)
        return (dgu if ctx.in_dtype == torch.bfloat16 else dgu.to(ctx.in_dtype)), None, None


def install_triton_nvfp4_grouped_moe(model: nn.Module) -> int:
    """Install sync-free fused Triton NVFP4/MXFP8 grouped GEMM + fused Triton SoftcappedSwiGLU across all 24 MoE layers."""
    patched = 0
    for mod in model.modules():
        if getattr(mod, "has_frozen_banks", False) and hasattr(mod, "_expert_base_proj"):
            fmts = getattr(mod, "_frozen_formats", {})
            if not fmts or not all(fmt in ("nvfp4", "mxfp8") for fmt in fmts.values()):
                continue
            mod._use_grouped_mm = True

            def _make_proj(module_ref):
                def _triton_base_proj(
                    self, x: torch.Tensor, weight_attr: str, offs: torch.Tensor, out_dtype: torch.dtype
                ) -> torch.Tensor:
                    return triton_nvfp4_grouped_mm(
                        x.to(out_dtype), module_ref.build_frozen_bank(weight_attr), offs=offs
                    )

                return _triton_base_proj

            mod._expert_base_proj = types.MethodType(_make_proj(mod), mod)

            # Also fuse Inkling2LoopSoftcappedSwiGLU packed combine in Triton (eliminates ~5-6 GiB fp32 temporaries!)
            act = getattr(mod, "_fused_glu_mul", None)
            owner = getattr(act, "__self__", act)
            if owner is not None and hasattr(owner, "gate_softcap") and hasattr(owner, "up_softcap"):
                cap_g = float(owner.gate_softcap.softcap)
                cap_u = float(owner.up_softcap.softcap)

                def _make_glu_packed(cg: float, cu: float):
                    def _glu_packed(self, gate_up: torch.Tensor) -> torch.Tensor:
                        return _TritonSoftcappedSwiGLUPacked.apply(gate_up, cg, cu)

                    return _glu_packed

                mod._glu_combine_packed = types.MethodType(_make_glu_packed(cap_g, cap_u), mod)

            patched += 1
    return patched
