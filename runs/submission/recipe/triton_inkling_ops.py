#!/usr/bin/env python3
"""Triton kernels for Inkling attention residuals, message gates and RMSNorm."""
from __future__ import annotations

import math
import types

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


# =============================================================================
# 1. Fused Triton Block / Message Attention Residual (Forward + Backward)
# =============================================================================
@triton.jit
def _attn_res_fwd_kernel(
    bs_ptr,
    ps_ptr,
    q_ptr,
    out_ptr,
    probs_ptr,
    inv_rms_ptr,
    stride_bs_t,
    stride_bs_n,
    stride_ps_t,
    stride_out_t,
    stride_out_q,
    T,
    N_PREV: tl.constexpr,
    Q_NUM: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    EPS: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
):
    """One CTA per token t in [0, B*T). Processes all D=2304 elements in registers in a single pass."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    N_TOT: tl.constexpr = N_PREV + 1

    # Pass 1: compute inv_rms[b] and scores[q, b] for each block b in [0, N_TOT)
    # Store inv_rms[t, b] and scores in small local arrays via probs_ptr scratch (written & overwritten with probs)
    for b in tl.static_range(N_TOT):
        if b < N_PREV:
            x = tl.load(bs_ptr + t * stride_bs_t + b * stride_bs_n + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            x = tl.load(ps_ptr + t * stride_ps_t + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        ir = tl.rsqrt(mean_sq + EPS)
        tl.store(inv_rms_ptr + t * N_TOT + b, ir)
        nx = x * ir
        for q_i in tl.static_range(Q_NUM):
            qv = tl.load(q_ptr + q_i * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            sc = tl.sum(nx * qv, axis=0) * INV_SQRT_D
            tl.store(probs_ptr + (t * Q_NUM + q_i) * N_TOT + b, sc)

    tl.debug_barrier()
    # Softmax over b in [0, N_TOT) for each query q_i
    b_offs = tl.arange(0, 16)
    b_mask = b_offs < N_TOT
    for q_i in tl.static_range(Q_NUM):
        base_p = (t * Q_NUM + q_i) * N_TOT
        sc_vec = tl.load(probs_ptr + base_p + b_offs, mask=b_mask, other=-1.0e20)
        sc_max = tl.max(sc_vec, axis=0)
        ex = tl.where(b_mask, tl.exp(sc_vec - sc_max), 0.0)
        pr = ex / tl.sum(ex, axis=0)
        tl.store(probs_ptr + base_p + b_offs, pr, mask=b_mask)

    tl.debug_barrier()
    # Pass 2: weighted sum out[t, q_i, :] = sum_b prob[q_i, b] * (x_b * inv_rms[b])
    for q_i in tl.static_range(Q_NUM):
        acc = tl.zeros((BLOCK_D,), dtype=tl.float32)
        base_p = (t * Q_NUM + q_i) * N_TOT
        for b in tl.static_range(N_TOT):
            p_qb = tl.load(probs_ptr + base_p + b)
            ir = tl.load(inv_rms_ptr + t * N_TOT + b)
            if b < N_PREV:
                x = tl.load(bs_ptr + t * stride_bs_t + b * stride_bs_n + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            else:
                x = tl.load(ps_ptr + t * stride_ps_t + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            acc += (p_qb * ir) * x
        tl.store(out_ptr + t * stride_out_t + q_i * stride_out_q + offs_d, acc, mask=mask_d)


@triton.jit
def _attn_res_bwd_kernel(
    bs_ptr,
    ps_ptr,
    q_ptr,
    dout_ptr,
    probs_ptr,
    inv_rms_ptr,
    dbs_ptr,
    dps_ptr,
    stride_bs_t,
    stride_bs_n,
    stride_ps_t,
    stride_dout_t,
    stride_dout_q,
    stride_dbs_t,
    stride_dbs_n,
    stride_dps_t,
    T,
    N_PREV: tl.constexpr,
    Q_NUM: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    INV_SQRT_D: tl.constexpr,
    NEED_BS: tl.constexpr,
    NEED_PS: tl.constexpr,
):
    """Exact backward of _attn_res_fwd_kernel w.r.t. frozen-query inputs (block_states, partial_block_states).

    Math for each token t:
      n_b = x_b * inv_rms_b
      out_q = sum_b p_{q,b} * n_b
      d_p_{q,b} = dot(dout_q, n_b)
      d_s_{q,b} = p_{q,b} * (d_p_{q,b} - sum_j p_{q,j} * d_p_{q,j})
      d_n_b = sum_q (p_{q,b} * dout_q + (d_s_{q,b} * INV_SQRT_D) * q_vec_q)
      d_x_b = inv_rms_b * (d_n_b - (dot(d_n_b, n_b) / D) * n_b)
    """
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return

    offs_d = tl.arange(0, BLOCK_D)
    mask_d = offs_d < D
    N_TOT: tl.constexpr = N_PREV + 1

    # Compute d_p[q, b] and softmax Jacobian sum_j p[q,j]*d_p[q,j] = dot(dout_q, out_q)
    # First compute out_q dot dout_q? Actually d_p[q, b] = dot(dout_q, n_b), and
    # sum_b p[q,b] * d_p[q,b] is accumulated directly in a loop!
    # Wait: for Q_NUM <= 4 and N_TOT <= 16, we can compute each b's d_n_b in TWO passes over b:
    #   Pass 1: compute d_p_dot_sum[q] = sum_b p[q,b] * dot(dout_q, n_b)
    #   Pass 2: for each b, recompute n_b, d_p[q,b] = dot(dout_q, n_b), d_s[q,b], d_n_b, d_x_b!
    # That uses ZERO scratch memory!

    # Wait: for Q_NUM = 1..4, accumulate sum_pdp[q_i] in registers!
    sum_pdp0 = 0.0
    sum_pdp1 = 0.0
    sum_pdp2 = 0.0
    sum_pdp3 = 0.0

    for b in tl.static_range(N_TOT):
        ir = tl.load(inv_rms_ptr + t * N_TOT + b)
        if b < N_PREV:
            x = tl.load(bs_ptr + t * stride_bs_t + b * stride_bs_n + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            x = tl.load(ps_ptr + t * stride_ps_t + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        nx = x * ir
        if Q_NUM >= 1:
            do0 = tl.load(dout_ptr + t * stride_dout_t + 0 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            p0 = tl.load(probs_ptr + (t * Q_NUM + 0) * N_TOT + b)
            sum_pdp0 += p0 * tl.sum(do0 * nx, axis=0)
        if Q_NUM >= 2:
            do1 = tl.load(dout_ptr + t * stride_dout_t + 1 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            p1 = tl.load(probs_ptr + (t * Q_NUM + 1) * N_TOT + b)
            sum_pdp1 += p1 * tl.sum(do1 * nx, axis=0)
        if Q_NUM >= 3:
            do2 = tl.load(dout_ptr + t * stride_dout_t + 2 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            p2 = tl.load(probs_ptr + (t * Q_NUM + 2) * N_TOT + b)
            sum_pdp2 += p2 * tl.sum(do2 * nx, axis=0)
        if Q_NUM >= 4:
            do3 = tl.load(dout_ptr + t * stride_dout_t + 3 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            p3 = tl.load(probs_ptr + (t * Q_NUM + 3) * N_TOT + b)
            sum_pdp3 += p3 * tl.sum(do3 * nx, axis=0)

    # Pass 2: compute d_x_b for each block b and store
    for b in tl.static_range(N_TOT):
        do_store = (NEED_BS and b < N_PREV) or (NEED_PS and b == N_PREV)
        if do_store:
            ir = tl.load(inv_rms_ptr + t * N_TOT + b)
            if b < N_PREV:
                x = tl.load(bs_ptr + t * stride_bs_t + b * stride_bs_n + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            else:
                x = tl.load(ps_ptr + t * stride_ps_t + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            nx = x * ir
            dn = tl.zeros((BLOCK_D,), dtype=tl.float32)

            if Q_NUM >= 1:
                do0 = tl.load(dout_ptr + t * stride_dout_t + 0 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                q0 = tl.load(q_ptr + 0 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                p0 = tl.load(probs_ptr + (t * Q_NUM + 0) * N_TOT + b)
                ds0 = p0 * (tl.sum(do0 * nx, axis=0) - sum_pdp0)
                dn += p0 * do0 + (ds0 * INV_SQRT_D) * q0
            if Q_NUM >= 2:
                do1 = tl.load(dout_ptr + t * stride_dout_t + 1 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                q1 = tl.load(q_ptr + 1 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                p1 = tl.load(probs_ptr + (t * Q_NUM + 1) * N_TOT + b)
                ds1 = p1 * (tl.sum(do1 * nx, axis=0) - sum_pdp1)
                dn += p1 * do1 + (ds1 * INV_SQRT_D) * q1
            if Q_NUM >= 3:
                do2 = tl.load(dout_ptr + t * stride_dout_t + 2 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                q2 = tl.load(q_ptr + 2 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                p2 = tl.load(probs_ptr + (t * Q_NUM + 2) * N_TOT + b)
                ds2 = p2 * (tl.sum(do2 * nx, axis=0) - sum_pdp2)
                dn += p2 * do2 + (ds2 * INV_SQRT_D) * q2
            if Q_NUM >= 4:
                do3 = tl.load(dout_ptr + t * stride_dout_t + 3 * stride_dout_q + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                q3 = tl.load(q_ptr + 3 * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                p3 = tl.load(probs_ptr + (t * Q_NUM + 3) * N_TOT + b)
                ds3 = p3 * (tl.sum(do3 * nx, axis=0) - sum_pdp3)
                dn += p3 * do3 + (ds3 * INV_SQRT_D) * q3

            # UnweightedRMSNorm backward: dx = inv_rms * (dn - (dot(dn, nx) / D) * nx)
            c = tl.sum(dn * nx, axis=0) / D
            dx = ir * (dn - c * nx)
            if b < N_PREV:
                tl.store(dbs_ptr + t * stride_dbs_t + b * stride_dbs_n + offs_d, dx, mask=mask_d)
            else:
                tl.store(dps_ptr + t * stride_dps_t + offs_d, dx, mask=mask_d)


class _TritonFrozenAttnRes(torch.autograd.Function):
    @staticmethod
    def forward(ctx, block_states: torch.Tensor, partial_block_states: torch.Tensor, query_2d: torch.Tensor, eps: float):
        bs = block_states.contiguous()
        ps = partial_block_states.contiguous()
        q = query_2d.float().contiguous()
        B, S, N_prev, D = bs.shape
        Q_num = q.shape[0]
        assert Q_num <= 4 and (N_prev + 1) <= 16, (Q_num, N_prev)
        T = B * S
        bs_flat = bs.view(T, N_prev, D)
        ps_flat = ps.view(T, D)

        out_dtype = (
            torch.get_autocast_dtype(bs.device.type)
            if torch.is_autocast_enabled(bs.device.type)
            else torch.float32
        )
        out = torch.empty((T, Q_num, D), dtype=out_dtype, device=bs.device)
        probs = torch.empty((T, Q_num, N_prev + 1), dtype=torch.float32, device=bs.device)
        inv_rms = torch.empty((T, N_prev + 1), dtype=torch.float32, device=bs.device)

        BLOCK_D = triton.next_power_of_2(D)
        _attn_res_fwd_kernel[(T,)](
            bs_flat,
            ps_flat,
            q,
            out,
            probs,
            inv_rms,
            bs_flat.stride(0),
            bs_flat.stride(1),
            ps_flat.stride(0),
            out.stride(0),
            out.stride(1),
            T,
            N_PREV=N_prev,
            Q_NUM=Q_num,
            D=D,
            BLOCK_D=BLOCK_D,
            EPS=float(eps),
            INV_SQRT_D=1.0 / math.sqrt(D),
            num_warps=8,
        )
        ctx.save_for_backward(bs, ps, q, probs, inv_rms)
        ctx.bs_dtype = block_states.dtype
        ctx.ps_dtype = partial_block_states.dtype
        return out.view(B, S, Q_num, D)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        bs, ps, q, probs, inv_rms = ctx.saved_tensors
        B, S, N_prev, D = bs.shape
        Q_num = q.shape[0]
        T = B * S
        dout = grad_output.contiguous().view(T, Q_num, D)
        bs_flat = bs.view(T, N_prev, D)
        ps_flat = ps.view(T, D)

        need_bs = bool(ctx.needs_input_grad[0])
        need_ps = bool(ctx.needs_input_grad[1])
        dbs = torch.empty((T, N_prev, D), dtype=ctx.bs_dtype, device=bs.device) if need_bs else torch.empty(1, dtype=ctx.bs_dtype, device=bs.device)
        dps = torch.empty((T, D), dtype=ctx.ps_dtype, device=ps.device) if need_ps else torch.empty(1, dtype=ctx.ps_dtype, device=ps.device)

        BLOCK_D = triton.next_power_of_2(D)
        _attn_res_bwd_kernel[(T,)](
            bs_flat,
            ps_flat,
            q,
            dout,
            probs,
            inv_rms,
            dbs,
            dps,
            bs_flat.stride(0),
            bs_flat.stride(1),
            ps_flat.stride(0),
            dout.stride(0),
            dout.stride(1),
            dbs.stride(0) if need_bs else 0,
            dbs.stride(1) if need_bs else 0,
            dps.stride(0) if need_ps else 0,
            T,
            N_PREV=N_prev,
            Q_NUM=Q_num,
            D=D,
            BLOCK_D=BLOCK_D,
            INV_SQRT_D=1.0 / math.sqrt(D),
            NEED_BS=need_bs,
            NEED_PS=need_ps,
            num_warps=8,
        )
        return (
            dbs.view(B, S, N_prev, D) if need_bs else None,
            dps.view(B, S, D) if need_ps else None,
            None,
            None,
        )


def triton_attn_res(block_states: torch.Tensor, partial_block_states: torch.Tensor, query_2d: torch.Tensor, eps: float) -> torch.Tensor:
    return _TritonFrozenAttnRes.apply(block_states, partial_block_states, query_2d, eps)


# =============================================================================
# 2. Fused Triton MessageGate (Forward + Backward, zero fp32 bloat!)
# =============================================================================
@triton.jit
def _unweighted_rmsnorm_cat_fwd(
    h_ptr, m_ptr, cat_ptr, ir_h_ptr, ir_m_ptr, T, D: tl.constexpr, BLOCK_D: tl.constexpr, EPS: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    h = tl.load(h_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
    ir_h = tl.rsqrt(tl.sum(h * h, axis=0) / D + EPS)
    ir_m = tl.rsqrt(tl.sum(m * m, axis=0) / D + EPS)
    tl.store(ir_h_ptr + t, ir_h)
    tl.store(ir_m_ptr + t, ir_m)
    tl.store(cat_ptr + t * (2 * D) + offs, (h * ir_h).to(tl.bfloat16), mask=mask)
    tl.store(cat_ptr + t * (2 * D) + D + offs, (m * ir_m).to(tl.bfloat16), mask=mask)


@triton.jit
def _gate_blend_fwd(h_ptr, m_ptr, fg_pre_ptr, mg_pre_ptr, out_ptr, T, D: tl.constexpr, BLOCK_D: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    idx = t * D + offs
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.load(fg_pre_ptr + idx, mask=mask, other=0.0).to(tl.float32)) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * tl.load(mg_pre_ptr + idx, mask=mask, other=0.0).to(tl.float32)) - 1.0
    out = (1.0 - fg) * h + mg * m
    tl.store(out_ptr + idx, out, mask=mask)


@triton.jit
def _gate_blend_bwd_part1(
    h_ptr, m_ptr, fg_pre_ptr, mg_pre_ptr, dout_ptr, dfg_pre_ptr, dmg_pre_ptr, dh_ptr, dm_ptr,
    T, D: tl.constexpr, BLOCK_D: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    idx = t * D + offs
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    fg = 2.0 * tl.sigmoid(2.0 * tl.load(fg_pre_ptr + idx, mask=mask, other=0.0).to(tl.float32)) - 1.0
    mg = 2.0 * tl.sigmoid(2.0 * tl.load(mg_pre_ptr + idx, mask=mask, other=0.0).to(tl.float32)) - 1.0
    tl.store(dh_ptr + idx, (1.0 - fg) * dout, mask=mask)
    tl.store(dm_ptr + idx, mg * dout, mask=mask)
    tl.store(dfg_pre_ptr + idx, (-h * dout) * (1.0 - fg * fg), mask=mask)
    tl.store(dmg_pre_ptr + idx, (m * dout) * (1.0 - mg * mg), mask=mask)


@triton.jit
def _unweighted_rmsnorm_cat_bwd_add(
    h_ptr, m_ptr, ir_h_ptr, ir_m_ptr, dcat_ptr, dh_ptr, dm_ptr, T, D: tl.constexpr, BLOCK_D: tl.constexpr
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    idx = t * D + offs
    h = tl.load(h_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    m = tl.load(m_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    ir_h = tl.load(ir_h_ptr + t)
    ir_m = tl.load(ir_m_ptr + t)
    nh = h * ir_h
    nm = m * ir_m
    dnh = tl.load(dcat_ptr + t * (2 * D) + offs, mask=mask, other=0.0).to(tl.float32)
    dnm = tl.load(dcat_ptr + t * (2 * D) + D + offs, mask=mask, other=0.0).to(tl.float32)
    dh_norm = ir_h * (dnh - (tl.sum(dnh * nh, axis=0) / D) * nh)
    dm_norm = ir_m * (dnm - (tl.sum(dnm * nm, axis=0) / D) * nm)
    dh_prev = tl.load(dh_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    dm_prev = tl.load(dm_ptr + idx, mask=mask, other=0.0).to(tl.float32)
    tl.store(dh_ptr + idx, dh_prev + dh_norm, mask=mask)
    tl.store(dm_ptr + idx, dm_prev + dm_norm, mask=mask)


class _TritonFrozenMessageGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        down_w: torch.Tensor,
        fg_w: torch.Tensor,
        mg_w: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        h = hidden_states.contiguous()
        m = message.contiguous()
        B, S, D = h.shape
        T = B * S
        h_flat = h.view(T, D)
        m_flat = m.view(T, D)
        BLOCK_D = triton.next_power_of_2(D)

        cat_bf16 = torch.empty((T, 2 * D), dtype=torch.bfloat16, device=h.device)
        ir_h = torch.empty((T,), dtype=torch.float32, device=h.device)
        ir_m = torch.empty((T,), dtype=torch.float32, device=h.device)
        _unweighted_rmsnorm_cat_fwd[(T,)](h_flat, m_flat, cat_bf16, ir_h, ir_m, T, D=D, BLOCK_D=BLOCK_D, EPS=float(eps), num_warps=8)

        # Low-rank bottleneck g: [T, 64] fp32 (tiny: only ~10 MB at 40K tokens!)
        g = F.linear(cat_bf16.to(down_w.dtype), down_w).float()
        del cat_bf16

        # Project fg_pre & mg_pre in fg_w/mg_w dtype (bf16 under autocast) -> fp32, exact match to modeling_inkling2_loop.py
        # Reuse fg_pre buffer in-place for `out` (100% elementwise -> saves 369-535 MiB peak VRAM!)
        fg_pre = F.linear(g.to(fg_w.dtype), fg_w).float()
        mg_pre = F.linear(g.to(mg_w.dtype), mg_w).float()
        _gate_blend_fwd[(T,)](h_flat, m_flat, fg_pre, mg_pre, fg_pre, T, D=D, BLOCK_D=BLOCK_D, num_warps=8)
        del mg_pre

        ctx.save_for_backward(h, m, g, ir_h, ir_m, down_w, fg_w, mg_w)
        ctx.h_dtype = hidden_states.dtype
        ctx.m_dtype = message.dtype
        return fg_pre.view(B, S, D)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        h, m, g, ir_h, ir_m, down_w, fg_w, mg_w = ctx.saved_tensors
        B, S, D = h.shape
        T = B * S
        h_flat = h.view(T, D)
        m_flat = m.view(T, D)
        dout = grad_output.contiguous().view(T, D)
        BLOCK_D = triton.next_power_of_2(D)

        # Recompute fg_pre / mg_pre in fg_w/mg_w dtype (bf16 under autocast) and overwrite in-place with dfg_pre / dmg_pre!
        # Saves 1.0 GiB at 58K / 700 MiB at 40K AND eliminates 2 full-sequence .to(bf16) copy kernels!
        fg_buf = F.linear(g.to(fg_w.dtype), fg_w)
        mg_buf = F.linear(g.to(mg_w.dtype), mg_w)
        dh = torch.empty((T, D), dtype=torch.float32, device=h.device)
        dm = torch.empty((T, D), dtype=torch.float32, device=h.device)
        _gate_blend_bwd_part1[(T,)](
            h_flat, m_flat, fg_buf, mg_buf, dout, fg_buf, mg_buf, dh, dm, T, D=D, BLOCK_D=BLOCK_D, num_warps=8
        )

        # dg = dfg_pre @ fg_w + dmg_pre @ mg_w  (shape [T, 64]!)
        dg = torch.matmul(fg_buf, fg_w).float()
        del fg_buf
        dg.add_(torch.matmul(mg_buf, mg_w).float())
        del mg_buf

        # dcat = dg @ down_w  (shape [T, 2*D], in down_w.dtype then fp32)
        dcat = torch.matmul(dg.to(down_w.dtype), down_w)
        del dg
        _unweighted_rmsnorm_cat_bwd_add[(T,)](
            h_flat, m_flat, ir_h, ir_m, dcat, dh, dm, T, D=D, BLOCK_D=BLOCK_D, num_warps=8
        )
        del dcat
        return (
            dh.view(B, S, D).to(ctx.h_dtype) if ctx.needs_input_grad[0] else None,
            dm.view(B, S, D).to(ctx.m_dtype) if ctx.needs_input_grad[1] else None,
            None,
            None,
            None,
            None,
        )


def triton_message_gate(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    down_w: torch.Tensor,
    fg_w: torch.Tensor,
    mg_w: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    return _TritonFrozenMessageGate.apply(hidden_states, message, down_w, fg_w, mg_w, eps)


# =============================================================================
# 3. Fused Triton Inkling2LoopRMSNorm (Forward + Backward, frozen weights)
# =============================================================================
@triton.jit
def _rmsnorm_fwd_kernel(x_ptr, w_ptr, y_ptr, ir_ptr, T, D: tl.constexpr, BLOCK_D: tl.constexpr, EPS: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    ir = tl.rsqrt(tl.sum(x * x, axis=0) / D + EPS)
    tl.store(ir_ptr + t, ir)
    y = (x * ir) * w
    tl.store(y_ptr + t * D + offs, y, mask=mask)


@triton.jit
def _rmsnorm_bwd_kernel(x_ptr, w_ptr, dy_ptr, ir_ptr, dx_ptr, T, D: tl.constexpr, BLOCK_D: tl.constexpr):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + t * D + offs, mask=mask, other=0.0).to(tl.float32)
    ir = tl.load(ir_ptr + t)
    nx = x * ir
    dn = dy * w
    c = tl.sum(dn * nx, axis=0) / D
    dx = ir * (dn - c * nx)
    tl.store(dx_ptr + t * D + offs, dx, mask=mask)


class _TritonFrozenRMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        xc = x.contiguous()
        orig_shape = xc.shape
        D = orig_shape[-1]
        T = xc.numel() // D
        y = torch.empty_like(xc)
        ir = torch.empty((T,), dtype=torch.float32, device=xc.device)
        BLOCK_D = triton.next_power_of_2(D)
        _rmsnorm_fwd_kernel[(T,)](xc.view(T, D), w.contiguous(), y.view(T, D), ir, T, D=D, BLOCK_D=BLOCK_D, EPS=float(eps), num_warps=8)
        ctx.save_for_backward(xc, w, ir)
        return y

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        xc, w, ir = ctx.saved_tensors
        dy = grad_output.contiguous()
        D = xc.shape[-1]
        T = xc.numel() // D
        dx = torch.empty_like(xc)
        BLOCK_D = triton.next_power_of_2(D)
        _rmsnorm_bwd_kernel[(T,)](xc.view(T, D), w.contiguous(), dy.view(T, D), ir, dx.view(T, D), T, D=D, BLOCK_D=BLOCK_D, num_warps=8)
        return dx, None, None


# =============================================================================
# 4. Fused Triton ScaledL2Clip / LogScaledL2Clip / L2Clip (saves ~2.35 GiB fp32!)
# =============================================================================
@triton.jit
def _scaled_l2_clip_fwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    out_ptr,
    norm_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    THRESHOLD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    LOG_ALPHA: tl.constexpr,
    LOG_FLOOR: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    total = T * H
    if pid >= total:
        return
    t = pid // H
    h = pid - t * H
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * D + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * sc
    else:
        y = x
    r = tl.sqrt(tl.sum(y * y, axis=0))
    tl.store(norm_ptr + pid, r)
    f = tl.minimum(THRESHOLD / (r + 1e-6), 1.0)
    out = y * f
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / LOG_FLOOR, 1.0)
        tau = 1.0 + LOG_ALPHA * tl.log(ratio)
        out = out.to(tl.bfloat16).to(tl.float32) * tau
    tl.store(out_ptr + pid * D + offs, out, mask=mask)


@triton.jit
def _scaled_l2_clip_bwd_kernel(
    x_ptr,
    scale_ptr,
    pos_ptr,
    norm_ptr,
    dout_ptr,
    dx_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
    THRESHOLD: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    HAS_LOG_SCALE: tl.constexpr,
    LOG_ALPHA: tl.constexpr,
    LOG_FLOOR: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    total = T * H
    if pid >= total:
        return
    t = pid // H
    h = pid - t * H
    offs = tl.arange(0, BLOCK_D)
    mask = offs < D
    x = tl.load(x_ptr + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
    dout = tl.load(dout_ptr + pid * D + offs, mask=mask, other=0.0).to(tl.float32)
    if HAS_LOG_SCALE:
        pos = tl.load(pos_ptr + t).to(tl.float32)
        ratio = tl.maximum((pos + 1.0) / LOG_FLOOR, 1.0)
        tau = 1.0 + LOG_ALPHA * tl.log(ratio)
        dout = dout * tau
    if HAS_SCALE:
        sc = tl.load(scale_ptr + h * D + offs, mask=mask, other=0.0).to(tl.float32)
        y = x * sc
    else:
        y = x
    r = tl.load(norm_ptr + pid)
    clipped = (r + 1e-6) > THRESHOLD
    f = tl.where(clipped, THRESHOLD / (r + 1e-6), 1.0)
    dot_dy = tl.sum(dout * y, axis=0)
    # df/dr = -f / (r + 1e-6), dr/dy = y / r -> d_y = f * dout - (f / (r * (r + 1e-6))) * dot(dout, y) * y
    coeff = tl.where(clipped & (r > 0.0), (f / (r * (r + 1e-6))) * dot_dy, 0.0)
    dy = f * dout - coeff * y
    dx = dy * sc if HAS_SCALE else dy
    tl.store(dx_ptr + pid * D + offs, dx, mask=mask)


class _TritonFrozenScaledL2Clip(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        scale: torch.Tensor | None,
        pos_ids: torch.Tensor | None,
        threshold: float,
        log_alpha: float,
        log_floor: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        orig_shape = xc.shape
        D = orig_shape[-1]
        H = orig_shape[-2]
        T = xc.numel() // (H * D)
        out = torch.empty_like(xc)
        norm = torch.empty((T * H,), dtype=torch.float32, device=xc.device)
        has_scale = scale is not None
        has_log = pos_ids is not None
        sc = scale.contiguous() if has_scale else xc
        pos_flat = pos_ids.contiguous().view(-1) if has_log else xc
        if has_log and pos_flat.numel() < T:
            pos_flat = pos_ids.expand(*orig_shape[:-2]).contiguous().view(-1)
        BLOCK_D = triton.next_power_of_2(D)
        _scaled_l2_clip_fwd_kernel[(T * H,)](
            xc.view(T * H, D),
            sc,
            pos_flat,
            out.view(T * H, D),
            norm,
            T,
            H=H,
            D=D,
            BLOCK_D=BLOCK_D,
            THRESHOLD=float(threshold),
            HAS_SCALE=has_scale,
            HAS_LOG_SCALE=has_log,
            LOG_ALPHA=float(log_alpha),
            LOG_FLOOR=float(log_floor),
            num_warps=4,
        )
        ctx.save_for_backward(xc, norm, *( [sc] if has_scale else [] ), *( [pos_flat] if has_log else [] ))
        ctx.has_scale = has_scale
        ctx.has_log = has_log
        ctx.threshold = float(threshold)
        ctx.log_alpha = float(log_alpha)
        ctx.log_floor = float(log_floor)
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        xc = saved[0]
        norm = saved[1]
        idx = 2
        sc = saved[idx] if ctx.has_scale else xc
        if ctx.has_scale:
            idx += 1
        pos_flat = saved[idx] if ctx.has_log else xc
        dout = grad_output.contiguous()
        D = xc.shape[-1]
        H = xc.shape[-2]
        T = xc.numel() // (H * D)
        dx = torch.empty_like(xc)
        BLOCK_D = triton.next_power_of_2(D)
        _scaled_l2_clip_bwd_kernel[(T * H,)](
            xc.view(T * H, D),
            sc,
            pos_flat,
            norm,
            dout.view(T * H, D),
            dx.view(T * H, D),
            T,
            H=H,
            D=D,
            BLOCK_D=BLOCK_D,
            THRESHOLD=ctx.threshold,
            HAS_SCALE=ctx.has_scale,
            HAS_LOG_SCALE=ctx.has_log,
            LOG_ALPHA=ctx.log_alpha,
            LOG_FLOOR=ctx.log_floor,
            num_warps=4,
        )
        return dx, None, None, None, None, None


# =============================================================================
# 5. Fused Triton ShortConvolution (K=4, linear -> saves ZERO bytes of x!)
# =============================================================================
@triton.jit
def _short_conv4_fwd_kernel(
    x_ptr,
    w_ptr,
    mask_ptr,
    out_ptr,
    S,
    C: tl.constexpr,
    HAS_MASK: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(2).to(tl.int64)
    pid_s = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_s = offs_s < S
    mask_c = offs_c < C

    # Load 4 static taps w[c, 0..3]
    w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

    base_b = pid_b * S * C
    x_cur = tl.load(x_ptr + base_b + offs_s[:, None] * C + offs_c[None, :], mask=mask_s[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    if HAS_MASK:
        m0 = tl.load(mask_ptr + pid_b * S + offs_s, mask=mask_s, other=0.0).to(tl.float32)[:, None]
        xm0 = x_cur * m0
    else:
        xm0 = x_cur
    acc = xm0 * w3[None, :]

    # Tap t-1 (w2)
    s1 = offs_s - 1
    ms1 = (s1 >= 0) & (s1 < S)
    x1 = tl.load(x_ptr + base_b + tl.maximum(s1, 0)[:, None] * C + offs_c[None, :], mask=ms1[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    if HAS_MASK:
        m1 = tl.load(mask_ptr + pid_b * S + tl.maximum(s1, 0), mask=ms1, other=0.0).to(tl.float32)[:, None]
        x1 = x1 * m1
    acc += x1 * w2[None, :]

    # Tap t-2 (w1)
    s2 = offs_s - 2
    ms2 = (s2 >= 0) & (s2 < S)
    x2 = tl.load(x_ptr + base_b + tl.maximum(s2, 0)[:, None] * C + offs_c[None, :], mask=ms2[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    if HAS_MASK:
        m2 = tl.load(mask_ptr + pid_b * S + tl.maximum(s2, 0), mask=ms2, other=0.0).to(tl.float32)[:, None]
        x2 = x2 * m2
    acc += x2 * w1[None, :]

    # Tap t-3 (w0)
    s3 = offs_s - 3
    ms3 = (s3 >= 0) & (s3 < S)
    x3 = tl.load(x_ptr + base_b + tl.maximum(s3, 0)[:, None] * C + offs_c[None, :], mask=ms3[:, None] & mask_c[None, :], other=0.0).to(tl.float32)
    if HAS_MASK:
        m3 = tl.load(mask_ptr + pid_b * S + tl.maximum(s3, 0), mask=ms3, other=0.0).to(tl.float32)[:, None]
        x3 = x3 * m3
    acc += x3 * w0[None, :]

    out = (acc + x_cur) * INV_SCALE
    tl.store(out_ptr + base_b + offs_s[:, None] * C + offs_c[None, :], out, mask=mask_s[:, None] & mask_c[None, :])


@triton.jit
def _short_conv4_bwd_kernel(
    dout_ptr,
    w_ptr,
    mask_ptr,
    dx_ptr,
    S,
    C: tl.constexpr,
    HAS_MASK: tl.constexpr,
    INV_SCALE: tl.constexpr,
    BLOCK_S: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid_b = tl.program_id(2).to(tl.int64)
    pid_s = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)

    offs_s = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
    offs_c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    mask_s = offs_s < S
    mask_c = offs_c < C

    w0 = tl.load(w_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

    base_b = pid_b * S * C
    d0 = tl.load(dout_ptr + base_b + offs_s[:, None] * C + offs_c[None, :], mask=mask_s[:, None] & mask_c[None, :], other=0.0).to(tl.float32) * INV_SCALE
    acc = d0 * w3[None, :]

    s1 = offs_s + 1
    ms1 = s1 < S
    d1 = tl.load(dout_ptr + base_b + tl.minimum(s1, S - 1)[:, None] * C + offs_c[None, :], mask=ms1[:, None] & mask_c[None, :], other=0.0).to(tl.float32) * INV_SCALE
    acc += d1 * w2[None, :]

    s2 = offs_s + 2
    ms2 = s2 < S
    d2 = tl.load(dout_ptr + base_b + tl.minimum(s2, S - 1)[:, None] * C + offs_c[None, :], mask=ms2[:, None] & mask_c[None, :], other=0.0).to(tl.float32) * INV_SCALE
    acc += d2 * w1[None, :]

    s3 = offs_s + 3
    ms3 = s3 < S
    d3 = tl.load(dout_ptr + base_b + tl.minimum(s3, S - 1)[:, None] * C + offs_c[None, :], mask=ms3[:, None] & mask_c[None, :], other=0.0).to(tl.float32) * INV_SCALE
    acc += d3 * w0[None, :]

    if HAS_MASK:
        m0 = tl.load(mask_ptr + pid_b * S + offs_s, mask=mask_s, other=0.0).to(tl.float32)[:, None]
        acc = acc * m0

    dx = d0 + acc
    tl.store(dx_ptr + base_b + offs_s[:, None] * C + offs_c[None, :], dx, mask=mask_s[:, None] & mask_c[None, :])


class _TritonFrozenShortConv4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_2d: torch.Tensor, conv_mask: torch.Tensor | None) -> torch.Tensor:
        xc = x.contiguous()
        B, S, C = xc.shape
        w = w_2d.contiguous()
        out = torch.empty_like(xc)
        has_mask = conv_mask is not None
        mc = conv_mask.contiguous() if has_mask else xc
        BLOCK_S = 32
        BLOCK_C = 128
        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C), B)
        _short_conv4_fwd_kernel[grid](
            xc, w, mc, out, S, C=C, HAS_MASK=has_mask, INV_SCALE=1.0 / math.sqrt(5.0),
            BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        # Linear in x & frozen in w -> ZERO bytes of x saved for backward!!
        if has_mask:
            ctx.save_for_backward(w, mc)
        else:
            ctx.save_for_backward(w)
        ctx.has_mask = has_mask
        ctx.x_dtype = x.dtype
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.has_mask:
            w, mc = ctx.saved_tensors
        else:
            (w,) = ctx.saved_tensors
            mc = grad_output
        dout = grad_output.contiguous()
        B, S, C = dout.shape
        dx = torch.empty((B, S, C), dtype=ctx.x_dtype, device=dout.device)
        BLOCK_S = 32
        BLOCK_C = 128
        grid = (triton.cdiv(S, BLOCK_S), triton.cdiv(C, BLOCK_C), B)
        _short_conv4_bwd_kernel[grid](
            dout, w, mc, dx, S, C=C, HAS_MASK=ctx.has_mask, INV_SCALE=1.0 / math.sqrt(5.0),
            BLOCK_S=BLOCK_S, BLOCK_C=BLOCK_C, num_warps=4,
        )
        return dx, None, None


def install_triton_inkling_ops(model: nn.Module) -> tuple[int, int, int, int, int]:
    """Install fused Triton Block/MessageAttnRes, MessageGate, RMSNorm, ScaledL2Clip, and ShortConv4."""
    n_res = 0
    n_gate = 0
    n_rms = 0
    n_clip = 0
    n_conv = 0
    for mod in model.modules():
        cls_name = type(mod).__name__
        if cls_name == "Inkling2LoopBlockAttentionResidual":
            assert not any(p.requires_grad for p in mod.parameters()), "BlockAttnRes has trainable params!"
            eps_v = float(getattr(mod.norm, "eps", 1e-6))
            orig_fn = mod.forward

            def _make_bar(m_ref, fn, ev):
                def _wrapped(self, block_states: torch.Tensor, partial_block_states: torch.Tensor):
                    if block_states.is_cuda and block_states.dim() == 4 and block_states.shape[-2] < 16:
                        q2d = m_ref.query.view(-1, block_states.shape[-1])
                        if q2d.shape[0] <= 4:
                            return triton_attn_res(block_states, partial_block_states, q2d, ev).unbind(-2)
                    return fn(block_states, partial_block_states)

                return _wrapped

            mod.forward = types.MethodType(_make_bar(mod, orig_fn, eps_v), mod)
            n_res += 1
        elif cls_name == "Inkling2LoopMessageAttentionResidual":
            assert not any(p.requires_grad for p in mod.parameters()), "MessageAttnRes has trainable params!"
            eps_v = float(getattr(mod.norm, "eps", 1e-6))
            orig_fn = mod.forward

            def _make_mar(m_ref, fn, ev):
                def _wrapped(self, block_states: torch.Tensor, partial_block_states: torch.Tensor, loop_layer_idx: int):
                    if block_states.is_cuda and block_states.dim() == 4 and block_states.shape[-2] < 16:
                        q2d = m_ref.query[loop_layer_idx].view(-1, block_states.shape[-1])
                        if q2d.shape[0] <= 4:
                            return triton_attn_res(block_states, partial_block_states, q2d, ev)
                    return fn(block_states, partial_block_states, loop_layer_idx)

                return _wrapped

            mod.forward = types.MethodType(_make_mar(mod, orig_fn, eps_v), mod)
            n_res += 1
        elif cls_name == "Inkling2LoopMessageGate":
            assert not any(p.requires_grad for p in mod.parameters()), "MessageGate has trainable params!"
            eps_v = float(getattr(mod.norm, "eps", 1e-6))
            orig_fn = mod.forward

            def _make_mg(m_ref, fn, ev):
                def _wrapped(self, hidden_states: torch.Tensor, message: torch.Tensor):
                    if hidden_states.is_cuda and hidden_states.dim() == 3:
                        return triton_message_gate(
                            hidden_states,
                            message,
                            m_ref.down_proj.weight,
                            m_ref.forget_gate_proj.weight,
                            m_ref.message_gate_proj.weight,
                            ev,
                        )
                    return fn(hidden_states, message)

                return _wrapped

            mod.forward = types.MethodType(_make_mg(mod, orig_fn, eps_v), mod)
            n_gate += 1
        elif cls_name == "Inkling2LoopRMSNorm" and not any(p.requires_grad for p in mod.parameters()):
            eps_v = float(getattr(mod, "variance_epsilon", 1e-6))
            orig_fn = mod.forward

            def _make_rms(m_ref, fn, ev):
                def _wrapped(self, hidden_states: torch.Tensor):
                    if hidden_states.is_cuda and hidden_states.shape[-1] <= 4096:
                        return _TritonFrozenRMSNorm.apply(hidden_states, m_ref.weight, ev)
                    return fn(hidden_states)

                return _wrapped

            mod.forward = types.MethodType(_make_rms(mod, orig_fn, eps_v), mod)
            n_rms += 1
        elif cls_name == "Inkling2LoopScaledL2Clip" and not any(p.requires_grad for p in mod.parameters()):
            thr = float(mod.threshold)
            orig_fn = mod.forward

            def _make_sclip(m_ref, fn, th):
                def _wrapped(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None):
                    if hidden_states.is_cuda and hidden_states.dim() == 4 and hidden_states.shape[-1] <= 512:
                        return _TritonFrozenScaledL2Clip.apply(hidden_states, m_ref.scale, None, th, 0.0, 1.0)
                    return fn(hidden_states, position_ids=position_ids)

                return _wrapped

            mod.forward = types.MethodType(_make_sclip(mod, orig_fn, thr), mod)
            n_clip += 1
        elif cls_name == "Inkling2LoopLogScaledL2Clip" and not any(p.requires_grad for p in mod.parameters()):
            thr = float(mod.l2_clip.threshold)
            alpha = float(mod.log_scale.log_scaling_alpha)
            n_floor = float(mod.log_scale.log_scaling_n_floor)
            orig_fn = mod.forward

            def _make_lsclip(m_ref, fn, th, al, nf):
                def _wrapped(self, hidden_states: torch.Tensor, position_ids: torch.Tensor):
                    if hidden_states.is_cuda and hidden_states.dim() == 4 and hidden_states.shape[-1] <= 512:
                        return _TritonFrozenScaledL2Clip.apply(hidden_states, m_ref.scale, position_ids, th, al, nf)
                    return fn(hidden_states, position_ids)

                return _wrapped

            mod.forward = types.MethodType(_make_lsclip(mod, orig_fn, thr, alpha, n_floor), mod)
            n_clip += 1
        elif (
            cls_name == "Inkling2LoopShortConvolution"
            and not any(p.requires_grad for p in mod.parameters())
            and int(getattr(mod, "conv_kernel_size", 0)) == 4
            and getattr(mod.conv1d, "bias", None) is None
        ):
            orig_fn = mod.forward

            def _make_conv4(m_ref, fn):
                def _wrapped(
                    self,
                    hidden_states: torch.Tensor,
                    dynamic_input: torch.Tensor | None = None,
                    cache=None,
                    conv_mask: torch.Tensor | None = None,
                    cache_offset: int = 0,
                    **kwargs,
                ):
                    if (
                        hidden_states.is_cuda
                        and hidden_states.dim() == 3
                        and cache is None
                        and kwargs.get("seq_idx") is None
                    ):
                        return _TritonFrozenShortConv4.apply(hidden_states, m_ref.conv1d.weight.squeeze(1), conv_mask)
                    return fn(
                        hidden_states,
                        dynamic_input=dynamic_input,
                        cache=cache,
                        conv_mask=conv_mask,
                        cache_offset=cache_offset,
                        **kwargs,
                    )

                return _wrapped

            mod.forward = types.MethodType(_make_conv4(mod, orig_fn), mod)
            n_conv += 1
    return n_res, n_gate, n_rms, n_clip, n_conv
