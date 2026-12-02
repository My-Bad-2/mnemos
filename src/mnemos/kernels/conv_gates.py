"""
Copyright [2026] [Yash Verma]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from __future__ import annotations

from typing import Any, cast

import torch
import triton  # type: ignore[import-not-found]
import triton.language as tl  # type: ignore[import-not-found]
from torch import Tensor

from mnemos.kernels import require_cuda

_LOG_MIN_DECAY: float = -13.815510557964274  # ln(1e-6)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_T": 32}, num_warps=4),
        triton.Config({"BLOCK_T": 64}, num_warps=4),
        triton.Config({"BLOCK_T": 64}, num_warps=8),
    ],
    key=["D", "K", "HAS_RESET"],
)
@triton.jit
def _conv_silu_norm_gates_fwd_kernel(
    qkv_ptr,
    w_ptr,
    gates_ptr,
    reset_ptr,
    q_out_ptr,
    k_out_ptr,
    v_out_ptr,
    g_out_ptr,
    beta_out_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    G_STRIDE,
    eps: tl.constexpr,
    LOG_MIN_DECAY: tl.constexpr,
    HAS_RESET: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_stream = tl.program_id(2)

    num_t_blocks = tl.cdiv(T, BLOCK_T)
    b_idx = pid_bt // num_t_blocks
    t_block = pid_bt % num_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    total_d = H * D
    c_offs = pid_stream * total_d + pid_h * D + d_offs
    qkv_row_stride = 3 * total_d

    conv_acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    alive = t_mask
    for lag in tl.static_range(K):
        t_tap = t_offs - lag
        in_bounds = (t_tap >= 0) & t_mask
        if lag > 0:
            alive = alive & in_bounds
            if HAS_RESET:
                t_prev = t_offs - (lag - 1)
                r_val = tl.load(
                    reset_ptr + b_idx * T + t_prev,
                    mask=(t_prev >= 0) & t_mask,
                    other=1,
                )
                alive = alive & (r_val == 0)

        tap = tl.load(
            qkv_ptr + (b_idx * T + t_tap[:, None]) * qkv_row_stride + c_offs[None, :],
            mask=alive[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_lag = tl.load(w_ptr + c_offs * K + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        conv_acc += tap * w_lag[None, :]

    act = conv_acc * tl.sigmoid(conv_acc)
    tok_offs = b_idx * T + t_offs
    if pid_stream < 2:
        norm = tl.maximum(tl.sqrt(tl.sum(act * act, axis=1)), eps)
        normed = tl.where(d_mask[None, :], act / norm[:, None], 0.0)
        out_ptr = q_out_ptr if pid_stream == 0 else k_out_ptr
        tl.store(
            out_ptr + (tok_offs[:, None] * H + pid_h) * D + d_offs[None, :],
            normed,
            mask=t_mask[:, None] & d_mask[None, :],
        )
    else:
        gate_row = gates_ptr + tok_offs * G_STRIDE
        a_raw = tl.load(gate_row + pid_h, mask=t_mask, other=0.0).to(tl.float32)
        e_raw = tl.load(gate_row + H + pid_h, mask=t_mask, other=0.0).to(tl.float32)
        w_raw = tl.load(
            gate_row[:, None] + 2 * H + pid_h * D + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        logsig_a = tl.minimum(a_raw, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(a_raw)))
        g_val = tl.maximum(logsig_a, LOG_MIN_DECAY)
        beta_val = 2.0 * tl.sigmoid(e_raw)
        beta_safe = tl.maximum(beta_val, 1e-6)
        v_eff = (tl.sigmoid(w_raw) / beta_safe[:, None]) * act

        tl.store(g_out_ptr + tok_offs * H + pid_h, g_val, mask=t_mask)
        tl.store(beta_out_ptr + tok_offs * H + pid_h, beta_val, mask=t_mask)
        tl.store(
            v_out_ptr + (tok_offs[:, None] * H + pid_h) * D + d_offs[None, :],
            v_eff,
            mask=t_mask[:, None] & d_mask[None, :],
        )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["D", "K", "HAS_RESET"],
)
@triton.jit
def _conv_silu_norm_gates_bwd_stage1_kernel(
    qkv_ptr,
    w_ptr,
    gates_ptr,
    reset_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dg_ptr,
    dbeta_ptr,
    dconv_ptr,
    dgates_ptr,
    dw_partial_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    K: tl.constexpr,
    G_STRIDE,
    eps: tl.constexpr,
    LOG_MIN_DECAY: tl.constexpr,
    HAS_RESET: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_stream = tl.program_id(2)

    num_t_blocks = tl.cdiv(T, BLOCK_T)
    b_idx = pid_bt // num_t_blocks
    t_block = pid_bt % num_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D

    total_d = H * D
    c_offs = pid_stream * total_d + pid_h * D + d_offs
    qkv_row_stride = 3 * total_d

    conv_acc = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
    alive = t_mask
    for lag in tl.static_range(K):
        t_tap = t_offs - lag
        in_bounds = (t_tap >= 0) & t_mask
        if lag > 0:
            alive = alive & in_bounds
            if HAS_RESET:
                t_prev = t_offs - (lag - 1)
                r_val = tl.load(
                    reset_ptr + b_idx * T + t_prev,
                    mask=(t_prev >= 0) & t_mask,
                    other=1,
                )
                alive = alive & (r_val == 0)

        tap = tl.load(
            qkv_ptr + (b_idx * T + t_tap[:, None]) * qkv_row_stride + c_offs[None, :],
            mask=alive[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_lag = tl.load(w_ptr + c_offs * K + (K - 1 - lag), mask=d_mask, other=0.0).to(tl.float32)
        conv_acc += tap * w_lag[None, :]

    sig = tl.sigmoid(conv_acc)
    act = conv_acc * sig
    dsilu = sig * (1.0 + conv_acc * (1.0 - sig))

    tok_offs = b_idx * T + t_offs
    if pid_stream < 2:
        dout_ptr = dq_ptr if pid_stream == 0 else dk_ptr
        dout = tl.load(
            dout_ptr + (tok_offs[:, None] * H + pid_h) * D + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        raw_norm = tl.sqrt(tl.sum(act * act, axis=1))
        active_norm = raw_norm > eps
        inv_norm = 1.0 / tl.maximum(raw_norm, eps)
        q_normed = tl.where(d_mask[None, :], act * inv_norm[:, None], 0.0)
        proj = tl.sum(dout * q_normed, axis=1)
        d_act = tl.where(
            active_norm[:, None],
            (dout - q_normed * proj[:, None]) * inv_norm[:, None],
            dout * inv_norm[:, None],
        )
    else:
        dv_eff = tl.load(
            dv_ptr + (tok_offs[:, None] * H + pid_h) * D + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dg_val = tl.load(dg_ptr + tok_offs * H + pid_h, mask=t_mask, other=0.0).to(tl.float32)
        dbeta_val = tl.load(dbeta_ptr + tok_offs * H + pid_h, mask=t_mask, other=0.0).to(tl.float32)

        gate_row = gates_ptr + tok_offs * G_STRIDE
        a_raw = tl.load(gate_row + pid_h, mask=t_mask, other=0.0).to(tl.float32)
        e_raw = tl.load(gate_row + H + pid_h, mask=t_mask, other=0.0).to(tl.float32)
        w_raw = tl.load(
            gate_row[:, None] + 2 * H + pid_h * D + d_offs[None, :],
            mask=t_mask[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)

        logsig_a = tl.minimum(a_raw, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(a_raw)))
        d_a_raw = tl.where(logsig_a >= LOG_MIN_DECAY, dg_val * tl.sigmoid(-a_raw), 0.0)

        sig_e = tl.sigmoid(e_raw)
        beta_val = 2.0 * sig_e
        beta_safe = tl.maximum(beta_val, 1e-6)
        w_sig = tl.sigmoid(w_raw)
        v_eff = tl.where(d_mask[None, :], (w_sig / beta_safe[:, None]) * act, 0.0)

        d_act = dv_eff * (w_sig / beta_safe[:, None])
        d_w_raw = (dv_eff * (act / beta_safe[:, None])) * w_sig * (1.0 - w_sig)

        d_beta_v = tl.sum(tl.where(d_mask[None, :], dv_eff * v_eff, 0.0), axis=1)
        d_beta_total = dbeta_val + tl.where(beta_val >= 1e-6, -d_beta_v / beta_safe, 0.0)
        d_e_raw = d_beta_total * (2.0 * sig_e * (1.0 - sig_e))

        dgate_row = dgates_ptr + tok_offs * G_STRIDE
        tl.store(dgate_row + pid_h, d_a_raw, mask=t_mask)
        tl.store(dgate_row + H + pid_h, d_e_raw, mask=t_mask)
        tl.store(
            dgate_row[:, None] + 2 * H + pid_h * D + d_offs[None, :],
            d_w_raw,
            mask=t_mask[:, None] & d_mask[None, :],
        )

    d_conv = tl.where(t_mask[:, None] & d_mask[None, :], d_act * dsilu, 0.0)
    tl.store(
        dconv_ptr + tok_offs[:, None] * qkv_row_stride + c_offs[None, :],
        d_conv,
        mask=t_mask[:, None] & d_mask[None, :],
    )

    alive_w = t_mask
    for lag in tl.static_range(K):
        t_tap = t_offs - lag
        in_bounds = (t_tap >= 0) & t_mask
        if lag > 0:
            alive_w = alive_w & in_bounds
            if HAS_RESET:
                t_prev = t_offs - (lag - 1)
                r_val = tl.load(
                    reset_ptr + b_idx * T + t_prev,
                    mask=(t_prev >= 0) & t_mask,
                    other=1,
                )
                alive_w = alive_w & (r_val == 0)

        tap = tl.load(
            qkv_ptr + (b_idx * T + t_tap[:, None]) * qkv_row_stride + c_offs[None, :],
            mask=alive_w[:, None] & d_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        dw_vec = tl.sum(d_conv * tap, axis=0)
        tl.store(
            dw_partial_ptr + (pid_bt * qkv_row_stride + c_offs) * K + (K - 1 - lag),
            dw_vec,
            mask=d_mask,
        )


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_T": 32, "BLOCK_C": 64}, num_warps=4),
        triton.Config({"BLOCK_T": 64, "BLOCK_C": 64}, num_warps=4),
        triton.Config({"BLOCK_T": 64, "BLOCK_C": 128}, num_warps=8),
    ],
    key=["C", "K", "HAS_RESET"],
)
@triton.jit
def _causal_conv_bwd_dx_kernel(
    dconv_ptr,
    w_ptr,
    reset_ptr,
    dx_ptr,
    T,
    C,
    K: tl.constexpr,
    HAS_RESET: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_C: tl.constexpr,
) -> None:
    pid_bt = tl.program_id(0)
    pid_c = tl.program_id(1)

    num_t_blocks = tl.cdiv(T, BLOCK_T)
    b_idx = pid_bt // num_t_blocks
    t_block = pid_bt % num_t_blocks
    t_offs = t_block * BLOCK_T + tl.arange(0, BLOCK_T)
    t_mask = t_offs < T

    c_offs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask = c_offs < C

    dx_acc = tl.zeros((BLOCK_T, BLOCK_C), dtype=tl.float32)
    alive = t_mask
    for lag in tl.static_range(K):
        t_fut = t_offs + lag
        in_bounds = t_fut < T
        if lag > 0:
            alive = alive & in_bounds
            if HAS_RESET:
                r_val = tl.load(
                    reset_ptr + b_idx * T + t_fut,
                    mask=in_bounds & t_mask,
                    other=1,
                )
                alive = alive & (r_val == 0)

        dc = tl.load(
            dconv_ptr + (b_idx * T + t_fut[:, None]) * C + c_offs[None, :],
            mask=alive[:, None] & c_mask[None, :],
            other=0.0,
        ).to(tl.float32)
        w_lag = tl.load(w_ptr + c_offs * K + (K - 1 - lag), mask=c_mask, other=0.0).to(tl.float32)
        dx_acc += dc * w_lag[None, :]

    tl.store(
        dx_ptr + (b_idx * T + t_offs[:, None]) * C + c_offs[None, :],
        dx_acc,
        mask=t_mask[:, None] & c_mask[None, :],
    )


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=2),
        triton.Config({}, num_warps=4),
    ],
    key=["D", "HAS_RESET", "BLOCK_T", "NEED_QKV", "NEED_W", "NEED_GATES"],
)
@triton.jit
def _conv_silu_norm_gates_bwd_fused_k4_kernel(
    qkv_ptr,
    w_ptr,
    gates_ptr,
    reset_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    dg_ptr,
    dbeta_ptr,
    dqkv_ptr,
    dgates_ptr,
    dw_partial_ptr,
    T,
    H: tl.constexpr,
    D: tl.constexpr,
    G_STRIDE: tl.constexpr,
    eps: tl.constexpr,
    LOG_MIN_DECAY: tl.constexpr,
    HAS_RESET: tl.constexpr,
    NEED_QKV: tl.constexpr,
    NEED_W: tl.constexpr,
    NEED_GATES: tl.constexpr,
    HAS_GATE_PAD: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    """Single-pass K=4 backward kernel keeping conv/dconv windows & dw accumulators in registers."""
    pid_bt = tl.program_id(0)
    pid_h = tl.program_id(1)
    pid_stream = tl.program_id(2)

    num_t_blocks = tl.cdiv(T, BLOCK_T)
    b_idx = pid_bt // num_t_blocks
    t_block = pid_bt % num_t_blocks
    t_start = t_block * BLOCK_T
    t_end = tl.minimum(T, t_start + BLOCK_T)
    u_hi = tl.minimum(T - 1, t_end + 2)

    d_offs = tl.arange(0, BLOCK_D)
    d_mask = d_offs < D
    total_d = H * D
    c_offs = pid_stream * total_d + pid_h * D + d_offs
    qkv_stride = 3 * total_d

    w0 = tl.load(w_ptr + c_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)
    w1 = tl.load(w_ptr + c_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
    w2 = tl.load(w_ptr + c_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
    w3 = tl.load(w_ptr + c_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)

    dw0 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dw3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    dc1 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dc2 = tl.zeros((BLOCK_D,), dtype=tl.float32)
    dc3 = tl.zeros((BLOCK_D,), dtype=tl.float32)

    b_row = b_idx * T
    x0 = tl.load(
        qkv_ptr + (b_row + u_hi) * qkv_stride + c_offs,
        mask=(u_hi >= 0) & d_mask,
        other=0.0,
    ).to(tl.float32)
    x1 = tl.load(
        qkv_ptr + (b_row + (u_hi - 1)) * qkv_stride + c_offs,
        mask=((u_hi - 1) >= 0) & d_mask,
        other=0.0,
    ).to(tl.float32)
    x2 = tl.load(
        qkv_ptr + (b_row + (u_hi - 2)) * qkv_stride + c_offs,
        mask=((u_hi - 2) >= 0) & d_mask,
        other=0.0,
    ).to(tl.float32)
    x3 = tl.load(
        qkv_ptr + (b_row + (u_hi - 3)) * qkv_stride + c_offs,
        mask=((u_hi - 3) >= 0) & d_mask,
        other=0.0,
    ).to(tl.float32)

    r0 = tl.load(reset_ptr + b_row + u_hi, mask=(u_hi >= 0), other=1) if HAS_RESET else 0
    r1 = tl.load(reset_ptr + b_row + (u_hi - 1), mask=((u_hi - 1) >= 0), other=1) if HAS_RESET else 0
    r2 = tl.load(reset_ptr + b_row + (u_hi - 2), mask=((u_hi - 2) >= 0), other=1) if HAS_RESET else 0

    pad_cols = 2 * H + total_d + d_offs
    pad_mask = pad_cols < G_STRIDE

    n_iters = u_hi - t_start + 1
    for step in range(n_iters):
        u = u_hi - step
        a1 = (u >= 1) & ((r0 == 0) if HAS_RESET else True)
        a2 = a1 & (u >= 2) & ((r1 == 0) if HAS_RESET else True)
        a3 = a2 & (u >= 3) & ((r2 == 0) if HAS_RESET else True)

        t1 = tl.where(a1, x1, 0.0)
        t2 = tl.where(a2, x2, 0.0)
        t3 = tl.where(a3, x3, 0.0)
        conv_acc = x0 * w0 + t1 * w1 + t2 * w2 + t3 * w3

        sig = tl.sigmoid(conv_acc)
        act = conv_acc * sig
        dsilu = sig * (1.0 + conv_acc * (1.0 - sig))
        tok = b_row + u

        if pid_stream < 2:
            dout_ptr = dq_ptr if pid_stream == 0 else dk_ptr
            dout = tl.load(
                dout_ptr + (tok * H + pid_h) * D + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            raw_norm = tl.sqrt(tl.sum(act * act, axis=0))
            inv_norm = 1.0 / tl.maximum(raw_norm, eps)
            q_normed = tl.where(d_mask, act * inv_norm, 0.0)
            proj = tl.sum(dout * q_normed, axis=0)
            d_act = tl.where(raw_norm > eps, (dout - q_normed * proj) * inv_norm, dout * inv_norm)
        else:
            dv_eff = tl.load(
                dv_ptr + (tok * H + pid_h) * D + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)
            dg_val = tl.load(dg_ptr + tok * H + pid_h).to(tl.float32)
            dbeta_val = tl.load(dbeta_ptr + tok * H + pid_h).to(tl.float32)
            gate_row = gates_ptr + tok * G_STRIDE
            a_raw = tl.load(gate_row + pid_h).to(tl.float32)
            e_raw = tl.load(gate_row + H + pid_h).to(tl.float32)
            w_raw = tl.load(
                gate_row + 2 * H + pid_h * D + d_offs, mask=d_mask, other=0.0
            ).to(tl.float32)

            logsig_a = tl.minimum(a_raw, 0.0) - tl.log(1.0 + tl.exp(-tl.abs(a_raw)))
            d_a_raw = tl.where(logsig_a >= LOG_MIN_DECAY, dg_val * tl.sigmoid(-a_raw), 0.0)
            sig_e = tl.sigmoid(e_raw)
            beta_val = 2.0 * sig_e
            beta_safe = tl.maximum(beta_val, 1e-6)
            w_sig = tl.sigmoid(w_raw)
            v_eff = tl.where(d_mask, (w_sig / beta_safe) * act, 0.0)
            d_act = dv_eff * (w_sig / beta_safe)
            d_w_raw = (dv_eff * (act / beta_safe)) * w_sig * (1.0 - w_sig)
            d_beta_v = tl.sum(tl.where(d_mask, dv_eff * v_eff, 0.0), axis=0)
            d_e_raw = (
                dbeta_val + tl.where(beta_val >= 1e-6, -d_beta_v / beta_safe, 0.0)
            ) * (2.0 * sig_e * (1.0 - sig_e))

            if NEED_GATES & (u < t_end):
                dgate_row = dgates_ptr + tok * G_STRIDE
                tl.store(dgate_row + pid_h, d_a_raw)
                tl.store(dgate_row + H + pid_h, d_e_raw)
                tl.store(dgate_row + 2 * H + pid_h * D + d_offs, d_w_raw, mask=d_mask)
                if HAS_GATE_PAD & (pid_h == 0):
                    tl.store(dgate_row + pad_cols, 0.0, mask=pad_mask)

        dc0 = tl.where(d_mask, d_act * dsilu, 0.0)
        if u < t_end:
            if NEED_QKV:
                dx = dc0 * w0 + dc1 * w1 + dc2 * w2 + dc3 * w3
                tl.store(dqkv_ptr + tok * qkv_stride + c_offs, dx, mask=d_mask)
            if NEED_W:
                dw0 += dc0 * x0
                dw1 += dc0 * t1
                dw2 += dc0 * t2
                dw3 += dc0 * t3

        not_r = (r0 == 0) if HAS_RESET else True
        dc3 = tl.where(not_r, dc2, 0.0)
        dc2 = tl.where(not_r, dc1, 0.0)
        dc1 = tl.where(not_r, dc0, 0.0)

        x0 = x1
        x1 = x2
        x2 = x3
        nx = u - 4
        x3 = tl.load(
            qkv_ptr + (b_row + nx) * qkv_stride + c_offs,
            mask=(nx >= 0) & d_mask,
            other=0.0,
        ).to(tl.float32)
        if HAS_RESET:
            r0 = r1
            r1 = r2
            nr = u - 3
            r2 = tl.load(reset_ptr + b_row + nr, mask=(nr >= 0), other=1)

    if NEED_W:
        base_dw = (pid_bt * qkv_stride + c_offs) * 4
        tl.store(dw_partial_ptr + base_dw + 3, dw0, mask=d_mask)
        tl.store(dw_partial_ptr + base_dw + 2, dw1, mask=d_mask)
        tl.store(dw_partial_ptr + base_dw + 1, dw2, mask=d_mask)
        tl.store(dw_partial_ptr + base_dw + 0, dw3, mask=d_mask)


@torch.library.custom_op("mnemos::conv_silu_norm_gates_fwd", mutates_args=())
def _conv_silu_norm_gates_fwd_op(
    qkv_raw: Tensor,
    conv_weight: Tensor,
    gates_raw: Tensor,
    reset_mask: Tensor | None,
    n_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    bsz, seq_len, _ = qkv_raw.shape
    total_tokens = bsz * seq_len
    conv_kernel = int(conv_weight.shape[2])
    g_stride = int(gates_raw.shape[-1])

    qkv_c = qkv_raw.contiguous()
    w_c = conv_weight.contiguous()
    gates_c = gates_raw.contiguous()
    reset_c = reset_mask.to(dtype=torch.bool).contiguous() if reset_mask is not None else None

    q_out = torch.empty((1, total_tokens, n_heads, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
    k_out = torch.empty_like(q_out)
    v_out = torch.empty_like(q_out)
    g_out = torch.empty((1, total_tokens, n_heads), device=qkv_c.device, dtype=torch.float32)
    beta_out = torch.empty_like(g_out)

    block_d = max(16, int(triton.next_power_of_2(head_dim)))
    has_reset = reset_c is not None
    reset_arg = reset_c if reset_c is not None else qkv_c
    det = torch.are_deterministic_algorithms_enabled()
    kernel = cast(
        "Any",
        _conv_silu_norm_gates_fwd_kernel.fn if det else _conv_silu_norm_gates_fwd_kernel,
    )
    grid = (
        (bsz * int(triton.cdiv(seq_len, 64)), n_heads, 3)
        if det
        else lambda meta: (bsz * int(triton.cdiv(seq_len, meta["BLOCK_T"])), n_heads, 3)
    )
    extra_kw: dict[str, int] = {"BLOCK_T": 64, "num_warps": 4} if det else {}

    kernel[grid](
        qkv_c,
        w_c,
        gates_c,
        reset_arg,
        q_out,
        k_out,
        v_out,
        g_out,
        beta_out,
        seq_len,
        H=n_heads,
        D=head_dim,
        K=conv_kernel,
        G_STRIDE=g_stride,
        eps=eps,
        LOG_MIN_DECAY=_LOG_MIN_DECAY,
        HAS_RESET=has_reset,
        BLOCK_D=block_d,
        **extra_kw,
    )
    return q_out, k_out, v_out, g_out, beta_out


@_conv_silu_norm_gates_fwd_op.register_fake
def _(
    qkv_raw: Tensor,
    conv_weight: Tensor,
    gates_raw: Tensor,
    reset_mask: Tensor | None,
    n_heads: int,
    head_dim: int,
    eps: float,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = conv_weight, gates_raw, reset_mask, eps
    total_tokens = qkv_raw.shape[0] * qkv_raw.shape[1]
    q_shape = (1, total_tokens, n_heads, head_dim)
    g_shape = (1, total_tokens, n_heads)
    return (
        torch.empty(q_shape, device=qkv_raw.device, dtype=qkv_raw.dtype),
        torch.empty(q_shape, device=qkv_raw.device, dtype=qkv_raw.dtype),
        torch.empty(q_shape, device=qkv_raw.device, dtype=qkv_raw.dtype),
        torch.empty(g_shape, device=qkv_raw.device, dtype=torch.float32),
        torch.empty(g_shape, device=qkv_raw.device, dtype=torch.float32),
    )


@torch.library.custom_op("mnemos::conv_silu_norm_gates_bwd", mutates_args=())
def _conv_silu_norm_gates_bwd_op(
    qkv_raw: Tensor,
    conv_weight: Tensor,
    gates_raw: Tensor,
    reset_mask: Tensor | None,
    dq: Tensor | None,
    dk: Tensor | None,
    dv_eff: Tensor | None,
    dg: Tensor | None,
    dbeta: Tensor | None,
    n_heads: int,
    head_dim: int,
    eps: float,
    need_qkv: bool,
    need_w: bool,
    need_gates: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    bsz, seq_len, channels = qkv_raw.shape
    total_tokens = bsz * seq_len
    conv_kernel = int(conv_weight.shape[2])
    g_stride = int(gates_raw.shape[-1])

    qkv_c = qkv_raw.contiguous()
    w_c = conv_weight.contiguous()
    gates_c = gates_raw.contiguous()
    reset_c = reset_mask.to(dtype=torch.bool).contiguous() if reset_mask is not None else None
    has_reset = reset_c is not None
    reset_arg = reset_c if reset_c is not None else qkv_c

    dq_c = (
        dq.contiguous()
        if dq is not None
        else torch.zeros((1, total_tokens, n_heads, head_dim), device=qkv_c.device, dtype=qkv_c.dtype)
    )
    dk_c = dk.contiguous() if dk is not None else torch.zeros_like(dq_c)
    dv_c = dv_eff.contiguous() if dv_eff is not None else torch.zeros_like(dq_c)
    dg_c = (
        dg.contiguous()
        if dg is not None
        else torch.zeros((1, total_tokens, n_heads), device=qkv_c.device, dtype=torch.float32)
    )
    dbeta_c = dbeta.contiguous() if dbeta is not None else torch.zeros_like(dg_c)

    total_d = n_heads * head_dim
    if conv_kernel == 4 and g_stride <= 2 * n_heads + total_d + max(16, int(triton.next_power_of_2(head_dim))):
        block_t = 64 if seq_len <= 64 else 128
        block_d = max(16, int(triton.next_power_of_2(head_dim)))
        num_bt = bsz * int(triton.cdiv(seq_len, block_t))
        d_qkv_raw = (
            torch.empty_like(qkv_c)
            if need_qkv
            else torch.empty(0, device=qkv_c.device, dtype=qkv_c.dtype)
        )
        dgates = (
            torch.empty_like(gates_c)
            if need_gates
            else torch.empty((1, 1, 1), device=qkv_c.device, dtype=gates_c.dtype)
        )
        dw_partial = (
            torch.empty((num_bt, channels, 4), device=qkv_c.device, dtype=torch.float32)
            if need_w
            else torch.empty((1, 1, 1), device=qkv_c.device, dtype=torch.float32)
        )
        has_gate_pad = g_stride > (2 * n_heads + total_d)
        det = torch.are_deterministic_algorithms_enabled()
        bwd_kernel = cast(
            "Any",
            _conv_silu_norm_gates_bwd_fused_k4_kernel.fn
            if det
            else _conv_silu_norm_gates_bwd_fused_k4_kernel,
        )
        bwd_extra: dict[str, int] = {"num_warps": 4} if det else {}
        bwd_kernel[(num_bt, n_heads, 3)](
            qkv_c,
            w_c,
            gates_c,
            reset_arg,
            dq_c,
            dk_c,
            dv_c,
            dg_c,
            dbeta_c,
            d_qkv_raw,
            dgates,
            dw_partial,
            seq_len,
            H=n_heads,
            D=head_dim,
            G_STRIDE=g_stride,
            eps=eps,
            LOG_MIN_DECAY=_LOG_MIN_DECAY,
            HAS_RESET=has_reset,
            NEED_QKV=need_qkv,
            NEED_W=need_w,
            NEED_GATES=need_gates,
            HAS_GATE_PAD=has_gate_pad,
            BLOCK_T=block_t,
            BLOCK_D=block_d,
            **bwd_extra,
        )
        d_conv_w = (
            dw_partial.sum(dim=0).unsqueeze(1).to(w_c.dtype)
            if need_w
            else torch.empty(0, device=qkv_c.device, dtype=w_c.dtype)
        )
        return d_qkv_raw, d_conv_w, dgates

    block_t = 32
    block_d = max(16, int(triton.next_power_of_2(head_dim)))
    num_bt = bsz * int(triton.cdiv(seq_len, block_t))

    dconv = torch.empty_like(qkv_c)
    dgates = torch.zeros_like(gates_c) if need_gates else torch.empty((1, 1, 1), device=qkv_c.device, dtype=gates_c.dtype)
    dw_partial = torch.empty((num_bt, channels, conv_kernel), device=qkv_c.device, dtype=torch.float32)

    cast("Any", _conv_silu_norm_gates_bwd_stage1_kernel)[(num_bt, n_heads, 3)](
        qkv_c,
        w_c,
        gates_c,
        reset_arg,
        dq_c,
        dk_c,
        dv_c,
        dg_c,
        dbeta_c,
        dconv,
        dgates,
        dw_partial,
        seq_len,
        H=n_heads,
        D=head_dim,
        K=conv_kernel,
        G_STRIDE=g_stride,
        eps=eps,
        LOG_MIN_DECAY=_LOG_MIN_DECAY,
        HAS_RESET=has_reset,
        BLOCK_T=block_t,
        BLOCK_D=block_d,
    )

    d_conv_w = (
        dw_partial.sum(dim=0).unsqueeze(1).to(w_c.dtype)
        if need_w
        else torch.empty(0, device=qkv_c.device, dtype=w_c.dtype)
    )
    if need_qkv:
        d_qkv_raw = torch.empty_like(qkv_c)
        def grid_dx(meta: dict[str, int]) -> tuple[int, int]:
            return (
                bsz * int(triton.cdiv(seq_len, meta["BLOCK_T"])),
                int(triton.cdiv(channels, meta["BLOCK_C"])),
            )

        cast("Any", _causal_conv_bwd_dx_kernel)[grid_dx](
            dconv,
            w_c,
            reset_arg,
            d_qkv_raw,
            seq_len,
            channels,
            K=conv_kernel,
            HAS_RESET=has_reset,
        )
    else:
        d_qkv_raw = torch.empty(0, device=qkv_c.device, dtype=qkv_c.dtype)
    return d_qkv_raw, d_conv_w, dgates


@_conv_silu_norm_gates_bwd_op.register_fake
def _(
    qkv_raw: Tensor,
    conv_weight: Tensor,
    gates_raw: Tensor,
    reset_mask: Tensor | None,
    dq: Tensor | None,
    dk: Tensor | None,
    dv_eff: Tensor | None,
    dg: Tensor | None,
    dbeta: Tensor | None,
    n_heads: int,
    head_dim: int,
    eps: float,
    need_qkv: bool,
    need_w: bool,
    need_gates: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = reset_mask, dq, dk, dv_eff, dg, dbeta, n_heads, head_dim, eps
    return (
        torch.empty_like(qkv_raw) if need_qkv else torch.empty(0, device=qkv_raw.device, dtype=qkv_raw.dtype),
        torch.empty_like(conv_weight) if need_w else torch.empty(0, device=conv_weight.device, dtype=conv_weight.dtype),
        torch.empty_like(gates_raw) if need_gates else torch.empty((1, 1, 1), device=gates_raw.device, dtype=gates_raw.dtype),
    )


def _conv_gates_setup(
    ctx: Any,
    inputs: tuple[Any, ...],
    output: tuple[Tensor, Tensor, Tensor, Tensor, Tensor],
) -> None:
    _ = output
    qkv_raw, conv_weight, gates_raw, reset_mask, n_heads, head_dim, eps = inputs
    ctx.save_for_backward(qkv_raw, conv_weight, gates_raw, reset_mask)
    ctx.n_heads = int(n_heads)
    ctx.head_dim = int(head_dim)
    ctx.eps = float(eps)


def _conv_gates_bwd(
    ctx: Any,
    dq: Tensor | None,
    dk: Tensor | None,
    dv_eff: Tensor | None,
    dg: Tensor | None,
    dbeta: Tensor | None,
) -> tuple[Tensor | None, Tensor | None, Tensor | None, None, None, None, None]:
    qkv_raw, conv_weight, gates_raw, reset_mask = ctx.saved_tensors
    need_qkv, need_w, need_gates = ctx.needs_input_grad[:3]
    if not (need_qkv or need_w or need_gates):
        return None, None, None, None, None, None, None
    d_qkv, d_w, d_g = _conv_silu_norm_gates_bwd_op(
        qkv_raw,
        conv_weight,
        gates_raw,
        reset_mask,
        dq,
        dk,
        dv_eff,
        dg,
        dbeta,
        ctx.n_heads,
        ctx.head_dim,
        ctx.eps,
        bool(need_qkv),
        bool(need_w),
        bool(need_gates),
    )
    return (
        d_qkv if need_qkv else None,
        d_w if need_w else None,
        d_g if need_gates else None,
        None,
        None,
        None,
        None,
    )


_conv_silu_norm_gates_fwd_op.register_autograd(_conv_gates_bwd, setup_context=_conv_gates_setup)


def fused_conv_silu_norm_gates(
    qkv_raw: Tensor,
    conv_weight: Tensor,
    gates_raw: Tensor,
    reset_mask: Tensor | None,
    *,
    n_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Fused Triton BOS-isolated causal conv + SiLU + q/k L2-norm + FLA gate prep."""
    require_cuda(qkv_raw, "qkv_raw")
    require_cuda(conv_weight, "conv_weight")
    require_cuda(gates_raw, "gates_raw")
    conv_kernel = int(conv_weight.shape[2])
    if conv_kernel > 8 or head_dim > 256:
        raise ValueError(f"Unsupported conv_kernel={conv_kernel} or head_dim={head_dim} (max 8, 256).")
    if qkv_raw.shape[1] == 0:
        raise ValueError("Expected non-empty sequence length T > 0.")
    return _conv_silu_norm_gates_fwd_op(
        qkv_raw,
        conv_weight,
        gates_raw,
        reset_mask,
        n_heads,
        head_dim,
        float(eps),
    )
