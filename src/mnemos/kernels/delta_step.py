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


@triton.jit
def _delta_rule_step_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    e_ptr,
    w_ptr,
    s_ptr,
    reset_ptr,
    out_ptr,
    s_out_ptr,
    stride_a_b,
    stride_a_h,
    stride_a_d,
    stride_e_b,
    stride_e_h,
    stride_e_d,
    stride_w_b,
    stride_w_h,
    stride_w_d,
    D: tl.constexpr,
    HAS_RESET: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    H = tl.num_programs(1)
    head_idx = pid_b * H + pid_h
    acc_t = tl.float64 if IS_FP64 else tl.float32

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D

    tok_base = head_idx * D + offs_d
    q_v = tl.load(q_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)
    k_v = tl.load(k_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)
    v_v = tl.load(v_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)

    a_v = tl.load(
        a_ptr + pid_b * stride_a_b + pid_h * stride_a_h + offs_d * stride_a_d,
        mask=d_mask,
        other=1.0,
    ).to(acc_t)
    e_v = tl.load(
        e_ptr + pid_b * stride_e_b + pid_h * stride_e_h + offs_d * stride_e_d,
        mask=d_mask,
        other=0.0,
    ).to(acc_t)
    w_v = tl.load(
        w_ptr + pid_b * stride_w_b + pid_h * stride_w_h + offs_d * stride_w_d,
        mask=d_mask,
        other=0.0,
    ).to(acc_t)

    s_mask = d_mask[:, None] & d_mask[None, :]
    s_offs = head_idx * (D * D) + offs_d[:, None] * D + offs_d[None, :]
    s = tl.load(s_ptr + s_offs, mask=s_mask, other=0.0).to(acc_t)

    if HAS_RESET:
        is_rst = tl.load(reset_ptr + pid_b) != 0
        s = tl.where(is_rst, 0.0, s)

    s_dec = s * a_v[None, :]
    recall = tl.sum(s_dec * k_v[None, :], axis=1)
    delta = tl.where(d_mask, w_v * v_v - e_v * recall, 0.0)
    s_next = s_dec + delta[:, None] * k_v[None, :]
    out = tl.sum(s_next * q_v[None, :], axis=1)

    tl.store(out_ptr + tok_base, out, mask=d_mask)
    tl.store(s_out_ptr + s_offs, s_next, mask=s_mask)


@triton.jit
def _delta_rule_step_bwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    a_ptr,
    e_ptr,
    w_ptr,
    s_ptr,
    reset_ptr,
    dout_ptr,
    ds_next_ptr,
    dq_ptr,
    dk_ptr,
    dv_ptr,
    da_ptr,
    de_ptr,
    dw_ptr,
    ds_ptr,
    stride_a_b,
    stride_a_h,
    stride_a_d,
    stride_e_b,
    stride_e_h,
    stride_e_d,
    stride_w_b,
    stride_w_h,
    stride_w_d,
    D: tl.constexpr,
    HAS_RESET: tl.constexpr,
    A_SCALAR: tl.constexpr,
    E_SCALAR: tl.constexpr,
    W_SCALAR: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_b = tl.program_id(0)
    pid_h = tl.program_id(1)
    H = tl.num_programs(1)
    head_idx = pid_b * H + pid_h
    acc_t = tl.float64 if IS_FP64 else tl.float32

    offs_d = tl.arange(0, BLOCK_D)
    d_mask = offs_d < D
    s_mask = d_mask[:, None] & d_mask[None, :]
    tok_base = head_idx * D + offs_d
    s_offs = head_idx * (D * D) + offs_d[:, None] * D + offs_d[None, :]

    q_v = tl.load(q_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)
    k_v = tl.load(k_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)
    v_v = tl.load(v_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)
    dout = tl.load(dout_ptr + tok_base, mask=d_mask, other=0.0).to(acc_t)

    a_v = tl.load(
        a_ptr + pid_b * stride_a_b + pid_h * stride_a_h + offs_d * stride_a_d,
        mask=d_mask,
        other=1.0,
    ).to(acc_t)
    e_v = tl.load(
        e_ptr + pid_b * stride_e_b + pid_h * stride_e_h + offs_d * stride_e_d,
        mask=d_mask,
        other=0.0,
    ).to(acc_t)
    w_v = tl.load(
        w_ptr + pid_b * stride_w_b + pid_h * stride_w_h + offs_d * stride_w_d,
        mask=d_mask,
        other=0.0,
    ).to(acc_t)

    s = tl.load(s_ptr + s_offs, mask=s_mask, other=0.0).to(acc_t)
    ds_next = tl.load(ds_next_ptr + s_offs, mask=s_mask, other=0.0).to(acc_t)

    is_rst = False
    if HAS_RESET:
        is_rst = tl.load(reset_ptr + pid_b) != 0
        s = tl.where(is_rst, 0.0, s)

    s_dec = s * a_v[None, :]
    recall = tl.sum(s_dec * k_v[None, :], axis=1)
    delta = tl.where(d_mask, w_v * v_v - e_v * recall, 0.0)
    s_next = s_dec + delta[:, None] * k_v[None, :]

    # Forward outputs: out[i] = sum_j s_next[i, j] * q[j]
    dq = tl.sum(s_next * dout[:, None], axis=0)
    ds_tot = ds_next + dout[:, None] * q_v[None, :]

    ddelta = tl.sum(ds_tot * k_v[None, :], axis=1)
    dk_from_snext = tl.sum(ds_tot * delta[:, None], axis=0)

    dv = tl.where(d_mask, ddelta * w_v, 0.0)
    dw = tl.where(d_mask, ddelta * v_v, 0.0)
    de = tl.where(d_mask, -ddelta * recall, 0.0)
    drecall = tl.where(d_mask, -ddelta * e_v, 0.0)

    ds_dec = ds_tot + drecall[:, None] * k_v[None, :]
    dk_from_rec = tl.sum(s_dec * drecall[:, None], axis=0)
    dk = dk_from_snext + dk_from_rec

    da_vec = tl.where(d_mask, tl.sum(ds_dec * s, axis=0), 0.0)
    ds_in = ds_dec * a_v[None, :]
    if HAS_RESET:
        ds_in = tl.where(is_rst, 0.0, ds_in)

    tl.store(dq_ptr + tok_base, dq, mask=d_mask)
    tl.store(dk_ptr + tok_base, dk, mask=d_mask)
    tl.store(dv_ptr + tok_base, dv, mask=d_mask)
    tl.store(ds_ptr + s_offs, ds_in, mask=s_mask)

    a_out_ptr = da_ptr + pid_b * stride_a_b + pid_h * stride_a_h
    if A_SCALAR:
        tl.store(a_out_ptr, tl.sum(da_vec, axis=0))
    else:
        tl.store(a_out_ptr + offs_d, da_vec, mask=d_mask)

    e_out_ptr = de_ptr + pid_b * stride_e_b + pid_h * stride_e_h
    if E_SCALAR:
        tl.store(e_out_ptr, tl.sum(de, axis=0))
    else:
        tl.store(e_out_ptr + offs_d, de, mask=d_mask)

    w_out_ptr = dw_ptr + pid_b * stride_w_b + pid_h * stride_w_h
    if W_SCALAR:
        tl.store(w_out_ptr, tl.sum(dw, axis=0))
    else:
        tl.store(w_out_ptr + offs_d, dw, mask=d_mask)


def _eff_strides(t: Tensor) -> tuple[int, int, int]:
    return int(t.stride(0)), int(t.stride(1)), (0 if t.shape[2] == 1 else int(t.stride(2)))


@torch.library.custom_op("mnemos::delta_rule_step_fwd", mutates_args=())
def _delta_rule_step_fwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    state: Tensor,
    reset: Tensor | None,
) -> tuple[Tensor, Tensor]:
    b, h, d = q.shape
    is_fp64 = q.dtype == torch.float64
    s_dtype = torch.float64 if is_fp64 else torch.float32
    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    a_c, e_c, w_c = a.contiguous(), e.contiguous(), w.contiguous()
    s_c = state.to(s_dtype).contiguous()
    reset_c = reset.to(torch.bool).contiguous() if reset is not None else None

    out = torch.empty((b, h, d), device=q.device, dtype=q.dtype)
    next_state = torch.empty((b, h, d, d), device=q.device, dtype=s_dtype)
    block_d = max(16, int(triton.next_power_of_2(d)))

    sab, sah, sad = _eff_strides(a_c)
    seb, seh, sed = _eff_strides(e_c)
    swb, swh, swd = _eff_strides(w_c)

    cast("Any", _delta_rule_step_fwd_kernel)[(b, h)](
        q_c,
        k_c,
        v_c,
        a_c,
        e_c,
        w_c,
        s_c,
        reset_c if reset_c is not None else q_c,
        out,
        next_state,
        sab,
        sah,
        sad,
        seb,
        seh,
        sed,
        swb,
        swh,
        swd,
        D=d,
        HAS_RESET=reset_c is not None,
        IS_FP64=is_fp64,
        BLOCK_D=block_d,
    )
    return out, next_state


@_delta_rule_step_fwd_op.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    state: Tensor,
    reset: Tensor | None,
) -> tuple[Tensor, Tensor]:
    _ = k, v, a, e, w, state, reset
    b, h, d = q.shape
    s_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    return (
        torch.empty((b, h, d), device=q.device, dtype=q.dtype),
        torch.empty((b, h, d, d), device=q.device, dtype=s_dtype),
    )


@torch.library.custom_op("mnemos::delta_rule_step_bwd", mutates_args=())
def _delta_rule_step_bwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    state: Tensor,
    reset: Tensor | None,
    dout: Tensor,
    ds_next: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    b, h, d = q.shape
    is_fp64 = q.dtype == torch.float64
    s_dtype = torch.float64 if is_fp64 else torch.float32

    q_c, k_c, v_c = q.contiguous(), k.contiguous(), v.contiguous()
    a_c, e_c, w_c = a.contiguous(), e.contiguous(), w.contiguous()
    s_c = state.to(s_dtype).contiguous()
    reset_c = reset.to(torch.bool).contiguous() if reset is not None else None
    dout_c = dout.to(dtype=q.dtype).contiguous()
    ds_next_c = ds_next.to(dtype=s_dtype).contiguous()

    dq = torch.empty_like(q_c)
    dk = torch.empty_like(k_c)
    dv = torch.empty_like(v_c)
    da = torch.empty_like(a_c)
    de = torch.empty_like(e_c)
    dw = torch.empty_like(w_c)
    ds = torch.empty_like(s_c)
    block_d = max(16, int(triton.next_power_of_2(d)))

    sab, sah, sad = _eff_strides(a_c)
    seb, seh, sed = _eff_strides(e_c)
    swb, swh, swd = _eff_strides(w_c)

    cast("Any", _delta_rule_step_bwd_kernel)[(b, h)](
        q_c,
        k_c,
        v_c,
        a_c,
        e_c,
        w_c,
        s_c,
        reset_c if reset_c is not None else q_c,
        dout_c,
        ds_next_c,
        dq,
        dk,
        dv,
        da,
        de,
        dw,
        ds,
        sab,
        sah,
        sad,
        seb,
        seh,
        sed,
        swb,
        swh,
        swd,
        D=d,
        HAS_RESET=reset_c is not None,
        A_SCALAR=a_c.shape[2] == 1,
        E_SCALAR=e_c.shape[2] == 1,
        W_SCALAR=w_c.shape[2] == 1,
        IS_FP64=is_fp64,
        BLOCK_D=block_d,
    )
    return dq, dk, dv, da, de, dw, ds.to(dtype=state.dtype)


@_delta_rule_step_bwd_op.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    state: Tensor,
    reset: Tensor | None,
    dout: Tensor,
    ds_next: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = reset, dout, ds_next
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(a),
        torch.empty_like(e),
        torch.empty_like(w),
        torch.empty_like(state),
    )


def _delta_step_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    _ = output
    q, k, v, a, e, w, state, reset = inputs
    ctx.save_for_backward(q, k, v, a, e, w, state, reset)


def _delta_step_bwd(
    ctx: Any, dout: Tensor | None, ds_next: Tensor | None
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    None,
]:
    q, k, v, a, e, w, state, reset = ctx.saved_tensors
    if not any(ctx.needs_input_grad[:7]) or (dout is None and ds_next is None):
        return None, None, None, None, None, None, None, None
    s_dt = torch.float64 if q.dtype == torch.float64 else torch.float32
    do = dout if dout is not None else torch.zeros_like(q)
    ds_n = (
        ds_next
        if ds_next is not None
        else torch.zeros(state.shape, device=q.device, dtype=s_dt)
    )
    dq, dk, dv, da, de, dw, ds = _delta_rule_step_bwd_op(
        q, k, v, a, e, w, state, reset, do, ds_n
    )
    n0, n1, n2, n3, n4, n5, n6 = ctx.needs_input_grad[:7]
    return (
        dq if n0 else None,
        dk if n1 else None,
        dv if n2 else None,
        da if n3 else None,
        de if n4 else None,
        dw if n5 else None,
        ds if n6 else None,
        None,
    )


_delta_rule_step_fwd_op.register_autograd(_delta_step_bwd, setup_context=_delta_step_setup)


def fused_delta_rule_step(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    state: Tensor,
    *,
    reset: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Single-launch SRAM Triton decode/step kernel with autograd (`D <= 128`)."""
    require_cuda(q, "q")
    d = q.shape[2]
    if d > 128:
        raise ValueError(f"fused_delta_rule_step supports head_dim <= 128, got {d}.")
    return _delta_rule_step_fwd_op(q, k, v, a, e, w, state, reset)
