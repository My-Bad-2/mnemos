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

_SM_COUNTS: dict[int, int] = {}


def _sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _SM_COUNTS.get(idx)
    if cached is not None:
        return cached
    count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
    _SM_COUNTS[idx] = count
    return count


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 4}, num_warps=4),
        triton.Config({"BLOCK_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 16}, num_warps=8),
    ],
    key=["D", "IS_FP64"],
)
@triton.jit
def _rms_norm_fwd_kernel(
    x_ptr,
    w_ptr,
    y_ptr,
    rstd_ptr,
    N,
    D: tl.constexpr,
    eps: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < N
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(acc_t)
    mean_sq = tl.sum(x * x, axis=1) / D
    rstd = (1.0 / tl.sqrt(mean_sq + eps)) if IS_FP64 else tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)
    y = x * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(acc_t)
        y = y * w[None, :]
    tl.store(y_ptr + rows[:, None] * D + cols[None, :], y, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["D", "BLOCK_M", "IS_FP64"],
)
@triton.jit
def _rms_norm_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dy_ptr,
    dres_ptr,
    dx_ptr,
    dw_partial_ptr,
    N,
    D: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    HAS_DRES: tl.constexpr,
    NEED_DW: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    acc_t = tl.float64 if IS_FP64 else tl.float32
    w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(acc_t) if HAS_WEIGHT else tl.zeros((BLOCK_D,), dtype=acc_t)
    acc_dw = tl.zeros((BLOCK_D,), dtype=acc_t)

    row_start = pid * BLOCK_M
    stride_rows = num_progs * BLOCK_M
    while row_start < N:
        rows = row_start + tl.arange(0, BLOCK_M)
        row_mask = rows < N
        mask = row_mask[:, None] & col_mask[None, :]

        x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(acc_t)
        dy = tl.load(dy_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(acc_t)
        rstd = tl.load(rstd_ptr + rows, mask=row_mask, other=0.0).to(acc_t)

        y_hat = x * rstd[:, None]
        dy_w = (dy * w[None, :]) if HAS_WEIGHT else dy

        mean_dot = tl.sum(dy_w * y_hat, axis=1) / D
        dx = rstd[:, None] * (dy_w - y_hat * mean_dot[:, None])
        if HAS_DRES:
            dres = tl.load(dres_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(acc_t)
            dx = dx + dres
        tl.store(dx_ptr + rows[:, None] * D + cols[None, :], dx, mask=mask)

        if HAS_WEIGHT and NEED_DW:
            acc_dw += tl.sum(tl.where(mask, dy * y_hat, 0.0), axis=0)
        row_start += stride_rows

    if HAS_WEIGHT and NEED_DW:
        tl.store(dw_partial_ptr + pid * D + cols, acc_dw, mask=col_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 4}, num_warps=4),
        triton.Config({"BLOCK_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 16}, num_warps=8),
    ],
    key=["D", "IS_FP64"],
)
@triton.jit
def _add_rms_norm_fwd_kernel(
    x_ptr,
    res_ptr,
    w_ptr,
    normed_ptr,
    upd_ptr,
    rstd_ptr,
    N,
    D: tl.constexpr,
    eps: tl.constexpr,
    HAS_WEIGHT: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < N
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    x = tl.load(x_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(acc_t)
    res = tl.load(res_ptr + rows[:, None] * D + cols[None, :], mask=mask, other=0.0).to(acc_t)
    upd = x + res
    tl.store(upd_ptr + rows[:, None] * D + cols[None, :], upd, mask=mask)

    mean_sq = tl.sum(upd * upd, axis=1) / D
    rstd = (1.0 / tl.sqrt(mean_sq + eps)) if IS_FP64 else tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + rows, rstd, mask=row_mask)

    y = upd * rstd[:, None]
    if HAS_WEIGHT:
        w = tl.load(w_ptr + cols, mask=col_mask, other=0.0).to(acc_t)
        y = y * w[None, :]
    tl.store(normed_ptr + rows[:, None] * D + cols[None, :], y, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 4}, num_warps=4),
        triton.Config({"BLOCK_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 16}, num_warps=8),
    ],
    key=["D", "IS_FP64"],
)
@triton.jit
def _head_rms_gate_fwd_kernel(
    o_ptr,
    w_ptr,
    g_ptr,
    out_ptr,
    rstd_ptr,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    eps: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_D)
    row_mask = rows < N
    col_mask = cols < D
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    offs = (rows[:, None] * H + pid_h) * D + cols[None, :]
    o = tl.load(o_ptr + offs, mask=mask, other=0.0).to(acc_t)
    w = tl.load(w_ptr + pid_h * D + cols, mask=col_mask, other=0.0).to(acc_t)
    g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(acc_t)

    mean_sq = tl.sum(o * o, axis=1) / D
    rstd = (1.0 / tl.sqrt(mean_sq + eps)) if IS_FP64 else tl.rsqrt(mean_sq + eps)
    tl.store(rstd_ptr + rows * H + pid_h, rstd, mask=row_mask)

    o_norm = o * rstd[:, None] * w[None, :]
    g_clamped = tl.minimum(tl.maximum(g, -500.0), 500.0) if IS_FP64 else g
    sig = (1.0 / (1.0 + tl.exp(-g_clamped))) if IS_FP64 else tl.sigmoid(g)
    out = o_norm * (g * sig)
    tl.store(out_ptr + offs, out, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({}, num_warps=4),
        triton.Config({}, num_warps=8),
    ],
    key=["D", "BLOCK_M", "IS_FP64"],
)
@triton.jit
def _head_rms_gate_bwd_kernel(
    o_ptr,
    w_ptr,
    g_ptr,
    rstd_ptr,
    dout_ptr,
    do_ptr,
    dg_ptr,
    dw_partial_ptr,
    N,
    H: tl.constexpr,
    D: tl.constexpr,
    NEED_DW: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    num_m_progs = tl.num_programs(0)
    cols = tl.arange(0, BLOCK_D)
    col_mask = cols < D
    acc_t = tl.float64 if IS_FP64 else tl.float32
    w = tl.load(w_ptr + pid_h * D + cols, mask=col_mask, other=0.0).to(acc_t)
    acc_dw = tl.zeros((BLOCK_D,), dtype=acc_t)

    row_start = pid_m * BLOCK_M
    stride_rows = num_m_progs * BLOCK_M
    while row_start < N:
        rows = row_start + tl.arange(0, BLOCK_M)
        row_mask = rows < N
        mask = row_mask[:, None] & col_mask[None, :]

        offs = (rows[:, None] * H + pid_h) * D + cols[None, :]
        o = tl.load(o_ptr + offs, mask=mask, other=0.0).to(acc_t)
        g = tl.load(g_ptr + offs, mask=mask, other=0.0).to(acc_t)
        dout = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(acc_t)
        rstd = tl.load(rstd_ptr + rows * H + pid_h, mask=row_mask, other=0.0).to(acc_t)

        g_clamped = tl.minimum(tl.maximum(g, -500.0), 500.0) if IS_FP64 else g
        sig = (1.0 / (1.0 + tl.exp(-g_clamped))) if IS_FP64 else tl.sigmoid(g)
        g_silu = g * sig
        dsilu = sig * (1.0 + g * (1.0 - sig))

        y_hat = o * rstd[:, None]
        o_norm = y_hat * w[None, :]
        dg = dout * o_norm * dsilu
        tl.store(dg_ptr + offs, dg, mask=mask)

        do_norm = dout * g_silu
        do_w = do_norm * w[None, :]
        mean_dot = tl.sum(do_w * y_hat, axis=1) / D
        do = rstd[:, None] * (do_w - y_hat * mean_dot[:, None])
        tl.store(do_ptr + offs, do, mask=mask)

        if NEED_DW:
            acc_dw += tl.sum(tl.where(mask, do_norm * y_hat, 0.0), axis=0)
        row_start += stride_rows

    if NEED_DW:
        tl.store(dw_partial_ptr + (pid_m * H + pid_h) * D + cols, acc_dw, mask=col_mask)


def _acc_dtype(x: Tensor) -> torch.dtype:
    return torch.float64 if x.dtype == torch.float64 else torch.float32


@torch.library.custom_op("mnemos::rms_norm_fwd", mutates_args=())
def _rms_norm_fwd_op(x: Tensor, weight: Tensor | None, eps: float) -> tuple[Tensor, Tensor]:
    dim = x.shape[-1]
    x_2d = x.contiguous().reshape(-1, dim)
    num_rows = int(x_2d.shape[0])
    acc_dt = _acc_dtype(x_2d)
    y = torch.empty_like(x_2d)
    rstd = torch.empty((num_rows,), device=x.device, dtype=acc_dt)
    w_c = weight.contiguous() if weight is not None else None
    block_d = max(16, int(triton.next_power_of_2(dim)))
    if num_rows > 0:
        det = torch.are_deterministic_algorithms_enabled()
        kernel = cast("Any", _rms_norm_fwd_kernel.fn if det else _rms_norm_fwd_kernel)
        grid = (
            (int(triton.cdiv(num_rows, 8)),)
            if det
            else lambda meta: (int(triton.cdiv(num_rows, meta["BLOCK_M"])),)
        )
        extra_kw: dict[str, int] = {"BLOCK_M": 8, "num_warps": 4} if det else {}
        kernel[grid](
            x_2d,
            w_c if w_c is not None else x_2d,
            y,
            rstd,
            num_rows,
            D=dim,
            eps=eps,
            HAS_WEIGHT=w_c is not None,
            IS_FP64=x_2d.dtype == torch.float64,
            BLOCK_D=block_d,
            **extra_kw,
        )
    return y.view(x.shape), rstd


@_rms_norm_fwd_op.register_fake
def _(x: Tensor, weight: Tensor | None, eps: float) -> tuple[Tensor, Tensor]:
    _ = weight, eps
    num_rows = x.numel() // x.shape[-1]
    return torch.empty_like(x), torch.empty((num_rows,), device=x.device, dtype=_acc_dtype(x))


@torch.library.custom_op("mnemos::rms_norm_bwd", mutates_args=())
def _rms_norm_bwd_op(
    x: Tensor,
    weight: Tensor | None,
    rstd: Tensor,
    dy: Tensor,
    need_w: bool,
) -> tuple[Tensor, Tensor]:
    dim = x.shape[-1]
    x_2d = x.contiguous().reshape(-1, dim)
    dy_2d = dy.contiguous().reshape(-1, dim)
    num_rows = int(x_2d.shape[0])
    w_c = weight.contiguous() if weight is not None else None
    acc_dt = _acc_dtype(x_2d)
    if num_rows == 0:
        dw = (
            torch.zeros_like(w_c)
            if (need_w and w_c is not None)
            else torch.empty(0, device=x.device, dtype=acc_dt)
        )
        return torch.empty_like(x), dw

    dx = torch.empty_like(x_2d)
    block_d = max(16, int(triton.next_power_of_2(dim)))
    block_m = 16 if block_d <= 512 else 4
    num_ctas = min(_sm_count(x_2d.device) * 4, int(triton.cdiv(num_rows, block_m)))
    dw_partial = (
        torch.empty((num_ctas, dim), device=x.device, dtype=acc_dt)
        if (need_w and w_c is not None)
        else torch.empty((1, 1), device=x.device, dtype=acc_dt)
    )
    det = torch.are_deterministic_algorithms_enabled()
    kernel = cast("Any", _rms_norm_bwd_kernel.fn if det else _rms_norm_bwd_kernel)
    extra_kw: dict[str, int] = {"num_warps": 4} if det else {}
    kernel[(num_ctas,)](
        x_2d,
        w_c if w_c is not None else x_2d,
        rstd,
        dy_2d,
        dy_2d,
        dx,
        dw_partial,
        num_rows,
        D=dim,
        HAS_WEIGHT=w_c is not None,
        HAS_DRES=False,
        NEED_DW=bool(need_w and w_c is not None),
        IS_FP64=x_2d.dtype == torch.float64,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        **extra_kw,
    )
    dw = (
        dw_partial.sum(dim=0).to(w_c.dtype)
        if (need_w and w_c is not None)
        else torch.empty(0, device=x.device, dtype=acc_dt)
    )
    return dx.view(x.shape), dw


@_rms_norm_bwd_op.register_fake
def _(
    x: Tensor,
    weight: Tensor | None,
    rstd: Tensor,
    dy: Tensor,
    need_w: bool,
) -> tuple[Tensor, Tensor]:
    _ = rstd, dy
    dw = (
        torch.empty_like(weight)
        if (need_w and weight is not None)
        else torch.empty(0, device=x.device, dtype=_acc_dtype(x))
    )
    return torch.empty_like(x), dw


def _rms_norm_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]) -> None:
    x, weight, _ = inputs
    _, rstd = output
    ctx.save_for_backward(x, weight, rstd)
    ctx.has_weight = weight is not None


def _rms_norm_bwd(
    ctx: Any, dy: Tensor | None, d_rstd: Tensor | None
) -> tuple[Tensor | None, Tensor | None, None]:
    _ = d_rstd
    x, weight, rstd = ctx.saved_tensors
    need_x, need_w = ctx.needs_input_grad[:2]
    if dy is None or (not need_x and not (need_w and ctx.has_weight)):
        return None, None, None
    dx, dw = _rms_norm_bwd_op(x, weight, rstd, dy, bool(need_w and ctx.has_weight))
    return (dx if need_x else None), (dw if (need_w and ctx.has_weight) else None), None


_rms_norm_fwd_op.register_autograd(_rms_norm_bwd, setup_context=_rms_norm_setup)


@torch.library.custom_op("mnemos::add_rms_norm_fwd", mutates_args=())
def _add_rms_norm_fwd_op(
    x: Tensor, residual: Tensor, weight: Tensor | None, eps: float
) -> tuple[Tensor, Tensor, Tensor]:
    dim = x.shape[-1]
    x_2d = x.contiguous().reshape(-1, dim)
    res_2d = residual.to(dtype=x_2d.dtype).contiguous().reshape(-1, dim)
    num_rows = int(x_2d.shape[0])
    acc_dt = _acc_dtype(x_2d)
    normed = torch.empty_like(x_2d)
    updated = torch.empty_like(x_2d)
    rstd = torch.empty((num_rows,), device=x.device, dtype=acc_dt)
    w_c = weight.contiguous() if weight is not None else None
    block_d = max(16, int(triton.next_power_of_2(dim)))
    if num_rows > 0:
        det = torch.are_deterministic_algorithms_enabled()
        kernel = cast("Any", _add_rms_norm_fwd_kernel.fn if det else _add_rms_norm_fwd_kernel)
        grid = (
            (int(triton.cdiv(num_rows, 8)),)
            if det
            else lambda meta: (int(triton.cdiv(num_rows, meta["BLOCK_M"])),)
        )
        extra_kw: dict[str, int] = {"BLOCK_M": 8, "num_warps": 4} if det else {}
        kernel[grid](
            x_2d,
            res_2d,
            w_c if w_c is not None else x_2d,
            normed,
            updated,
            rstd,
            num_rows,
            D=dim,
            eps=eps,
            HAS_WEIGHT=w_c is not None,
            IS_FP64=x_2d.dtype == torch.float64,
            BLOCK_D=block_d,
            **extra_kw,
        )
    return normed.view(x.shape), updated.view(x.shape), rstd


@_add_rms_norm_fwd_op.register_fake
def _(x: Tensor, residual: Tensor, weight: Tensor | None, eps: float) -> tuple[Tensor, Tensor, Tensor]:
    _ = residual, weight, eps
    num_rows = x.numel() // x.shape[-1]
    return (
        torch.empty_like(x),
        torch.empty_like(x),
        torch.empty((num_rows,), device=x.device, dtype=_acc_dtype(x)),
    )


@torch.library.custom_op("mnemos::add_rms_norm_bwd", mutates_args=())
def _add_rms_norm_bwd_op(
    updated: Tensor,
    weight: Tensor | None,
    rstd: Tensor,
    d_normed: Tensor | None,
    d_updated: Tensor | None,
    need_w: bool,
) -> tuple[Tensor, Tensor]:
    dim = updated.shape[-1]
    upd_2d = updated.contiguous().reshape(-1, dim)
    num_rows = int(upd_2d.shape[0])
    w_c = weight.contiguous() if weight is not None else None
    acc_dt = _acc_dtype(upd_2d)

    if num_rows == 0:
        dw = (
            torch.zeros_like(w_c)
            if (need_w and w_c is not None)
            else torch.empty(0, device=updated.device, dtype=acc_dt)
        )
        return torch.empty_like(updated), dw

    if d_normed is None:
        assert d_updated is not None
        dw = (
            torch.zeros_like(w_c)
            if (need_w and w_c is not None)
            else torch.empty(0, device=updated.device, dtype=acc_dt)
        )
        return d_updated.to(dtype=updated.dtype), dw

    dn_2d = d_normed.contiguous().reshape(num_rows, dim)
    du_2d = (
        d_updated.to(dtype=updated.dtype).contiguous().reshape(num_rows, dim)
        if d_updated is not None
        else dn_2d
    )
    dx = torch.empty_like(upd_2d)
    block_d = max(16, int(triton.next_power_of_2(dim)))
    block_m = 16 if block_d <= 512 else 4
    num_ctas = min(_sm_count(upd_2d.device) * 4, int(triton.cdiv(num_rows, block_m)))
    dw_partial = (
        torch.empty((num_ctas, dim), device=updated.device, dtype=acc_dt)
        if (need_w and w_c is not None)
        else torch.empty((1, 1), device=updated.device, dtype=acc_dt)
    )
    det = torch.are_deterministic_algorithms_enabled()
    kernel = cast("Any", _rms_norm_bwd_kernel.fn if det else _rms_norm_bwd_kernel)
    extra_kw: dict[str, int] = {"num_warps": 4} if det else {}
    kernel[(num_ctas,)](
        upd_2d,
        w_c if w_c is not None else upd_2d,
        rstd,
        dn_2d,
        du_2d,
        dx,
        dw_partial,
        num_rows,
        D=dim,
        HAS_WEIGHT=w_c is not None,
        HAS_DRES=d_updated is not None,
        NEED_DW=bool(need_w and w_c is not None),
        IS_FP64=upd_2d.dtype == torch.float64,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        **extra_kw,
    )
    dw = (
        dw_partial.sum(dim=0).to(w_c.dtype)
        if (need_w and w_c is not None)
        else torch.empty(0, device=updated.device, dtype=acc_dt)
    )
    return dx.view(updated.shape), dw


@_add_rms_norm_bwd_op.register_fake
def _(
    updated: Tensor,
    weight: Tensor | None,
    rstd: Tensor,
    d_normed: Tensor | None,
    d_updated: Tensor | None,
    need_w: bool,
) -> tuple[Tensor, Tensor]:
    _ = rstd, d_normed, d_updated
    dw = (
        torch.empty_like(weight)
        if (need_w and weight is not None)
        else torch.empty(0, device=updated.device, dtype=_acc_dtype(updated))
    )
    return torch.empty_like(updated), dw


def _add_rms_norm_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor]
) -> None:
    x, residual, weight, _ = inputs
    _, updated, rstd = output
    ctx.save_for_backward(updated, weight, rstd)
    ctx.has_weight = weight is not None
    ctx.res_dtype = residual.dtype
    ctx.x_dtype = x.dtype


def _add_rms_norm_bwd(
    ctx: Any, d_normed: Tensor | None, d_updated: Tensor | None, d_rstd: Tensor | None
) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
    _ = d_rstd
    updated, weight, rstd = ctx.saved_tensors
    need_x, need_res, need_w = ctx.needs_input_grad[:3]
    if d_normed is None and d_updated is None:
        return None, None, None, None
    dx_sum, dw = _add_rms_norm_bwd_op(
        updated, weight, rstd, d_normed, d_updated, bool(need_w and ctx.has_weight)
    )
    return (
        dx_sum.to(ctx.x_dtype) if need_x else None,
        dx_sum.to(ctx.res_dtype) if need_res else None,
        dw if (need_w and ctx.has_weight) else None,
        None,
    )


_add_rms_norm_fwd_op.register_autograd(_add_rms_norm_bwd, setup_context=_add_rms_norm_setup)


@torch.library.custom_op("mnemos::head_rms_gate_fwd", mutates_args=())
def _head_rms_gate_fwd_op(
    o_bthd: Tensor,
    head_norm_w: Tensor,
    gate_in: Tensor,
    eps: float,
) -> tuple[Tensor, Tensor]:
    bsz, seq_len, n_heads, head_dim = o_bthd.shape
    num_rows = bsz * seq_len
    o_c = o_bthd.contiguous()
    w_c = head_norm_w.contiguous()
    g_c = gate_in.to(dtype=o_c.dtype).contiguous()
    out = torch.empty((bsz, seq_len, n_heads * head_dim), device=o_c.device, dtype=o_c.dtype)
    acc_dt = _acc_dtype(o_c)
    rstd = torch.empty((num_rows, n_heads), device=o_c.device, dtype=acc_dt)
    block_d = max(16, int(triton.next_power_of_2(head_dim)))
    if num_rows > 0:
        det = torch.are_deterministic_algorithms_enabled()
        kernel = cast("Any", _head_rms_gate_fwd_kernel.fn if det else _head_rms_gate_fwd_kernel)
        grid = (
            (int(triton.cdiv(num_rows, 8)), n_heads)
            if det
            else lambda meta: (int(triton.cdiv(num_rows, meta["BLOCK_M"])), n_heads)
        )
        extra_kw: dict[str, int] = {"BLOCK_M": 8, "num_warps": 4} if det else {}
        kernel[grid](
            o_c,
            w_c,
            g_c,
            out,
            rstd,
            num_rows,
            H=n_heads,
            D=head_dim,
            eps=eps,
            IS_FP64=o_c.dtype == torch.float64,
            BLOCK_D=block_d,
            **extra_kw,
        )
    return out, rstd


@_head_rms_gate_fwd_op.register_fake
def _(o_bthd: Tensor, head_norm_w: Tensor, gate_in: Tensor, eps: float) -> tuple[Tensor, Tensor]:
    _ = head_norm_w, gate_in, eps
    bsz, seq_len, n_heads, head_dim = o_bthd.shape
    return (
        torch.empty((bsz, seq_len, n_heads * head_dim), device=o_bthd.device, dtype=o_bthd.dtype),
        torch.empty((bsz * seq_len, n_heads), device=o_bthd.device, dtype=_acc_dtype(o_bthd)),
    )


@torch.library.custom_op("mnemos::head_rms_gate_bwd", mutates_args=())
def _head_rms_gate_bwd_op(
    o_c: Tensor,
    w_c: Tensor,
    g_c: Tensor,
    rstd: Tensor,
    dout: Tensor,
    need_w: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    bsz, seq_len, n_heads, head_dim = o_c.shape
    num_rows = bsz * seq_len
    acc_dt = _acc_dtype(o_c)
    if num_rows == 0:
        return torch.empty_like(o_c), torch.zeros_like(w_c), torch.empty_like(g_c)

    dout_c = dout.contiguous()
    do = torch.empty_like(o_c)
    dg = torch.empty_like(g_c)
    block_d = max(16, int(triton.next_power_of_2(head_dim)))
    block_m = 32 if block_d <= 256 else 16
    num_m = min(
        max(1, (_sm_count(o_c.device) * 4) // max(1, n_heads)),
        int(triton.cdiv(num_rows, block_m)),
    )
    dw_partial = (
        torch.empty((num_m, n_heads, head_dim), device=o_c.device, dtype=acc_dt)
        if need_w
        else torch.empty((1, 1, 1), device=o_c.device, dtype=acc_dt)
    )
    det = torch.are_deterministic_algorithms_enabled()
    kernel = cast("Any", _head_rms_gate_bwd_kernel.fn if det else _head_rms_gate_bwd_kernel)
    extra_kw: dict[str, int] = {"num_warps": 4} if det else {}
    kernel[(num_m, n_heads)](
        o_c,
        w_c,
        g_c,
        rstd,
        dout_c,
        do,
        dg,
        dw_partial,
        num_rows,
        H=n_heads,
        D=head_dim,
        NEED_DW=need_w,
        IS_FP64=o_c.dtype == torch.float64,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        **extra_kw,
    )
    dw = dw_partial.sum(dim=0).reshape(w_c.shape).to(w_c.dtype) if need_w else torch.empty(0, device=o_c.device, dtype=w_c.dtype)
    return do, dw, dg


@_head_rms_gate_bwd_op.register_fake
def _(
    o_c: Tensor,
    w_c: Tensor,
    g_c: Tensor,
    rstd: Tensor,
    dout: Tensor,
    need_w: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = rstd, dout
    dw = torch.empty_like(w_c) if need_w else torch.empty(0, device=o_c.device, dtype=w_c.dtype)
    return torch.empty_like(o_c), dw, torch.empty_like(g_c)


def _head_rms_gate_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    o_bthd, head_norm_w, gate_in, _ = inputs
    _, rstd = output
    ctx.save_for_backward(o_bthd, head_norm_w, gate_in, rstd)
    ctx.gate_dtype = gate_in.dtype


def _head_rms_gate_bwd(
    ctx: Any, dout: Tensor | None, d_rstd: Tensor | None
) -> tuple[Tensor | None, Tensor | None, Tensor | None, None]:
    _ = d_rstd
    o_bthd, head_norm_w, gate_in, rstd = ctx.saved_tensors
    need_o, need_w, need_g = ctx.needs_input_grad[:3]
    if dout is None:
        return None, None, None, None
    do, dw, dg = _head_rms_gate_bwd_op(
        o_bthd, head_norm_w, gate_in.to(dtype=o_bthd.dtype), rstd, dout, bool(need_w)
    )
    return (do if need_o else None), (dw if need_w else None), (dg.to(ctx.gate_dtype) if need_g else None), None


_head_rms_gate_fwd_op.register_autograd(_head_rms_gate_bwd, setup_context=_head_rms_gate_setup)


def fused_rms_norm(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    """Fused Triton RMSNorm over the last dimension (`0 < D <= 8192`)."""
    require_cuda(x, "x")
    if x.ndim < 1 or not (0 < x.shape[-1] <= 8192):
        raise ValueError(f"Expected x.shape[-1] in [1, 8192], got shape={tuple(x.shape)}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")
    return _rms_norm_fwd_op(x, weight, float(eps))[0]


def fused_add_rms_norm(
    x: Tensor,
    residual: Tensor,
    weight: Tensor | None = None,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor]:
    """Fused Triton residual addition + RMSNorm returning `(normed, x + residual)`."""
    require_cuda(x, "x")
    require_cuda(residual, "residual")
    if x.shape != residual.shape:
        raise ValueError(f"Expected x.shape == residual.shape, got {tuple(x.shape)} vs {tuple(residual.shape)}.")
    if not (0 < x.shape[-1] <= 8192):
        raise ValueError(f"Expected hidden dim in [1, 8192], got shape={tuple(x.shape)}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be positive, got {eps}.")
    normed, updated, _ = _add_rms_norm_fwd_op(x, residual, weight, float(eps))
    return normed, updated


def fused_head_rms_gate(
    o_bthd: Tensor,
    head_norm_w: Tensor,
    gate_in: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    """Fused Triton per-head RMSNorm + SiLU output gate."""
    require_cuda(o_bthd, "o_bthd")
    require_cuda(head_norm_w, "head_norm_w")
    require_cuda(gate_in, "gate_in")
    if o_bthd.ndim != 4 or not (0 < o_bthd.shape[-1] <= 512):
        raise ValueError(f"Expected 4-D (B, T, H, D<=512), got shape={tuple(o_bthd.shape)}.")
    return _head_rms_gate_fwd_op(o_bthd, head_norm_w, gate_in, float(eps))[0]
