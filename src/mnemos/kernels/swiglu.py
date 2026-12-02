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


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 8, "BLOCK_H": 256}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_H": 512}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_H": 1024}, num_warps=8),
    ],
    key=["H", "IS_FP64"],
)
@triton.jit
def _swiglu_fwd_kernel(
    gate_up_ptr,
    out_ptr,
    N,
    H: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    row_mask = rows < N
    col_mask = cols < H
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    in_offs = rows[:, None] * (2 * H) + cols[None, :]
    a = tl.load(gate_up_ptr + in_offs, mask=mask, other=0.0).to(acc_t)
    b = tl.load(gate_up_ptr + in_offs + H, mask=mask, other=0.0).to(acc_t)
    a_c = tl.minimum(tl.maximum(a, -500.0), 500.0) if IS_FP64 else a
    sig = (1.0 / (1.0 + tl.exp(-a_c))) if IS_FP64 else tl.sigmoid(a)
    tl.store(out_ptr + rows[:, None] * H + cols[None, :], (a * sig) * b, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 8, "BLOCK_H": 256}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_H": 512}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_H": 1024}, num_warps=8),
    ],
    key=["H", "IS_FP64"],
)
@triton.jit
def _swiglu_bwd_kernel(
    gate_up_ptr,
    dout_ptr,
    d_gate_up_ptr,
    N,
    H: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    row_mask = rows < N
    col_mask = cols < H
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    in_offs = rows[:, None] * (2 * H) + cols[None, :]
    a = tl.load(gate_up_ptr + in_offs, mask=mask, other=0.0).to(acc_t)
    b = tl.load(gate_up_ptr + in_offs + H, mask=mask, other=0.0).to(acc_t)
    dout = tl.load(dout_ptr + rows[:, None] * H + cols[None, :], mask=mask, other=0.0).to(acc_t)

    a_c = tl.minimum(tl.maximum(a, -500.0), 500.0) if IS_FP64 else a
    sig = (1.0 / (1.0 + tl.exp(-a_c))) if IS_FP64 else tl.sigmoid(a)
    silu_a = a * sig
    dsilu_a = sig * (1.0 + a * (1.0 - sig))
    tl.store(d_gate_up_ptr + in_offs, dout * b * dsilu_a, mask=mask)
    tl.store(d_gate_up_ptr + in_offs + H, dout * silu_a, mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 8, "BLOCK_H": 256}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_H": 512}, num_warps=4),
        triton.Config({"BLOCK_M": 16, "BLOCK_H": 1024}, num_warps=8),
    ],
    key=["H", "IS_FP64"],
)
@triton.jit
def _swiglu_bwd_recompute_kernel(
    gate_up_ptr,
    dout_ptr,
    d_gate_up_ptr,
    sg_ptr,
    N,
    H: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    """Single-pass SwiGLU backward that also emits recomputed `sg = silu(a) * b`."""
    pid_m = tl.program_id(0)
    pid_h = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_h * BLOCK_H + tl.arange(0, BLOCK_H)
    row_mask = rows < N
    col_mask = cols < H
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    in_offs = rows[:, None] * (2 * H) + cols[None, :]
    a = tl.load(gate_up_ptr + in_offs, mask=mask, other=0.0).to(acc_t)
    b = tl.load(gate_up_ptr + in_offs + H, mask=mask, other=0.0).to(acc_t)
    dout = tl.load(dout_ptr + rows[:, None] * H + cols[None, :], mask=mask, other=0.0).to(acc_t)

    a_c = tl.minimum(tl.maximum(a, -500.0), 500.0) if IS_FP64 else a
    sig = (1.0 / (1.0 + tl.exp(-a_c))) if IS_FP64 else tl.sigmoid(a)
    silu_a = a * sig
    dsilu_a = sig * (1.0 + a * (1.0 - sig))
    tl.store(d_gate_up_ptr + in_offs, dout * b * dsilu_a, mask=mask)
    tl.store(d_gate_up_ptr + in_offs + H, dout * silu_a, mask=mask)
    tl.store(sg_ptr + rows[:, None] * H + cols[None, :], silu_a * b, mask=mask)


@torch.library.custom_op("mnemos::swiglu_fwd", mutates_args=())
def _swiglu_fwd_op(gate_up: Tensor) -> Tensor:
    two_h = gate_up.shape[-1]
    hidden = two_h // 2
    lead_shape = gate_up.shape[:-1]
    x_2d = gate_up.contiguous().reshape(-1, two_h)
    num_rows = int(x_2d.shape[0])
    out = torch.empty((num_rows, hidden), device=gate_up.device, dtype=gate_up.dtype)
    if num_rows > 0:
        def grid(meta: dict[str, int]) -> tuple[int, int]:
            return (
                int(triton.cdiv(num_rows, meta["BLOCK_M"])),
                int(triton.cdiv(hidden, meta["BLOCK_H"])),
            )

        cast("Any", _swiglu_fwd_kernel)[grid](
            x_2d,
            out,
            num_rows,
            H=hidden,
            IS_FP64=gate_up.dtype == torch.float64,
        )
    return out.view(*lead_shape, hidden)


@_swiglu_fwd_op.register_fake
def _(gate_up: Tensor) -> Tensor:
    return torch.empty(
        (*gate_up.shape[:-1], gate_up.shape[-1] // 2),
        device=gate_up.device,
        dtype=gate_up.dtype,
    )


@torch.library.custom_op("mnemos::swiglu_bwd", mutates_args=())
def _swiglu_bwd_op(gate_up: Tensor, dout: Tensor) -> Tensor:
    two_h = gate_up.shape[-1]
    hidden = two_h // 2
    lead_shape = gate_up.shape[:-1]
    x_2d = gate_up.contiguous().reshape(-1, two_h)
    num_rows = int(x_2d.shape[0])
    if num_rows == 0:
        return torch.empty_like(gate_up)
    dout_2d = dout.contiguous().reshape(num_rows, hidden)
    dx = torch.empty_like(x_2d)
    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return (
            int(triton.cdiv(num_rows, meta["BLOCK_M"])),
            int(triton.cdiv(hidden, meta["BLOCK_H"])),
        )

    cast("Any", _swiglu_bwd_kernel)[grid](
        x_2d,
        dout_2d,
        dx,
        num_rows,
        H=hidden,
        IS_FP64=gate_up.dtype == torch.float64,
    )
    return dx.view(*lead_shape, two_h)


@_swiglu_bwd_op.register_fake
def _(gate_up: Tensor, dout: Tensor) -> Tensor:
    _ = dout
    return torch.empty_like(gate_up)


def _swiglu_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    _ = output
    (gate_up,) = inputs
    ctx.save_for_backward(gate_up)


def _swiglu_bwd(ctx: Any, dout: Tensor | None) -> tuple[Tensor | None]:
    (gate_up,) = ctx.saved_tensors
    if dout is None or not ctx.needs_input_grad[0]:
        return (None,)
    return (_swiglu_bwd_op(gate_up, dout),)


_swiglu_fwd_op.register_autograd(_swiglu_bwd, setup_context=_swiglu_setup)


def fused_swiglu(gate_up: Tensor) -> Tensor:
    """Fused Triton SwiGLU reading `(..., 2*H)` directly without split/cat copies."""
    require_cuda(gate_up, "gate_up")
    if gate_up.ndim < 1 or gate_up.shape[-1] < 2 or gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dim >= 2 for gate_up, got shape={tuple(gate_up.shape)}.")
    return _swiglu_fwd_op(gate_up)


@torch.library.custom_op("mnemos::swiglu_bwd_recompute", mutates_args=())
def _swiglu_bwd_recompute_op(gate_up: Tensor, dout: Tensor) -> tuple[Tensor, Tensor]:
    two_h = gate_up.shape[-1]
    hidden = two_h // 2
    lead_shape = gate_up.shape[:-1]
    x_2d = gate_up.contiguous().reshape(-1, two_h)
    num_rows = int(x_2d.shape[0])
    if num_rows == 0:
        return torch.empty_like(gate_up), torch.empty((*lead_shape, hidden), device=gate_up.device, dtype=gate_up.dtype)
    dout_2d = dout.contiguous().reshape(num_rows, hidden)
    dx = torch.empty_like(x_2d)
    sg = torch.empty((num_rows, hidden), device=gate_up.device, dtype=gate_up.dtype)

    def grid(meta: dict[str, int]) -> tuple[int, int]:
        return (
            int(triton.cdiv(num_rows, meta["BLOCK_M"])),
            int(triton.cdiv(hidden, meta["BLOCK_H"])),
        )

    cast("Any", _swiglu_bwd_recompute_kernel)[grid](
        x_2d,
        dout_2d,
        dx,
        sg,
        num_rows,
        H=hidden,
        IS_FP64=gate_up.dtype == torch.float64,
    )
    return dx.view(*lead_shape, two_h), sg.view(*lead_shape, hidden)


@_swiglu_bwd_recompute_op.register_fake
def _(gate_up: Tensor, dout: Tensor) -> tuple[Tensor, Tensor]:
    _ = dout
    hidden = gate_up.shape[-1] // 2
    return (
        torch.empty_like(gate_up),
        torch.empty((*gate_up.shape[:-1], hidden), device=gate_up.device, dtype=gate_up.dtype),
    )


class _FusedSwiGLUDownFn(torch.autograd.Function):
    """Compute `down_proj(silu(gate) * up)` without saving intermediate `sg (..., H)` for backward."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda")
    def forward(ctx: Any, gate_up: Tensor, down_weight: Tensor) -> Tensor:
        compute_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else gate_up.dtype
        gu_cast = gate_up if gate_up.dtype == compute_dt else gate_up.to(compute_dt)
        sg = _swiglu_fwd_op(gu_cast)
        hidden = sg.shape[-1]
        lead_shape = sg.shape[:-1]
        w_eff = down_weight if down_weight.dtype == compute_dt else down_weight.to(compute_dt)
        out = torch.mm(sg.reshape(-1, hidden), w_eff.T).view(*lead_shape, w_eff.shape[0])
        ctx.save_for_backward(gu_cast, down_weight)
        ctx.in_dtype = gate_up.dtype
        ctx.w_dtype = down_weight.dtype
        return out

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, dout: Tensor | None
    ) -> tuple[Tensor | None, Tensor | None]:
        gu_cast, down_weight = ctx.saved_tensors
        need_gu, need_w = ctx.needs_input_grad[:2]
        if dout is None or not (need_gu or need_w):
            return None, None
        compute_dt = gu_cast.dtype
        hidden = gu_cast.shape[-1] // 2
        out_dim = down_weight.shape[0]
        lead_shape = gu_cast.shape[:-1]
        dout_2d = dout.to(compute_dt).contiguous().reshape(-1, out_dim)
        w_eff = down_weight if down_weight.dtype == compute_dt else down_weight.to(compute_dt)
        if need_gu:
            d_sg = torch.mm(dout_2d, w_eff).view(*lead_shape, hidden)
            d_gu_cast, sg = _swiglu_bwd_recompute_op(gu_cast, d_sg)
            d_gu = d_gu_cast if d_gu_cast.dtype == ctx.in_dtype else d_gu_cast.to(ctx.in_dtype)
        else:
            d_gu = None
            sg = _swiglu_fwd_op(gu_cast)
        if need_w:
            d_w = torch.mm(dout_2d.T, sg.reshape(-1, hidden))
            if d_w.dtype != ctx.w_dtype:
                d_w = d_w.to(ctx.w_dtype)
        else:
            d_w = None
        return d_gu, d_w


@torch.library.custom_op("mnemos::swiglu_selective_fwd", mutates_args=())
def _swiglu_selective_fwd_op(
    x_cast: Tensor, gate_up_weight: Tensor, down_weight: Tensor
) -> Tensor:
    compute_dt = x_cast.dtype
    d_in = int(x_cast.shape[-1])
    lead_shape = x_cast.shape[:-1]
    gu_w = gate_up_weight if gate_up_weight.dtype == compute_dt else gate_up_weight.to(compute_dt)
    dn_w = down_weight if down_weight.dtype == compute_dt else down_weight.to(compute_dt)
    gate_up = torch.mm(x_cast.contiguous().reshape(-1, d_in), gu_w.T).view(
        *lead_shape, int(gate_up_weight.shape[0])
    )
    sg = _swiglu_fwd_op(gate_up)
    hidden = int(gate_up_weight.shape[0]) // 2
    return torch.mm(sg.reshape(-1, hidden), dn_w.T).view(*lead_shape, int(down_weight.shape[0]))


@_swiglu_selective_fwd_op.register_fake
def _(x_cast: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> Tensor:
    _ = gate_up_weight
    return torch.empty(
        (*x_cast.shape[:-1], int(down_weight.shape[0])),
        device=x_cast.device,
        dtype=x_cast.dtype,
    )


@torch.library.custom_op("mnemos::swiglu_selective_bwd", mutates_args=())
def _swiglu_selective_bwd_op(
    x_cast: Tensor,
    gate_up_weight: Tensor,
    down_weight: Tensor,
    dout: Tensor,
    need_x: bool,
    need_gu_w: bool,
    need_dn_w: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    compute_dt = x_cast.dtype
    d_in = int(x_cast.shape[-1])
    lead_shape = x_cast.shape[:-1]
    hidden = int(gate_up_weight.shape[0]) // 2
    out_dim = int(down_weight.shape[0])

    x_2d = x_cast.contiguous().reshape(-1, d_in)
    gu_w = gate_up_weight if gate_up_weight.dtype == compute_dt else gate_up_weight.to(compute_dt)
    dn_w = down_weight if down_weight.dtype == compute_dt else down_weight.to(compute_dt)
    gate_up = torch.mm(x_2d, gu_w.T).view(*lead_shape, 2 * hidden)
    dout_2d = dout.to(compute_dt).contiguous().reshape(-1, out_dim)

    if need_x or need_gu_w:
        d_sg = torch.mm(dout_2d, dn_w).view(*lead_shape, hidden)
        d_gate_up, sg = _swiglu_bwd_recompute_op(gate_up, d_sg)
        d_gu_2d = d_gate_up.reshape(-1, 2 * hidden)
        dx = (
            torch.mm(d_gu_2d, gu_w).view(*lead_shape, d_in)
            if need_x
            else torch.empty((0,), device=x_cast.device, dtype=x_cast.dtype)
        )
        if need_gu_w:
            d_gu_w = torch.mm(d_gu_2d.T, x_2d)
            if d_gu_w.dtype != gate_up_weight.dtype:
                d_gu_w = d_gu_w.to(gate_up_weight.dtype)
        else:
            d_gu_w = torch.empty((0,), device=gate_up_weight.device, dtype=gate_up_weight.dtype)
    else:
        dx = torch.empty((0,), device=x_cast.device, dtype=x_cast.dtype)
        d_gu_w = torch.empty((0,), device=gate_up_weight.device, dtype=gate_up_weight.dtype)
        sg = _swiglu_fwd_op(gate_up)

    if need_dn_w:
        d_dn_w = torch.mm(dout_2d.T, sg.reshape(-1, hidden))
        if d_dn_w.dtype != down_weight.dtype:
            d_dn_w = d_dn_w.to(down_weight.dtype)
    else:
        d_dn_w = torch.empty((0,), device=down_weight.device, dtype=down_weight.dtype)

    return dx, d_gu_w, d_dn_w


@_swiglu_selective_bwd_op.register_fake
def _(
    x_cast: Tensor,
    gate_up_weight: Tensor,
    down_weight: Tensor,
    dout: Tensor,
    need_x: bool,
    need_gu_w: bool,
    need_dn_w: bool,
) -> tuple[Tensor, Tensor, Tensor]:
    _ = dout
    dx = torch.empty_like(x_cast) if need_x else torch.empty((0,), device=x_cast.device, dtype=x_cast.dtype)
    d_gu_w = (
        torch.empty_like(gate_up_weight)
        if need_gu_w
        else torch.empty((0,), device=gate_up_weight.device, dtype=gate_up_weight.dtype)
    )
    d_dn_w = (
        torch.empty_like(down_weight)
        if need_dn_w
        else torch.empty((0,), device=down_weight.device, dtype=down_weight.dtype)
    )
    return dx, d_gu_w, d_dn_w


def _swiglu_selective_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    _ = output
    x_cast, gate_up_weight, down_weight = inputs
    ctx.save_for_backward(x_cast, gate_up_weight, down_weight)


def _swiglu_selective_bwd(
    ctx: Any, dout: Tensor | None
) -> tuple[Tensor | None, Tensor | None, Tensor | None]:
    x_cast, gate_up_weight, down_weight = ctx.saved_tensors
    need_x, need_gu_w, need_dn_w = ctx.needs_input_grad[:3]
    if dout is None or not (need_x or need_gu_w or need_dn_w):
        return None, None, None
    dx, d_gu_w, d_dn_w = _swiglu_selective_bwd_op(
        x_cast,
        gate_up_weight,
        down_weight,
        dout,
        bool(need_x),
        bool(need_gu_w),
        bool(need_dn_w),
    )
    return (
        dx if need_x else None,
        d_gu_w if need_gu_w else None,
        d_dn_w if need_dn_w else None,
    )


_swiglu_selective_fwd_op.register_autograd(
    _swiglu_selective_bwd, setup_context=_swiglu_selective_setup
)


def fused_swiglu_down(gate_up: Tensor, down_weight: Tensor) -> Tensor:
    """Fused SwiGLU + `down_proj` that recomputes `sg` in backward to drop `H` activation storage."""
    require_cuda(gate_up, "gate_up")
    require_cuda(down_weight, "down_weight")
    if gate_up.ndim < 1 or gate_up.shape[-1] < 2 or gate_up.shape[-1] % 2 != 0:
        raise ValueError(f"Expected even last dim >= 2 for gate_up, got shape={tuple(gate_up.shape)}.")
    return cast("Tensor", _FusedSwiGLUDownFn.apply(gate_up, down_weight))


def fused_swiglu_ffn_selective(x: Tensor, gate_up_weight: Tensor, down_weight: Tensor) -> Tensor:
    """Selectively checkpointed SwiGLU FFN: saves only `x (..., D)` instead of `gate_up` + `sg`."""
    require_cuda(x, "x")
    require_cuda(gate_up_weight, "gate_up_weight")
    require_cuda(down_weight, "down_weight")
    compute_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    x_cast = x if x.dtype == compute_dt else x.to(compute_dt)
    return _swiglu_selective_fwd_op(x_cast, gate_up_weight, down_weight)
