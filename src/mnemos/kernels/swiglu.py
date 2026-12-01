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
