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
        triton.Config({"BLOCK_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 16}, num_warps=4),
        triton.Config({"BLOCK_M": 32}, num_warps=8),
    ],
    key=["V", "IS_FP64"],
)
@triton.jit
def _ce_z_loss_fwd_kernel(
    logits_ptr,
    targets_ptr,
    weights_ptr,
    ce_tok_ptr,
    z_tok_ptr,
    lse_ptr,
    N,
    stride_n,
    V: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_V)
    row_mask = rows < N
    col_mask = cols < V
    acc_t = tl.float64 if IS_FP64 else tl.float32

    wt = tl.load(weights_ptr + rows, mask=row_mask, other=0.0).to(acc_t)
    active = row_mask & (wt > 0.0)

    vals = tl.load(
        logits_ptr + rows[:, None] * stride_n + cols[None, :],
        mask=active[:, None] & col_mask[None, :],
        other=-float("inf"),
    ).to(acc_t)
    row_max = tl.max(vals, axis=1)
    safe_max = tl.where(active, row_max, 0.0)
    exp_vals = tl.where(active[:, None] & col_mask[None, :], tl.exp(vals - safe_max[:, None]), 0.0)
    lse = safe_max + tl.log(tl.maximum(tl.sum(exp_vals, axis=1), 1e-30))
    lse = tl.where(active, lse, 0.0)

    tgt = tl.load(targets_ptr + rows, mask=row_mask, other=0)
    valid_tgt = active & (tgt >= 0) & (tgt < V)
    safe_tgt = tl.where(valid_tgt, tgt, 0)
    tgt_val = tl.load(logits_ptr + rows * stride_n + safe_tgt, mask=valid_tgt, other=0.0).to(acc_t)
    raw_ce = tl.where(valid_tgt, lse - tgt_val, 0.0)
    z_val = tl.where(active, lse * lse, 0.0)

    tl.store(ce_tok_ptr + rows, raw_ce, mask=row_mask)
    tl.store(z_tok_ptr + rows, z_val, mask=row_mask)
    tl.store(lse_ptr + rows, lse, mask=row_mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 8}, num_warps=4),
        triton.Config({"BLOCK_M": 16}, num_warps=4),
        triton.Config({"BLOCK_M": 32}, num_warps=8),
    ],
    key=["V", "IS_FP64"],
)
@triton.jit
def _ce_z_loss_bwd_kernel(
    logits_ptr,
    targets_ptr,
    weights_ptr,
    lse_ptr,
    d_ce_tok_ptr,
    d_z_tok_ptr,
    d_logits_ptr,
    N,
    stride_n,
    V: tl.constexpr,
    IS_FP64: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_V: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    rows = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = tl.arange(0, BLOCK_V)
    row_mask = rows < N
    col_mask = cols < V
    mask = row_mask[:, None] & col_mask[None, :]
    acc_t = tl.float64 if IS_FP64 else tl.float32

    wt = tl.load(weights_ptr + rows, mask=row_mask, other=0.0).to(acc_t)
    active = row_mask & (wt > 0.0)

    d_ce = tl.load(d_ce_tok_ptr + rows, mask=active, other=0.0).to(acc_t)
    d_z = tl.load(d_z_tok_ptr + rows, mask=active, other=0.0).to(acc_t)
    lse = tl.load(lse_ptr + rows, mask=active, other=0.0).to(acc_t)
    tgt = tl.load(targets_ptr + rows, mask=active, other=-1)

    vals = tl.load(
        logits_ptr + rows[:, None] * stride_n + cols[None, :],
        mask=active[:, None] & col_mask[None, :],
        other=-float("inf"),
    ).to(acc_t)
    probs = tl.where(active[:, None] & col_mask[None, :], tl.exp(vals - lse[:, None]), 0.0)
    is_tgt = active[:, None] & (cols[None, :] == tgt[:, None])
    d_row = probs * (d_ce[:, None] + 2.0 * lse[:, None] * d_z[:, None]) - tl.where(
        is_tgt, d_ce[:, None], 0.0
    )
    d_row = tl.where(active[:, None] & col_mask[None, :], d_row, 0.0)
    tl.store(d_logits_ptr + rows[:, None] * stride_n + cols[None, :], d_row, mask=mask)


@torch.library.custom_op("mnemos::ce_z_loss_fwd", mutates_args=())
def _ce_z_loss_fwd_op(
    logits: Tensor,
    targets: Tensor,
    weights: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    lead_shape = logits.shape[:-1]
    vocab = logits.shape[-1]
    logits_2d = logits.contiguous().reshape(-1, vocab)
    num_rows = int(logits_2d.shape[0])
    acc_dt = torch.float64 if logits.dtype == torch.float64 else torch.float32

    if num_rows == 0:
        z = torch.zeros(lead_shape, device=logits.device, dtype=acc_dt)
        denom = torch.ones((), device=logits.device, dtype=acc_dt)
        return z, z.clone(), z.clone(), denom

    tgt_1d = targets.to(device=logits.device, dtype=torch.long).contiguous().reshape(-1)
    wt_1d = weights.to(device=logits.device, dtype=acc_dt).contiguous().reshape(-1)
    denom = wt_1d.sum().clamp_min(1.0)
    ce_tok = torch.empty((num_rows,), device=logits.device, dtype=acc_dt)
    z_tok = torch.empty_like(ce_tok)
    lse_buf = torch.empty_like(ce_tok)
    block_v = max(16, int(triton.next_power_of_2(vocab)))

    det = torch.are_deterministic_algorithms_enabled()
    kernel = cast("Any", _ce_z_loss_fwd_kernel.fn if det else _ce_z_loss_fwd_kernel)
    grid = (
        (int(triton.cdiv(num_rows, 16)),)
        if det
        else lambda meta: (int(triton.cdiv(num_rows, meta["BLOCK_M"])),)
    )
    extra_kw: dict[str, int] = {"BLOCK_M": 16, "num_warps": 4} if det else {}

    kernel[grid](
        logits_2d,
        tgt_1d,
        wt_1d,
        ce_tok,
        z_tok,
        lse_buf,
        num_rows,
        vocab,
        V=vocab,
        IS_FP64=logits.dtype == torch.float64,
        BLOCK_V=block_v,
        **extra_kw,
    )
    return ce_tok.view(lead_shape), z_tok.view(lead_shape), lse_buf.view(lead_shape), denom


@_ce_z_loss_fwd_op.register_fake
def _(logits: Tensor, targets: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = targets, weights
    lead_shape = logits.shape[:-1]
    acc_dt = torch.float64 if logits.dtype == torch.float64 else torch.float32
    return (
        torch.empty(lead_shape, device=logits.device, dtype=acc_dt),
        torch.empty(lead_shape, device=logits.device, dtype=acc_dt),
        torch.empty(lead_shape, device=logits.device, dtype=acc_dt),
        torch.empty((), device=logits.device, dtype=acc_dt),
    )


@torch.library.custom_op("mnemos::ce_z_loss_bwd", mutates_args=())
def _ce_z_loss_bwd_op(
    logits: Tensor,
    targets: Tensor,
    weights: Tensor,
    lse_buf: Tensor,
    d_ce_tok: Tensor,
    d_z_tok: Tensor,
) -> Tensor:
    lead_shape = logits.shape[:-1]
    vocab = logits.shape[-1]
    logits_2d = logits.contiguous().reshape(-1, vocab)
    num_rows = int(logits_2d.shape[0])
    if num_rows == 0:
        return torch.empty_like(logits)

    acc_dt = torch.float64 if logits.dtype == torch.float64 else torch.float32
    tgt_1d = targets.to(device=logits.device, dtype=torch.long).contiguous().reshape(-1)
    wt_1d = weights.to(device=logits.device, dtype=acc_dt).contiguous().reshape(-1)
    lse_1d = lse_buf.contiguous().reshape(-1)
    dce_1d = d_ce_tok.to(dtype=acc_dt).contiguous().reshape(-1)
    dz_1d = d_z_tok.to(dtype=acc_dt).contiguous().reshape(-1)
    d_logits = torch.empty_like(logits_2d)
    block_v = max(16, int(triton.next_power_of_2(vocab)))

    det = torch.are_deterministic_algorithms_enabled()
    kernel = cast("Any", _ce_z_loss_bwd_kernel.fn if det else _ce_z_loss_bwd_kernel)
    grid = (
        (int(triton.cdiv(num_rows, 16)),)
        if det
        else lambda meta: (int(triton.cdiv(num_rows, meta["BLOCK_M"])),)
    )
    extra_kw: dict[str, int] = {"BLOCK_M": 16, "num_warps": 4} if det else {}

    kernel[grid](
        logits_2d,
        tgt_1d,
        wt_1d,
        lse_1d,
        dce_1d,
        dz_1d,
        d_logits,
        num_rows,
        vocab,
        V=vocab,
        IS_FP64=logits.dtype == torch.float64,
        BLOCK_V=block_v,
        **extra_kw,
    )
    return d_logits.view(*lead_shape, vocab)


@_ce_z_loss_bwd_op.register_fake
def _(
    logits: Tensor,
    targets: Tensor,
    weights: Tensor,
    lse_buf: Tensor,
    d_ce_tok: Tensor,
    d_z_tok: Tensor,
) -> Tensor:
    _ = targets, weights, lse_buf, d_ce_tok, d_z_tok
    return torch.empty_like(logits)


def _ce_z_loss_setup(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor, Tensor]
) -> None:
    logits, targets, weights = inputs
    _, _, lse_buf, _ = output
    ctx.save_for_backward(logits, targets, weights, lse_buf)


def _ce_z_loss_bwd(
    ctx: Any,
    d_ce_tok: Tensor | None,
    d_z_tok: Tensor | None,
    d_lse: Tensor | None,
    d_denom: Tensor | None,
) -> tuple[Tensor | None, None, None]:
    _ = d_lse, d_denom
    logits, targets, weights, lse_buf = ctx.saved_tensors
    if not ctx.needs_input_grad[0] or (d_ce_tok is None and d_z_tok is None):
        return None, None, None
    acc_dt = torch.float64 if logits.dtype == torch.float64 else torch.float32
    dce = d_ce_tok if d_ce_tok is not None else torch.zeros_like(lse_buf, dtype=acc_dt)
    dz = d_z_tok if d_z_tok is not None else torch.zeros_like(lse_buf, dtype=acc_dt)
    return _ce_z_loss_bwd_op(logits, targets, weights, lse_buf, dce, dz), None, None


_ce_z_loss_fwd_op.register_autograd(_ce_z_loss_bwd, setup_context=_ce_z_loss_setup)


def fused_ce_z_loss(
    logits: Tensor,
    targets: Tensor,
    weights: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Single-pass Triton cross-entropy + z-loss keeping `(N, V)` logits in native dtype."""
    require_cuda(logits, "logits")
    vocab = logits.shape[-1]
    if not (0 < vocab <= 4096):
        raise ValueError(f"Expected vocab_size in [1, 4096], got {vocab}.")
    per_tok_ce, z_tok, _, denom = _ce_z_loss_fwd_op(logits, targets, weights)
    wt = weights.to(device=logits.device, dtype=per_tok_ce.dtype)
    ce_loss = (per_tok_ce * wt).sum() / denom
    z_loss = (z_tok * wt).sum() / denom
    return ce_loss, z_loss, per_tok_ce
