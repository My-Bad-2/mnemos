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
import triton
import triton.language as tl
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


@triton.jit
def _muon_pre_ns_kernel(
    buf_ptr,
    grad_ptr,
    out_ptr,
    sq_partial_ptr,
    n_elems,
    one_minus_mom,
    NESTEROV: tl.constexpr,
    BLOCK: tl.constexpr,
) -> None:
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    sq_acc = tl.zeros((), dtype=tl.float32)

    off = pid * BLOCK
    step = num_progs * BLOCK
    while off < n_elems:
        idx = off + tl.arange(0, BLOCK)
        mask = idx < n_elems
        b = tl.load(buf_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(grad_ptr + idx, mask=mask, other=0.0).to(tl.float32)
        b_new = b + one_minus_mom * (g - b)
        tl.store(buf_ptr + idx, b_new, mask=mask)

        u = (b_new - one_minus_mom * (b_new - g)) if NESTEROV else b_new
        u_bf16 = u.to(tl.bfloat16)
        tl.store(out_ptr + idx, u_bf16, mask=mask)

        u_f32 = u_bf16.to(tl.float32)
        sq_acc += tl.sum(tl.where(mask, u_f32 * u_f32, 0.0), axis=0)
        off += step

    tl.store(sq_partial_ptr + pid, sq_acc)


@triton.jit
def _muon_post_ns_kernel(
    p_ptr,
    o_ptr,
    M,
    N,
    sp_r,
    sp_c,
    so_r,
    so_c,
    decay_factor,
    neg_adj_lr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rows[:, None] < M) & (cols[None, :] < N)

    p_offs = rows[:, None] * sp_r + cols[None, :] * sp_c
    o_offs = rows[:, None] * so_r + cols[None, :] * so_c

    p = tl.load(p_ptr + p_offs, mask=mask, other=0.0).to(tl.float32)
    o = tl.load(o_ptr + o_offs, mask=mask, other=0.0).to(tl.float32)
    p_new = p * decay_factor + neg_adj_lr * o
    tl.store(p_ptr + p_offs, p_new, mask=mask)


def fused_muon_pre_ns(
    buf: Tensor,
    grad: Tensor,
    *,
    momentum: float,
    nesterov: bool,
    eps: float,
) -> Tensor:
    """Update momentum buffer in-place, form Nesterov update in `bf16`, and normalize."""
    require_cuda(buf, "buf")
    require_cuda(grad, "grad")
    if buf.ndim != 2 or buf.shape != grad.shape:
        raise ValueError(f"Expected matching 2-D buf/grad, got {tuple(buf.shape)} vs {tuple(grad.shape)}.")

    n_elems = buf.numel()
    out = torch.empty(buf.shape, device=buf.device, dtype=torch.bfloat16)
    if n_elems == 0:
        return out

    buf_work = buf if buf.is_contiguous() else buf.contiguous()
    grad_work = grad if grad.is_contiguous() else grad.contiguous()

    block = 1024
    num_ctas = min(_sm_count(buf.device) * 4, int(triton.cdiv(n_elems, block)))
    sq_partial = torch.empty((num_ctas,), device=buf.device, dtype=torch.float32)

    cast("Any", _muon_pre_ns_kernel)[(num_ctas,)](
        buf_work,
        grad_work,
        out,
        sq_partial,
        n_elems,
        1.0 - float(momentum),
        NESTEROV=bool(nesterov),
        BLOCK=block,
        num_warps=4,
    )
    if buf_work is not buf:
        buf.copy_(buf_work)

    inv_norm = sq_partial.sum().sqrt().to(dtype=torch.bfloat16).clamp_(min=float(eps))
    out.div_(inv_norm)
    return out


def fused_muon_post_ns(
    param: Tensor,
    ortho_bf16: Tensor,
    *,
    decay_factor: float,
    neg_adj_lr: float,
) -> None:
    """Fused decoupled weight decay + orthogonalized Muon parameter update in one pass."""
    require_cuda(param, "param")
    require_cuda(ortho_bf16, "ortho_bf16")
    if param.ndim != 2 or param.shape != ortho_bf16.shape:
        raise ValueError(
            f"Expected matching 2-D param/ortho, got {tuple(param.shape)} vs {tuple(ortho_bf16.shape)}."
        )

    m, n = param.shape
    if m == 0 or n == 0:
        return

    block_m = 32
    block_n = 32
    grid = (int(triton.cdiv(m, block_m)), int(triton.cdiv(n, block_n)))
    cast("Any", _muon_post_ns_kernel)[grid](
        param,
        ortho_bf16,
        m,
        n,
        param.stride(0),
        param.stride(1),
        ortho_bf16.stride(0),
        ortho_bf16.stride(1),
        float(decay_factor),
        float(neg_adj_lr),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
    )
