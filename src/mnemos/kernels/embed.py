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


def _dtype_to_code(dtype: torch.dtype) -> int:
    if dtype == torch.bfloat16:
        return 1
    if dtype == torch.float16:
        return 2
    if dtype == torch.float32:
        return 3
    return 0


def _code_to_dtype(code: int, fallback: torch.dtype) -> torch.dtype:
    if code == 1:
        return torch.bfloat16
    if code == 2:
        return torch.float16
    if code == 3:
        return torch.float32
    return fallback


@triton.jit
def _fused_embed_fwd_kernel(
    byte_ptr,
    lut_ptr,
    bucket_ptr,
    byte_w_ptr,
    role_w_ptr,
    ngram_w_ptr,
    bias_ptr,
    out_ptr,
    num_rows,
    D: tl.constexpr,
    M: tl.constexpr,
    HAS_BIAS: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_row = tl.program_id(0)
    pid_d = tl.program_id(1)
    if pid_row >= num_rows:
        return

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    b_id = tl.load(byte_ptr + pid_row).to(tl.int64)
    r_id = tl.load(lut_ptr + b_id).to(tl.int64)

    acc = tl.load(byte_w_ptr + b_id * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    acc += tl.load(role_w_ptr + r_id * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
    if HAS_BIAS:
        acc += tl.load(bias_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    for m in tl.static_range(M):  # pyright: ignore[reportGeneralTypeIssues]
        ng_id = tl.load(bucket_ptr + pid_row * M + m).to(tl.int64)
        acc += tl.load(ngram_w_ptr + ng_id * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

    tl.store(out_ptr + pid_row * D + offs_d, acc.to(out_ptr.dtype.element_ty), mask=mask_d)


@triton.jit
def _fused_embed_bwd_kernel(
    byte_ptr,
    lut_ptr,
    bucket_ptr,
    dout_ptr,
    d_byte_ptr,
    d_role_ptr,
    d_ngram_ptr,
    d_bias_ptr,
    num_rows,
    D: tl.constexpr,
    M: tl.constexpr,
    NEED_BYTE: tl.constexpr,
    NEED_ROLE: tl.constexpr,
    NEED_NGRAM: tl.constexpr,
    NEED_BIAS: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_d = tl.program_id(1)
    row_start = pid_m * BLOCK_M
    if row_start >= num_rows:
        return

    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_d = offs_d < D

    acc_bias = tl.zeros((BLOCK_D,), dtype=tl.float32)
    cur_r = tl.full((), -1, dtype=tl.int64)
    acc_role = tl.zeros((BLOCK_D,), dtype=tl.float32)

    for r_off in range(BLOCK_M):
        row = row_start + r_off
        if row < num_rows:
            dy = tl.load(dout_ptr + row * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            b_id = tl.load(byte_ptr + row).to(tl.int64)
            if NEED_BIAS:
                acc_bias += dy
            if NEED_ROLE:
                r_id = tl.load(lut_ptr + b_id).to(tl.int64)
                if r_id == cur_r:
                    acc_role += dy
                else:
                    if cur_r >= 0:
                        tl.atomic_add(d_role_ptr + cur_r * D + offs_d, acc_role, mask=mask_d)
                    cur_r = r_id
                    acc_role = dy
            if NEED_BYTE:
                tl.atomic_add(d_byte_ptr + b_id * D + offs_d, dy, mask=mask_d)
            if NEED_NGRAM:
                for m in tl.static_range(M):
                    ng_id = tl.load(bucket_ptr + row * M + m).to(tl.int64)
                    tl.atomic_add(d_ngram_ptr + ng_id * D + offs_d, dy, mask=mask_d)

    if NEED_ROLE:  # noqa: SIM102
        if cur_r >= 0:
            tl.atomic_add(d_role_ptr + cur_r * D + offs_d, acc_role, mask=mask_d)
    if NEED_BIAS:
        tl.atomic_add(d_bias_ptr + offs_d, acc_bias, mask=mask_d)


@torch.library.custom_op("mnemos::fused_byte_ngram_embed_fwd", mutates_args=())
def _fused_embed_fwd_op(
    byte_ids: Tensor,
    utf8_role_lut: Tensor,
    bucket_ids: Tensor,
    byte_w: Tensor,
    role_w: Tensor,
    ngram_w: Tensor,
    static_bias: Tensor | None,
    out_dtype_code: int,
) -> Tensor:
    bsz, seq_len = byte_ids.shape
    num_orders = int(bucket_ids.shape[2])
    dim = int(byte_w.shape[1])
    out_dt = _code_to_dtype(out_dtype_code, byte_w.dtype)
    out = torch.empty((bsz, seq_len, dim), device=byte_w.device, dtype=out_dt)
    num_rows = bsz * seq_len
    if num_rows == 0:
        return out

    byte_c = byte_ids.contiguous()
    lut_c = utf8_role_lut.contiguous()
    bucket_c = bucket_ids.contiguous()
    byte_w_c = byte_w.contiguous()
    role_w_c = role_w.contiguous()
    ngram_w_c = ngram_w.contiguous()
    bias_c = static_bias.contiguous() if static_bias is not None else byte_w_c

    block_d = min(512, max(16, int(triton.next_power_of_2(dim))))
    num_d_blocks = int(triton.cdiv(dim, block_d))
    num_warps = 4 if block_d >= 256 else 2
    cast("Any", _fused_embed_fwd_kernel)[(num_rows, num_d_blocks)](
        byte_c,
        lut_c,
        bucket_c,
        byte_w_c,
        role_w_c,
        ngram_w_c,
        bias_c,
        out,
        num_rows,
        D=dim,
        M=num_orders,
        HAS_BIAS=static_bias is not None,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return out


@_fused_embed_fwd_op.register_fake
def _(
    byte_ids: Tensor,
    utf8_role_lut: Tensor,
    bucket_ids: Tensor,
    byte_w: Tensor,
    role_w: Tensor,
    ngram_w: Tensor,
    static_bias: Tensor | None,
    out_dtype_code: int,
) -> Tensor:
    _ = utf8_role_lut, bucket_ids, role_w, ngram_w, static_bias
    out_dt = _code_to_dtype(out_dtype_code, byte_w.dtype)
    return torch.empty(
        (byte_ids.shape[0], byte_ids.shape[1], byte_w.shape[1]),
        device=byte_w.device,
        dtype=out_dt,
    )


@torch.library.custom_op("mnemos::fused_byte_ngram_embed_bwd", mutates_args=())
def _fused_embed_bwd_op(
    byte_ids: Tensor,
    utf8_role_lut: Tensor,
    bucket_ids: Tensor,
    dout: Tensor,
    v_byte: int,
    v_role: int,
    v_ngram: int,
    dim: int,
    w_dtype_code: int,
    need_byte: bool,
    need_role: bool,
    need_ngram: bool,
    need_bias: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    w_dt = _code_to_dtype(w_dtype_code, dout.dtype)
    dev = dout.device
    num_rows = int(byte_ids.numel())
    num_orders = int(bucket_ids.shape[2])

    d_byte = (
        torch.zeros((v_byte, dim), device=dev, dtype=torch.float32)
        if need_byte
        else torch.empty((0, dim), device=dev, dtype=w_dt)
    )
    d_role = (
        torch.zeros((v_role, dim), device=dev, dtype=torch.float32)
        if need_role
        else torch.empty((0, dim), device=dev, dtype=w_dt)
    )
    d_ngram = (
        torch.zeros((v_ngram, dim), device=dev, dtype=torch.float32)
        if need_ngram
        else torch.empty((0, dim), device=dev, dtype=w_dt)
    )
    d_bias = (
        torch.zeros((dim,), device=dev, dtype=torch.float32)
        if need_bias
        else torch.empty((0,), device=dev, dtype=w_dt)
    )

    if num_rows == 0:
        return (
            d_byte.to(w_dt) if need_byte else d_byte,
            d_role.to(w_dt) if need_role else d_role,
            d_ngram.to(w_dt) if need_ngram else d_ngram,
            d_bias.to(w_dt) if need_bias else d_bias,
        )

    dout_2d = dout.contiguous().reshape(num_rows, dim)
    if torch.are_deterministic_algorithms_enabled():
        ids_1d = byte_ids.reshape(-1).to(torch.long)
        dout_fp32 = dout_2d.to(torch.float32)
        if need_byte:
            d_byte.index_add_(0, ids_1d, dout_fp32)
        if need_role:
            roles_1d = utf8_role_lut[ids_1d].to(torch.long)
            d_role.index_add_(0, roles_1d, dout_fp32)
        if need_ngram:
            buckets_2d = bucket_ids.reshape(num_rows, num_orders).to(torch.long)
            for m in range(num_orders):
                d_ngram.index_add_(0, buckets_2d[:, m], dout_fp32)
        if need_bias:
            d_bias.copy_(dout_fp32.sum(dim=0))
    else:
        byte_c = byte_ids.contiguous()
        lut_c = utf8_role_lut.contiguous()
        bucket_c = bucket_ids.contiguous()
        block_m = 64
        block_d = min(512, max(16, int(triton.next_power_of_2(dim))))
        num_m_blocks = int(triton.cdiv(num_rows, block_m))
        num_d_blocks = int(triton.cdiv(dim, block_d))
        num_warps = 4 if block_d >= 256 else 2
        cast("Any", _fused_embed_bwd_kernel)[(num_m_blocks, num_d_blocks)](
            byte_c,
            lut_c,
            bucket_c,
            dout_2d,
            d_byte,
            d_role,
            d_ngram,
            d_bias,
            num_rows,
            D=dim,
            M=num_orders,
            NEED_BYTE=need_byte,
            NEED_ROLE=need_role,
            NEED_NGRAM=need_ngram,
            NEED_BIAS=need_bias,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )

    return (
        d_byte.to(w_dt) if need_byte else d_byte,
        d_role.to(w_dt) if need_role else d_role,
        d_ngram.to(w_dt) if need_ngram else d_ngram,
        d_bias.to(w_dt) if need_bias else d_bias,
    )


@_fused_embed_bwd_op.register_fake
def _(
    byte_ids: Tensor,
    utf8_role_lut: Tensor,
    bucket_ids: Tensor,
    dout: Tensor,
    v_byte: int,
    v_role: int,
    v_ngram: int,
    dim: int,
    w_dtype_code: int,
    need_byte: bool,
    need_role: bool,
    need_ngram: bool,
    need_bias: bool,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = byte_ids, utf8_role_lut, bucket_ids
    w_dt = _code_to_dtype(w_dtype_code, dout.dtype)
    dev = dout.device
    return (
        torch.empty((v_byte if need_byte else 0, dim), device=dev, dtype=w_dt),
        torch.empty((v_role if need_role else 0, dim), device=dev, dtype=w_dt),
        torch.empty((v_ngram if need_ngram else 0, dim), device=dev, dtype=w_dt),
        torch.empty((dim if need_bias else 0,), device=dev, dtype=w_dt),
    )


def _fused_embed_setup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    _ = output
    byte_ids, utf8_role_lut, bucket_ids, byte_w, role_w, ngram_w, static_bias, _ = inputs
    ctx.save_for_backward(byte_ids, utf8_role_lut, bucket_ids)
    ctx.v_byte = int(byte_w.shape[0])
    ctx.v_role = int(role_w.shape[0])
    ctx.v_ngram = int(ngram_w.shape[0])
    ctx.dim = int(byte_w.shape[1])
    ctx.w_dtype_code = _dtype_to_code(byte_w.dtype)
    ctx.has_bias = static_bias is not None


def _fused_embed_bwd(
    ctx: Any, dout: Tensor | None
) -> tuple[None, None, None, Tensor | None, Tensor | None, Tensor | None, Tensor | None, None]:
    if dout is None:
        return None, None, None, None, None, None, None, None
    need_byte, need_role, need_ngram, need_bias_in = ctx.needs_input_grad[3:7]
    need_bias = bool(need_bias_in and ctx.has_bias)
    if not (need_byte or need_role or need_ngram or need_bias):
        return None, None, None, None, None, None, None, None

    byte_ids, utf8_role_lut, bucket_ids = ctx.saved_tensors
    d_byte, d_role, d_ngram, d_bias = _fused_embed_bwd_op(
        byte_ids,
        utf8_role_lut,
        bucket_ids,
        dout,
        ctx.v_byte,
        ctx.v_role,
        ctx.v_ngram,
        ctx.dim,
        ctx.w_dtype_code,
        bool(need_byte),
        bool(need_role),
        bool(need_ngram),
        need_bias,
    )
    return (
        None,
        None,
        None,
        d_byte if need_byte else None,
        d_role if need_role else None,
        d_ngram if need_ngram else None,
        d_bias if need_bias else None,
        None,
    )


_fused_embed_fwd_op.register_autograd(_fused_embed_bwd, setup_context=_fused_embed_setup)


def fused_byte_ngram_embed(
    byte_ids: Tensor,
    utf8_role_lut: Tensor,
    bucket_ids: Tensor,
    byte_w: Tensor,
    role_w: Tensor,
    ngram_w: Tensor,
    static_bias: Tensor | None = None,
    *,
    out_dtype: torch.dtype | None = None,
) -> Tensor:
    """Single-kernel CUDA/Triton lookup-and-sum for byte, role, bias, and n-gram embeddings."""
    require_cuda(byte_ids, "byte_ids")
    require_cuda(utf8_role_lut, "utf8_role_lut")
    require_cuda(bucket_ids, "bucket_ids")
    require_cuda(byte_w, "byte_w")
    require_cuda(role_w, "role_w")
    require_cuda(ngram_w, "ngram_w")
    if static_bias is not None:
        require_cuda(static_bias, "static_bias")

    target_dt = out_dtype
    if target_dt is None:
        target_dt = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else byte_w.dtype
    return _fused_embed_fwd_op(
        byte_ids,
        utf8_role_lut,
        bucket_ids,
        byte_w,
        role_w,
        ngram_w,
        static_bias,
        _dtype_to_code(target_dt),
    )
