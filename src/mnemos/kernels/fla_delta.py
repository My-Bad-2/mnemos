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
from fla.ops.gated_delta_rule.chunk import (  # type: ignore[import-not-found]
    chunk_gated_delta_rule_bwd,
    chunk_gated_delta_rule_fwd,
)
from fla.ops.utils import prepare_chunk_indices  # type: ignore[import-not-found]
from torch import Tensor

from mnemos.kernels import require_cuda


@torch.library.custom_op("mnemos::fla_delta_rule_fwd", mutates_args=())
def _fla_delta_rule_fwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    output_final_state: bool,
    cu_seqlens: Tensor | None,
    chunk_indices: Tensor | None,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    eff_chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if (chunk_indices is None and cu_seqlens is not None)
        else chunk_indices
    )
    g_cum, o, A, final_state, _, _ = cast("Any", chunk_gated_delta_rule_fwd)(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=1.0,
        initial_state=initial_state,
        output_final_state=output_final_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=eff_chunk_indices,
        state_v_first=True,
        chunk_size=chunk_size,
    )
    s_ret = (
        final_state.to(torch.float32)
        if (output_final_state and final_state is not None)
        else torch.empty((0,), device=q.device, dtype=torch.float32)
    )
    return o.to(q.dtype), s_ret, g_cum, A


@_fla_delta_rule_fwd_op.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    initial_state: Tensor | None,
    output_final_state: bool,
    cu_seqlens: Tensor | None,
    chunk_indices: Tensor | None,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    _ = k, v, beta, chunk_indices
    bsz, seq_len, n_heads, head_dim = q.shape
    num_chunks = (seq_len + chunk_size - 1) // chunk_size
    if output_final_state:
        num_seq = (cu_seqlens.shape[0] - 1) if cu_seqlens is not None else bsz
        s_ret = torch.empty((num_seq, n_heads, head_dim, head_dim), device=q.device, dtype=torch.float32)
    else:
        s_ret = torch.empty((0,), device=q.device, dtype=torch.float32)
    _ = initial_state
    g_cum = torch.empty_like(g, dtype=torch.float32)
    A = torch.empty((bsz, seq_len, n_heads, chunk_size), device=q.device, dtype=q.dtype)
    _ = num_chunks
    return torch.empty_like(q), s_ret, g_cum, A


@torch.library.custom_op("mnemos::fla_delta_rule_bwd", mutates_args=())
def _fla_delta_rule_bwd_op(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g_cum: Tensor,
    beta: Tensor,
    A: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor | None,
    chunk_indices: Tensor | None,
    do: Tensor,
    dht: Tensor | None,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    eff_chunk_indices = (
        prepare_chunk_indices(cu_seqlens, chunk_size)
        if (chunk_indices is None and cu_seqlens is not None)
        else chunk_indices
    )
    do_c = do.contiguous()
    dht_c = dht.contiguous() if dht is not None else None
    dq, dk, dv, db, dg, dh0, _, _ = cast("Any", chunk_gated_delta_rule_bwd)(
        q=q,
        k=k,
        v=v,
        g=g_cum,
        beta=beta,
        A=A,
        scale=1.0,
        initial_state=initial_state,
        do=do_c,
        dht=dht_c,
        cu_seqlens=cu_seqlens,
        chunk_indices=eff_chunk_indices,
        state_v_first=True,
        chunk_size=chunk_size,
    )
    dh0_ret = (
        dh0.to(initial_state.dtype)
        if (dh0 is not None and initial_state is not None)
        else torch.empty((0,), device=q.device, dtype=torch.float32)
    )
    return dq.to(q.dtype), dk.to(k.dtype), dv.to(v.dtype), dg.to(g_cum.dtype), db.to(beta.dtype), dh0_ret


@_fla_delta_rule_bwd_op.register_fake
def _(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g_cum: Tensor,
    beta: Tensor,
    A: Tensor,
    initial_state: Tensor | None,
    cu_seqlens: Tensor | None,
    chunk_indices: Tensor | None,
    do: Tensor,
    dht: Tensor | None,
    chunk_size: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    _ = A, cu_seqlens, chunk_indices, do, dht, chunk_size
    dh0_ret = (
        torch.empty_like(initial_state)
        if initial_state is not None
        else torch.empty((0,), device=q.device, dtype=torch.float32)
    )
    return (
        torch.empty_like(q),
        torch.empty_like(k),
        torch.empty_like(v),
        torch.empty_like(g_cum),
        torch.empty_like(beta),
        dh0_ret,
    )


def _fla_setup(ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor, Tensor, Tensor]) -> None:
    q, k, v, _, beta, initial_state, output_final_state, cu_seqlens, chunk_indices, chunk_size = inputs
    _, _, g_cum, A = output
    ctx.save_for_backward(q, k, v, g_cum, beta, A, initial_state, cu_seqlens, chunk_indices)
    ctx.output_final_state = bool(output_final_state)
    ctx.chunk_size = int(chunk_size)
    ctx.has_initial_state = initial_state is not None


def _fla_bwd(
    ctx: Any,
    do: Tensor | None,
    dht: Tensor | None,
    d_g_cum: Tensor | None,
    d_A: Tensor | None,
) -> tuple[
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    Tensor | None,
    None,
    None,
    None,
    None,
]:
    _ = d_g_cum, d_A
    q, k, v, g_cum, beta, A, initial_state, cu_seqlens, chunk_indices = ctx.saved_tensors
    if do is None and dht is None:
        return None, None, None, None, None, None, None, None, None, None
    do_arg = do if do is not None else torch.zeros_like(q)
    dht_arg = dht if (ctx.output_final_state and dht is not None) else None
    dq, dk, dv, dg, dbeta, dh0 = _fla_delta_rule_bwd_op(
        q,
        k,
        v,
        g_cum,
        beta,
        A,
        initial_state,
        cu_seqlens,
        chunk_indices,
        do_arg,
        dht_arg,
        ctx.chunk_size,
    )
    return dq, dk, dv, dg, dbeta, (dh0 if ctx.has_initial_state else None), None, None, None, None


_fla_delta_rule_fwd_op.register_autograd(_fla_bwd, setup_context=_fla_setup)


def fla_chunk_delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    g: Tensor,
    beta: Tensor,
    *,
    initial_state: Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: Tensor | None = None,
    chunk_indices: Tensor | None = None,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor | None]:
    """Fullgraph-compilable FLA chunked gated delta rule wrapper via `torch.library.custom_op`."""
    require_cuda(q, "q")
    eff_chunk = chunk_size if chunk_size in (16, 32, 64) else 64
    o, s_ret, _, _ = _fla_delta_rule_fwd_op(
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        g.contiguous(),
        beta.contiguous(),
        initial_state.float().contiguous() if initial_state is not None else None,
        output_final_state,
        cu_seqlens,
        chunk_indices,
        eff_chunk,
    )
    return o, (s_ret if output_final_state else None)
