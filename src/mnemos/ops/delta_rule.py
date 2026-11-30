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

from typing import TYPE_CHECKING, Literal

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.utils.checkpoint import checkpoint

if TYPE_CHECKING:
    from collections.abc import Callable

DeltaRuleMode = Literal["auto", "chunkwise", "recurrent"]

_COMPILED_SCAN_CACHE: dict[tuple[bool, int], Callable[..., tuple[Tensor, Tensor]]] = {}


def _state_dtype(x_dtype: torch.dtype) -> torch.dtype:
    """Accumulate fast-weight state S in f32 and preserve f64 for gradcheck."""
    return torch.float64 if x_dtype == torch.float64 else torch.float32


def _validate_delta_inputs(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    initial_state: Tensor | None,
    reset_mask: Tensor | None,
) -> tuple[int, int, int, int]:
    if q.ndim != 4:
        raise ValueError(f"Expected 4-D tensors (B, H, T, D), got {tuple(q.shape)}.")

    shape = q.shape
    b, h, t, d = shape
    if t <= 0:
        raise ValueError(f"Sequence length T must be positive, got {t}.")

    for name, tensor in (("k", k), ("v", v), ("a", a), ("w", w)):
        if tensor.shape != shape:
            raise ValueError(f"Expected '{name}' shape {tuple(shape)}, got {tuple(tensor.shape)}.")
        if tensor.device != q.device:
            raise ValueError(f"Expected '{name}' on device {q.device}, got {tensor.device}.")

    if e.shape not in (shape, (b, h, t, 1)):
        raise ValueError(
            f"Expected 'e' shape {tuple(shape)} or {(b, h, t, 1)}, got {tuple(e.shape)}."
        )
    if e.device != q.device:
        raise ValueError(f"Expected 'e' on device {q.device}, got {e.device}.")

    if initial_state is not None:
        if initial_state.shape != (b, h, d, d):
            raise ValueError(
                f"Expected initial_state shape {(b, h, d, d)}, got {tuple(initial_state.shape)}."
            )
        if initial_state.device != q.device:
            raise ValueError(
                f"Expected initial_state on device {q.device}, got {initial_state.device}."
            )

    if reset_mask is not None:
        if reset_mask.shape != (b, t):
            raise ValueError(f"Expected reset_mask shape {(b, t)}, got {tuple(reset_mask.shape)}.")
        if reset_mask.dtype != torch.bool:
            raise ValueError(f"Expected bool reset_mask, got {reset_mask.dtype}.")
        if reset_mask.device != q.device:
            raise ValueError(f"Expected reset_mask on device {q.device}, got {reset_mask.device}.")

    return b, h, t, d


def delta_rule_step(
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
    """Single-step streaming decode update.

    Shapes:
        q, k, v, a, w: (B, H, D)
        e: (B, H, D) or (B, H, 1)
        state: (B, H, D, D)
        reset: optional bool (B,)
    """
    if q.ndim != 3:
        raise ValueError(f"Expected 3-D tensors (B, H, D), got {tuple(q.shape)}.")
    b, h, d = q.shape
    for name, tensor in (("k", k), ("v", v), ("a", a), ("w", w)):
        if tensor.shape != (b, h, d):
            raise ValueError(f"Expected '{name}' shape {(b, h, d)}, got {tuple(tensor.shape)}.")
        if tensor.device != q.device:
            raise ValueError(f"Expected '{name}' on device {q.device}, got {tensor.device}.")
    if e.shape not in ((b, h, d), (b, h, 1)):
        raise ValueError(f"Expected 'e' shape {(b, h, d)} or {(b, h, 1)}, got {tuple(e.shape)}.")
    if e.device != q.device:
        raise ValueError(f"Expected 'e' on device {q.device}, got {e.device}.")
    if state.shape != (b, h, d, d):
        raise ValueError(f"Expected state shape {(b, h, d, d)}, got {tuple(state.shape)}.")
    if state.device != q.device:
        raise ValueError(f"Expected state on device {q.device}, got {state.device}.")
    if reset is not None:
        if reset.shape != (b,):
            raise ValueError(f"Expected reset shape {(b,)}, got {tuple(reset.shape)}.")
        if reset.dtype != torch.bool:
            raise ValueError(f"Expected bool reset, got {reset.dtype}.")
        if reset.device != q.device:
            raise ValueError(f"Expected reset on device {q.device}, got {reset.device}.")

    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)

    s = state.to(s_dtype)
    if reset is not None:
        s = torch.where(reset[:, None, None, None], 0.0, s)

    q_f = q.to(s_dtype)
    k_f = k.to(s_dtype)
    v_f = v.to(s_dtype)
    a_f = a.to(s_dtype)
    e_f = e.to(s_dtype)
    w_f = w.to(s_dtype)

    s_dec = s * a_f.unsqueeze(-2)  # S_{t-1} * diag(a_t)
    recall = torch.einsum("bhvd,bhd->bhv", s_dec, k_f)
    delta = w_f * v_f - e_f * recall
    next_state = s_dec + delta.unsqueeze(-1) * k_f.unsqueeze(-2)
    out = torch.einsum("bhvd,bhd->bhv", next_state, q_f)

    return out.to(orig_dtype), next_state


def delta_rule_recurrent(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    *,
    initial_state: Tensor | None = None,
    reset_mask: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    b, h, t, d = _validate_delta_inputs(q, k, v, a, e, w, initial_state, reset_mask)
    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)

    s = (
        initial_state.to(s_dtype)
        if initial_state is not None
        else torch.zeros((b, h, d, d), device=q.device, dtype=s_dtype)
    )
    q_f, k_f, v_f = q.to(s_dtype), k.to(s_dtype), v.to(s_dtype)
    a_f, e_f, w_f = a.to(s_dtype), e.to(s_dtype), w.to(s_dtype)

    outputs: list[Tensor] = []
    for idx in range(t):
        if reset_mask is not None:
            s = torch.where(reset_mask[:, None, idx, None, None], 0.0, s)
        s_dec = s * a_f[:, :, idx, None, :]
        k_t = k_f[:, :, idx]
        recall = torch.einsum("bhvd,bhd->bhv", s_dec, k_t)
        delta = w_f[:, :, idx] * v_f[:, :, idx] - e_f[:, :, idx] * recall
        s = s_dec + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        outputs.append(torch.einsum("bhvd,bhd->bhv", s, q_f[:, :, idx]))

    out = torch.stack(outputs, dim=-2)
    return out.to(orig_dtype), s


def _scan_chunk_no_reset(
    s: Tensor,
    qc: Tensor,
    kc: Tensor,
    vc: Tensor,
    ac: Tensor,
    ec: Tensor,
    wc: Tensor,
) -> tuple[Tensor, Tensor]:
    outputs: list[Tensor] = []
    steps = qc.shape[2]
    rhs_all = wc * vc
    for idx in range(steps):
        s_dec = s * ac[:, :, idx, None, :]
        k_t = kc[:, :, idx]
        recall = torch.matmul(s_dec, k_t.unsqueeze(-1)).squeeze(-1)
        delta = rhs_all[:, :, idx] - ec[:, :, idx] * recall
        s = s_dec + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        outputs.append(torch.matmul(s, qc[:, :, idx].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs, dim=-2), s


def _scan_chunk_with_reset(
    s: Tensor,
    qc: Tensor,
    kc: Tensor,
    vc: Tensor,
    ac: Tensor,
    ec: Tensor,
    wc: Tensor,
    rc: Tensor,
) -> tuple[Tensor, Tensor]:
    outputs: list[Tensor] = []
    steps = qc.shape[2]
    rhs_all = wc * vc
    for idx in range(steps):
        s = torch.where(rc[:, None, idx, None, None], 0.0, s)
        s_dec = s * ac[:, :, idx, None, :]
        k_t = kc[:, :, idx]
        recall = torch.matmul(s_dec, k_t.unsqueeze(-1)).squeeze(-1)
        delta = rhs_all[:, :, idx] - ec[:, :, idx] * recall
        s = s_dec + delta.unsqueeze(-1) * k_t.unsqueeze(-2)
        outputs.append(torch.matmul(s, qc[:, :, idx].unsqueeze(-1)).squeeze(-1))
    return torch.stack(outputs, dim=-2), s


def _get_compiled_scan(with_reset: bool, steps: int) -> Callable[..., tuple[Tensor, Tensor]]:
    key = (with_reset, steps)
    cached = _COMPILED_SCAN_CACHE.get(key)
    if cached is not None:
        return cached
    target = _scan_chunk_with_reset if with_reset else _scan_chunk_no_reset

    def _chunk_fn(*args: Tensor) -> tuple[Tensor, Tensor]:
        return target(*args)

    compiled = torch.compile(_chunk_fn, fullgraph=True, dynamic=None)
    _COMPILED_SCAN_CACHE[key] = compiled
    return compiled


def delta_rule_chunkwise(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    *,
    initial_state: Tensor | None = None,
    reset_mask: Tensor | None = None,
    chunk_size: int = 32,
) -> tuple[Tensor, Tensor]:
    """Chunked scan of the Delta Rule with per-chunk activation checkpointing.

    Fuses intra-chunk steps under `torch.compile` on CUDA so no 5-D `(B, H, D, C, C)`
    tensors are ever materialized, while accumulating state `S` in f32 (f64 for gradcheck).
    """
    if chunk_size <= 0:
        msg = f"chunk_size must be positive, got {chunk_size}."
        raise ValueError(msg)

    b, h, t, d = _validate_delta_inputs(q, k, v, a, e, w, initial_state, reset_mask)
    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)
    scalar_erase = e.shape[-1] == 1

    c = min(chunk_size, 32, t)
    pad = (c - (t % c)) % c

    q_f, k_f, v_f = q.to(s_dtype), k.to(s_dtype), v.to(s_dtype)
    a_f, e_f, w_f = a.to(s_dtype), e.to(s_dtype), w.to(s_dtype)

    # Identity padding on tail positions: a=1 (no decay), k=v=e=w=0 (zero update), reset=False
    if pad > 0:
        q_f = F.pad(q_f, (0, 0, 0, pad), value=0.0)
        k_f = F.pad(k_f, (0, 0, 0, pad), value=0.0)
        v_f = F.pad(v_f, (0, 0, 0, pad), value=0.0)
        a_f = F.pad(a_f, (0, 0, 0, pad), value=1.0)
        e_f = F.pad(e_f, (0, 0, 0, pad), value=0.0)
        w_f = F.pad(w_f, (0, 0, 0, pad), value=0.0)

        if reset_mask is not None:
            reset_mask = F.pad(reset_mask, (0, pad), value=False)

    num_chunks = (t + pad) // c
    q_chunks = q_f.view(b, h, num_chunks, c, d)
    k_chunks = k_f.view(b, h, num_chunks, c, d)
    v_chunks = v_f.view(b, h, num_chunks, c, d)
    a_chunks = a_f.view(b, h, num_chunks, c, d)
    e_chunks = e_f.view(b, h, num_chunks, c, 1 if scalar_erase else d)
    w_chunks = w_f.view(b, h, num_chunks, c, d)
    r_chunks = reset_mask.view(b, num_chunks, c) if reset_mask is not None else None

    s = (
        initial_state.to(s_dtype)
        if initial_state is not None
        else torch.zeros((b, h, d, d), device=q.device, dtype=s_dtype)
    )

    use_compiled_cuda = (
        c >= 8
        and q.device.type == "cuda"
        and s_dtype != torch.float64
        and not torch.compiler.is_dynamo_compiling()
    )
    scan_with_reset = (
        _get_compiled_scan(True, c) if use_compiled_cuda else _scan_chunk_with_reset
    )
    scan_no_reset = _get_compiled_scan(False, c) if use_compiled_cuda else _scan_chunk_no_reset

    needs_ckpt = (
        torch.is_grad_enabled()
        and s_dtype != torch.float64
        and num_chunks > 1
        and not torch.compiler.is_dynamo_compiling()
        and any(t_.requires_grad for t_ in (q_f, k_f, v_f, a_f, e_f, w_f, s))
    )

    out_chunks: list[Tensor] = []
    for chunk_idx in range(num_chunks):
        qc = q_chunks[:, :, chunk_idx]
        kc = k_chunks[:, :, chunk_idx]
        vc = v_chunks[:, :, chunk_idx]
        ac = a_chunks[:, :, chunk_idx]
        ec = e_chunks[:, :, chunk_idx]
        wc = w_chunks[:, :, chunk_idx]
        if r_chunks is not None:
            rc = r_chunks[:, chunk_idx]
            if needs_ckpt:
                o_c, s = checkpoint(
                    scan_with_reset,
                    s,
                    qc,
                    kc,
                    vc,
                    ac,
                    ec,
                    wc,
                    rc,
                    use_reentrant=False,
                )
            else:
                o_c, s = scan_with_reset(s, qc, kc, vc, ac, ec, wc, rc)
        else:
            if needs_ckpt:
                o_c, s = checkpoint(
                    scan_no_reset,
                    s,
                    qc,
                    kc,
                    vc,
                    ac,
                    ec,
                    wc,
                    use_reentrant=False,
                )
            else:
                o_c, s = scan_no_reset(s, qc, kc, vc, ac, ec, wc)
        out_chunks.append(o_c)

    out = torch.cat(out_chunks, dim=-2)
    if pad > 0:
        out = out[:, :, :t, :]
    return out.to(orig_dtype), s


def delta_rule(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    *,
    initial_state: Tensor | None = None,
    reset_mask: Tensor | None = None,
    chunk_size: int = 32,
    mode: DeltaRuleMode = "auto",
) -> tuple[Tensor, Tensor]:
    """Unified delta-rule dispatcher."""
    if q.ndim != 4:
        raise ValueError(f"Expected 4-D tensors (B, H, T, D), got {tuple(q.shape)}.")

    if mode == "recurrent" or (mode == "auto" and q.shape[2] == 1):
        return delta_rule_recurrent(
            q, k, v, a, e, w, initial_state=initial_state, reset_mask=reset_mask
        )

    if mode in ("chunkwise", "auto"):
        return delta_rule_chunkwise(
            q,
            k,
            v,
            a,
            e,
            w,
            initial_state=initial_state,
            reset_mask=reset_mask,
            chunk_size=chunk_size,
        )
    raise ValueError(f"Unknown delta_rule mode '{mode}'.")
