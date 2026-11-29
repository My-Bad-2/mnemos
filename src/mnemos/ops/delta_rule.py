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

from typing import Literal

import torch
import torch.nn.functional as F
from torch import Tensor

DeltaRuleMode = Literal["auto", "chunkwise", "recurrent"]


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
    """Chunkwise parallel WY form of Delta Rule.

    Supports both per-channel `e` `(B, H, T, D)` and scalar-per-head `e` `(B, H, T, 1)` (4-D
    triangular solve fast path), keeps state `S` in f32 (f64 for gradcheck), isolates segment
    cumulative log-decays across `reset_mask` boundaries, and shares a single lower-triangular
    decay tensor between `a_mat` and `m_mat`.
    """
    if chunk_size <= 0:
        msg = f"chunk_size must be positive, got {chunk_size}."
        raise ValueError(msg)

    b, h, t, d = _validate_delta_inputs(q, k, v, a, e, w, initial_state, reset_mask)
    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)
    scalar_erase = e.shape[-1] == 1

    c = min(chunk_size, t)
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
    tril_mask = torch.ones((c, c), device=q.device, dtype=torch.bool).tril(diagonal=0)
    strict_tril_mask = torch.ones((c, c), device=q.device, dtype=torch.bool).tril(diagonal=-1)
    eye_c = torch.eye(c, device=q.device, dtype=s_dtype)

    # Vectorize chunk reshape & log-decay preparation across all N chunks simultaneously
    q_chunks = q_f.view(b, h, num_chunks, c, d)
    k_chunks = k_f.view(b, h, num_chunks, c, d)
    v_chunks = v_f.view(b, h, num_chunks, c, d)
    a_chunks = a_f.view(b, h, num_chunks, c, d)
    e_chunks = e_f.view(b, h, num_chunks, c, 1 if scalar_erase else d)
    w_chunks = w_f.view(b, h, num_chunks, c, d)

    log_a = torch.log(a_chunks.clamp_min(1e-12))

    mask_tril_base = tril_mask[None, None, :, :]
    mask_strict_base = strict_tril_mask[None, None, :, :]
    if reset_mask is not None:
        r_chunks = reset_mask.view(b, num_chunks, c)
        seg_all = r_chunks.to(torch.int32).cumsum(dim=-1)  # (B, N, C)
        same_seg_all = seg_all.unsqueeze(-1).eq(seg_all.unsqueeze(-2))  # (B, N, C, C)
        mask_tril_all = mask_tril_base & same_seg_all  # (B, N, C, C)
        mask_strict_all = mask_strict_base & same_seg_all  # (B, N, C, C)
        # Per-segment isolated log-decay sum prevents cross-reset mantissa drift
        g_all = torch.einsum("bnij,bhnjd->bhnid", mask_tril_all.to(s_dtype), log_a)
        from_s0_all = seg_all.eq(0)  # (B, N, C)
        end_seg_all = seg_all[:, :, -1]  # (B, N)
        s0_alive_all = end_seg_all.eq(0)  # (B, N)
        upd_alive_all = seg_all.eq(end_seg_all.unsqueeze(-1))  # (B, N, C)
    else:
        g_all = log_a.cumsum(dim=-2)  # (B, H, N, C, D)
        mask_tril_all = None
        mask_strict_all = None
        from_s0_all = None
        s0_alive_all = None
        upd_alive_all = None

    gamma_all = torch.exp(g_all)  # (B, H, N, C, D)
    g_end_all = g_all[:, :, :, -1:, :]  # (B, H, N, 1, D)
    k_end_all = k_chunks * torch.exp((g_end_all - g_all).clamp_max(0.0))

    if from_s0_all is not None:
        k_scaled_all = torch.where(from_s0_all[:, None, :, :, None], k_chunks * gamma_all, 0.0)
        q_scaled_all = torch.where(from_s0_all[:, None, :, :, None], q_chunks * gamma_all, 0.0)
    else:
        k_scaled_all = k_chunks * gamma_all
        q_scaled_all = q_chunks * gamma_all

    if upd_alive_all is not None:
        k_end_all = torch.where(upd_alive_all[:, None, :, :, None], k_end_all, 0.0)

    rhs_base_all = w_chunks * v_chunks

    s = (
        initial_state.to(s_dtype)
        if initial_state is not None
        else torch.zeros((b, h, d, d), device=q.device, dtype=s_dtype)
    )

    out_chunks: list[Tensor] = []
    for chunk_idx in range(num_chunks):
        qc = q_chunks[:, :, chunk_idx]
        kc = k_chunks[:, :, chunk_idx]
        ec = e_chunks[:, :, chunk_idx]
        gc = g_all[:, :, chunk_idx]
        k_scaled = k_scaled_all[:, :, chunk_idx]
        q_scaled = q_scaled_all[:, :, chunk_idx]
        rhs_base = rhs_base_all[:, :, chunk_idx]

        # Single lower-triangular decay tensor shared by a_mat and m_mat (50% less 5-D memory)
        diff = (gc.unsqueeze(-2) - gc.unsqueeze(-3)).clamp_max(0.0)  # (B, H, C, C, D)
        exp_diff = torch.exp(diff)

        if mask_tril_all is not None and mask_strict_all is not None:
            mask_tril = mask_tril_all[:, chunk_idx, None, :, :]
            mask_strict = mask_strict_all[:, chunk_idx, None, :, :]
        else:
            mask_tril = mask_tril_base
            mask_strict = mask_strict_base

        decay_tril = torch.where(mask_tril.unsqueeze(-1), exp_diff, 0.0)
        a_gram = torch.einsum("bhijd,bhid,bhjd->bhij", decay_tril, kc, kc)
        a_mat = torch.where(mask_strict, a_gram, 0.0)
        m_mat = torch.einsum("bhijd,bhid,bhjd->bhij", decay_tril, qc, kc)

        # Parallel recall from chunk-start state S_0
        r0 = torch.einsum("bhvd,bhcd->bhcv", s, k_scaled)
        rhs = rhs_base - ec * r0  # (B, H, C, D)

        if scalar_erase:
            # 4-D solve path: (B, H, C, C) instead of (B, H, D, C, C)
            e_s = ec.squeeze(-1)  # (B, H, C)
            l_mat = eye_c[None, None, :, :] + e_s.unsqueeze(-1) * a_mat
            delta = torch.linalg.solve_triangular(l_mat, rhs, upper=False, unitriangular=True)
        else:
            e_t = ec.transpose(-1, -2)  # (B, H, D, C)
            l_mat = eye_c[None, None, None, :, :] + e_t.unsqueeze(-1) * a_mat.unsqueeze(-3)
            delta_t = torch.linalg.solve_triangular(
                l_mat,
                rhs.transpose(-1, -2).unsqueeze(-1),
                upper=False,
                unitriangular=True,
            ).squeeze(-1)
            delta = delta_t.transpose(-1, -2)

        o_c = torch.einsum("bhvd,bhcd->bhcv", s, q_scaled) + torch.einsum(
            "bhij,bhjv->bhiv", m_mat, delta
        )
        out_chunks.append(o_c)

        g_end = g_end_all[:, :, chunk_idx]
        if s0_alive_all is not None:
            s_carried = torch.where(
                s0_alive_all[:, chunk_idx, None, None, None], s * torch.exp(g_end), 0.0
            )
        else:
            s_carried = s * torch.exp(g_end)

        s = s_carried + torch.einsum("bhcv,bhcd->bhvd", delta, k_end_all[:, :, chunk_idx])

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
