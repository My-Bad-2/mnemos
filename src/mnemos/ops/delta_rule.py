"""
Copyright [2026] [Yash Verms]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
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
    for name, tensor in (("k", k), ("v", v), ("a", a), ("e", e), ("w", w)):
        if tensor.shape != shape:
            raise ValueError(f"Expected '{name}' shape {tuple(shape)}, got {tuple(tensor.shape)}.")

    b, h, t, d = shape
    if initial_state is not None and initial_state.shape != (b, h, d, d):
        raise ValueError(
            f"Expected initial_state shape {(b, h, d, d)}, got {tuple(initial_state.shape)}."
        )
    if reset_mask is not None and reset_mask.shape != (b, t):
        raise ValueError(f"Expected reset_mask shape {(b, t)}, got {tuple(reset_mask.shape)}.")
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
    """Single-step streaming decode update (shapes: q/k/v/a/e/w (B, H, D), state (B, H, D, D))."""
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

    # "batch heads vocab dim, batch heads dim -> batch heads vocab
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

    Folds all intra-chunk rank-1 state updates into a single lower-triangular unitriangular
    solve (`solve_triangular`) plus batched GEMMs, keeping state S in f32 (or f64 for gradcheck)
    and supporting exact mid-chunk BOS resets via `reset_mask` with zero dynamic branches.
    """
    if chunk_size <= 0:
        msg = f"chunk_size must be positive, got {chunk_size}."
        raise ValueError(msg)

    b, h, t, d = _validate_delta_inputs(q, k, v, a, e, w, initial_state, reset_mask)
    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)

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

    s = (
        initial_state.to(s_dtype)
        if initial_state is not None
        else torch.zeros((b, h, d, d), device=q.device, dtype=s_dtype)
    )

    out_chunks: list[Tensor] = []
    for chunk_idx in range(num_chunks):
        start = chunk_idx * c
        end = start + c

        qc = q_f[:, :, start:end]
        kc = k_f[:, :, start:end]
        vc = v_f[:, :, start:end]
        ac = a_f[:, :, start:end]
        ec = e_f[:, :, start:end]
        wc = w_f[:, :, start:end]

        # Log-space cumulative decay: diff = g_i - g_j <= 0 on lower triangle
        log_a = torch.log(ac.clamp_min(1e-12))
        g = log_a.cumsum(dim=-2)  # (B, H, C, D)
        diff = (g.unsqueeze(-2) - g.unsqueeze(-3)).clamp_max(0.0)  # (B, H, C, C, D)
        exp_diff = torch.exp(diff)

        if reset_mask is not None:
            rc = reset_mask[:, start:end]
            seg = rc.to(torch.int32).cumsum(dim=-1)  # (B, C)
            same_seg = seg[:, None, :, None].eq(seg[:, None, None, :])  # (B, 1, C, C)
            mask_strict = strict_tril_mask[None, None, :, :] & same_seg
            mask_tril = tril_mask[None, None, :, :] & same_seg
            from_s0 = seg.eq(0)[:, None, :, None]  # (B, 1, C, 1)
        else:
            mask_strict = strict_tril_mask[None, None, :, :]
            mask_tril = tril_mask[None, None, :, :]
            from_s0 = None

        decay_strict = torch.where(mask_strict.unsqueeze(-1), exp_diff, 0.0)
        decay_tril = torch.where(mask_tril.unsqueeze(-1), exp_diff, 0.0)

        # Scalar intra-chunk Gram matrices (B, H, C, C)
        a_mat = torch.einsum("bhijd,bhid,bhjd->bhij", decay_strict, kc, kc)
        m_mat = torch.einsum("bhijd,bhid,bhjd->bhij", decay_tril, qc, kc)

        gamma = torch.exp(g)  # (B, H, C, D)
        k_scaled = torch.where(from_s0, kc * gamma, 0.0) if from_s0 is not None else kc * gamma
        q_scaled = torch.where(from_s0, qc * gamma, 0.0) if from_s0 is not None else qc * gamma

        # Parallel recall from chunk-start state S_0
        r0 = torch.einsum("bhvd,bhcd->bhcv", s, k_scaled)
        rhs = wc * vc - ec * r0  # (B, H, C, D)

        # Solve (I + diag(e[:, d]) * A_strict) * delta[:, d] = rhs[:, d] via batched trsm
        # Shapes: L -> (B, H, D, C, C), rhs_t -> (B, H, D, C, 1)
        e_t = ec.transpose(-1, -2)  # (B, H, D, C)
        l_mat = eye_c[None, None, None, :, :] + e_t.unsqueeze(-1) * a_mat.unsqueeze(-3)
        delta_t = torch.linalg.solve_triangular(
            l_mat,
            rhs.transpose(-1, -2).unsqueeze(-1),
            upper=False,
            unitriangular=True,
        ).squeeze(-1)
        delta = delta_t.transpose(-1, -2)  # (B, H, C, D)

        # Parallel chunk outputs: O_c = (Q * gamma) @ S_0^T + M_tril @ delta
        o_c = torch.einsum("bhvd,bhcd->bhcv", s, q_scaled) + torch.einsum(
            "bhij,bhjv->bhiv", m_mat, delta
        )
        out_chunks.append(o_c)

        # Advance state S to end of chunk (with exact segment-reset carry)
        g_end = g[:, :, -1:, :]
        k_end = kc * torch.exp((g_end - g).clamp_max(0.0))
        if reset_mask is not None:
            end_seg = seg[:, -1]
            s0_alive = end_seg.eq(0)[:, None, None, None]
            upd_alive = seg.eq(end_seg.unsqueeze(-1))[:, None, :, None]
            s_carried = torch.where(s0_alive, s * torch.exp(g_end), 0.0)
            k_end = torch.where(upd_alive, k_end, 0.0)
        else:
            s_carried = s * torch.exp(g_end)

        s = s_carried + torch.einsum("bhcv,bhcd->bhvd", delta, k_end)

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
