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

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, cast

import torch
import torch.nn.functional as F
from fla.ops.utils import prepare_chunk_indices as _fla_prepare_chunk_indices  # type: ignore[import-not-found]
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from mnemos.kernels import fla_chunk_delta_rule, fused_delta_rule_step, require_cuda

if TYPE_CHECKING:
    from collections.abc import Callable

DeltaRuleMode = Literal["auto", "chunkwise", "recurrent"]

_COMPILED_WY_CACHE: dict[tuple[bool, torch.dtype, int], Callable[..., tuple[Tensor, Tensor]]] = {}
_WY_MASK_CACHE: dict[tuple[str, int, int], tuple[Tensor, Tensor]] = {}


def _get_wy_masks(chunk_len: int, device: torch.device) -> tuple[Tensor, Tensor]:
    if torch.compiler.is_dynamo_compiling():
        ones = torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool)
        return ones.tril(diagonal=0), ones.tril(diagonal=-1)
    key = (device.type, device.index if device.index is not None else -1, chunk_len)
    cached = _WY_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    # Create cached masks outside inference_mode so later autograd backward calls can save them.
    with torch.inference_mode(False), torch.no_grad():
        ones = torch.ones((chunk_len, chunk_len), device=device, dtype=torch.bool)
        tril = ones.tril(diagonal=0)
        strict = ones.tril(diagonal=-1)
    _WY_MASK_CACHE[key] = (tril, strict)
    return tril, strict


@dataclass(frozen=True, slots=True)
class FlaVarlenMeta:
    """Precomputed varlen metadata shared across all layers for a single packed microbatch."""

    cu_seqlens: Tensor
    cu_seqlens_cpu: Tensor | None
    chunk_indices: Tensor | None
    start_idx: Tensor | None = None
    row_end: Tensor | None = None


def prepare_fla_varlen(reset_mask: Tensor, chunk_size: int = 64) -> FlaVarlenMeta:
    """Compute `cu_seqlens` and `chunk_indices` once for an entire batch across all layers."""
    require_cuda(reset_mask, "reset_mask")
    if reset_mask.ndim != 2 or reset_mask.dtype != torch.bool:
        raise ValueError(
            f"Expected 2-D bool reset_mask (B, T), got shape={tuple(reset_mask.shape)}, dtype={reset_mask.dtype}."
        )
    b, t = reset_mask.shape
    doc_starts = reset_mask.clone()
    doc_starts[:, 0] = True
    start_idx = torch.nonzero(doc_starts.reshape(-1), as_tuple=False).squeeze(-1).to(torch.long)
    cu_seqlens = torch.cat(
        (start_idx, torch.tensor([b * t], device=reset_mask.device, dtype=torch.long))
    )
    eff_chunk = chunk_size if chunk_size in (16, 32, 64) else 64
    if torch.compiler.is_compiling():
        cu_seqlens_cpu = None
        chunk_indices = None
    else:
        cu_seqlens_cpu = cu_seqlens.cpu()
        chunk_indices = _fla_prepare_chunk_indices(
            cu_seqlens, eff_chunk, cu_seqlens_cpu=cu_seqlens_cpu
        )
    row_end = (torch.arange(b, device=reset_mask.device, dtype=torch.long) + 1) * t
    return FlaVarlenMeta(
        cu_seqlens=cu_seqlens,
        cu_seqlens_cpu=cu_seqlens_cpu,
        chunk_indices=chunk_indices,
        start_idx=start_idx,
        row_end=row_end,
    )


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
    require_cuda(q, "q")
    if q.ndim != 4:
        raise ValueError(f"Expected 4-D tensors (B, H, T, D), got {tuple(q.shape)}.")

    shape = q.shape
    b, h, t, d = shape
    if t <= 0:
        raise ValueError(f"Sequence length T must be positive, got {t}.")

    for name, tensor in (("k", k), ("v", v)):
        if tensor.shape != shape:
            raise ValueError(f"Expected '{name}' shape {tuple(shape)}, got {tuple(tensor.shape)}.")
        if tensor.device != q.device:
            raise ValueError(f"Expected '{name}' on device {q.device}, got {tensor.device}.")

    for name, tensor in (("a", a), ("e", e), ("w", w)):
        if tensor.shape not in (shape, (b, h, t, 1)):
            raise ValueError(
                f"Expected '{name}' shape {tuple(shape)} or {(b, h, t, 1)}, "
                f"got {tuple(tensor.shape)}."
            )
        if tensor.device != q.device:
            raise ValueError(f"Expected '{name}' on device {q.device}, got {tensor.device}.")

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
    """Single-step streaming decode update executed in Triton SRAM (`D <= 128`).

    Shapes:
        q, k, v: `(B, H, D)`
        a, e, w: `(B, H, D)` or `(B, H, 1)`
        state: `(B, H, D, D)`
        reset: optional bool `(B,)`
    """
    require_cuda(q, "q")
    if q.ndim != 3:
        raise ValueError(f"Expected 3-D tensors (B, H, D), got {tuple(q.shape)}.")
    b, h, d = q.shape
    for name, tensor in (("k", k), ("v", v)):
        if tensor.shape != (b, h, d):
            raise ValueError(f"Expected '{name}' shape {(b, h, d)}, got {tuple(tensor.shape)}.")
        if tensor.device != q.device:
            raise ValueError(f"Expected '{name}' on device {q.device}, got {tensor.device}.")
    for name, tensor in (("a", a), ("e", e), ("w", w)):
        if tensor.shape not in ((b, h, d), (b, h, 1)):
            raise ValueError(
                f"Expected '{name}' shape {(b, h, d)} or {(b, h, 1)}, got {tuple(tensor.shape)}."
            )
        if tensor.device != q.device:
            raise ValueError(f"Expected '{name}' on device {q.device}, got {tensor.device}.")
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

    return fused_delta_rule_step(q, k, v, a, e, w, state, reset=reset)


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


def _exact_unit_tril_inv(n_mat: Tensor) -> Tensor:
    """Compute `(I + N)^{-1}` via block-recursive Schur complement (`||inv|| ~ O(1)`)."""
    c = n_mat.shape[-1]
    if c <= 1:
        return torch.ones_like(n_mat)

    p = 1 << (c - 1).bit_length()
    pad = p - c
    n_p = F.pad(n_mat, (0, pad, 0, pad), value=0.0) if pad > 0 else n_mat
    batch = n_p.shape[:-2]
    b_flat = math.prod(batch) if batch else 1
    n_p_flat = n_p.reshape(b_flat, p, p)
    d_inv = torch.ones((b_flat, p, 1, 1), device=n_p.device, dtype=n_p.dtype)

    m = 1
    while m < p:
        g = p // (2 * m)
        inv_11 = d_inv[:, 0::2, :, :]
        inv_22 = d_inv[:, 1::2, :, :]
        idx_g = torch.arange(g, device=n_p.device)
        n_blk = n_p_flat.view(b_flat, g, 2, m, g, 2, m)
        l_21 = n_blk[:, idx_g, 1, :, idx_g, 0, :].permute(1, 0, 2, 3)
        off = -l_21 if m == 1 else -torch.matmul(torch.matmul(inv_22, l_21), inv_11)
        zeros = torch.zeros_like(inv_11)
        top = torch.cat((inv_11, zeros), dim=-1)
        bot = torch.cat((off, inv_22), dim=-1)
        d_inv = torch.cat((top, bot), dim=-2)
        m *= 2

    inv = d_inv.reshape(*batch, p, p)
    return inv[..., :c, :c] if pad > 0 else inv


def _wy_scalar_core(
    q_c: Tensor,
    k_c: Tensor,
    v_c: Tensor,
    a_c: Tensor,
    e_c: Tensor,
    w_c: Tensor,
    s0: Tensor,
    r_c: Tensor | None,
    tril: Tensor,
    strict: Tensor,
    *,
    mat_dtype: torch.dtype,
) -> tuple[Tensor, Tensor]:
    """Parallel WY chunkwise core for per-head scalar decay `a` and erase `e` `(B, H, N, C, 1)`."""
    b, h, num_chunks, c, d = q_c.shape
    s_dtype = s0.dtype
    log_a = torch.log(a_c.to(s_dtype).clamp_min(1e-12)).squeeze(-1)  # (B, H, N, C)

    if r_c is not None:
        seg = r_c.to(torch.int32).cumsum(dim=-1)  # (B, N, C)
        same = seg.unsqueeze(-1).eq(seg.unsqueeze(-2))  # (B, N, C, C)
        m_tril = (tril[None, None] & same).unsqueeze(1)  # (B, 1, N, C, C)
        m_strict = (strict[None, None] & same).unsqueeze(1)
        g = torch.matmul(m_tril.to(s_dtype), log_a.unsqueeze(-1)).squeeze(-1)  # (B, H, N, C)
        from_s0 = seg.eq(0)[:, None, :, :, None]
        end_seg = seg[:, :, -1]
        s0_alive = end_seg.eq(0)[:, None, :, None, None]
        upd_alive = seg.eq(end_seg.unsqueeze(-1))[:, None, :, :, None]
    else:
        m_tril = tril[None, None, None]  # (1, 1, 1, C, C)
        m_strict = strict[None, None, None]
        g = log_a.cumsum(dim=-1)
        from_s0 = None
        s0_alive = None
        upd_alive = None

    diff = (g.unsqueeze(-1) - g.unsqueeze(-2)).clamp_max(0.0)
    decay = torch.where(m_tril, torch.exp(diff), 0.0)  # (B, H, N, C, C)

    q_m = q_c.to(mat_dtype)
    k_m = k_c.to(mat_dtype)
    kk = torch.matmul(k_m, k_m.transpose(-1, -2)).to(s_dtype)
    qk = torch.matmul(q_m, k_m.transpose(-1, -2)).to(s_dtype)

    n_mat = e_c.to(s_dtype) * torch.where(m_strict, decay * kk, 0.0)
    m_mat = (decay * qk).to(mat_dtype)
    l_inv = _exact_unit_tril_inv(n_mat).to(mat_dtype)

    gamma = torch.exp(g).unsqueeze(-1)  # (B, H, N, C, 1)
    k_f = k_c.to(s_dtype)
    q_f = q_c.to(s_dtype)
    if from_s0 is not None:
        k_scaled = torch.where(from_s0, k_f * gamma, 0.0)
        q_scaled = torch.where(from_s0, q_f * gamma, 0.0).to(mat_dtype)
    else:
        k_scaled = k_f * gamma
        q_scaled = (q_f * gamma).to(mat_dtype)

    g_end = g[:, :, :, -1:]  # (B, H, N, 1)
    k_end_raw = k_f * torch.exp((g_end - g).clamp_max(0.0)).unsqueeze(-1)
    if upd_alive is not None:
        k_end = torch.where(upd_alive, k_end_raw, 0.0).to(mat_dtype)
    else:
        k_end = k_end_raw.to(mat_dtype)

    u_all = torch.matmul(l_inv, (w_c.to(s_dtype) * v_c.to(s_dtype)).to(mat_dtype))
    w_all = torch.matmul(l_inv, (e_c.to(s_dtype) * k_scaled).to(mat_dtype))
    exp_g_end = torch.exp(g_end).unsqueeze(-1)  # (B, H, N, 1, 1)

    s = s0
    out_chunks: list[Tensor] = []
    for idx in range(num_chunks):
        s_m = s.to(mat_dtype)
        s_t = s_m.transpose(-1, -2)
        delta = u_all[:, :, idx] - torch.matmul(w_all[:, :, idx], s_t)
        o_c = torch.matmul(q_scaled[:, :, idx], s_t) + torch.matmul(m_mat[:, :, idx], delta)
        out_chunks.append(o_c)
        s_dec = s * exp_g_end[:, :, idx]
        s_car = torch.where(s0_alive[:, :, idx], s_dec, 0.0) if s0_alive is not None else s_dec
        s = s_car + torch.matmul(delta.transpose(-1, -2), k_end[:, :, idx]).to(s_dtype)

    out = torch.cat(out_chunks, dim=-2).reshape(b, h, num_chunks * c, d)
    return out, s


def _get_compiled_wy(
    with_reset: bool,
    mat_dtype: torch.dtype,
    steps: int,
) -> Callable[..., tuple[Tensor, Tensor]]:
    key = (with_reset, mat_dtype, steps)
    cached = _COMPILED_WY_CACHE.get(key)
    if cached is not None:
        return cached

    def _wy_fn(
        q_c: Tensor,
        k_c: Tensor,
        v_c: Tensor,
        a_c: Tensor,
        e_c: Tensor,
        w_c: Tensor,
        s0: Tensor,
        r_c: Tensor | None,
        tril: Tensor,
        strict: Tensor,
    ) -> tuple[Tensor, Tensor]:
        return _wy_scalar_core(
            q_c,
            k_c,
            v_c,
            a_c,
            e_c,
            w_c,
            s0,
            r_c,
            tril,
            strict,
            mat_dtype=mat_dtype,
        )

    compiled = cast("Callable[..., tuple[Tensor, Tensor]]", torch.compile(_wy_fn, fullgraph=True, dynamic=None))
    _COMPILED_WY_CACHE[key] = compiled
    return compiled


def _delta_rule_wy_scalar(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    *,
    initial_state: Tensor | None,
    reset_mask: Tensor | None,
    chunk_size: int,
    compile_kernels: bool = True,
) -> tuple[Tensor, Tensor]:
    b, h, t, d = q.shape
    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)
    c = min(chunk_size, 32, t)
    pad = (c - (t % c)) % c

    q_p, k_p, v_p = q, k, v
    a_p, e_p, w_p = a, e, w
    r_p = reset_mask
    if pad > 0:
        q_p = F.pad(q_p, (0, 0, 0, pad), value=0.0)
        k_p = F.pad(k_p, (0, 0, 0, pad), value=0.0)
        v_p = F.pad(v_p, (0, 0, 0, pad), value=0.0)
        a_p = F.pad(a_p, (0, 0, 0, pad), value=1.0)
        e_p = F.pad(e_p, (0, 0, 0, pad), value=0.0)
        w_p = F.pad(w_p, (0, 0, 0, pad), value=0.0)
        if r_p is not None:
            r_p = F.pad(r_p, (0, pad), value=False)

    num_chunks = (t + pad) // c
    w_dim = w_p.shape[-1]
    q_c = q_p.view(b, h, num_chunks, c, d)
    k_c = k_p.view(b, h, num_chunks, c, d)
    v_c = v_p.view(b, h, num_chunks, c, d)
    a_c = a_p.view(b, h, num_chunks, c, 1)
    e_c = e_p.view(b, h, num_chunks, c, 1)
    w_c = w_p.view(b, h, num_chunks, c, w_dim)
    r_c = r_p.view(b, num_chunks, c) if r_p is not None else None

    s0 = (
        initial_state.to(s_dtype)
        if initial_state is not None
        else torch.zeros((b, h, d, d), device=q.device, dtype=s_dtype)
    )
    tril, strict = _get_wy_masks(c, q.device)

    if s_dtype == torch.float64:
        mat_dtype = torch.float64
    elif orig_dtype in (torch.bfloat16, torch.float16):
        mat_dtype = orig_dtype
    else:
        mat_dtype = s_dtype

    use_compiled_cuda = (
        compile_kernels
        and c >= 8
        and s_dtype != torch.float64
        and not torch.compiler.is_dynamo_compiling()
    )
    if use_compiled_cuda:
        wy_fn = _get_compiled_wy(r_c is not None, mat_dtype, c)
        out, s = wy_fn(q_c, k_c, v_c, a_c, e_c, w_c, s0, r_c, tril, strict)
    else:
        out, s = _wy_scalar_core(
            q_c,
            k_c,
            v_c,
            a_c,
            e_c,
            w_c,
            s0,
            r_c,
            tril,
            strict,
            mat_dtype=mat_dtype,
        )

    if pad > 0:
        out = out[:, :, :t, :]
    return out.to(orig_dtype), s


def delta_rule_fla_packed(
    q_fla: Tensor,
    k_fla: Tensor,
    v_eff_fla: Tensor,
    g_fla: Tensor,
    beta_fla: Tensor,
    *,
    bsz: int,
    seq_len: int,
    chunk_size: int = 64,
    fla_varlen: FlaVarlenMeta | None = None,
    reset_mask: Tensor | None = None,
) -> Tensor:
    """Zero-transpose `(1, B*T, H, D)` FLA chunked gated delta rule returning `(B, T, H, D)`."""
    require_cuda(q_fla, "q_fla")
    orig_dtype = q_fla.dtype
    _, _, n_heads, head_dim = q_fla.shape

    if reset_mask is not None or fla_varlen is not None:
        meta = (
            fla_varlen
            if fla_varlen is not None
            else prepare_fla_varlen(cast("Tensor", reset_mask), chunk_size=chunk_size)
        )
        o_t, _ = fla_chunk_delta_rule(
            q_fla,
            k_fla,
            v_eff_fla,
            g_fla,
            beta_fla,
            initial_state=None,
            output_final_state=False,
            cu_seqlens=meta.cu_seqlens,
            chunk_indices=meta.chunk_indices,
            chunk_size=chunk_size,
        )
        return o_t.view(bsz, seq_len, n_heads, head_dim).to(orig_dtype)

    o_t, _ = fla_chunk_delta_rule(
        q_fla.view(bsz, seq_len, n_heads, head_dim),
        k_fla.view(bsz, seq_len, n_heads, head_dim),
        v_eff_fla.view(bsz, seq_len, n_heads, head_dim),
        g_fla.view(bsz, seq_len, n_heads),
        beta_fla.view(bsz, seq_len, n_heads),
        initial_state=None,
        output_final_state=False,
        chunk_size=chunk_size,
    )
    return o_t.to(orig_dtype)


def _delta_rule_fla(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    a: Tensor,
    e: Tensor,
    w: Tensor,
    *,
    initial_state: Tensor | None,
    reset_mask: Tensor | None,
    chunk_size: int = 64,
    fla_varlen: FlaVarlenMeta | None = None,
    output_final_state: bool = True,
) -> tuple[Tensor, Tensor]:
    b, h, t, d = q.shape
    orig_dtype = q.dtype

    q_bthd = q.transpose(1, 2)
    k_bthd = k.transpose(1, 2)
    e_f = e.float()
    g_bth = torch.log(a.float().clamp_min(1e-6)).squeeze(-1).transpose(1, 2)
    beta_bth = e_f.squeeze(-1).transpose(1, 2)
    v_eff_bthd = ((w.float() / e_f.clamp_min(1e-6)) * v.float()).to(orig_dtype).transpose(1, 2)

    if reset_mask is not None or fla_varlen is not None:
        meta = (
            fla_varlen
            if fla_varlen is not None
            else prepare_fla_varlen(cast("Tensor", reset_mask), chunk_size=chunk_size)
        )
        o_t, final_states = fla_chunk_delta_rule(
            q_bthd.reshape(1, b * t, h, d),
            k_bthd.reshape(1, b * t, h, d),
            v_eff_bthd.reshape(1, b * t, h, d),
            g_bth.reshape(1, b * t, h),
            beta_bth.reshape(1, b * t, h),
            initial_state=None,
            output_final_state=output_final_state,
            cu_seqlens=meta.cu_seqlens,
            chunk_indices=meta.chunk_indices,
            chunk_size=chunk_size,
        )
        out = o_t.view(b, t, h, d).transpose(1, 2).to(orig_dtype)
        if not output_final_state or final_states is None:
            return out, q.new_empty((b, h, 0, 0), dtype=torch.float32)
        start_idx = meta.start_idx if meta.start_idx is not None else meta.cu_seqlens[:-1]
        row_end = (
            meta.row_end
            if meta.row_end is not None
            else (torch.arange(b, device=q.device, dtype=torch.long) + 1) * t
        )
        last_seg = torch.searchsorted(start_idx, row_end, right=False) - 1
        return out, final_states[last_seg].to(torch.float32)

    o_t, s_out_opt = fla_chunk_delta_rule(
        q_bthd,
        k_bthd,
        v_eff_bthd,
        g_bth,
        beta_bth,
        initial_state=initial_state,
        output_final_state=output_final_state,
        chunk_size=chunk_size,
    )
    out = o_t.transpose(1, 2).to(orig_dtype)
    if not output_final_state or s_out_opt is None:
        return out, q.new_empty((b, h, 0, 0), dtype=torch.float32)
    return out, s_out_opt.to(torch.float32)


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
    fla_varlen: FlaVarlenMeta | None = None,
    output_final_state: bool = True,
    compile_kernels: bool = True,
) -> tuple[Tensor, Tensor]:
    """CUDA chunkwise Delta Rule dispatcher.

    - Per-head scalar `(a, e)` (`D >= 16`, non-fp64): runs on `fla` Triton kernels via `custom_op`.
    - `fp64` gradcheck, tiny `D < 16`, or `initial_state + reset_mask`: runs on CUDA parallel WY.
    - Per-channel `(a, e)`: runs on compiled `C=32` chunk scan with per-chunk checkpointing.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}.")

    b, h, t, d = _validate_delta_inputs(q, k, v, a, e, w, initial_state, reset_mask)
    orig_dtype = q.dtype
    s_dtype = _state_dtype(orig_dtype)
    scalar_ae = a.shape[-1] == 1 and e.shape[-1] == 1

    if scalar_ae:
        can_use_fla = (
            d >= 16
            and orig_dtype != torch.float64
            and not (initial_state is not None and reset_mask is not None)
        )
        if can_use_fla:
            return _delta_rule_fla(
                q,
                k,
                v,
                a,
                e,
                w,
                initial_state=initial_state,
                reset_mask=reset_mask,
                chunk_size=chunk_size,
                fla_varlen=fla_varlen,
                output_final_state=output_final_state,
            )
        return _delta_rule_wy_scalar(
            q,
            k,
            v,
            a,
            e,
            w,
            initial_state=initial_state,
            reset_mask=reset_mask,
            chunk_size=chunk_size,
            compile_kernels=compile_kernels,
        )

    a_dim = a.shape[-1]
    e_dim = e.shape[-1]
    w_dim = w.shape[-1]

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
    a_chunks = a_f.view(b, h, num_chunks, c, a_dim)
    e_chunks = e_f.view(b, h, num_chunks, c, e_dim)
    w_chunks = w_f.view(b, h, num_chunks, c, w_dim)
    r_chunks = reset_mask.view(b, num_chunks, c) if reset_mask is not None else None

    s = (
        initial_state.to(s_dtype)
        if initial_state is not None
        else torch.zeros((b, h, d, d), device=q.device, dtype=s_dtype)
    )

    _ = compile_kernels
    needs_ckpt = (
        torch.is_grad_enabled()
        and s_dtype != torch.float64
        and num_chunks > 1
        and not torch.compiler.is_compiling()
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
                    _scan_chunk_with_reset,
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
                o_c, s = _scan_chunk_with_reset(s, qc, kc, vc, ac, ec, wc, rc)
        else:
            if needs_ckpt:
                o_c, s = checkpoint(
                    _scan_chunk_no_reset,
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
                o_c, s = _scan_chunk_no_reset(s, qc, kc, vc, ac, ec, wc)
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
    fla_varlen: FlaVarlenMeta | None = None,
    output_final_state: bool = True,
    compile_kernels: bool = True,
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
            fla_varlen=fla_varlen,
            output_final_state=output_final_state,
            compile_kernels=compile_kernels,
        )
    raise ValueError(f"Unknown delta_rule mode '{mode}'.")
