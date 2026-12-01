"""Pure-PyTorch reference implementations kept strictly inside `tests/` for equivalence checks."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from mnemos.config import SpecialByte
from mnemos.nn.ngram_embed import _LAG_PRIMES, _ORDER_SEEDS

_BOS_ID: int = int(SpecialByte.BOS)
_LOG_MIN_DECAY: float = -13.815510557964274
_HASH_MULT: int = 0x27D4EB2D
_MASK_32: int = 0xFFFFFFFF


def rms_norm_ref(x: Tensor, weight: Tensor | None = None, eps: float = 1e-6) -> Tensor:
    orig_dtype = x.dtype
    norm_shape = (x.shape[-1],)
    if orig_dtype in (torch.float16, torch.bfloat16):
        w_f32 = weight.to(torch.float32) if weight is not None else None
        return F.rms_norm(x.to(torch.float32), norm_shape, w_f32, eps).to(orig_dtype)
    if weight is not None and weight.dtype != orig_dtype:
        weight = weight.to(orig_dtype)
    return F.rms_norm(x, norm_shape, weight, eps)


def add_rms_norm_ref(
    x: Tensor, residual: Tensor, weight: Tensor | None = None, eps: float = 1e-6
) -> tuple[Tensor, Tensor]:
    updated = x + residual.to(dtype=x.dtype)
    return rms_norm_ref(updated, weight, eps), updated


def head_rms_gate_ref(
    o_bthd: Tensor,
    head_norm_w: Tensor,
    gate_in: Tensor,
    *,
    eps: float = 1e-6,
) -> Tensor:
    bsz, seq_len, n_heads, head_dim = o_bthd.shape
    d_model = n_heads * head_dim
    orig_dtype = o_bthd.dtype
    if orig_dtype in (torch.float16, torch.bfloat16):
        o_f32 = F.rms_norm(o_bthd.float(), (head_dim,), eps=eps)
        w = head_norm_w.to(dtype=torch.float32).view(1, 1, n_heads, head_dim)
        o_norm = (o_f32 * w).to(orig_dtype)
    else:
        o_f = F.rms_norm(o_bthd, (head_dim,), eps=eps)
        o_norm = o_f * head_norm_w.to(dtype=orig_dtype).view(1, 1, n_heads, head_dim)
    return o_norm.reshape(bsz, seq_len, d_model) * F.silu(gate_in)


def swiglu_ref(gate_up: Tensor) -> Tensor:
    a, b = gate_up.chunk(2, dim=-1)
    return F.silu(a) * b


def conv_silu_norm_gates_ref(
    qkv_raw: Tensor,
    conv_weight: Tensor,
    gates_raw: Tensor,
    reset_mask: Tensor | None,
    *,
    n_heads: int,
    head_dim: int,
    eps: float = 1e-6,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    bsz, seq_len, channels = qkv_raw.shape
    d_model = n_heads * head_dim
    conv_kernel = int(conv_weight.shape[2])
    k_pad = conv_kernel - 1
    w_conv = conv_weight.to(dtype=qkv_raw.dtype)
    w_2d = w_conv[:, 0, :]

    if k_pad == 0:
        qkv_conv = qkv_raw * w_2d[:, 0]
    elif reset_mask is None:
        padded = F.pad(qkv_raw.transpose(1, 2), (k_pad, 0), value=0.0)
        qkv_conv = F.conv1d(padded, w_conv, bias=None, groups=channels).transpose(1, 2)
    else:
        padded_qkv = F.pad(qkv_raw.float(), (0, 0, k_pad, 0), value=0.0)
        w_f32 = w_2d.float()
        padded_resets = F.pad(reset_mask.to(dtype=torch.bool), (k_pad, 0), value=False)
        seg_ids = padded_resets.to(torch.int32).cumsum(dim=1)
        cur_seg = seg_ids[:, k_pad : k_pad + seq_len]
        qkv_conv = qkv_raw.float() * w_f32[:, k_pad]
        for lag in range(1, conv_kernel):
            start = k_pad - lag
            same_doc = (seg_ids[:, start : start + seq_len] == cur_seg).unsqueeze(-1)
            tap = torch.where(same_doc, padded_qkv[:, start : start + seq_len, :], 0.0)
            qkv_conv = qkv_conv + tap * w_f32[:, k_pad - lag]

    qkv = F.silu(qkv_conv).to(dtype=qkv_raw.dtype)
    q, k, v = qkv.chunk(3, dim=-1)
    qkv_dtype = qkv.dtype
    total_tokens = bsz * seq_len

    q_fla = F.normalize(q.reshape(1, total_tokens, n_heads, head_dim), p=2, dim=-1, eps=eps).to(qkv_dtype)
    k_fla = F.normalize(k.reshape(1, total_tokens, n_heads, head_dim), p=2, dim=-1, eps=eps).to(qkv_dtype)

    gate_dim = 2 * n_heads + d_model
    a_raw, e_raw, w_raw = gates_raw[..., :gate_dim].split((n_heads, n_heads, d_model), dim=-1)
    g_fla = F.logsigmoid(a_raw.float()).clamp_min(_LOG_MIN_DECAY).reshape(1, total_tokens, n_heads)
    beta_f = 2.0 * torch.sigmoid(e_raw.float())
    beta_fla = beta_f.reshape(1, total_tokens, n_heads)

    w_f = torch.sigmoid(w_raw.float()).view(1, total_tokens, n_heads, head_dim)
    v_f = v.reshape(1, total_tokens, n_heads, head_dim).float()
    beta_scale = beta_f.reshape(1, total_tokens, n_heads, 1).clamp_min(1e-6)
    v_eff_fla = ((w_f / beta_scale) * v_f).to(qkv_dtype)
    return q_fla, k_fla, v_eff_fla, g_fla, beta_fla


def delta_rule_step_ref(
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
    orig_dtype = q.dtype
    s_dtype = torch.float64 if orig_dtype == torch.float64 else torch.float32
    s = state.to(s_dtype)
    if reset is not None:
        s = torch.where(reset[:, None, None, None], 0.0, s)
    q_f, k_f, v_f = q.to(s_dtype), k.to(s_dtype), v.to(s_dtype)
    a_f, e_f, w_f = a.to(s_dtype), e.to(s_dtype), w.to(s_dtype)
    s_dec = s * a_f.unsqueeze(-2)
    recall = torch.einsum("bhvd,bhd->bhv", s_dec, k_f)
    delta = w_f * v_f - e_f * recall
    next_state = s_dec + delta.unsqueeze(-1) * k_f.unsqueeze(-2)
    out = torch.einsum("bhvd,bhd->bhv", next_state, q_f)
    return out.to(orig_dtype), next_state


def ce_z_loss_ref(logits: Tensor, targets: Tensor, weights: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    lg_f = logits.float() if logits.dtype in (torch.float16, torch.bfloat16) else logits
    w_f = weights.to(device=logits.device, dtype=lg_f.dtype)
    lse = torch.logsumexp(lg_f, dim=-1)
    active = w_f > 0.0
    vocab = logits.shape[-1]
    tgt = targets.to(device=logits.device, dtype=torch.long)
    safe_tgt = torch.where((tgt >= 0) & (tgt < vocab) & active, tgt, 0)
    ptok = torch.where(active, lse - lg_f.gather(-1, safe_tgt.unsqueeze(-1)).squeeze(-1), 0.0)
    denom = w_f.sum().clamp_min(1.0)
    ce = (ptok * w_f).sum() / denom
    z = torch.where(active, lse.square() * w_f, 0.0).sum() / denom
    return ce, z, ptok


def ngram_hash_ref(
    padded_ids: Tensor,
    padded_resets: Tensor,
    *,
    orders: tuple[int, ...],
    num_buckets: int,
) -> Tensor:
    bsz, total_len = padded_ids.shape
    max_order = orders[-1]
    k_pad = max_order - 1
    seq_len = total_len - k_pad
    seg_ids = padded_resets.to(torch.long).cumsum(dim=1)
    cur_seg = seg_ids[:, k_pad : k_pad + seq_len]

    masked_lags: list[Tensor] = []
    for lag in range(max_order):
        start = k_pad - lag
        tok = padded_ids[:, start : start + seq_len]
        if lag == 0:
            masked_lags.append(tok)
        else:
            lag_seg = seg_ids[:, start : start + seq_len]
            masked_lags.append(torch.where(lag_seg == cur_seg, tok, _BOS_ID))

    mixed_lags = [((masked_lags[lag] + 1) * _LAG_PRIMES[lag]) & _MASK_32 for lag in range(max_order)]
    is_pow2 = (num_buckets & (num_buckets - 1)) == 0
    order_indices: list[Tensor] = []
    for order_idx, n in enumerate(orders):
        h = torch.full((bsz, seq_len), _ORDER_SEEDS[order_idx % len(_ORDER_SEEDS)], device=padded_ids.device, dtype=torch.long)
        for lag in range(n):
            h = ((h ^ mixed_lags[lag]) * _HASH_MULT) & _MASK_32
        h = ((h ^ (h >> 16)) * _HASH_MULT) & _MASK_32
        bucket = (h & (num_buckets - 1)) if is_pow2 else torch.remainder(h, num_buckets)
        order_indices.append(bucket + order_idx * num_buckets)
    return torch.stack(order_indices, dim=-1)
