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
from functools import partial
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mnemos.device import DeviceSpec, detect_device
from mnemos.kernels.dispatch import (
    KernelTier,
    resolve_kernel_tier,
    triton_compiler_params,
)
from mnemos.kernels.norms import qk_norm

if TYPE_CHECKING:
    from jax.typing import DTypeLike

    from mnemos.config.engine import KernelBackend


def apply_rope(
    x: jax.Array,
    positions: jax.Array,
    base: float = 10_000.0,
) -> jax.Array:
    """Apply standard rotary position embeddings on ``(B, H, T, D)`` using document positions."""
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    half = head_dim // 2
    acc_dtype = jnp.dtype(jnp.float64) if x.dtype == jnp.float64 else jnp.dtype(jnp.float32)

    inv_freq = 1.0 / (
        jnp.asarray(base, dtype=acc_dtype)
        ** (jnp.arange(0, half, dtype=acc_dtype) / jnp.asarray(half, dtype=acc_dtype))
    )
    angles = positions.astype(acc_dtype)[..., None] * inv_freq[None, None, :]
    cos = jnp.cos(angles)[:, None, :, :]
    sin = jnp.sin(angles)[:, None, :, :]

    x_acc = x.astype(acc_dtype)
    x_even = x_acc[..., 0::2]
    x_odd = x_acc[..., 1::2]
    rot_even = x_even * cos - x_odd * sin
    rot_odd = x_even * sin + x_odd * cos
    out = jnp.stack([rot_even, rot_odd], axis=-1).reshape(x.shape)
    return out.astype(x.dtype)


def build_doc_metadata(
    seq_len: int,
    reset_mask: jax.Array | None = None,
    batch_size: int = 1,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``O(T)`` document metadata ``(is_doc_start, seg_id, doc_pos)`` of shape ``(B, T)``."""
    if reset_mask is None:
        is_doc_start = jnp.zeros((batch_size, seq_len), dtype=jnp.bool_).at[:, 0].set(True)
    else:
        if reset_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"reset_mask must have shape {(batch_size, seq_len)}, got {reset_mask.shape}"
            )
        is_doc_start = reset_mask.astype(jnp.bool_).at[:, 0].set(True)

    seg_id = jnp.cumsum(is_doc_start.astype(jnp.int32), axis=-1)
    pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    start_pos = jnp.where(is_doc_start, pos, 0)
    last_start = jax.lax.associative_scan(jnp.maximum, start_pos, axis=-1)
    doc_pos = pos - last_start
    return is_doc_start, seg_id, doc_pos


def build_window_sink_mask(
    seq_len: int,
    window_size: int,
    reset_mask: jax.Array | None = None,
    batch_size: int = 1,
) -> tuple[jax.Array, jax.Array]:
    """Build causal sliding-window + document-start sink-0 mask ``(B, 1, T, T)`` and ``doc_pos``."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")

    is_doc_start, seg_id, doc_pos = build_doc_metadata(
        seq_len=seq_len,
        reset_mask=reset_mask,
        batch_size=batch_size,
    )
    pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    same_seg = seg_id[:, :, None] == seg_id[:, None, :]
    q_idx = pos[:, :, None]
    k_idx = pos[:, None, :]
    causal = k_idx <= q_idx
    in_window = (q_idx - k_idx) < window_size
    is_sink = is_doc_start[:, None, :]
    mask = (same_seg & causal & (in_window | is_sink))[:, None, :, :]
    return mask, doc_pos


def _attention_xla(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    mask: jax.Array,
    *,
    spec: DeviceSpec,
) -> jax.Array:
    _, _, _, head_dim = q.shape
    if q.dtype in (jnp.float32, jnp.float64):
        acc_dtype = q.dtype
        scale = jnp.asarray(1.0 / math.sqrt(head_dim), dtype=acc_dtype)
        logits = (
            jnp.einsum(
                "bhqd,bhkd->bhqk",
                q,
                k,
                precision=jax.lax.Precision.HIGHEST,
            )
            * scale
        )
        logits = jnp.where(mask, logits, jnp.asarray(-1e30, dtype=acc_dtype))
        probs = jax.nn.softmax(logits, axis=-1)
        return jnp.einsum(
            "bhqk,bhkd->bhqd",
            probs,
            v,
            precision=jax.lax.Precision.HIGHEST,
        )

    q_bthd = jnp.swapaxes(q, 1, 2)
    k_bthd = jnp.swapaxes(k, 1, 2)
    v_bthd = jnp.swapaxes(v, 1, 2)

    use_cudnn = (
        spec.backend == "gpu"
        and q.dtype in (jnp.bfloat16, jnp.float16)
        and head_dim <= 128
        and head_dim % 8 == 0
    )
    impl = "cudnn" if use_cudnn else "xla"
    out_bthd = jax.nn.dot_product_attention(
        q_bthd,
        k_bthd,
        v_bthd,
        mask=mask,
        implementation=impl,
    )
    return jnp.swapaxes(out_bthd, 1, 2)


def _attn_block_sizes(seq_len: int, head_dim: int, tier: KernelTier) -> tuple[int, int]:
    b_size = min(64, seq_len) if tier == "mosaic" else 16 if head_dim > 64 else min(32, seq_len)
    return b_size, b_size


def _attention_pallas_fwd_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seg_id: jax.Array,
    is_doc_start: jax.Array,
    window_size: int,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array]:
    """Tiled FlashAttention-2 forward returning ``(out, logsumexp)`` with zero ``O(T^2)`` mask."""
    batch, heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    bq, bk = _attn_block_sizes(seq_len, head_dim, tier)
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)
    sink_i32 = is_doc_start.astype(jnp.int32)
    is_bf16 = q.dtype == jnp.bfloat16

    def _kernel(
        q_ref: jax.Array,
        k_ref: jax.Array,
        v_ref: jax.Array,
        seg_ref: jax.Array,
        sink_ref: jax.Array,
        o_ref: jax.Array,
        l_ref: jax.Array,
    ) -> None:
        qh_raw = q_ref[...]
        qh = qh_raw.astype(jnp.bfloat16) if is_bf16 else qh_raw.astype(jnp.float32)
        q_start = pl.program_id(2) * bq
        q_idx = q_start + jnp.arange(bq, dtype=jnp.int32)
        q_seg = seg_ref[pl.ds(q_start, bq)]
        m_i = jnp.full((bq,), -1e30, dtype=jnp.float32)
        l_i = jnp.zeros((bq,), dtype=jnp.float32)
        acc = jnp.zeros((bq, head_dim), dtype=jnp.float32)
        max_kv = (q_start + bq + bk - 1) // bk

        def _kv_step(
            b_idx: int,
            carry: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            m_prev, l_prev, acc_prev = carry
            k_start = b_idx * bk
            k_sink = sink_ref[pl.ds(k_start, bk)]
            in_win_block = (q_start - (k_start + bk - 1)) < window_size
            has_sink_in_block = jnp.max(k_sink) > 0

            def _compute() -> tuple[jax.Array, jax.Array, jax.Array]:
                if is_bf16:
                    kt = k_ref[pl.ds(k_start, bk), :].astype(jnp.bfloat16)
                    vt = v_ref[pl.ds(k_start, bk), :].astype(jnp.bfloat16)
                    scores = (
                        jnp.dot(qh, kt.T, preferred_element_type=jnp.float32) * scale
                    )
                else:
                    kt = k_ref[pl.ds(k_start, bk), :].astype(jnp.float32)
                    vt = v_ref[pl.ds(k_start, bk), :].astype(jnp.float32)
                    scores = (
                        jnp.dot(qh, kt.T, precision=jax.lax.Precision.HIGHEST) * scale
                    )
                k_seg = seg_ref[pl.ds(k_start, bk)]
                k_idx = k_start + jnp.arange(bk, dtype=jnp.int32)
                same_seg = q_seg[:, None] == k_seg[None, :]
                causal = k_idx[None, :] <= q_idx[:, None]
                in_win = (q_idx[:, None] - k_idx[None, :]) < window_size
                tile_mask = same_seg & causal & (in_win | (k_sink[None, :] != 0))
                masked_scores = jnp.where(tile_mask, scores, -1e30)
                m_tile = jnp.max(masked_scores, axis=-1)
                m_new = jnp.maximum(m_prev, m_tile)
                exp_prev = jnp.exp(m_prev - m_new)
                exp_curr = jnp.where(tile_mask, jnp.exp(masked_scores - m_new[:, None]), 0.0)
                l_new = l_prev * exp_prev + jnp.sum(exp_curr, axis=-1)
                if is_bf16:
                    pv = jnp.dot(
                        exp_curr.astype(jnp.bfloat16),
                        vt,
                        preferred_element_type=jnp.float32,
                    )
                else:
                    pv = jnp.dot(exp_curr, vt, precision=jax.lax.Precision.HIGHEST)
                acc_new = acc_prev * exp_prev[:, None] + pv
                return m_new, l_new, acc_new

            return jax.lax.cond(
                in_win_block | has_sink_in_block,
                lambda: _compute(),
                lambda: (m_prev, l_prev, acc_prev),
            )

        m_fin, l_fin, acc_fin = jax.lax.fori_loop(0, max_kv, _kv_step, (m_i, l_i, acc))
        o_ref[...] = (acc_fin / jnp.maximum(l_fin[:, None], 1e-30)).astype(o_ref.dtype)
        l_ref[...] = m_fin + jnp.log(jnp.maximum(l_fin, 1e-30))

    spec_q = pl.BlockSpec((None, None, bq, head_dim), lambda b, h, qi: (b, h, qi, 0))
    spec_kv = pl.BlockSpec((None, None, seq_len, head_dim), lambda b, h, _qi: (b, h, 0, 0))
    spec_meta = pl.BlockSpec((None, seq_len), lambda b, _h, _qi: (b, 0))
    spec_lse = pl.BlockSpec((None, None, bq), lambda b, h, qi: (b, h, qi))
    return pl.pallas_call(
        _kernel,
        out_shape=(
            jax.ShapeDtypeStruct(q.shape, q.dtype),
            jax.ShapeDtypeStruct((batch, heads, seq_len), jnp.float32),
        ),
        grid=(batch, heads, seq_len // bq),
        in_specs=(spec_q, spec_kv, spec_kv, spec_meta, spec_meta),
        out_specs=(spec_q, spec_lse),
        compiler_params=cp,
        name="mnemos_window_sink_attn_fwd",
    )(q, k, v, seg_id, sink_i32)


def _attention_pallas_bwd_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    out: jax.Array,
    lse: jax.Array,
    do: jax.Array,
    seg_id: jax.Array,
    is_doc_start: jax.Array,
    window_size: int,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Tiled FlashAttention-2 backward computing ``(dQ, dK, dV)`` in SRAM."""
    batch, heads, seq_len, head_dim = q.shape
    scale = 1.0 / math.sqrt(head_dim)
    bq, bk = _attn_block_sizes(seq_len, head_dim, tier)
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)
    sink_i32 = is_doc_start.astype(jnp.int32)
    delta = jnp.sum(do.astype(jnp.float32) * out.astype(jnp.float32), axis=-1)
    is_bf16 = q.dtype == jnp.bfloat16

    def _dq_kernel(
        q_ref: jax.Array,
        k_ref: jax.Array,
        v_ref: jax.Array,
        do_ref: jax.Array,
        l_ref: jax.Array,
        d_ref: jax.Array,
        seg_ref: jax.Array,
        sink_ref: jax.Array,
        dq_ref: jax.Array,
    ) -> None:
        qh_raw = q_ref[...]
        doh_raw = do_ref[...]
        qh = qh_raw.astype(jnp.bfloat16) if is_bf16 else qh_raw.astype(jnp.float32)
        doh = doh_raw.astype(jnp.bfloat16) if is_bf16 else doh_raw.astype(jnp.float32)
        li = l_ref[...]
        di = d_ref[...]
        q_start = pl.program_id(2) * bq
        q_idx = q_start + jnp.arange(bq, dtype=jnp.int32)
        q_seg = seg_ref[pl.ds(q_start, bq)]
        dq_acc = jnp.zeros((bq, head_dim), dtype=jnp.float32)
        max_kv = (q_start + bq + bk - 1) // bk

        def _kv_step(b_idx: int, dq_prev: jax.Array) -> jax.Array:
            k_start = b_idx * bk
            k_sink = sink_ref[pl.ds(k_start, bk)]
            in_win_block = (q_start - (k_start + bk - 1)) < window_size
            has_sink_in_block = jnp.max(k_sink) > 0

            def _compute() -> jax.Array:
                if is_bf16:
                    kt = k_ref[pl.ds(k_start, bk), :].astype(jnp.bfloat16)
                    vt = v_ref[pl.ds(k_start, bk), :].astype(jnp.bfloat16)
                    scores = (
                        jnp.dot(qh, kt.T, preferred_element_type=jnp.float32) * scale
                    )
                    dp = jnp.dot(doh, vt.T, preferred_element_type=jnp.float32)
                else:
                    kt = k_ref[pl.ds(k_start, bk), :].astype(jnp.float32)
                    vt = v_ref[pl.ds(k_start, bk), :].astype(jnp.float32)
                    scores = (
                        jnp.dot(qh, kt.T, precision=jax.lax.Precision.HIGHEST) * scale
                    )
                    dp = jnp.dot(doh, vt.T, precision=jax.lax.Precision.HIGHEST)

                k_seg = seg_ref[pl.ds(k_start, bk)]
                k_idx = k_start + jnp.arange(bk, dtype=jnp.int32)
                same_seg = q_seg[:, None] == k_seg[None, :]
                causal = k_idx[None, :] <= q_idx[:, None]
                in_win = (q_idx[:, None] - k_idx[None, :]) < window_size
                tile_mask = same_seg & causal & (in_win | (k_sink[None, :] != 0))
                p_ij = jnp.where(tile_mask, jnp.exp(scores - li[:, None]), 0.0)
                ds = p_ij * (dp - di[:, None]) * scale
                if is_bf16:
                    return dq_prev + jnp.dot(
                        ds.astype(jnp.bfloat16),
                        kt,
                        preferred_element_type=jnp.float32,
                    )
                return dq_prev + jnp.dot(ds, kt, precision=jax.lax.Precision.HIGHEST)

            return jax.lax.cond(
                in_win_block | has_sink_in_block,
                lambda: _compute(),
                lambda: dq_prev,
            )

        dq_fin = jax.lax.fori_loop(0, max_kv, _kv_step, dq_acc)
        dq_ref[...] = dq_fin.astype(dq_ref.dtype)

    def _dkv_kernel(
        q_ref: jax.Array,
        k_ref: jax.Array,
        v_ref: jax.Array,
        do_ref: jax.Array,
        l_ref: jax.Array,
        d_ref: jax.Array,
        seg_ref: jax.Array,
        sink_ref: jax.Array,
        dk_ref: jax.Array,
        dv_ref: jax.Array,
    ) -> None:
        kh_raw = k_ref[...]
        vh_raw = v_ref[...]
        kh = kh_raw.astype(jnp.bfloat16) if is_bf16 else kh_raw.astype(jnp.float32)
        vh = vh_raw.astype(jnp.bfloat16) if is_bf16 else vh_raw.astype(jnp.float32)
        k_block = pl.program_id(2)
        k_start = k_block * bk
        k_idx = k_start + jnp.arange(bk, dtype=jnp.int32)
        k_seg = seg_ref[pl.ds(k_start, bk)]
        k_sink = sink_ref[pl.ds(k_start, bk)]
        has_sink_in_block = jnp.max(k_sink) > 0
        q_blocks_total = seq_len // bq
        first_q_block = (k_start) // bq
        dk_acc = jnp.zeros((bk, head_dim), dtype=jnp.float32)
        dv_acc = jnp.zeros((bk, head_dim), dtype=jnp.float32)

        def _q_step(
            q_b: int,
            carry: tuple[jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array]:
            dk_prev, dv_prev = carry
            q_start = q_b * bq
            in_win_block = (q_start - (k_start + bk - 1)) < window_size

            def _compute() -> tuple[jax.Array, jax.Array]:
                if is_bf16:
                    qt = q_ref[pl.ds(q_start, bq), :].astype(jnp.bfloat16)
                    dot = do_ref[pl.ds(q_start, bq), :].astype(jnp.bfloat16)
                    scores = (
                        jnp.dot(qt, kh.T, preferred_element_type=jnp.float32) * scale
                    )
                    dp = jnp.dot(dot, vh.T, preferred_element_type=jnp.float32)
                else:
                    qt = q_ref[pl.ds(q_start, bq), :].astype(jnp.float32)
                    dot = do_ref[pl.ds(q_start, bq), :].astype(jnp.float32)
                    scores = (
                        jnp.dot(qt, kh.T, precision=jax.lax.Precision.HIGHEST) * scale
                    )
                    dp = jnp.dot(dot, vh.T, precision=jax.lax.Precision.HIGHEST)

                li = l_ref[pl.ds(q_start, bq)]
                di = d_ref[pl.ds(q_start, bq)]
                q_seg = seg_ref[pl.ds(q_start, bq)]
                q_idx = q_start + jnp.arange(bq, dtype=jnp.int32)
                same_seg = q_seg[:, None] == k_seg[None, :]
                causal = k_idx[None, :] <= q_idx[:, None]
                in_win = (q_idx[:, None] - k_idx[None, :]) < window_size
                tile_mask = same_seg & causal & (in_win | (k_sink[None, :] != 0))
                p_ij = jnp.where(tile_mask, jnp.exp(scores - li[:, None]), 0.0)
                ds = p_ij * (dp - di[:, None]) * scale
                if is_bf16:
                    dv_new = dv_prev + jnp.dot(
                        p_ij.astype(jnp.bfloat16).T,
                        dot,
                        preferred_element_type=jnp.float32,
                    )
                    dk_new = dk_prev + jnp.dot(
                        ds.astype(jnp.bfloat16).T,
                        qt,
                        preferred_element_type=jnp.float32,
                    )
                else:
                    dv_new = dv_prev + jnp.dot(p_ij.T, dot, precision=jax.lax.Precision.HIGHEST)
                    dk_new = dk_prev + jnp.dot(ds.T, qt, precision=jax.lax.Precision.HIGHEST)
                return dk_new, dv_new

            return jax.lax.cond(
                in_win_block | has_sink_in_block,
                lambda: _compute(),
                lambda: (dk_prev, dv_prev),
            )

        dk_fin, dv_fin = jax.lax.fori_loop(
            first_q_block,
            q_blocks_total,
            _q_step,
            (dk_acc, dv_acc),
        )
        dk_ref[...] = dk_fin.astype(dk_ref.dtype)
        dv_ref[...] = dv_fin.astype(dv_ref.dtype)

    spec_q_tile = pl.BlockSpec((None, None, bq, head_dim), lambda b, h, qi: (b, h, qi, 0))
    spec_kv_full = pl.BlockSpec((None, None, seq_len, head_dim), lambda b, h, _i: (b, h, 0, 0))
    spec_lse_tile = pl.BlockSpec((None, None, bq), lambda b, h, qi: (b, h, qi))
    spec_lse_full = pl.BlockSpec((None, None, seq_len), lambda b, h, _i: (b, h, 0))
    spec_meta = pl.BlockSpec((None, seq_len), lambda b, _h, _i: (b, 0))
    spec_k_tile = pl.BlockSpec((None, None, bk, head_dim), lambda b, h, ki: (b, h, ki, 0))

    dq = pl.pallas_call(
        _dq_kernel,
        out_shape=jax.ShapeDtypeStruct(q.shape, q.dtype),
        grid=(batch, heads, seq_len // bq),
        in_specs=(
            spec_q_tile,
            spec_kv_full,
            spec_kv_full,
            spec_q_tile,
            spec_lse_tile,
            spec_lse_tile,
            spec_meta,
            spec_meta,
        ),
        out_specs=spec_q_tile,
        compiler_params=cp,
        name="mnemos_window_sink_attn_dq",
    )(q, k, v, do, lse, delta, seg_id, sink_i32)

    dk, dv = pl.pallas_call(
        _dkv_kernel,
        out_shape=(
            jax.ShapeDtypeStruct(k.shape, k.dtype),
            jax.ShapeDtypeStruct(v.shape, v.dtype),
        ),
        grid=(batch, heads, seq_len // bk),
        in_specs=(
            spec_kv_full,
            spec_k_tile,
            spec_k_tile,
            spec_kv_full,
            spec_lse_full,
            spec_lse_full,
            spec_meta,
            spec_meta,
        ),
        out_specs=(spec_k_tile, spec_k_tile),
        compiler_params=cp,
        name="mnemos_window_sink_attn_dkv",
    )(q, k, v, do, lse, delta, seg_id, sink_i32)
    return dq, dk, dv


@partial(jax.custom_vjp, nondiff_argnums=(5, 6))
def _attention_pallas(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seg_id: jax.Array,
    is_doc_start: jax.Array,
    window_size: int,
    tier: KernelTier,
) -> jax.Array:
    out, _ = _attention_pallas_fwd_impl(q, k, v, seg_id, is_doc_start, window_size, tier)
    return out


def _attention_pallas_vjp_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    seg_id: jax.Array,
    is_doc_start: jax.Array,
    window_size: int,
    tier: KernelTier,
) -> tuple[jax.Array, tuple[jax.Array, ...]]:
    out, lse = _attention_pallas_fwd_impl(q, k, v, seg_id, is_doc_start, window_size, tier)
    return out, (q, k, v, out, lse, seg_id, is_doc_start)


def _attention_pallas_vjp_bwd(
    window_size: int,
    tier: KernelTier,
    residuals: tuple[jax.Array, ...],
    do: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, None, None]:
    q, k, v, out, lse, seg_id, is_doc_start = residuals
    dq, dk, dv = _attention_pallas_bwd_impl(
        q, k, v, out, lse, do, seg_id, is_doc_start, window_size, tier
    )
    return dq, dk, dv, None, None


_attention_pallas.defvjp(_attention_pallas_vjp_fwd, _attention_pallas_vjp_bwd)


@partial(
    jax.jit,
    static_argnames=("window_size", "use_rope", "rope_base", "rms_norm_eps", "backend", "device_spec"),
)
def window_sink_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    window_size: int = 512,
    reset_mask: jax.Array | None = None,
    use_rope: bool = False,
    rope_base: float = 10_000.0,
    rms_norm_eps: float = 1e-6,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> jax.Array:
    """NoPE (or optional RoPE) sliding-window + doc-start sink-0 attention."""
    if window_size < 1:
        raise ValueError(f"window_size must be >= 1, got {window_size}")
    batch, _, seq_len, head_dim = q.shape
    spec = detect_device() if device_spec is None else device_spec
    tier = resolve_kernel_tier(backend, spec)

    qn, kn = qk_norm(q, k, eps=rms_norm_eps)
    is_doc_start, seg_id, doc_pos = build_doc_metadata(
        seq_len=seq_len,
        reset_mask=reset_mask,
        batch_size=batch,
    )
    if use_rope:
        qn = apply_rope(qn, doc_pos, base=rope_base)
        kn = apply_rope(kn, doc_pos, base=rope_base)

    bq, _ = _attn_block_sizes(seq_len, head_dim, tier)
    can_pallas = (
        tier in ("mosaic", "triton")
        and q.dtype != jnp.float64
        and head_dim in (16, 32, 64, 128)
        and seq_len >= 32
        and bq > 0
        and seq_len % bq == 0
    )
    if can_pallas:
        return _attention_pallas(qn, kn, v, seg_id, is_doc_start, window_size, tier)

    mask, _ = build_window_sink_mask(
        seq_len=seq_len,
        window_size=window_size,
        reset_mask=reset_mask,
        batch_size=batch,
    )
    return _attention_xla(qn, kn, v, mask, spec=spec)


class WindowKVCache(eqx.Module):
    """Fixed-size ``O(1)`` circular ring + dedicated sink-0 KV cache for streaming decode."""

    sink_k: jax.Array
    sink_v: jax.Array
    ring_k: jax.Array
    ring_v: jax.Array
    ring_pos: jax.Array
    write_ptr: jax.Array
    doc_len: jax.Array
    has_sink: jax.Array
    window_size: int = eqx.field(static=True)

    @classmethod
    def init(
        cls,
        batch_size: int,
        n_heads: int,
        window_size: int,
        head_dim: int,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> WindowKVCache:
        """Allocate a zeroed fixed-shape ``WindowKVCache``."""
        if window_size < 1:
            raise ValueError(f"window_size must be >= 1, got {window_size}")
        resolved_dtype = jnp.dtype(dtype)
        return cls(
            sink_k=jnp.zeros((batch_size, n_heads, 1, head_dim), dtype=resolved_dtype),
            sink_v=jnp.zeros((batch_size, n_heads, 1, head_dim), dtype=resolved_dtype),
            ring_k=jnp.zeros((batch_size, n_heads, window_size, head_dim), dtype=resolved_dtype),
            ring_v=jnp.zeros((batch_size, n_heads, window_size, head_dim), dtype=resolved_dtype),
            ring_pos=jnp.full((batch_size, window_size), -1, dtype=jnp.int32),
            write_ptr=jnp.zeros((batch_size,), dtype=jnp.int32),
            doc_len=jnp.zeros((batch_size,), dtype=jnp.int32),
            has_sink=jnp.zeros((batch_size,), dtype=jnp.bool_),
            window_size=window_size,
        )


@partial(jax.jit, static_argnames=("use_rope", "rope_base", "rms_norm_eps"))
def window_sink_attention_decode_step(
    q_t: jax.Array,
    k_t: jax.Array,
    v_t: jax.Array,
    cache: WindowKVCache,
    *,
    reset_mask: jax.Array | None = None,
    use_rope: bool = False,
    rope_base: float = 10_000.0,
    rms_norm_eps: float = 1e-6,
) -> tuple[jax.Array, WindowKVCache]:
    """Single-token ``T=1`` streaming decode step matching ``window_sink_attention``."""
    batch, _, seq_t, head_dim = q_t.shape
    if seq_t != 1:
        raise ValueError(f"Expected T=1 for decode step, got shape {q_t.shape}")

    if reset_mask is None:
        rst = jnp.zeros((batch,), dtype=jnp.bool_)
    else:
        if reset_mask.shape != (batch,):
            raise ValueError(f"reset_mask must have shape {(batch,)}, got {reset_mask.shape}")
        rst = reset_mask.astype(jnp.bool_)

    keep_4d = (~rst)[:, None, None, None].astype(cache.sink_k.dtype)
    sink_k = cache.sink_k * keep_4d
    sink_v = cache.sink_v * keep_4d
    ring_k = cache.ring_k * keep_4d
    ring_v = cache.ring_v * keep_4d
    ring_pos = jnp.where(rst[:, None], -1, cache.ring_pos)
    write_ptr = jnp.where(rst, 0, cache.write_ptr)
    pos = jnp.where(rst, 0, cache.doc_len)
    has_sink = jnp.where(rst, False, cache.has_sink)

    qn, kn = qk_norm(q_t, k_t, eps=rms_norm_eps)
    if use_rope:
        pos_2d = pos[:, None]
        qn = apply_rope(qn, pos_2d, base=rope_base)
        kn = apply_rope(kn, pos_2d, base=rope_base)

    is_sink_step = pos == 0
    sink_k = jnp.where(is_sink_step[:, None, None, None], kn, sink_k)
    sink_v = jnp.where(is_sink_step[:, None, None, None], v_t, sink_v)
    has_sink = has_sink | is_sink_step

    batch_idx = jnp.arange(batch, dtype=jnp.int32)
    should_ring_write = ~is_sink_step
    old_rk = ring_k[batch_idx, :, write_ptr, :]
    old_rv = ring_v[batch_idx, :, write_ptr, :]
    new_rk = jnp.where(should_ring_write[:, None, None], kn[:, :, 0, :], old_rk)
    new_rv = jnp.where(should_ring_write[:, None, None], v_t[:, :, 0, :], old_rv)
    ring_k = ring_k.at[batch_idx, :, write_ptr, :].set(new_rk)
    ring_v = ring_v.at[batch_idx, :, write_ptr, :].set(new_rv)

    old_rp = ring_pos[batch_idx, write_ptr]
    new_rp = jnp.where(should_ring_write, pos, old_rp)
    ring_pos = ring_pos.at[batch_idx, write_ptr].set(new_rp)
    write_ptr = jnp.where(
        should_ring_write,
        (write_ptr + 1) % cache.window_size,
        write_ptr,
    )

    all_k = jnp.concatenate([sink_k, ring_k], axis=2)
    all_v = jnp.concatenate([sink_v, ring_v], axis=2)

    ring_valid = (ring_pos >= 0) & ((pos[:, None] - ring_pos) < cache.window_size)
    valid_mask = jnp.concatenate([has_sink[:, None], ring_valid], axis=1)

    acc_dtype = jnp.dtype(jnp.float64) if q_t.dtype == jnp.float64 else jnp.dtype(jnp.float32)
    scale = jnp.asarray(1.0 / math.sqrt(head_dim), dtype=acc_dtype)
    scores = (
        jnp.einsum(
            "bhqd,bhkd->bhqk",
            qn.astype(acc_dtype),
            all_k.astype(acc_dtype),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale
    )
    scores = jnp.where(
        valid_mask[:, None, None, :],
        scores,
        jnp.asarray(-1e30, dtype=acc_dtype),
    )
    probs = jax.nn.softmax(scores, axis=-1)
    out = jnp.einsum(
        "bhqk,bhkd->bhqd",
        probs,
        all_v.astype(acc_dtype),
        precision=jax.lax.Precision.HIGHEST,
    ).astype(q_t.dtype)

    next_cache = WindowKVCache(
        sink_k=sink_k,
        sink_v=sink_v,
        ring_k=ring_k,
        ring_v=ring_v,
        ring_pos=ring_pos,
        write_ptr=write_ptr,
        doc_len=pos + 1,
        has_sink=has_sink,
        window_size=cache.window_size,
    )
    return out, next_cache


@partial(
    jax.jit,
    static_argnames=(
        "is_fresh_cache",
        "use_rope",
        "rope_base",
        "rms_norm_eps",
        "backend",
        "device_spec",
    ),
)
def window_sink_attention_prefill(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    cache: WindowKVCache,
    *,
    reset_mask: jax.Array | None = None,
    is_fresh_cache: bool = True,
    use_rope: bool = False,
    rope_base: float = 10_000.0,
    rms_norm_eps: float = 1e-6,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> tuple[jax.Array, WindowKVCache]:
    """Parallel prefill (when ``is_fresh_cache=True``) or scan over decode steps."""
    batch, _, seq_len, _ = q.shape
    if seq_len == 0:
        return q, cache
    if not is_fresh_cache or seq_len == 1:
        rst_seq = (
            jnp.zeros((batch, seq_len), dtype=jnp.bool_)
            if reset_mask is None
            else reset_mask.astype(jnp.bool_)
        )

        # Fold via lax.scan after swapping seq_len axis to axis 0.
        def _scan_body(
            cur_cache: WindowKVCache,
            inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[WindowKVCache, jax.Array]:
            qt, kt, vt, rt = inputs
            out_t, next_c = window_sink_attention_decode_step(
                qt[:, :, None, :],
                kt[:, :, None, :],
                vt[:, :, None, :],
                cur_cache,
                reset_mask=rt,
                use_rope=use_rope,
                rope_base=rope_base,
                rms_norm_eps=rms_norm_eps,
            )
            return next_c, out_t[:, :, 0, :]

        next_cache, out_seq = jax.lax.scan(
            _scan_body,
            cache,
            (
                jnp.moveaxis(q, 2, 0),
                jnp.moveaxis(k, 2, 0),
                jnp.moveaxis(v, 2, 0),
                jnp.moveaxis(rst_seq, 1, 0),
            ),
        )
        return jnp.moveaxis(out_seq, 0, 2), next_cache

    out = window_sink_attention(
        q,
        k,
        v,
        window_size=cache.window_size,
        reset_mask=reset_mask,
        use_rope=use_rope,
        rope_base=rope_base,
        rms_norm_eps=rms_norm_eps,
        backend=backend,
        device_spec=device_spec,
    )
    qn, kn = qk_norm(q, k, eps=rms_norm_eps)
    is_doc_start, seg_id, doc_pos = build_doc_metadata(
        seq_len=seq_len,
        reset_mask=reset_mask,
        batch_size=batch,
    )
    if use_rope:
        _ = qn
        kn = apply_rope(kn, doc_pos, base=rope_base)

    in_last_seg = seg_id == seg_id[:, -1:]
    pos_grid = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    sink_idx = jnp.argmax(jnp.where(is_doc_start & in_last_seg, pos_grid, -1), axis=1)
    batch_idx = jnp.arange(batch, dtype=jnp.int32)
    sink_k = kn[batch_idx, :, sink_idx, :][:, :, None, :].astype(cache.sink_k.dtype)
    sink_v = v[batch_idx, :, sink_idx, :][:, :, None, :].astype(cache.sink_v.dtype)

    doc_len_last = doc_pos[:, -1] + 1
    n_ring = doc_len_last - 1
    newest_offset = n_ring - 1
    w_len = cache.window_size
    slots = jnp.arange(w_len, dtype=jnp.int32)[None, :]
    offsets = newest_offset[:, None] - ((newest_offset[:, None] - slots) % w_len)
    valid_slot = offsets >= 0
    token_idx = jnp.clip(sink_idx[:, None] + 1 + offsets, 0, seq_len - 1)

    gathered_k = kn[batch_idx[:, None], :, token_idx, :].swapaxes(1, 2)
    gathered_v = v[batch_idx[:, None], :, token_idx, :].swapaxes(1, 2)
    ring_k = jnp.where(valid_slot[:, None, :, None], gathered_k, 0).astype(cache.ring_k.dtype)
    ring_v = jnp.where(valid_slot[:, None, :, None], gathered_v, 0).astype(cache.ring_v.dtype)
    ring_pos = jnp.where(valid_slot, 1 + offsets, -1).astype(jnp.int32)
    write_ptr = (n_ring % w_len).astype(jnp.int32)
    has_sink = jnp.ones((batch,), dtype=jnp.bool_)

    next_cache = WindowKVCache(
        sink_k=sink_k,
        sink_v=sink_v,
        ring_k=ring_k,
        ring_v=ring_v,
        ring_pos=ring_pos,
        write_ptr=write_ptr,
        doc_len=doc_len_last.astype(jnp.int32),
        has_sink=has_sink,
        window_size=w_len,
    )
    return out, next_cache
