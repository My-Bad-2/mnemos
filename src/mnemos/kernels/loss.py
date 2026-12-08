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

from functools import partial
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mnemos.device import detect_device
from mnemos.kernels.dispatch import KernelTier, resolve_kernel_tier, triton_compiler_params

if TYPE_CHECKING:
    from mnemos.config.engine import KernelBackend
    from mnemos.device import DeviceSpec


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def _fused_ce_z_xla(
    logits2d: jax.Array,
    targets1d: jax.Array,
    weights1d: jax.Array,
    z_loss_weight: float,
    acc_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    logits_acc = logits2d.astype(acc_dtype)
    active = weights1d > jnp.asarray(0.0, dtype=acc_dtype)
    safe_logits = jnp.where(active[:, None], logits_acc, jnp.asarray(0.0, dtype=acc_dtype))
    safe_targets = jnp.where(active, targets1d, 0)

    lse = jax.scipy.special.logsumexp(safe_logits, axis=-1)
    t_logits = jnp.take_along_axis(safe_logits, safe_targets[:, None], axis=-1)[:, 0]

    ce_tok = jnp.where(active, lse - t_logits, jnp.asarray(0.0, dtype=acc_dtype))
    z_tok = jnp.where(active, jnp.square(lse), jnp.asarray(0.0, dtype=acc_dtype))
    weight_sum = jnp.sum(weights1d)
    denom = jnp.maximum(weight_sum, jnp.asarray(1.0, dtype=acc_dtype))
    ce_mean = jnp.sum(ce_tok * weights1d) / denom
    z_mean = jnp.sum(z_tok * weights1d) / denom
    _ = z_loss_weight
    return ce_mean, z_mean, weight_sum


def _fused_ce_z_pallas_fwd_only(
    logits2d: jax.Array,
    targets1d: jax.Array,
    weights1d: jax.Array,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    n_rows, vocab = logits2d.shape
    v_pad = _next_pow2(vocab)
    bn = 16
    pad_n = (-n_rows) % bn
    pad_v = v_pad - vocab

    lg_pad = jnp.pad(logits2d, ((0, pad_n), (0, pad_v))) if (pad_n > 0 or pad_v > 0) else logits2d
    tgt_pad = jnp.pad(targets1d, ((0, pad_n),)) if pad_n > 0 else targets1d
    wt_pad = jnp.pad(weights1d, ((0, pad_n),)) if pad_n > 0 else weights1d
    n_tot = lg_pad.shape[0]
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    def _ker(
        lg_ref: jax.Array,
        tgt_ref: jax.Array,
        wt_ref: jax.Array,
        ce_ref: jax.Array,
        z_ref: jax.Array,
        lse_ref: jax.Array,
    ) -> None:
        lg = lg_ref[...].astype(jnp.float32)
        v_idx = jnp.arange(v_pad, dtype=jnp.int32)[None, :]
        valid_v = v_idx < vocab
        lg_masked = jnp.where(valid_v, lg, -1e30)
        m_row = jnp.max(lg_masked, axis=-1, keepdims=True)
        exp_l = jnp.where(valid_v, jnp.exp(lg_masked - m_row), 0.0)
        lse = m_row[:, 0] + jnp.log(jnp.sum(exp_l, axis=-1))

        tgt = tgt_ref[...].astype(jnp.int32)
        t_logits = jnp.sum(jnp.where(v_idx == tgt[:, None], lg, 0.0), axis=-1)
        wt = wt_ref[...].astype(jnp.float32)
        active = wt > 0.0
        ce_ref[...] = jnp.where(active, (lse - t_logits) * wt, 0.0)
        z_ref[...] = jnp.where(active, jnp.square(lse) * wt, 0.0)
        lse_ref[...] = jnp.where(active, lse, 0.0)

    ce_pad, z_pad, lse_pad = pl.pallas_call(
        _ker,
        out_shape=(
            jax.ShapeDtypeStruct((n_tot,), jnp.float32),
            jax.ShapeDtypeStruct((n_tot,), jnp.float32),
            jax.ShapeDtypeStruct((n_tot,), jnp.float32),
        ),
        grid=(n_tot // bn,),
        in_specs=[
            pl.BlockSpec((bn, v_pad), lambda i: (i, 0)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn,), lambda i: (i,)),
        ],
        out_specs=[
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn,), lambda i: (i,)),
        ],
        compiler_params=cp,
        name="mnemos_fused_ce_z_fwd",
    )(lg_pad, tgt_pad, wt_pad)
    return ce_pad[:n_rows], z_pad[:n_rows], lse_pad[:n_rows], lg_pad


def _fused_ce_z_pallas_bwd_impl(
    lg_pad: jax.Array,
    targets1d: jax.Array,
    weights1d: jax.Array,
    lse1d: jax.Array,
    dce_mean: jax.Array,
    dz_mean: jax.Array,
    n_rows: int,
    vocab: int,
    tier: KernelTier,
) -> jax.Array:
    bn = 16
    pad_n = (-n_rows) % bn
    n_tot, v_pad = lg_pad.shape
    tgt_pad = jnp.pad(targets1d, ((0, pad_n),)) if pad_n > 0 else targets1d
    wt_pad = jnp.pad(weights1d, ((0, pad_n),)) if pad_n > 0 else weights1d
    lse_pad = jnp.pad(lse1d, ((0, pad_n),)) if pad_n > 0 else lse1d

    weight_sum = jnp.sum(weights1d.astype(jnp.float32))
    denom = jnp.maximum(weight_sum, jnp.asarray(1.0, dtype=jnp.float32))
    dce_scale = dce_mean.astype(jnp.float32) / denom
    dz_scale = dz_mean.astype(jnp.float32) / denom
    dce_vec = jnp.full((bn,), dce_scale, dtype=jnp.float32)
    dz_vec = jnp.full((bn,), dz_scale, dtype=jnp.float32)
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    def _bwd_ker(
        lg_ref: jax.Array,
        tgt_ref: jax.Array,
        wt_ref: jax.Array,
        lse_ref: jax.Array,
        dce_ref: jax.Array,
        dz_ref: jax.Array,
        dlg_ref: jax.Array,
    ) -> None:
        lg = lg_ref[...].astype(jnp.float32)
        tgt = tgt_ref[...].astype(jnp.int32)
        wt = wt_ref[...].astype(jnp.float32)
        lse = lse_ref[...].astype(jnp.float32)
        dce_sc = dce_ref[...][:, None]
        dz_sc = dz_ref[...][:, None]
        v_idx = jnp.arange(v_pad, dtype=jnp.int32)[None, :]
        valid_v = v_idx < vocab
        probs = jnp.where(valid_v, jnp.exp(lg - lse[:, None]), 0.0)
        one_hot_t = (v_idx == tgt[:, None]).astype(jnp.float32)
        active = (wt > 0.0).astype(jnp.float32) * wt
        row_scale = active[:, None]
        grad_ce = (probs - one_hot_t) * (dce_sc * row_scale)
        grad_z = probs * ((2.0 * lse)[:, None] * dz_sc * row_scale)
        dlg_ref[...] = jnp.where(valid_v, grad_ce + grad_z, 0.0).astype(dlg_ref.dtype)

    dlg_pad = pl.pallas_call(
        _bwd_ker,
        out_shape=jax.ShapeDtypeStruct(lg_pad.shape, jnp.float32),
        grid=(n_tot // bn,),
        in_specs=[
            pl.BlockSpec((bn, v_pad), lambda i: (i, 0)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn,), lambda _i: (0,)),
            pl.BlockSpec((bn,), lambda _i: (0,)),
        ],
        out_specs=pl.BlockSpec((bn, v_pad), lambda i: (i, 0)),
        compiler_params=cp,
        name="mnemos_fused_ce_z_bwd",
    )(lg_pad, tgt_pad, wt_pad, lse_pad, dce_vec, dz_vec)
    return dlg_pad[:n_rows, :vocab]


@partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5))
def _fused_ce_z_pallas_exact(
    logits2d: jax.Array,
    targets1d: jax.Array,
    weights1d: jax.Array,
    orig_dtype: jnp.dtype,
    vocab: int,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    del orig_dtype, vocab
    ce_tok, z_tok, _, _ = _fused_ce_z_pallas_fwd_only(logits2d, targets1d, weights1d, tier)
    weight_sum = jnp.sum(weights1d.astype(jnp.float32))
    denom = jnp.maximum(weight_sum, jnp.asarray(1.0, dtype=jnp.float32))
    return jnp.sum(ce_tok) / denom, jnp.sum(z_tok) / denom, weight_sum


def _fused_ce_z_exact_fwd(
    logits2d: jax.Array,
    targets1d: jax.Array,
    weights1d: jax.Array,
    orig_dtype: jnp.dtype,
    vocab: int,
    tier: KernelTier,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    del orig_dtype, vocab
    ce_tok, z_tok, lse, lg_pad = _fused_ce_z_pallas_fwd_only(
        logits2d, targets1d, weights1d, tier
    )
    weight_sum = jnp.sum(weights1d.astype(jnp.float32))
    denom = jnp.maximum(weight_sum, jnp.asarray(1.0, dtype=jnp.float32))
    out = (jnp.sum(ce_tok) / denom, jnp.sum(z_tok) / denom, weight_sum)
    return out, (lg_pad, targets1d, weights1d, lse)


def _fused_ce_z_exact_bwd(
    orig_dtype: jnp.dtype,
    vocab: int,
    tier: KernelTier,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    cotangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, None, None]:
    lg_pad, targets1d, weights1d, lse = residuals
    dce, dz, _ = cotangents
    n_rows = targets1d.shape[0]
    dlg = _fused_ce_z_pallas_bwd_impl(
        lg_pad, targets1d, weights1d, lse, dce, dz, n_rows, vocab, tier
    )
    return dlg.astype(orig_dtype), None, None


_fused_ce_z_pallas_exact.defvjp(_fused_ce_z_exact_fwd, _fused_ce_z_exact_bwd)


def fused_ce_z_loss(
    logits: jax.Array,
    targets: jax.Array,
    token_weights: jax.Array,
    *,
    z_loss_weight: float = 1e-4,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(ce_mean, z_mean, weight_sum)`` with fused Pallas SRAM softmax/grad."""
    vocab = logits.shape[-1]
    n_rows = int(logits.size // max(1, vocab))
    logits2d = logits.reshape(n_rows, vocab)
    targets1d = targets.reshape(n_rows).astype(jnp.int32)
    weights1d = token_weights.reshape(n_rows)

    spec = detect_device() if device_spec is None else device_spec
    tier = resolve_kernel_tier(backend, spec)
    acc_dtype = (
        jnp.dtype(jnp.float64) if logits.dtype == jnp.float64 else jnp.dtype(jnp.float32)
    )
    can_pallas = (
        (tier == "mosaic" or (tier == "triton" and backend == "pallas"))
        and logits.dtype != jnp.float64
        and 1 <= vocab <= 512
        and n_rows >= 16
    )
    if can_pallas:
        return _fused_ce_z_pallas_exact(
            logits2d,
            targets1d,
            weights1d.astype(jnp.float32),
            logits.dtype,
            vocab,
            tier,
        )
    return _fused_ce_z_xla(logits2d, targets1d, weights1d.astype(acc_dtype), z_loss_weight, acc_dtype)
