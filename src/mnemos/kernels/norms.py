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


def _accum_dtype(dtype: jnp.dtype) -> jnp.dtype:
    return jnp.dtype(jnp.float64) if dtype == jnp.float64 else jnp.dtype(jnp.float32)


def rms_norm(
    x: jax.Array,
    weight: jax.Array | None = None,
    eps: float = 1e-6,
) -> jax.Array:
    """Apply RMSNorm along the trailing axis with float32/float64 accumulation."""
    orig_dtype = x.dtype
    acc_dtype = _accum_dtype(orig_dtype)
    x_acc = x.astype(acc_dtype)
    mean_sq = jnp.mean(jnp.square(x_acc), axis=-1, keepdims=True)
    inv_rms = jax.lax.rsqrt(mean_sq + jnp.asarray(eps, dtype=acc_dtype))
    normed = x_acc * inv_rms
    if weight is not None:
        normed = normed * weight.astype(acc_dtype)
    return normed.astype(orig_dtype)


def _rms_norm_gated_xla(
    x: jax.Array,
    gate: jax.Array,
    weight: jax.Array | None,
    eps: float,
) -> jax.Array:
    orig_dtype = x.dtype
    acc_dtype = _accum_dtype(orig_dtype)
    x_acc = x.astype(acc_dtype)
    mean_sq = jnp.mean(jnp.square(x_acc), axis=-1, keepdims=True)
    inv_rms = jax.lax.rsqrt(mean_sq + jnp.asarray(eps, dtype=acc_dtype))
    normed = x_acc * inv_rms
    if weight is not None:
        normed = normed * weight.astype(acc_dtype)
    g_acc = gate.astype(acc_dtype)
    silu_g = g_acc * jax.nn.sigmoid(g_acc)
    return (normed * silu_g).astype(orig_dtype)


def _rms_norm_gated_pallas_fwd_only(
    x2d: jax.Array,
    g2d: jax.Array,
    w1d: jax.Array,
    eps: float,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array]:
    n_rows, d_dim = x2d.shape
    bn = 16 if d_dim <= 256 else 8
    pad_n = (-n_rows) % bn
    if pad_n > 0:
        x_pad = jnp.pad(x2d, ((0, pad_n), (0, 0)))
        g_pad = jnp.pad(g2d, ((0, pad_n), (0, 0)))
    else:
        x_pad = x2d
        g_pad = g2d
    n_tot = x_pad.shape[0]
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    def _ker(
        x_ref: jax.Array,
        g_ref: jax.Array,
        w_ref: jax.Array,
        o_ref: jax.Array,
        r_ref: jax.Array,
    ) -> None:
        x_t = x_ref[...].astype(jnp.float32)
        g_t = g_ref[...].astype(jnp.float32)
        w_t = w_ref[...].astype(jnp.float32)
        ms = jnp.mean(jnp.square(x_t), axis=-1, keepdims=True)
        inv_rms = jax.lax.rsqrt(ms + eps)
        silu_g = g_t * jax.nn.sigmoid(g_t)
        o_ref[...] = (x_t * inv_rms * w_t[None, :] * silu_g).astype(o_ref.dtype)
        r_ref[...] = inv_rms[:, 0]

    out_pad, inv_rms_pad = pl.pallas_call(
        _ker,
        out_shape=(
            jax.ShapeDtypeStruct(x_pad.shape, x2d.dtype),
            jax.ShapeDtypeStruct((n_tot,), jnp.float32),
        ),
        grid=(n_tot // bn,),
        in_specs=[
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((d_dim,), lambda _: (0,)),
        ],
        out_specs=[
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn,), lambda i: (i,)),
        ],
        compiler_params=cp,
        name="mnemos_rms_norm_gated_fwd",
    )(x_pad, g_pad, w1d)
    return out_pad[:n_rows], inv_rms_pad[:n_rows]


def _rms_norm_gated_pallas_bwd_impl(
    x2d: jax.Array,
    g2d: jax.Array,
    w1d: jax.Array,
    inv_rms: jax.Array,
    dy2d: jax.Array,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    n_rows, d_dim = x2d.shape
    bn = 16 if d_dim <= 256 else 8
    pad_n = (-n_rows) % bn
    if pad_n > 0:
        x_pad = jnp.pad(x2d, ((0, pad_n), (0, 0)))
        g_pad = jnp.pad(g2d, ((0, pad_n), (0, 0)))
        r_pad = jnp.pad(inv_rms, ((0, pad_n),))
        dy_pad = jnp.pad(dy2d, ((0, pad_n), (0, 0)))
    else:
        x_pad, g_pad, r_pad, dy_pad = x2d, g2d, inv_rms, dy2d
    n_tot = x_pad.shape[0]
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    def _bwd_ker(
        x_ref: jax.Array,
        g_ref: jax.Array,
        w_ref: jax.Array,
        r_ref: jax.Array,
        dy_ref: jax.Array,
        dx_ref: jax.Array,
        dg_ref: jax.Array,
        dw_part_ref: jax.Array,
    ) -> None:
        x_t = x_ref[...].astype(jnp.float32)
        g_t = g_ref[...].astype(jnp.float32)
        w_t = w_ref[...].astype(jnp.float32)[None, :]
        r_t = r_ref[...][:, None]
        dy_t = dy_ref[...].astype(jnp.float32)

        x_hat = x_t * r_t
        sig_g = jax.nn.sigmoid(g_t)
        silu_g = g_t * sig_g
        dsilu_g = sig_g * (1.0 + g_t * (1.0 - sig_g))

        dy_w_silu = dy_t * w_t * silu_g
        dot_mean = jnp.mean(dy_w_silu * x_hat, axis=-1, keepdims=True)
        dx_t = r_t * (dy_w_silu - x_hat * dot_mean)
        dg_t = dy_t * x_hat * w_t * dsilu_g
        dw_row = dy_t * x_hat * silu_g

        dx_ref[...] = dx_t.astype(dx_ref.dtype)
        dg_ref[...] = dg_t.astype(dg_ref.dtype)
        dw_part_ref[...] = dw_row.astype(dw_part_ref.dtype)

    dx_pad, dg_pad, dw_rows_pad = pl.pallas_call(
        _bwd_ker,
        out_shape=(
            jax.ShapeDtypeStruct(x_pad.shape, x2d.dtype),
            jax.ShapeDtypeStruct(g_pad.shape, g2d.dtype),
            jax.ShapeDtypeStruct(x_pad.shape, jnp.float32),
        ),
        grid=(n_tot // bn,),
        in_specs=[
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((d_dim,), lambda _: (0,)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
        ],
        out_specs=[
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
        ],
        compiler_params=cp,
        name="mnemos_rms_norm_gated_bwd",
    )(x_pad, g_pad, w1d, r_pad, dy_pad)
    dw = jnp.sum(dw_rows_pad[:n_rows], axis=0).astype(w1d.dtype)
    return dx_pad[:n_rows], dg_pad[:n_rows], dw


@partial(jax.custom_vjp, nondiff_argnums=(3, 4))
def _rms_norm_gated_pallas(
    x2d: jax.Array,
    g2d: jax.Array,
    w1d: jax.Array,
    eps: float,
    tier: KernelTier,
) -> jax.Array:
    out, _ = _rms_norm_gated_pallas_fwd_only(x2d, g2d, w1d, eps, tier)
    return out


def _rms_norm_gated_vjp_fwd(
    x2d: jax.Array,
    g2d: jax.Array,
    w1d: jax.Array,
    eps: float,
    tier: KernelTier,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    out, inv_rms = _rms_norm_gated_pallas_fwd_only(x2d, g2d, w1d, eps, tier)
    return out, (x2d, g2d, w1d, inv_rms)


def _rms_norm_gated_vjp_bwd(
    eps: float,
    tier: KernelTier,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    dy2d: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    del eps
    x2d, g2d, w1d, inv_rms = residuals
    return _rms_norm_gated_pallas_bwd_impl(x2d, g2d, w1d, inv_rms, dy2d, tier)


_rms_norm_gated_pallas.defvjp(_rms_norm_gated_vjp_fwd, _rms_norm_gated_vjp_bwd)


def rms_norm_gated(
    x: jax.Array,
    gate: jax.Array,
    weight: jax.Array | None = None,
    eps: float = 1e-6,
    *,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> jax.Array:
    """Fused RMSNorm + SiLU output gate ``rms_norm(x, weight, eps) * silu(gate)``."""
    spec = detect_device() if device_spec is None else device_spec
    tier = resolve_kernel_tier(backend, spec)
    d_dim = x.shape[-1]
    n_rows = int(x.size // max(1, d_dim))
    can_pallas = (
        (tier == "mosaic" or (tier == "triton" and backend == "pallas"))
        and x.dtype != jnp.float64
        and weight is not None
        and weight.ndim == 1
        and d_dim in (16, 32, 64, 128, 256, 512)
        and n_rows >= 16
    )
    if can_pallas and weight is not None:
        w1d = weight.astype(x.dtype)
        out2d = _rms_norm_gated_pallas(
            x.reshape(n_rows, d_dim),
            gate.astype(x.dtype).reshape(n_rows, d_dim),
            w1d,
            eps,
            tier,
        )
        return out2d.reshape(x.shape)
    return _rms_norm_gated_xla(x, gate, weight, eps)


def add_rms_norm(
    x: jax.Array,
    residual: jax.Array,
    weight: jax.Array | None = None,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Fused residual addition followed by RMSNorm, returning ``(normed, updated_residual)``."""
    acc_dtype = (
        jnp.dtype(jnp.float64)
        if (x.dtype == jnp.float64 or residual.dtype == jnp.float64)
        else jnp.dtype(jnp.float32)
    )
    updated_residual = (x.astype(acc_dtype) + residual.astype(acc_dtype)).astype(x.dtype)
    normed = rms_norm(updated_residual, weight=weight, eps=eps)
    return normed, updated_residual


def qk_norm(
    q: jax.Array,
    k: jax.Array,
    eps: float = 1e-6,
) -> tuple[jax.Array, jax.Array]:
    """Parameter-free RMSNorm applied independently to Q and K heads."""
    return rms_norm(q, weight=None, eps=eps), rms_norm(k, weight=None, eps=eps)
