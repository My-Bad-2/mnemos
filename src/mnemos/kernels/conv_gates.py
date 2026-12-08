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

ConvState = tuple[jax.Array, jax.Array]


def _acc_dtype(dtype: jnp.dtype) -> jnp.dtype:
    return jnp.dtype(jnp.float64) if dtype == jnp.float64 else jnp.dtype(jnp.float32)


def _compute_doc_pos(
    reset_mask: jax.Array | None,
    prev_doc_len: jax.Array,
    batch_size: int,
    seq_len: int,
) -> jax.Array:
    if reset_mask is None:
        is_rst = jnp.zeros((batch_size, seq_len), dtype=jnp.bool_)
    else:
        if reset_mask.shape != (batch_size, seq_len):
            raise ValueError(
                f"reset_mask must have shape {(batch_size, seq_len)}, got {reset_mask.shape}"
            )
        is_rst = reset_mask.astype(jnp.bool_)

    if seq_len == 1:
        return jnp.where(is_rst[:, 0], jnp.asarray(0, dtype=jnp.int32), prev_doc_len)[:, None]

    pos = jnp.arange(seq_len, dtype=jnp.int32)[None, :]
    reset_pos = jnp.where(is_rst, pos, -1)
    last_reset = jax.lax.associative_scan(jnp.maximum, reset_pos, axis=-1)
    return jnp.where(last_reset >= 0, pos - last_reset, prev_doc_len[:, None] + pos)


def _l2_norm_xla(x: jax.Array, eps: float) -> jax.Array:
    acc_dtype = _acc_dtype(x.dtype)
    x_acc = x.astype(acc_dtype)
    sq_sum = jnp.sum(jnp.square(x_acc), axis=-1, keepdims=True)
    return (x_acc * jax.lax.rsqrt(sq_sum + jnp.asarray(eps, dtype=acc_dtype))).astype(x.dtype)


def _l2_norm_pallas_fwd_only(
    x2d: jax.Array,
    eps: float,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array]:
    n_rows, d_dim = x2d.shape
    bn = 16 if d_dim <= 256 else 8
    pad_n = (-n_rows) % bn
    x_pad = jnp.pad(x2d, ((0, pad_n), (0, 0))) if pad_n > 0 else x2d
    n_tot = x_pad.shape[0]
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    def _ker(x_ref: jax.Array, o_ref: jax.Array, r_ref: jax.Array) -> None:
        x_t = x_ref[...].astype(jnp.float32)
        sq = jnp.sum(jnp.square(x_t), axis=-1, keepdims=True)
        inv = jax.lax.rsqrt(sq + eps)
        o_ref[...] = (x_t * inv).astype(o_ref.dtype)
        r_ref[...] = inv[:, 0]

    out_pad, inv_pad = pl.pallas_call(
        _ker,
        out_shape=(
            jax.ShapeDtypeStruct(x_pad.shape, x2d.dtype),
            jax.ShapeDtypeStruct((n_tot,), jnp.float32),
        ),
        grid=(n_tot // bn,),
        in_specs=[pl.BlockSpec((bn, d_dim), lambda i: (i, 0))],
        out_specs=[
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn,), lambda i: (i,)),
        ],
        compiler_params=cp,
        name="mnemos_l2_norm_fwd",
    )(x_pad)
    return out_pad[:n_rows], inv_pad[:n_rows]


def _l2_norm_pallas_bwd_impl(
    x2d: jax.Array,
    inv_norm: jax.Array,
    dy2d: jax.Array,
    tier: KernelTier,
) -> jax.Array:
    n_rows, d_dim = x2d.shape
    bn = 16 if d_dim <= 256 else 8
    pad_n = (-n_rows) % bn
    if pad_n > 0:
        x_pad = jnp.pad(x2d, ((0, pad_n), (0, 0)))
        r_pad = jnp.pad(inv_norm, ((0, pad_n),))
        dy_pad = jnp.pad(dy2d, ((0, pad_n), (0, 0)))
    else:
        x_pad, r_pad, dy_pad = x2d, inv_norm, dy2d
    n_tot = x_pad.shape[0]
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    def _ker(x_ref: jax.Array, r_ref: jax.Array, dy_ref: jax.Array, dx_ref: jax.Array) -> None:
        x_t = x_ref[...].astype(jnp.float32)
        r_t = r_ref[...][:, None]
        dy_t = dy_ref[...].astype(jnp.float32)
        x_hat = x_t * r_t
        dot = jnp.sum(dy_t * x_hat, axis=-1, keepdims=True)
        dx_ref[...] = (r_t * (dy_t - x_hat * dot)).astype(dx_ref.dtype)

    dx_pad = pl.pallas_call(
        _ker,
        out_shape=jax.ShapeDtypeStruct(x_pad.shape, x2d.dtype),
        grid=(n_tot // bn,),
        in_specs=[
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
            pl.BlockSpec((bn,), lambda i: (i,)),
            pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
        ],
        out_specs=pl.BlockSpec((bn, d_dim), lambda i: (i, 0)),
        compiler_params=cp,
        name="mnemos_l2_norm_bwd",
    )(x_pad, r_pad, dy_pad)
    return dx_pad[:n_rows]


@partial(jax.custom_vjp, nondiff_argnums=(1, 2))
def _l2_norm_pallas(x2d: jax.Array, eps: float, tier: KernelTier) -> jax.Array:
    out, _ = _l2_norm_pallas_fwd_only(x2d, eps, tier)
    return out


def _l2_norm_vjp_fwd(
    x2d: jax.Array,
    eps: float,
    tier: KernelTier,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    out, inv = _l2_norm_pallas_fwd_only(x2d, eps, tier)
    return out, (x2d, inv)


def _l2_norm_vjp_bwd(
    eps: float,
    tier: KernelTier,
    residuals: tuple[jax.Array, jax.Array],
    dy2d: jax.Array,
) -> tuple[jax.Array]:
    del eps
    x2d, inv = residuals
    return (_l2_norm_pallas_bwd_impl(x2d, inv, dy2d, tier),)


_l2_norm_pallas.defvjp(_l2_norm_vjp_fwd, _l2_norm_vjp_bwd)


def l2_norm(
    x: jax.Array,
    *,
    eps: float = 1e-6,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> jax.Array:
    """L2-normalize along the trailing axis with custom-VJP Pallas dispatch on ``sm_80+``."""
    spec = detect_device() if device_spec is None else device_spec
    tier = resolve_kernel_tier(backend, spec)
    d_dim = x.shape[-1]
    n_rows = int(x.size // max(1, d_dim))
    if (
        (tier == "mosaic" or (tier == "triton" and backend == "pallas"))
        and x.dtype != jnp.float64
        and d_dim in (16, 32, 64, 128)
        and n_rows >= 16
    ):
        return _l2_norm_pallas(x.reshape(n_rows, d_dim), eps, tier).reshape(x.shape)
    return _l2_norm_xla(x, eps)


def _conv1d_silu_xla(
    combined_x: jax.Array,
    doc_pos: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None,
) -> jax.Array:
    orig_dtype = combined_x.dtype
    acc_dtype = _acc_dtype(orig_dtype)
    k_len = weight.shape[1]
    seq_len = doc_pos.shape[1]

    comb_acc = combined_x.astype(acc_dtype)
    w_acc = weight.astype(acc_dtype)
    acc = jnp.zeros((combined_x.shape[0], seq_len, combined_x.shape[2]), dtype=acc_dtype)

    for offset in range(k_len):
        t_start = (k_len - 1) - offset
        x_slice = comb_acc[:, t_start : t_start + seq_len, :]
        valid = (doc_pos >= offset).astype(acc_dtype)[..., None]
        w_tap = w_acc[:, (k_len - 1) - offset][None, None, :]
        acc = acc + x_slice * valid * w_tap

    if bias is not None:
        acc = acc + bias.astype(acc_dtype)[None, None, :]
    return (acc * jax.nn.sigmoid(acc)).astype(orig_dtype)


def _conv1d_silu_pallas_fwd_only(
    combined_x: jax.Array,
    doc_pos: jax.Array,
    weight: jax.Array,
    bias_val: jax.Array,
    seq_len: int,
    k_len: int,
    bt: int,
    tier: KernelTier,
) -> jax.Array:
    batch, _, channels = combined_x.shape
    bc = 64
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)
    comb_len = seq_len + (k_len - 1)

    def _ker(
        x_ref: jax.Array,
        pos_ref: jax.Array,
        w_ref: jax.Array,
        b_ref: jax.Array,
        o_ref: jax.Array,
    ) -> None:
        c_blk = pl.program_id(1)
        t_blk = pl.program_id(2)
        c_start = c_blk * bc
        t_start = t_blk * bt
        dp = pos_ref[pl.ds(t_start, bt)].astype(jnp.int32)
        b_vec = b_ref[pl.ds(c_start, bc)].astype(jnp.float32)
        acc = jnp.broadcast_to(b_vec[None, :], (bt, bc))
        for offset in range(k_len):
            src_start = t_start + (k_len - 1) - offset
            x_sl = x_ref[pl.ds(src_start, bt), pl.ds(c_start, bc)].astype(jnp.float32)
            w_t = w_ref[pl.ds(c_start, bc), (k_len - 1) - offset].astype(jnp.float32)
            valid = (dp >= offset).astype(jnp.float32)[:, None]
            acc = acc + x_sl * valid * w_t[None, :]
        o_ref[...] = (acc * jax.nn.sigmoid(acc)).astype(o_ref.dtype)

    return pl.pallas_call(
        _ker,
        out_shape=jax.ShapeDtypeStruct((batch, seq_len, channels), combined_x.dtype),
        grid=(batch, channels // bc, seq_len // bt),
        in_specs=[
            pl.BlockSpec((None, comb_len, channels), lambda b, _c, _t: (b, 0, 0)),
            pl.BlockSpec((None, seq_len), lambda b, _c, _t: (b, 0)),
            pl.BlockSpec((channels, k_len), lambda _b, _c, _t: (0, 0)),
            pl.BlockSpec((channels,), lambda _b, _c, _t: (0,)),
        ],
        out_specs=pl.BlockSpec((None, bt, bc), lambda b, c, t: (b, t, c)),
        compiler_params=cp,
        name="mnemos_causal_conv1d_silu_fwd",
    )(combined_x, doc_pos, weight, bias_val)


@partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7))
def _conv1d_silu_pallas(
    combined_x: jax.Array,
    doc_pos: jax.Array,
    weight: jax.Array,
    bias_val: jax.Array,
    seq_len: int,
    k_len: int,
    bt: int,
    tier: KernelTier,
) -> jax.Array:
    return _conv1d_silu_pallas_fwd_only(
        combined_x, doc_pos, weight, bias_val, seq_len, k_len, bt, tier
    )


def _conv1d_silu_vjp_fwd(
    combined_x: jax.Array,
    doc_pos: jax.Array,
    weight: jax.Array,
    bias_val: jax.Array,
    seq_len: int,
    k_len: int,
    bt: int,
    tier: KernelTier,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    out = _conv1d_silu_pallas_fwd_only(
        combined_x, doc_pos, weight, bias_val, seq_len, k_len, bt, tier
    )
    return out, (combined_x, doc_pos, weight, bias_val)


def _conv1d_silu_vjp_bwd(
    seq_len: int,
    k_len: int,
    bt: int,
    tier: KernelTier,
    residuals: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    dy: jax.Array,
) -> tuple[jax.Array, None, jax.Array, jax.Array]:
    del seq_len, k_len, bt, tier
    combined_x, doc_pos, weight, bias_val = residuals
    _, vjp_fn = jax.vjp(
        lambda cx, w, b: _conv1d_silu_xla(cx, doc_pos, w, b),
        combined_x,
        weight,
        bias_val,
    )
    dx, dw, db = vjp_fn(dy)
    return dx, None, dw, db


_conv1d_silu_pallas.defvjp(_conv1d_silu_vjp_fwd, _conv1d_silu_vjp_bwd)


def causal_conv1d_silu(
    x: jax.Array,
    weight: jax.Array,
    bias: jax.Array | None = None,
    *,
    reset_mask: jax.Array | None = None,
    doc_pos: jax.Array | None = None,
    initial_state: ConvState | None = None,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> tuple[jax.Array, ConvState]:
    """BOS-isolated depthwise causal Conv1d + SiLU returning ``(out, (conv_buf, doc_len))``."""
    batch, seq_len, channels = x.shape
    k_len = weight.shape[1]
    if weight.shape[0] != channels:
        raise ValueError(
            f"Expected weight shape {(channels, k_len)}, got {weight.shape}"
        )

    hist_len = max(0, k_len - 1)
    if initial_state is None:
        prev_buf = jnp.zeros((batch, hist_len, channels), dtype=x.dtype)
        prev_doc_len = jnp.zeros((batch,), dtype=jnp.int32)
    else:
        prev_buf = initial_state[0].astype(x.dtype)
        prev_doc_len = initial_state[1].astype(jnp.int32)

    if doc_pos is None:
        doc_pos = _compute_doc_pos(reset_mask, prev_doc_len, batch, seq_len)
    combined_x = jnp.concatenate([prev_buf, x], axis=1)

    spec = detect_device() if device_spec is None else device_spec
    tier = resolve_kernel_tier(backend, spec)
    bt = 64 if seq_len % 64 == 0 else (32 if seq_len % 32 == 0 else (16 if seq_len % 16 == 0 else 0))
    can_pallas = (
        (tier == "mosaic" or (tier == "triton" and backend == "pallas"))
        and x.dtype != jnp.float64
        and channels % 64 == 0
        and bt > 0
    )
    if can_pallas:
        bias_val = (
            jnp.zeros((channels,), dtype=x.dtype)
            if bias is None
            else bias.astype(x.dtype)
        )
        out = _conv1d_silu_pallas(
            combined_x, doc_pos, weight.astype(x.dtype), bias_val, seq_len, k_len, bt, tier
        )
    else:
        out = _conv1d_silu_xla(combined_x, doc_pos, weight, bias)

    next_buf = (
        combined_x[:, -hist_len:, :]
        if hist_len > 0
        else jnp.zeros((batch, 0, channels), dtype=x.dtype)
    )
    next_doc_len = doc_pos[:, -1] + 1
    return out, (next_buf, next_doc_len)
