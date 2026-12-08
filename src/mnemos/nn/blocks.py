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

from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp

from mnemos.kernels import (
    ConvState,
    EMDState,
    WindowKVCache,
    causal_conv1d_silu,
    emd_rule_chunkwise,
    emd_rule_recurrent,
    l2_norm,
    rms_norm,
    rms_norm_gated,
    window_sink_attention,
    window_sink_attention_decode_step,
    window_sink_attention_prefill,
)
from mnemos.nn.layers import Linear, SwiGLU

if TYPE_CHECKING:
    from jax.typing import DTypeLike

    from mnemos.config.flat import FlatModelConfig


class FastWeightCache(eqx.Module):
    """Constant-size ``O(1)`` streaming state for one ``FastWeightBlock``."""

    emd_state: EMDState
    conv_buf: jax.Array
    conv_doc_len: jax.Array

    @classmethod
    def init(
        cls,
        batch_size: int,
        n_heads: int,
        head_dim: int,
        d_model: int,
        conv_kernel: int,
        *,
        compute_dtype: DTypeLike = jnp.bfloat16,
        state_dtype: DTypeLike = jnp.float32,
    ) -> FastWeightCache:
        """Allocate a zeroed ``O(1)`` ``FastWeightCache``."""
        c_dt = jnp.dtype(compute_dtype)
        s_dt = jnp.dtype(state_dtype)
        zeros_sm = jnp.zeros((batch_size, n_heads, head_dim, head_dim), dtype=s_dt)
        hist_len = max(0, conv_kernel - 1)
        return cls(
            emd_state=(zeros_sm, zeros_sm),
            conv_buf=jnp.zeros((batch_size, hist_len, 3 * d_model), dtype=c_dt),
            conv_doc_len=jnp.zeros((batch_size,), dtype=jnp.int32),
        )


def _split_heads(x: jax.Array, n_heads: int, head_dim: int) -> jax.Array:
    batch, seq_len, _ = x.shape
    return x.reshape(batch, seq_len, n_heads, head_dim).swapaxes(1, 2)


def _merge_heads(x: jax.Array) -> jax.Array:
    batch, n_heads, seq_len, head_dim = x.shape
    return x.swapaxes(1, 2).reshape(batch, seq_len, n_heads * head_dim)


class FastWeightMixer(eqx.Module):
    """EMD-Rule (or eta=0 Gated DeltaNet) linear fast-weight recurrent mixer."""

    qkv_proj: Linear
    conv_weight: jax.Array
    conv_bias: jax.Array
    gate_scalar_proj: Linear
    w_proj: Linear
    out_gate_proj: Linear
    head_norm: jax.Array
    out_proj: Linear
    cfg: FlatModelConfig = eqx.field(static=True)

    def __init__(
        self,
        cfg: FlatModelConfig,
        *,
        key: jax.Array,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        resolved_dtype = jnp.dtype(dtype)
        self.cfg = cfg
        keys = jax.random.split(key, 6)
        c_dim = 3 * cfg.d_model

        self.qkv_proj = Linear(
            cfg.d_model,
            c_dim,
            key=keys[0],
            use_bias=False,
            use_muon=True,
            dtype=resolved_dtype,
        )
        self.conv_weight = (
            jax.random.normal(keys[1], (c_dim, cfg.conv_kernel), dtype=jnp.float32) * 0.02
        ).astype(resolved_dtype)
        self.conv_bias = jnp.zeros((c_dim,), dtype=resolved_dtype)

        gate_proj = Linear(
            cfg.d_model,
            3 * cfg.n_heads,
            key=keys[2],
            use_bias=True,
            use_muon=False,
            dtype=resolved_dtype,
        )
        # Initialize log-decay `a` bias to +4.0 so initial state retention ~ 0.982.
        a_init = jnp.full((cfg.n_heads,), 4.0, dtype=resolved_dtype)
        rest_init = jnp.zeros((2 * cfg.n_heads,), dtype=resolved_dtype)
        gate_bias = jnp.concatenate([a_init, rest_init], axis=0)
        self.gate_scalar_proj = eqx.tree_at(lambda m: m.bias, gate_proj, gate_bias)

        self.w_proj = Linear(
            cfg.d_model,
            cfg.d_model,
            key=keys[3],
            use_bias=True,
            use_muon=True,
            dtype=resolved_dtype,
        )
        self.out_gate_proj = Linear(
            cfg.d_model,
            cfg.d_model,
            key=keys[4],
            use_bias=False,
            use_muon=True,
            dtype=resolved_dtype,
        )
        self.head_norm = jnp.ones((cfg.n_heads, cfg.head_dim), dtype=resolved_dtype)
        self.out_proj = Linear(
            cfg.d_model,
            cfg.d_model,
            key=keys[5],
            use_bias=False,
            use_muon=True,
            residual_depth=cfg.n_layers,
            dtype=resolved_dtype,
        )

    def call_with_cache(
        self,
        x: jax.Array,
        *,
        cache: FastWeightCache | None = None,
        reset_mask: jax.Array | None = None,
        doc_pos: jax.Array | None = None,
        kernel_backend: str = "auto",
    ) -> tuple[jax.Array, FastWeightCache | None]:
        """Run chunkwise training or ``O(1)`` streaming forward pass."""
        batch, seq_len, _ = x.shape
        n_heads = self.cfg.n_heads
        head_dim = self.cfg.head_dim
        backend: str = kernel_backend

        qkv = self.qkv_proj(x)
        conv_in_state: ConvState | None = (
            None if cache is None else (cache.conv_buf, cache.conv_doc_len)
        )
        qkv_conv, next_conv_state = causal_conv1d_silu(
            qkv,
            self.conv_weight,
            self.conv_bias,
            reset_mask=reset_mask,
            doc_pos=doc_pos,
            initial_state=conv_in_state,
            backend=backend,  # type: ignore[arg-type]
        )
        q_raw, k_raw, v_raw = jnp.split(qkv_conv, 3, axis=-1)
        q_heads = l2_norm(
            _split_heads(q_raw, n_heads, head_dim),
            eps=self.cfg.rms_norm_eps,
            backend=backend,  # type: ignore[arg-type]
        )
        k_heads = l2_norm(
            _split_heads(k_raw, n_heads, head_dim),
            eps=self.cfg.rms_norm_eps,
            backend=backend,  # type: ignore[arg-type]
        )
        v_heads = _split_heads(v_raw, n_heads, head_dim)

        scalar_logits = self.gate_scalar_proj(x)
        a_log, e_log, eta_log = jnp.split(scalar_logits, 3, axis=-1)
        a = jax.nn.sigmoid(a_log.swapaxes(1, 2))
        e = 2.0 * jax.nn.sigmoid(e_log.swapaxes(1, 2))
        if self.cfg.titans_momentum:
            eta = jax.nn.sigmoid(eta_log.swapaxes(1, 2))
        else:
            eta = jnp.zeros_like(eta_log.swapaxes(1, 2))
        w = jax.nn.sigmoid(_split_heads(self.w_proj(x), n_heads, head_dim))

        init_emd = None if cache is None else cache.emd_state
        if seq_len == 1:
            y_heads, next_emd = emd_rule_recurrent(
                q_heads,
                k_heads,
                v_heads,
                w,
                a,
                e,
                eta,
                initial_state=init_emd,
                reset_mask=reset_mask,
                max_state_norm=self.cfg.max_state_norm,
            )
        else:
            y_heads, next_emd = emd_rule_chunkwise(
                q_heads,
                k_heads,
                v_heads,
                w,
                a,
                e,
                eta,
                chunk_size=self.cfg.chunk_size,
                initial_state=init_emd,
                reset_mask=reset_mask,
                max_state_norm=self.cfg.max_state_norm,
                backend=backend,  # type: ignore[arg-type]
            )

        y_bthd = y_heads.swapaxes(1, 2)
        gate_bthd = self.out_gate_proj(x).reshape(batch, seq_len, n_heads, head_dim)
        if backend == "pallas":
            y_normed = jax.vmap(
                lambda yh, gh, wh: rms_norm_gated(
                    yh,
                    gh,
                    weight=wh,
                    eps=self.cfg.rms_norm_eps,
                    backend=backend,  # type: ignore[arg-type]
                ),
                in_axes=(2, 2, 0),
                out_axes=2,
            )(y_bthd, gate_bthd, self.head_norm)
        else:
            y_normed = rms_norm_gated(
                y_bthd,
                gate_bthd,
                weight=self.head_norm[None, None, :, :],
                eps=self.cfg.rms_norm_eps,
                backend=backend,  # type: ignore[arg-type]
            )

        out = self.out_proj(y_normed.reshape(batch, seq_len, self.cfg.d_model))
        next_cache = (
            None
            if cache is None
            else FastWeightCache(
                emd_state=next_emd,
                conv_buf=next_conv_state[0],
                conv_doc_len=next_conv_state[1],
            )
        )
        return out, next_cache


class FastWeightBlock(eqx.Module):
    """Pre-RMSNorm ``FastWeightMixer`` + Pre-RMSNorm ``SwiGLU`` residual block."""

    mixer_norm: jax.Array
    mixer: FastWeightMixer
    ffn_norm: jax.Array
    ffn: SwiGLU
    rms_norm_eps: float = eqx.field(static=True)

    def __init__(
        self,
        cfg: FlatModelConfig,
        *,
        key: jax.Array,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        resolved_dtype = jnp.dtype(dtype)
        k_mix, k_ffn = jax.random.split(key, 2)
        self.mixer_norm = jnp.ones((cfg.d_model,), dtype=resolved_dtype)
        self.mixer = FastWeightMixer(cfg, key=k_mix, dtype=resolved_dtype)
        self.ffn_norm = jnp.ones((cfg.d_model,), dtype=resolved_dtype)
        self.ffn = SwiGLU(
            cfg.d_model,
            cfg.ffn_hidden,
            key=k_ffn,
            residual_depth=cfg.n_layers,
            dtype=resolved_dtype,
        )
        self.rms_norm_eps = cfg.rms_norm_eps

    def call_with_cache(
        self,
        x: jax.Array,
        *,
        cache: FastWeightCache | None = None,
        reset_mask: jax.Array | None = None,
        doc_pos: jax.Array | None = None,
        kernel_backend: str = "auto",
    ) -> tuple[jax.Array, FastWeightCache | None]:
        """Forward pass through ``FastWeightMixer`` + ``SwiGLU`` with optional cache."""
        h_norm = rms_norm(x, self.mixer_norm, eps=self.rms_norm_eps)
        mix_out, next_cache = self.mixer.call_with_cache(
            h_norm,
            cache=cache,
            reset_mask=reset_mask,
            doc_pos=doc_pos,
            kernel_backend=kernel_backend,
        )
        h = x + mix_out
        h = h + self.ffn(rms_norm(h, self.ffn_norm, eps=self.rms_norm_eps))
        return h, next_cache


class WindowAttentionBlock(eqx.Module):
    """Pre-RMSNorm sliding-window + sink-0 attention + Pre-RMSNorm ``SwiGLU`` block."""

    attn_norm: jax.Array
    qkv_proj: Linear
    out_proj: Linear
    ffn_norm: jax.Array
    ffn: SwiGLU
    cfg: FlatModelConfig = eqx.field(static=True)

    def __init__(
        self,
        cfg: FlatModelConfig,
        *,
        key: jax.Array,
        dtype: DTypeLike = jnp.bfloat16,
    ) -> None:
        resolved_dtype = jnp.dtype(dtype)
        k_qkv, k_out, k_ffn = jax.random.split(key, 3)
        self.cfg = cfg
        self.attn_norm = jnp.ones((cfg.d_model,), dtype=resolved_dtype)
        self.qkv_proj = Linear(
            cfg.d_model,
            3 * cfg.d_model,
            key=k_qkv,
            use_bias=False,
            use_muon=True,
            dtype=resolved_dtype,
        )
        self.out_proj = Linear(
            cfg.d_model,
            cfg.d_model,
            key=k_out,
            use_bias=False,
            use_muon=True,
            residual_depth=cfg.n_layers,
            dtype=resolved_dtype,
        )
        self.ffn_norm = jnp.ones((cfg.d_model,), dtype=resolved_dtype)
        self.ffn = SwiGLU(
            cfg.d_model,
            cfg.ffn_hidden,
            key=k_ffn,
            residual_depth=cfg.n_layers,
            dtype=resolved_dtype,
        )

    def call_with_cache(
        self,
        x: jax.Array,
        *,
        cache: WindowKVCache | None = None,
        reset_mask: jax.Array | None = None,
        is_fresh_cache: bool = False,
        kernel_backend: str = "auto",
    ) -> tuple[jax.Array, WindowKVCache | None]:
        """Forward pass through ``window_sink_attention`` + ``SwiGLU`` with optional KV cache."""
        h_norm = rms_norm(x, self.attn_norm, eps=self.cfg.rms_norm_eps)
        qkv = self.qkv_proj(h_norm)
        q_raw, k_raw, v_raw = jnp.split(qkv, 3, axis=-1)
        q = _split_heads(q_raw, self.cfg.n_heads, self.cfg.head_dim)
        k = _split_heads(k_raw, self.cfg.n_heads, self.cfg.head_dim)
        v = _split_heads(v_raw, self.cfg.n_heads, self.cfg.head_dim)
        use_rope = not self.cfg.use_nope
        backend: str = kernel_backend

        if cache is None:
            attn_out = window_sink_attention(
                q,
                k,
                v,
                window_size=self.cfg.window_size,
                reset_mask=reset_mask,
                use_rope=use_rope,
                rope_base=self.cfg.rope_base,
                rms_norm_eps=self.cfg.rms_norm_eps,
                backend=backend,  # type: ignore[arg-type]
            )
            next_cache: WindowKVCache | None = None
        elif x.shape[1] == 1:
            rst_1d = None if reset_mask is None else reset_mask[:, 0]
            attn_out, next_cache = window_sink_attention_decode_step(
                q,
                k,
                v,
                cache,
                reset_mask=rst_1d,
                use_rope=use_rope,
                rope_base=self.cfg.rope_base,
                rms_norm_eps=self.cfg.rms_norm_eps,
            )
        else:
            attn_out, next_cache = window_sink_attention_prefill(
                q,
                k,
                v,
                cache,
                reset_mask=reset_mask,
                is_fresh_cache=is_fresh_cache,
                use_rope=use_rope,
                rope_base=self.cfg.rope_base,
                rms_norm_eps=self.cfg.rms_norm_eps,
                backend=backend,  # type: ignore[arg-type]
            )

        h = x + self.out_proj(_merge_heads(attn_out))
        h = h + self.ffn(rms_norm(h, self.ffn_norm, eps=self.cfg.rms_norm_eps))
        return h, next_cache
