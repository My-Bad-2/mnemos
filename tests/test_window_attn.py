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

import jax
import jax.numpy as jnp
import jax.test_util
import pytest

from mnemos.kernels.norms import qk_norm
from mnemos.kernels.window_attn import (
    WindowKVCache,
    apply_rope,
    build_window_sink_mask,
    window_sink_attention,
    window_sink_attention_decode_step,
)


def _reference_window_sink_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    *,
    window_size: int,
    reset_mask: jax.Array | None,
    use_rope: bool,
) -> jax.Array:
    batch, _, seq_len, head_dim = q.shape
    qn, kn = qk_norm(q, k, eps=1e-6)
    mask, doc_pos = build_window_sink_mask(
        seq_len=seq_len,
        window_size=window_size,
        reset_mask=reset_mask,
        batch_size=batch,
    )
    if use_rope:
        qn = apply_rope(qn, doc_pos)
        kn = apply_rope(kn, doc_pos)

    acc_dtype = jnp.dtype(jnp.float64) if q.dtype == jnp.float64 else jnp.dtype(jnp.float32)
    scale = jnp.asarray(1.0 / math.sqrt(head_dim), dtype=acc_dtype)
    logits = (
        jnp.einsum(
            "bhqd,bhkd->bhqk",
            qn.astype(acc_dtype),
            kn.astype(acc_dtype),
            precision=jax.lax.Precision.HIGHEST,
        )
        * scale
    )
    logits = jnp.where(mask, logits, jnp.asarray(-1e30, dtype=acc_dtype))
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum(
        "bhqk,bhkd->bhqd",
        probs,
        v.astype(acc_dtype),
        precision=jax.lax.Precision.HIGHEST,
    ).astype(q.dtype)


@pytest.mark.eng
@pytest.mark.golden
@pytest.mark.parametrize("use_rope", [False, True])
def test_window_sink_attention_and_streaming_cache_parity(use_rope: bool) -> None:
    batch, heads, seq_len, head_dim, window_size = 2, 3, 15, 8, 4
    k1, k2, k3 = jax.random.split(jax.random.key(505), 3)
    q = jax.random.normal(k1, (batch, heads, seq_len, head_dim), dtype=jnp.float32)
    k = jax.random.normal(k2, (batch, heads, seq_len, head_dim), dtype=jnp.float32)
    v = jax.random.normal(k3, (batch, heads, seq_len, head_dim), dtype=jnp.float32)
    reset = jnp.zeros((batch, seq_len), dtype=jnp.bool_).at[0, 6].set(True).at[1, 10].set(True)

    ref = _reference_window_sink_attention(
        q, k, v, window_size=window_size, reset_mask=reset, use_rope=use_rope
    )
    out = window_sink_attention(
        q, k, v, window_size=window_size, reset_mask=reset, use_rope=use_rope
    )
    assert float(jnp.max(jnp.abs(ref - out))) < 1e-5

    cache = WindowKVCache.init(batch, heads, window_size, head_dim, dtype=jnp.float32)
    streamed: list[jax.Array] = []
    for t in range(seq_len):
        step_out, cache = window_sink_attention_decode_step(
            q[:, :, t : t + 1, :],
            k[:, :, t : t + 1, :],
            v[:, :, t : t + 1, :],
            cache,
            reset_mask=reset[:, t],
            use_rope=use_rope,
        )
        streamed.append(step_out)
    stream_out = jnp.concatenate(streamed, axis=2)
    assert float(jnp.max(jnp.abs(ref - stream_out))) < 1e-5


@pytest.mark.eng
def test_window_sink_attention_bf16_dispatch() -> None:
    k1, k2, k3 = jax.random.split(jax.random.key(606), 3)
    q = jax.random.normal(k1, (2, 2, 16, 16), dtype=jnp.bfloat16)
    k = jax.random.normal(k2, (2, 2, 16, 16), dtype=jnp.bfloat16)
    v = jax.random.normal(k3, (2, 2, 16, 16), dtype=jnp.bfloat16)
    out = window_sink_attention(q, k, v, window_size=8, backend="xla")
    assert out.dtype == jnp.bfloat16
    assert out.shape == (2, 2, 16, 16)
    assert not bool(jnp.any(jnp.isnan(out)))


@pytest.mark.eng
def test_window_sink_attention_gradcheck_f64() -> None:
    with jax.enable_x64():
        k1, k2, k3 = jax.random.split(jax.random.key(707), 3)
        q = jax.random.normal(k1, (1, 2, 6, 4), dtype=jnp.float64)
        k = jax.random.normal(k2, (1, 2, 6, 4), dtype=jnp.float64)
        v = jax.random.normal(k3, (1, 2, 6, 4), dtype=jnp.float64)
        reset = jnp.zeros((1, 6), dtype=jnp.bool_).at[0, 3].set(True)

        jax.test_util.check_grads(
            lambda q_i, k_i, v_i: window_sink_attention(
                q_i, k_i, v_i, window_size=2, reset_mask=reset, use_rope=False
            ),
            (q, k, v),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
        )
