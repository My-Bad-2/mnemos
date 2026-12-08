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

import jax
import jax.numpy as jnp
import pytest

from mnemos.device import detect_device
from mnemos.kernels import (
    WindowKVCache,
    causal_conv1d_silu,
    emd_rule_chunkwise,
    fused_ce_z_loss,
    l2_norm,
    resolve_kernel_tier,
    rms_norm_gated,
    window_sink_attention,
    window_sink_attention_decode_step,
    window_sink_attention_prefill,
)


def _require_pallas_device() -> None:
    spec = detect_device()
    if not spec.supports_pallas:
        pytest.skip(f"Active device {spec.device_kind!r} does not support Pallas.")


@pytest.mark.eng
@pytest.mark.golden
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.bfloat16])
def test_pallas_emd_and_window_attn_parity(dtype: jnp.dtype) -> None:
    _require_pallas_device()
    assert resolve_kernel_tier("auto") in ("triton", "mosaic")

    ks = jax.random.split(jax.random.key(901), 7)
    batch, heads, seq_len, head_dim, chunk_size = 2, 2, 64, 32, 32
    q = (jax.random.normal(ks[0], (batch, heads, seq_len, head_dim), jnp.float32) * 0.25).astype(dtype)
    k = (jax.random.normal(ks[1], (batch, heads, seq_len, head_dim), jnp.float32) * 0.25).astype(dtype)
    v = (jax.random.normal(ks[2], (batch, heads, seq_len, head_dim), jnp.float32) * 0.25).astype(dtype)
    w = (jax.random.normal(ks[3], (batch, heads, seq_len, head_dim), jnp.float32) * 0.25).astype(dtype)
    a = jax.nn.sigmoid(jax.random.normal(ks[4], (batch, heads, seq_len, 1), dtype))
    e = 2.0 * jax.nn.sigmoid(jax.random.normal(ks[5], (batch, heads, seq_len, 1), dtype))
    eta = 0.8 * jax.nn.sigmoid(jax.random.normal(ks[6], (batch, heads, seq_len, 1), dtype))
    rst = jnp.zeros((batch, seq_len), dtype=jnp.bool_).at[0, 17].set(True)

    tol = 1e-5 if dtype == jnp.float32 else 1e-2

    def _emd_obj(be: str, q_: jax.Array, k_: jax.Array, v_: jax.Array, w_: jax.Array, a_: jax.Array, e_: jax.Array, et_: jax.Array) -> jax.Array:
        out, (sf, mf) = emd_rule_chunkwise(
            q_,
            k_,
            v_,
            w_,
            a_,
            e_,
            et_,
            chunk_size=chunk_size,
            reset_mask=rst,
            backend=be,  # type: ignore[arg-type]
        )
        return jnp.sum(out.astype(jnp.float32)) + 0.1 * jnp.sum(sf) + 0.1 * jnp.sum(mf)

    vx, gx = jax.value_and_grad(lambda *xs: _emd_obj("xla", *xs))(q, k, v, w, a, e, eta)
    vp, gp = jax.value_and_grad(lambda *xs: _emd_obj("pallas", *xs))(q, k, v, w, a, e, eta)
    assert float(jnp.abs(vx - vp)) < tol
    for ga, gb in zip(gx, gp, strict=True):
        assert float(jnp.max(jnp.abs(ga.astype(jnp.float32) - gb.astype(jnp.float32)))) < tol

    def _attn_obj(be: str, q_: jax.Array, k_: jax.Array, v_: jax.Array) -> jax.Array:
        return jnp.sum(
            window_sink_attention(
                q_,
                k_,
                v_,
                window_size=16,
                reset_mask=rst,
                backend=be,  # type: ignore[arg-type]
            ).astype(jnp.float32)
        )

    ax, agx = jax.value_and_grad(lambda *xs: _attn_obj("xla", *xs))(q, k, v)
    ap, agp = jax.value_and_grad(lambda *xs: _attn_obj("pallas", *xs))(q, k, v)
    assert float(jnp.abs(ax - ap)) < tol
    for ga, gb in zip(agx, agp, strict=True):
        assert float(jnp.max(jnp.abs(ga.astype(jnp.float32) - gb.astype(jnp.float32)))) < tol


@pytest.mark.eng
@pytest.mark.golden
def test_pallas_elementwise_conv_and_ce_loss_parity_plus_prefill() -> None:
    _require_pallas_device()
    ks = jax.random.split(jax.random.key(902), 6)

    for dtype in (jnp.float32, jnp.bfloat16):
        tol = 1e-5 if dtype == jnp.float32 else 1e-2
        x = jax.random.normal(ks[0], (2, 16, 64), dtype)
        gate = jax.random.normal(ks[1], (2, 16, 64), dtype)
        w = (jax.random.normal(ks[2], (64,), jnp.float32) + 1.0).astype(dtype)

        vx, gx = jax.value_and_grad(
            lambda x_, g_, w_: jnp.mean(rms_norm_gated(x_, g_, w_, backend="xla").astype(jnp.float32))
        )(x, gate, w)
        vp, gp = jax.value_and_grad(
            lambda x_, g_, w_: jnp.mean(rms_norm_gated(x_, g_, w_, backend="pallas").astype(jnp.float32))
        )(x, gate, w)
        assert float(jnp.abs(vx - vp)) < tol
        for ga, gb in zip(gx, gp, strict=True):
            assert float(jnp.max(jnp.abs(ga.astype(jnp.float32) - gb.astype(jnp.float32)))) < tol

        lx, glx = jax.value_and_grad(lambda a: jnp.mean(l2_norm(a, backend="xla").astype(jnp.float32)))(x)
        lp, glp = jax.value_and_grad(lambda a: jnp.mean(l2_norm(a, backend="pallas").astype(jnp.float32)))(x)
        assert float(jnp.abs(lx - lp)) < tol
        assert float(jnp.max(jnp.abs(glx.astype(jnp.float32) - glp.astype(jnp.float32)))) < tol

        xc = jax.random.normal(ks[3], (2, 32, 64), dtype)
        wc = (jax.random.normal(ks[4], (64, 4), jnp.float32) * 0.1).astype(dtype)
        bc = jnp.zeros((64,), dtype=dtype)
        rst = jnp.zeros((2, 32), dtype=jnp.bool_).at[0, 17].set(True)

        def _conv_sum(
            a: jax.Array,
            b_: jax.Array,
            c_: jax.Array,
            *,
            reset: jax.Array,
            be: str,
        ) -> jax.Array:
            return jnp.mean(
                causal_conv1d_silu(a, b_, c_, reset_mask=reset, backend=be)[0].astype(jnp.float32)  # type: ignore[arg-type]
            )

        cx, gcx = jax.value_and_grad(
            lambda a, b_, c_, r=rst: _conv_sum(a, b_, c_, reset=r, be="xla")
        )(xc, wc, bc)
        cp, gcp = jax.value_and_grad(
            lambda a, b_, c_, r=rst: _conv_sum(a, b_, c_, reset=r, be="pallas")
        )(xc, wc, bc)
        assert float(jnp.abs(cx - cp)) < tol
        for ga, gb in zip(gcx, gcp, strict=True):
            assert float(jnp.max(jnp.abs(ga.astype(jnp.float32) - gb.astype(jnp.float32)))) < tol

        logits = jax.random.normal(ks[5], (4, 16, 260), dtype)
        targets = jax.random.randint(ks[0], (4, 16), 0, 260, jnp.int32)
        tw = jnp.ones((4, 16), dtype=jnp.float32).at[0, 3].set(0.0)

        def _ce_fn(
            be: str,
            lg: jax.Array,
            tgt: jax.Array = targets,
            w: jax.Array = tw,
        ) -> jax.Array:
            ce, z, _ = fused_ce_z_loss(lg, tgt, w, backend=be)  # type: ignore[arg-type]
            return ce + 1e-4 * z

        fx, gfx = jax.value_and_grad(lambda lg: _ce_fn("xla", lg))(logits)
        fp, gfp = jax.value_and_grad(lambda lg: _ce_fn("pallas", lg))(logits)
        assert float(jnp.abs(fx - fp)) < tol
        assert float(jnp.max(jnp.abs(gfx.astype(jnp.float32) - gfp.astype(jnp.float32)))) < tol

    # Prefill cache construction vs step-by-step decode equivalence (incl. multi-doc + wrap).
    q32 = jax.random.normal(ks[0], (2, 2, 20, 16), jnp.float32)
    k32 = jax.random.normal(ks[1], (2, 2, 20, 16), jnp.float32)
    v32 = jax.random.normal(ks[2], (2, 2, 20, 16), jnp.float32)
    rst20 = jnp.zeros((2, 20), dtype=jnp.bool_).at[0, 7].set(True)
    cache0 = WindowKVCache.init(2, 2, 6, 16, jnp.float32)
    with jax.default_matmul_precision("highest"):
        opref, cpref = window_sink_attention_prefill(
            q32, k32, v32, cache0, reset_mask=rst20, is_fresh_cache=True
        )
        cstep = cache0
        steps = []
        for t in range(20):
            ot, cstep = window_sink_attention_decode_step(
                q32[:, :, t : t + 1], k32[:, :, t : t + 1], v32[:, :, t : t + 1], cstep, reset_mask=rst20[:, t]
            )
            steps.append(ot)
        odecode = jnp.concatenate(steps, axis=2)
    assert float(jnp.max(jnp.abs(opref - odecode))) < 1e-5
    assert float(jnp.max(jnp.abs(cpref.ring_k - cstep.ring_k))) < 1e-5
    assert int(cpref.write_ptr[0]) == int(cstep.write_ptr[0])
