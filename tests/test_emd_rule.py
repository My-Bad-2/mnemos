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
import jax.test_util
import numpy as np
import pytest

from mnemos.kernels.emd_rule import emd_rule_chunkwise, emd_rule_recurrent


def _make_emd_inputs(
    key: jax.Array,
    *,
    batch: int,
    heads: int,
    seq_len: int,
    head_dim: int,
    dtype: jnp.dtype,
    zero_eta: bool = False,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    tuple[jax.Array, jax.Array],
    jax.Array,
]:
    ks = jax.random.split(key, 9)
    q = jax.random.normal(ks[0], (batch, heads, seq_len, head_dim), dtype=dtype) * 0.25
    k = jax.random.normal(ks[1], (batch, heads, seq_len, head_dim), dtype=dtype) * 0.25
    v = jax.random.normal(ks[2], (batch, heads, seq_len, head_dim), dtype=dtype) * 0.25
    w = jax.random.normal(ks[3], (batch, heads, seq_len, head_dim), dtype=dtype) * 0.25
    a = jax.nn.sigmoid(jax.random.normal(ks[4], (batch, heads, seq_len, 1), dtype=dtype))
    e = 2.0 * jax.nn.sigmoid(jax.random.normal(ks[5], (batch, heads, seq_len, 1), dtype=dtype))
    if zero_eta:
        eta = jnp.zeros((batch, heads, seq_len, 1), dtype=dtype)
    else:
        eta = 0.9 * jax.nn.sigmoid(
            jax.random.normal(ks[6], (batch, heads, seq_len, 1), dtype=dtype)
        )
    acc_dt = jnp.dtype(jnp.float64) if dtype == jnp.float64 else jnp.dtype(jnp.float32)
    s0 = jax.random.normal(ks[7], (batch, heads, head_dim, head_dim), dtype=acc_dt) * 0.2
    m0 = jax.random.normal(ks[8], (batch, heads, head_dim, head_dim), dtype=acc_dt) * 0.2
    reset = jnp.zeros((batch, seq_len), dtype=jnp.bool_)
    if seq_len >= 12:
        reset = reset.at[0, 3].set(True).at[0, 11].set(True)
    if batch >= 2 and seq_len >= 9:
        reset = reset.at[1, 6].set(True)
    return q, k, v, w, a, e, eta, (s0, m0), reset


@pytest.mark.eng
@pytest.mark.golden
@pytest.mark.parametrize("zero_eta", [False, True])
def test_emd_rule_chunkwise_vs_recurrent_parity_f32(zero_eta: bool) -> None:
    q, k, v, w, a, e, eta, init_state, reset = _make_emd_inputs(
        jax.random.key(101),
        batch=2,
        heads=3,
        seq_len=21,
        head_dim=8,
        dtype=jnp.dtype(jnp.float32),
        zero_eta=zero_eta,
    )
    o_rec, (s_rec, m_rec) = emd_rule_recurrent(
        q, k, v, w, a, e, eta, initial_state=init_state, reset_mask=reset
    )
    o_chk, (s_chk, m_chk) = emd_rule_chunkwise(
        q, k, v, w, a, e, eta, chunk_size=8, initial_state=init_state, reset_mask=reset
    )
    assert float(jnp.max(jnp.abs(o_rec - o_chk))) < 1e-5
    assert float(jnp.max(jnp.abs(s_rec - s_chk))) < 1e-5
    assert float(jnp.max(jnp.abs(m_rec - m_chk))) < 1e-5


@pytest.mark.eng
@pytest.mark.golden
@pytest.mark.parametrize("zero_eta", [False, True])
def test_emd_rule_chunkwise_vs_recurrent_parity_f64(zero_eta: bool) -> None:
    with jax.enable_x64():
        q, k, v, w, a, e, eta, init_state, reset = _make_emd_inputs(
            jax.random.key(202),
            batch=2,
            heads=2,
            seq_len=19,
            head_dim=6,
            dtype=jnp.dtype(jnp.float64),
            zero_eta=zero_eta,
        )
        o_rec, (s_rec, m_rec) = emd_rule_recurrent(
            q, k, v, w, a, e, eta, initial_state=init_state, reset_mask=reset
        )
        o_chk, (s_chk, m_chk) = emd_rule_chunkwise(
            q, k, v, w, a, e, eta, chunk_size=6, initial_state=init_state, reset_mask=reset
        )
        assert float(jnp.max(jnp.abs(o_rec - o_chk))) < 1e-12
        assert float(jnp.max(jnp.abs(s_rec - s_chk))) < 1e-12
        assert float(jnp.max(jnp.abs(m_rec - m_chk))) < 1e-12


@pytest.mark.eng
def test_emd_rule_gated_deltanet_reduction_and_bf16_stability() -> None:
    q32, k32, v32, w32, a32, e32, eta32, (s0_32, m0_32), rst32 = _make_emd_inputs(
        jax.random.key(302),
        batch=1,
        heads=2,
        seq_len=12,
        head_dim=6,
        dtype=jnp.dtype(jnp.float32),
        zero_eta=True,
    )
    o_emd_rand_m0, (s_emd_rand_m0, _) = emd_rule_recurrent(
        q32,
        k32,
        v32,
        w32,
        a32,
        e32,
        eta32,
        initial_state=(s0_32, m0_32),
        reset_mask=rst32,
        max_state_norm=None,
    )
    o_emd, (s_emd, _) = emd_rule_recurrent(
        q32,
        k32,
        v32,
        w32,
        a32,
        e32,
        eta32,
        initial_state=(s0_32, jnp.zeros_like(m0_32)),
        reset_mask=rst32,
        max_state_norm=None,
    )
    # When eta == 0, prior momentum M has bit-identical zero influence.
    assert np.array_equal(np.asarray(o_emd), np.asarray(o_emd_rand_m0))
    assert np.array_equal(np.asarray(s_emd), np.asarray(s_emd_rand_m0))

    def _gdn_step(
        state_s: jax.Array,
        xs: tuple[jax.Array, ...],
    ) -> tuple[jax.Array, jax.Array]:
        qt, kt, vt, wt, at, et, rst_t = xs
        keep = (~rst_t)[:, None, None, None].astype(jnp.float32)
        state_s = state_s * keep
        sk = jnp.einsum(
            "bhde,bhe->bhd",
            state_s,
            kt,
            precision=jax.lax.Precision.HIGHEST,
        )
        delta = wt * vt - (et * at)[..., None] * sk
        m_t = jnp.einsum(
            "bhd,bhe->bhde",
            delta,
            kt,
            precision=jax.lax.Precision.HIGHEST,
        )
        state_s = at[..., None, None] * state_s + m_t
        out_t = jnp.einsum(
            "bhde,bhe->bhd",
            state_s,
            qt,
            precision=jax.lax.Precision.HIGHEST,
        )
        return state_s, out_t

    gdn_xs = (
        jnp.moveaxis(q32, 2, 0),
        jnp.moveaxis(k32, 2, 0),
        jnp.moveaxis(v32, 2, 0),
        jnp.moveaxis(w32, 2, 0),
        jnp.moveaxis(a32[..., 0], 2, 0),
        jnp.moveaxis(e32[..., 0], 2, 0),
        jnp.moveaxis(rst32, 1, 0),
    )
    s_gdn, o_gdn_seq = jax.lax.scan(_gdn_step, s0_32, gdn_xs)
    o_gdn = jnp.moveaxis(o_gdn_seq, 0, 2)
    assert float(jnp.max(jnp.abs(o_emd - o_gdn))) < 1e-7
    assert float(jnp.max(jnp.abs(s_emd - s_gdn))) < 1e-7

    q, k, v, w, a, e, eta, _, reset = _make_emd_inputs(
        jax.random.key(303),
        batch=1,
        heads=2,
        seq_len=16,
        head_dim=8,
        dtype=jnp.dtype(jnp.bfloat16),
        zero_eta=True,
    )
    o_chk, (s_chk, m_chk) = emd_rule_chunkwise(
        q * 50.0,
        k * 10.0,
        v * 50.0,
        w * 5.0,
        a,
        e,
        eta,
        chunk_size=8,
        reset_mask=reset,
        max_state_norm=1e3,
    )
    assert o_chk.dtype == jnp.bfloat16
    assert s_chk.dtype == jnp.float32
    assert m_chk.dtype == jnp.float32
    assert not bool(jnp.any(jnp.isnan(o_chk)))
    assert not bool(jnp.any(jnp.isinf(o_chk)))
    max_s_norm = float(jnp.max(jnp.sqrt(jnp.sum(jnp.square(s_chk), axis=(-2, -1)))))
    assert max_s_norm <= 1e3 + 1e-2


@pytest.mark.eng
def test_emd_rule_gradcheck_f64() -> None:
    with jax.enable_x64():
        q, k, v, w, a, e, eta, (s0, m0), reset = _make_emd_inputs(
            jax.random.key(404),
            batch=1,
            heads=2,
            seq_len=8,
            head_dim=4,
            dtype=jnp.dtype(jnp.float64),
            zero_eta=False,
        )

        def _fn(
            q_i: jax.Array,
            k_i: jax.Array,
            v_i: jax.Array,
            w_i: jax.Array,
            a_i: jax.Array,
            e_i: jax.Array,
            eta_i: jax.Array,
            s0_i: jax.Array,
            m0_i: jax.Array,
        ) -> jax.Array:
            out, (sf, mf) = emd_rule_chunkwise(
                q_i,
                k_i,
                v_i,
                w_i,
                a_i,
                e_i,
                eta_i,
                chunk_size=4,
                initial_state=(s0_i, m0_i),
                reset_mask=reset,
            )
            return jnp.sum(out) + 0.1 * jnp.sum(sf) + 0.1 * jnp.sum(mf)

        jax.test_util.check_grads(
            _fn,
            (q, k, v, w, a, e, eta, s0, m0),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
        )
