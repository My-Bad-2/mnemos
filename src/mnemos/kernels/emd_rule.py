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
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mnemos.kernels.dispatch import (
    KernelTier,
    resolve_kernel_tier,
    triton_compiler_params,
)

if TYPE_CHECKING:
    from mnemos.config.engine import KernelBackend
    from mnemos.device import DeviceSpec

EMDState = tuple[jax.Array, jax.Array]


def _state_dtype_for(x: jax.Array) -> jnp.dtype:
    return jnp.dtype(jnp.float64) if x.dtype == jnp.float64 else jnp.dtype(jnp.float32)


def _normalize_scalar_gate(gate: jax.Array, batch: int, heads: int, seq_len: int) -> jax.Array:
    if gate.ndim == 4 and gate.shape[-1] == 1:
        return gate[..., 0]
    if gate.ndim == 3 and gate.shape == (batch, heads, seq_len):
        return gate
    raise ValueError(
        f"Expected scalar gate shape {(batch, heads, seq_len, 1)} or "
        f"{(batch, heads, seq_len)}, got {gate.shape}"
    )


def _prepare_initial_state(
    initial_state: EMDState | None,
    batch: int,
    heads: int,
    head_dim: int,
    state_dtype: jnp.dtype,
) -> EMDState:
    if initial_state is None:
        zeros = jnp.zeros((batch, heads, head_dim, head_dim), dtype=state_dtype)
        return zeros, zeros
    s0, m0 = initial_state
    return s0.astype(state_dtype), m0.astype(state_dtype)


def _prepare_reset_mask(
    reset_mask: jax.Array | None,
    batch: int,
    seq_len: int,
) -> jax.Array:
    if reset_mask is None:
        return jnp.zeros((batch, seq_len), dtype=jnp.bool_)
    if reset_mask.shape != (batch, seq_len):
        raise ValueError(
            f"reset_mask must have shape {(batch, seq_len)}, got {reset_mask.shape}"
        )
    return reset_mask.astype(jnp.bool_)


def _log_domain_clamp_state(
    state_s: jax.Array,
    state_m: jax.Array,
    max_state_norm: float | None,
) -> EMDState:
    """xLSTM-style log-domain normalizer clamping ||S||_F <= max_state_norm."""
    if max_state_norm is None:
        return state_s, state_m
    log_cap = jnp.asarray(math.log(max_state_norm), dtype=state_s.dtype)
    sq_norm = jnp.sum(jnp.square(state_s), axis=(-2, -1), keepdims=True)
    log_norm = 0.5 * jnp.log(jnp.maximum(sq_norm, jnp.asarray(1e-30, dtype=state_s.dtype)))
    excess = jax.nn.relu(log_norm - log_cap)
    scale = jnp.exp(-excess)
    return state_s * scale, state_m * scale


def emd_rule_recurrent(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    w: jax.Array,
    a: jax.Array,
    e: jax.Array,
    eta: jax.Array,
    *,
    initial_state: EMDState | None = None,
    reset_mask: jax.Array | None = None,
    max_state_norm: float | None = 1e4,
) -> tuple[jax.Array, EMDState]:
    """Exact sequential EMD-Rule recurrence via ``jax.lax.scan``."""
    out_dtype = q.dtype
    state_dtype = _state_dtype_for(q)
    batch, heads, seq_len, head_dim = q.shape

    q_acc = q.astype(state_dtype)
    k_acc = k.astype(state_dtype)
    v_acc = v.astype(state_dtype)
    w_acc = w.astype(state_dtype)
    a_acc = _normalize_scalar_gate(a, batch, heads, seq_len).astype(state_dtype)
    e_acc = _normalize_scalar_gate(e, batch, heads, seq_len).astype(state_dtype)
    eta_acc = _normalize_scalar_gate(eta, batch, heads, seq_len).astype(state_dtype)

    s0, m0 = _prepare_initial_state(initial_state, batch, heads, head_dim, state_dtype)
    rst = _prepare_reset_mask(reset_mask, batch, seq_len)

    def _step(
        carry: EMDState,
        inputs: tuple[jax.Array, ...],
    ) -> tuple[EMDState, jax.Array]:
        state_s, state_m = carry
        qt, kt, vt, wt, at, et, etat, rst_t = inputs
        keep = (~rst_t)[:, None, None, None].astype(state_dtype)
        state_s = state_s * keep
        state_m = state_m * keep

        sk = jnp.einsum(
            "bhde,bhe->bhd",
            state_s,
            kt,
            precision=jax.lax.Precision.HIGHEST,
        )
        u = wt * vt - (et * at)[..., None] * sk
        state_m = etat[..., None, None] * state_m + jnp.einsum(
            "bhd,bhe->bhde",
            u,
            kt,
            precision=jax.lax.Precision.HIGHEST,
        )
        state_s = at[..., None, None] * state_s + state_m
        state_s, state_m = _log_domain_clamp_state(state_s, state_m, max_state_norm)
        out_t = jnp.einsum(
            "bhde,bhe->bhd",
            state_s,
            qt,
            precision=jax.lax.Precision.HIGHEST,
        )
        return (state_s, state_m), out_t

    if seq_len == 1:
        (s_final, m_final), out_t = _step(
            (s0, m0),
            (
                q_acc[:, :, 0, :],
                k_acc[:, :, 0, :],
                v_acc[:, :, 0, :],
                w_acc[:, :, 0, :],
                a_acc[:, :, 0],
                e_acc[:, :, 0],
                eta_acc[:, :, 0],
                rst[:, 0],
            ),
        )
        return out_t[:, :, None, :].astype(out_dtype), (s_final, m_final)

    scan_inputs = (
        jnp.moveaxis(q_acc, 2, 0),
        jnp.moveaxis(k_acc, 2, 0),
        jnp.moveaxis(v_acc, 2, 0),
        jnp.moveaxis(w_acc, 2, 0),
        jnp.moveaxis(a_acc, 2, 0),
        jnp.moveaxis(e_acc, 2, 0),
        jnp.moveaxis(eta_acc, 2, 0),
        jnp.moveaxis(rst, 1, 0),
    )
    (s_final, m_final), out_seq = jax.lax.scan(_step, (s0, m0), scan_inputs)
    out = jnp.moveaxis(out_seq, 0, 2).astype(out_dtype)
    return out, (s_final, m_final)


def _prefix_prod_matrix(x: jax.Array, reset_bool: jax.Array) -> jax.Array:
    """Closed-form segment-aware prefix product matrix ``m[t, j] = prod_{r=j..t} x[r]``."""
    c_len = x.shape[-1]
    dt = x.dtype
    is_z = reset_bool | (x <= jnp.asarray(0.0, dtype=dt))
    seg = jnp.cumsum(is_z.astype(jnp.int32), axis=-1)
    seg_ext = jnp.concatenate([jnp.zeros_like(seg[..., :1]), seg], axis=-1)
    safe_x = jnp.where(is_z, jnp.asarray(1.0, dtype=dt), x)
    cs = jnp.cumsum(jnp.log(safe_x), axis=-1)
    cs_ext = jnp.concatenate([jnp.zeros_like(cs[..., :1]), cs], axis=-1)
    t_idx = jnp.arange(1, c_len + 1)[:, None]
    j_idx = jnp.arange(0, c_len + 1)[None, :]
    valid = (j_idx <= t_idx) & (seg_ext[..., 1:, None] == seg_ext[..., None, :])
    diff = jnp.where(
        valid,
        cs[..., :, None] - cs_ext[..., None, :],
        jnp.asarray(-1e9, dtype=dt),
    )
    return jnp.where(valid, jnp.exp(diff), jnp.asarray(0.0, dtype=dt))


def _inv_unit_lower(l_strict: jax.Array, use_bf16_mm: bool) -> jax.Array:
    """Invert unit lower-triangular ``(I + L_strict)`` via batched recursive 2x2 halving."""
    dt = l_strict.dtype
    mm_dtype = jnp.dtype(jnp.bfloat16) if (use_bf16_mm and dt == jnp.float32) else dt
    mm_prec = None if (use_bf16_mm and dt == jnp.float32) else jax.lax.Precision.HIGHEST

    def _rec(m_mat: jax.Array) -> jax.Array:
        n = m_mat.shape[-1]
        if n == 1:
            return jnp.ones_like(m_mat)
        if n == 2:
            return jnp.eye(2, dtype=dt) - jnp.tril(m_mat, -1)
        half = n // 2
        a11 = m_mat[..., :half, :half]
        a21 = m_mat[..., half:, :half]
        a22 = m_mat[..., half:, half:]
        both_inv = _rec(jnp.stack([a11, a22], axis=-3))
        inv11 = both_inv[..., 0, :, :]
        inv22 = both_inv[..., 1, :, :]
        step1 = jnp.matmul(
            inv22.astype(mm_dtype),
            a21.astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=dt,
        )
        inv21 = -jnp.matmul(
            step1.astype(mm_dtype),
            inv11.astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=dt,
        )
        top = jnp.concatenate([inv11, jnp.zeros_like(inv21)], axis=-1)
        bot = jnp.concatenate([inv21, inv22], axis=-1)
        return jnp.concatenate([top, bot], axis=-2)

    return _rec(l_strict)


@partial(jax.custom_vjp, nondiff_argnums=(2,))
def _solve_unit_lower_tri(
    l_strict: jax.Array,
    rhs: jax.Array,
    use_bf16_mm: bool,
) -> jax.Array:
    dt = l_strict.dtype
    mm_dtype = jnp.dtype(jnp.bfloat16) if (use_bf16_mm and dt == jnp.float32) else dt
    mm_prec = None if (use_bf16_mm and dt == jnp.float32) else jax.lax.Precision.HIGHEST
    a_inv = _inv_unit_lower(l_strict, use_bf16_mm)
    return jnp.matmul(
        a_inv.astype(mm_dtype),
        rhs.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=dt,
    )


def _solve_unit_lower_tri_fwd(
    l_strict: jax.Array,
    rhs: jax.Array,
    use_bf16_mm: bool,
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    dt = l_strict.dtype
    mm_dtype = jnp.dtype(jnp.bfloat16) if (use_bf16_mm and dt == jnp.float32) else dt
    mm_prec = None if (use_bf16_mm and dt == jnp.float32) else jax.lax.Precision.HIGHEST
    a_inv = _inv_unit_lower(l_strict, use_bf16_mm)
    x = jnp.matmul(
        a_inv.astype(mm_dtype),
        rhs.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=dt,
    )
    return x, (a_inv, x)


def _solve_unit_lower_tri_bwd(
    use_bf16_mm: bool,
    residuals: tuple[jax.Array, jax.Array],
    dx: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    a_inv, x = residuals
    dt = dx.dtype
    mm_dtype = jnp.dtype(jnp.bfloat16) if (use_bf16_mm and dt == jnp.float32) else dt
    mm_prec = None if (use_bf16_mm and dt == jnp.float32) else jax.lax.Precision.HIGHEST
    drhs = jnp.matmul(
        a_inv.swapaxes(-1, -2).astype(mm_dtype),
        dx.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=dt,
    )
    dl = -jnp.tril(
        jnp.matmul(
            drhs.astype(mm_dtype),
            x.swapaxes(-1, -2).astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=dt,
        ),
        k=-1,
    )
    return dl, drhs


_solve_unit_lower_tri.defvjp(_solve_unit_lower_tri_fwd, _solve_unit_lower_tri_bwd)


def _compute_wy_factors(
    q_acc: jax.Array,
    k_acc: jax.Array,
    v_acc: jax.Array,
    w_acc: jax.Array,
    a_acc: jax.Array,
    e_acc: jax.Array,
    eta_acc: jax.Array,
    rst: jax.Array,
    *,
    chunk_size: int,
    compute_dtype: jnp.dtype,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Compute parallel intra-chunk WY operators ``O(T/C)`` across all chunks."""
    state_dtype = q_acc.dtype
    batch, heads, seq_len, head_dim = q_acc.shape
    bh = batch * heads
    num_chunks = seq_len // chunk_size
    c_len = chunk_size
    use_bf16_mm = compute_dtype == jnp.bfloat16 and state_dtype == jnp.float32
    mm_dtype = jnp.dtype(jnp.bfloat16) if use_bf16_mm else state_dtype
    mm_prec = None if use_bf16_mm else jax.lax.Precision.HIGHEST

    def _chunk4(x: jax.Array) -> jax.Array:
        return x.reshape(bh, num_chunks, c_len, head_dim)

    qc = _chunk4(q_acc)
    kc = _chunk4(k_acc)
    vc = _chunk4(v_acc)
    wc = _chunk4(w_acc)
    ac = a_acc.reshape(bh, num_chunks, c_len)
    ec = e_acc.reshape(bh, num_chunks, c_len)
    etac = eta_acc.reshape(bh, num_chunks, c_len)
    rst_bh = jnp.broadcast_to(rst[:, None, :], (batch, heads, seq_len)).reshape(
        bh, num_chunks, c_len
    )

    keep = (~rst_bh).astype(state_dtype)
    at = ac * keep
    etat = etac * keep

    init_row = jnp.zeros((bh, num_chunks, 1, c_len + 1), dtype=state_dtype).at[..., 0, 0].set(1.0)
    zero_row = jnp.zeros((bh, num_chunks, 1, c_len + 1), dtype=state_dtype)

    al = _prefix_prod_matrix(at, rst_bh)
    be = _prefix_prod_matrix(etat, rst_bh)
    al_p = jnp.concatenate([init_row, al[..., :-1, :]], axis=-2)
    be_p = jnp.concatenate([init_row, be[..., :-1, :]], axis=-2)
    ga = jnp.matmul(
        al[..., 1:],
        etat[..., :, None] * be_p,
        precision=jax.lax.Precision.HIGHEST,
    )
    ga_p = jnp.concatenate([zero_row, ga[..., :-1, :]], axis=-2)

    al_init = al[..., 0]
    ga_init = ga[..., 0]
    al_prev_init = al_p[..., 0]
    ga_prev_init = ga_p[..., 0]

    gamma = al[..., 1:] + ga[..., 1:]
    gamma_prev = al_p[..., 1:] + ga_p[..., 1:]
    beta = be[..., 1:]

    kc_mm = kc.astype(mm_dtype)
    qc_mm = qc.astype(mm_dtype)
    kk = jnp.matmul(
        kc_mm,
        kc_mm.swapaxes(-1, -2),
        precision=mm_prec,
        preferred_element_type=state_dtype,
    )
    ea = (ec * at)[..., None]
    lower_mat = jnp.tril(ea * gamma_prev * kk, k=-1)

    rhs_v = wc * vc
    rhs_s = (ec * at * al_prev_init)[..., None] * kc
    rhs_m = (ec * at * ga_prev_init)[..., None] * kc
    rhs = jnp.concatenate([rhs_v, rhs_s, rhs_m], axis=-1)

    if c_len in (16, 32, 64):
        solved = _solve_unit_lower_tri(lower_mat, rhs, False)
    else:
        sys_mat = jnp.eye(c_len, dtype=state_dtype) + lower_mat
        solved = jax.scipy.linalg.solve_triangular(
            sys_mat, rhs, lower=True, unit_diagonal=True
        )
    uv, ws, wm = jnp.split(solved, 3, axis=-1)

    qk = jnp.matmul(
        qc_mm,
        kc_mm.swapaxes(-1, -2),
        precision=mm_prec,
        preferred_element_type=state_dtype,
    )
    a_intra = gamma * qk

    al_end = al[..., -1, 0]
    ga_end = ga[..., -1, 0]
    be_end = be[..., -1, 0]
    gamma_end = gamma[..., -1, :]
    beta_end = beta[..., -1, :]

    return (
        qc,
        kc,
        uv,
        ws,
        wm,
        a_intra,
        al_init,
        ga_init,
        al_end,
        ga_end,
        be_end,
        gamma_end,
        beta_end,
    )


def _stage2_xla(
    qc: jax.Array,
    kc: jax.Array,
    uv: jax.Array,
    ws: jax.Array,
    wm: jax.Array,
    a_intra: jax.Array,
    al_init: jax.Array,
    ga_init: jax.Array,
    al_end: jax.Array,
    ga_end: jax.Array,
    be_end: jax.Array,
    gamma_end: jax.Array,
    beta_end: jax.Array,
    init_s_bh: jax.Array,
    init_m_bh: jax.Array,
    *,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    state_dtype = qc.dtype
    use_bf16_mm = compute_dtype == jnp.bfloat16 and state_dtype == jnp.float32
    mm_dtype = jnp.dtype(jnp.bfloat16) if use_bf16_mm else state_dtype
    mm_prec = None if use_bf16_mm else jax.lax.Precision.HIGHEST

    def _chunk_step(
        carry: EMDState,
        xs: tuple[jax.Array, ...],
    ) -> tuple[EMDState, jax.Array]:
        state_s, state_m = carry
        (
            q_c,
            k_c,
            uv_c,
            ws_c,
            wm_c,
            a_intra_c,
            ali_c,
            gai_c,
            ale_c,
            gae_c,
            bee_c,
            ge_c,
            be_e_c,
        ) = xs

        s_t_mm = state_s.swapaxes(-1, -2).astype(mm_dtype)
        m_t_mm = state_m.swapaxes(-1, -2).astype(mm_dtype)
        u_c = (
            uv_c
            - jnp.matmul(
                ws_c.astype(mm_dtype),
                s_t_mm,
                precision=mm_prec,
                preferred_element_type=state_dtype,
            )
            - jnp.matmul(
                wm_c.astype(mm_dtype),
                m_t_mm,
                precision=mm_prec,
                preferred_element_type=state_dtype,
            )
        )
        q_c_mm = q_c.astype(mm_dtype)
        u_c_mm = u_c.astype(mm_dtype)
        k_c_mm = k_c.astype(mm_dtype)
        o_s = ali_c[..., None] * jnp.matmul(
            q_c_mm,
            s_t_mm,
            precision=mm_prec,
            preferred_element_type=state_dtype,
        )
        o_m = gai_c[..., None] * jnp.matmul(
            q_c_mm,
            m_t_mm,
            precision=mm_prec,
            preferred_element_type=state_dtype,
        )
        o_intra = jnp.matmul(
            a_intra_c.astype(mm_dtype),
            u_c_mm,
            precision=mm_prec,
            preferred_element_type=state_dtype,
        )
        o_c = o_s + o_m + o_intra

        s_next = (
            ale_c[..., None, None] * state_s
            + gae_c[..., None, None] * state_m
            + jnp.matmul(
                (ge_c[..., None] * u_c).astype(mm_dtype).swapaxes(-1, -2),
                k_c_mm,
                precision=mm_prec,
                preferred_element_type=state_dtype,
            )
        )
        m_next = (
            bee_c[..., None, None] * state_m
            + jnp.matmul(
                (be_e_c[..., None] * u_c).astype(mm_dtype).swapaxes(-1, -2),
                k_c_mm,
                precision=mm_prec,
                preferred_element_type=state_dtype,
            )
        )
        s_next, m_next = _log_domain_clamp_state(s_next, m_next, max_state_norm)
        return (s_next, m_next), o_c

    scan_xs = tuple(
        jnp.moveaxis(arr, 1, 0)
        for arr in (
            qc,
            kc,
            uv,
            ws,
            wm,
            a_intra,
            al_init,
            ga_init,
            al_end,
            ga_end,
            be_end,
            gamma_end,
            beta_end,
        )
    )
    (s_final_bh, m_final_bh), out_chunks = jax.lax.scan(
        _chunk_step,
        (init_s_bh, init_m_bh),
        scan_xs,
    )
    return jnp.moveaxis(out_chunks, 0, 1), s_final_bh, m_final_bh


def _stage2_pallas_fwd_only(
    qc: jax.Array,
    kc: jax.Array,
    uv: jax.Array,
    ws: jax.Array,
    wm: jax.Array,
    a_intra: jax.Array,
    al_init: jax.Array,
    ga_init: jax.Array,
    al_end: jax.Array,
    ga_end: jax.Array,
    be_end: jax.Array,
    gamma_end: jax.Array,
    beta_end: jax.Array,
    init_s_bh: jax.Array,
    init_m_bh: jax.Array,
    chunk_size: int,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
    tier: KernelTier,
    *,
    save_history: bool = False,
) -> tuple[Any, ...]:
    """Pallas SRAM state-carry kernel over ``(B * H,)`` with optional history for VJP."""
    del chunk_size
    bh, num_chunks, c_len, head_dim = qc.shape
    seq_len = num_chunks * c_len
    ncd = num_chunks * head_dim
    use_bf16_mm = compute_dtype == jnp.bfloat16
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    qc_flat = qc.reshape(bh, seq_len, head_dim)
    kc_flat = kc.reshape(bh, seq_len, head_dim)
    uv_flat = uv.reshape(bh, seq_len, head_dim)
    ws_flat = ws.reshape(bh, seq_len, head_dim)
    wm_flat = wm.reshape(bh, seq_len, head_dim)
    ai_flat = a_intra.reshape(bh, seq_len, c_len)
    ali_flat = al_init.reshape(bh, seq_len)
    gai_flat = ga_init.reshape(bh, seq_len)

    def _run_kernel(
        ker_fn: Any,
        out_shape: tuple[jax.ShapeDtypeStruct, ...],
        out_specs: list[pl.BlockSpec],
        name: str,
    ) -> tuple[jax.Array, ...]:
        return pl.pallas_call(
            ker_fn,
            out_shape=out_shape,
            grid=(bh,),
            in_specs=[
                pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, seq_len, c_len), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, seq_len), lambda i: (i, 0)),
                pl.BlockSpec((None, seq_len), lambda i: (i, 0)),
                pl.BlockSpec((None, num_chunks), lambda i: (i, 0)),
                pl.BlockSpec((None, num_chunks), lambda i: (i, 0)),
                pl.BlockSpec((None, num_chunks), lambda i: (i, 0)),
                pl.BlockSpec((None, num_chunks, c_len), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, num_chunks, c_len), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
            ],
            out_specs=out_specs,
            compiler_params=cp,
            name=name,
        )(
            qc_flat,
            kc_flat,
            uv_flat,
            ws_flat,
            wm_flat,
            ai_flat,
            ali_flat,
            gai_flat,
            al_end,
            ga_end,
            be_end,
            gamma_end,
            beta_end,
            init_s_bh,
            init_m_bh,
        )

    def _chunk_step_body(
        c: int,
        carry: tuple[jax.Array, jax.Array],
        refs: tuple[Any, ...],
        hist_refs: tuple[Any, Any, Any, Any] | None,
    ) -> tuple[jax.Array, jax.Array]:
        (
            q_ref,
            k_ref,
            uv_ref,
            ws_ref,
            wm_ref,
            ai_ref,
            ali_ref,
            gai_ref,
            ale_ref,
            gae_ref,
            bee_ref,
            ge_ref,
            be_e_ref,
            o_ref,
        ) = refs
        st_s, st_m = carry
        c0 = c * c_len
        if hist_refs is not None:
            sh_ref, mh_ref, _, _ = hist_refs
            d0 = c * head_dim
            sh_ref[pl.ds(d0, head_dim), :] = st_s
            mh_ref[pl.ds(d0, head_dim), :] = st_m
        if use_bf16_mm:
            s_t = st_s.T.astype(jnp.bfloat16)
            m_t = st_m.T.astype(jnp.bfloat16)
            u_c = (
                uv_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
                - jnp.dot(
                    ws_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16),
                    s_t,
                    preferred_element_type=jnp.float32,
                )
                - jnp.dot(
                    wm_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16),
                    m_t,
                    preferred_element_type=jnp.float32,
                )
            )
            if hist_refs is not None:
                hist_refs[2][pl.ds(c0, c_len), :] = u_c
            q_c = q_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16)
            a_i = ai_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16)
            u_mm = u_c.astype(jnp.bfloat16)
            o_c = (
                ali_ref[pl.ds(c0, c_len)][:, None]
                * jnp.dot(q_c, s_t, preferred_element_type=jnp.float32)
                + gai_ref[pl.ds(c0, c_len)][:, None]
                * jnp.dot(q_c, m_t, preferred_element_type=jnp.float32)
                + jnp.dot(a_i, u_mm, preferred_element_type=jnp.float32)
            )
            o_ref[pl.ds(c0, c_len), :] = o_c
            k_c = k_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16)
            ge_c = (ge_ref[c, :][:, None] * u_c).astype(jnp.bfloat16)
            be_c = (be_e_ref[c, :][:, None] * u_c).astype(jnp.bfloat16)
            s_n = (
                ale_ref[c] * st_s
                + gae_ref[c] * st_m
                + jnp.dot(ge_c.T, k_c, preferred_element_type=jnp.float32)
            )
            m_n = bee_ref[c] * st_m + jnp.dot(be_c.T, k_c, preferred_element_type=jnp.float32)
        else:
            s_t = st_s.T
            m_t = st_m.T
            u_c = (
                uv_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
                - jnp.dot(
                    ws_ref[pl.ds(c0, c_len), :].astype(jnp.float32),
                    s_t,
                    precision=jax.lax.Precision.HIGHEST,
                )
                - jnp.dot(
                    wm_ref[pl.ds(c0, c_len), :].astype(jnp.float32),
                    m_t,
                    precision=jax.lax.Precision.HIGHEST,
                )
            )
            if hist_refs is not None:
                hist_refs[2][pl.ds(c0, c_len), :] = u_c
            q_c = q_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
            a_i = ai_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
            o_c = (
                ali_ref[pl.ds(c0, c_len)][:, None]
                * jnp.dot(q_c, s_t, precision=jax.lax.Precision.HIGHEST)
                + gai_ref[pl.ds(c0, c_len)][:, None]
                * jnp.dot(q_c, m_t, precision=jax.lax.Precision.HIGHEST)
                + jnp.dot(a_i, u_c, precision=jax.lax.Precision.HIGHEST)
            )
            o_ref[pl.ds(c0, c_len), :] = o_c
            k_c = k_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
            ge_c = ge_ref[c, :][:, None] * u_c
            be_c = be_e_ref[c, :][:, None] * u_c
            s_n = (
                ale_ref[c] * st_s
                + gae_ref[c] * st_m
                + jnp.dot(ge_c.T, k_c, precision=jax.lax.Precision.HIGHEST)
            )
            m_n = bee_ref[c] * st_m + jnp.dot(
                be_c.T, k_c, precision=jax.lax.Precision.HIGHEST
            )

        if max_state_norm is not None:
            log_cap = jnp.asarray(math.log(max_state_norm), dtype=jnp.float32)
            sq_norm = jnp.sum(jnp.square(s_n))
            log_norm = 0.5 * jnp.log(jnp.maximum(sq_norm, jnp.asarray(1e-30, dtype=jnp.float32)))
            excess = jax.nn.relu(log_norm - log_cap)
            scale = jnp.exp(-excess)
            s_n = s_n * scale
            m_n = m_n * scale
            if hist_refs is not None:
                hist_refs[3][c] = scale
        elif hist_refs is not None:
            hist_refs[3][c] = 1.0
        return s_n, m_n

    if not save_history:
        def _ker_nohist(
            q_ref: jax.Array,
            k_ref: jax.Array,
            uv_ref: jax.Array,
            ws_ref: jax.Array,
            wm_ref: jax.Array,
            ai_ref: jax.Array,
            ali_ref: jax.Array,
            gai_ref: jax.Array,
            ale_ref: jax.Array,
            gae_ref: jax.Array,
            bee_ref: jax.Array,
            ge_ref: jax.Array,
            be_e_ref: jax.Array,
            s0_ref: jax.Array,
            m0_ref: jax.Array,
            o_ref: jax.Array,
            sf_ref: jax.Array,
            mf_ref: jax.Array,
        ) -> None:
            refs = (
                q_ref,
                k_ref,
                uv_ref,
                ws_ref,
                wm_ref,
                ai_ref,
                ali_ref,
                gai_ref,
                ale_ref,
                gae_ref,
                bee_ref,
                ge_ref,
                be_e_ref,
                o_ref,
            )
            sf, mf = jax.lax.fori_loop(
                0,
                num_chunks,
                lambda c, carry: _chunk_step_body(c, carry, refs, None),
                (s0_ref[...].astype(jnp.float32), m0_ref[...].astype(jnp.float32)),
            )
            sf_ref[...] = sf
            mf_ref[...] = mf

        out_flat, s_final, m_final = _run_kernel(
            _ker_nohist,
            out_shape=(
                jax.ShapeDtypeStruct((bh, seq_len, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((bh, head_dim, head_dim), jnp.float32),
                jax.ShapeDtypeStruct((bh, head_dim, head_dim), jnp.float32),
            ),
            out_specs=[
                pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
                pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
            ],
            name="mnemos_emd_state_carry",
        )
        return out_flat.reshape(bh, num_chunks, c_len, head_dim), s_final, m_final

    def _ker_hist(
        q_ref: jax.Array,
        k_ref: jax.Array,
        uv_ref: jax.Array,
        ws_ref: jax.Array,
        wm_ref: jax.Array,
        ai_ref: jax.Array,
        ali_ref: jax.Array,
        gai_ref: jax.Array,
        ale_ref: jax.Array,
        gae_ref: jax.Array,
        bee_ref: jax.Array,
        ge_ref: jax.Array,
        be_e_ref: jax.Array,
        s0_ref: jax.Array,
        m0_ref: jax.Array,
        o_ref: jax.Array,
        sf_ref: jax.Array,
        mf_ref: jax.Array,
        sh_ref: jax.Array,
        mh_ref: jax.Array,
        uh_ref: jax.Array,
        sch_ref: jax.Array,
    ) -> None:
        refs = (
            q_ref,
            k_ref,
            uv_ref,
            ws_ref,
            wm_ref,
            ai_ref,
            ali_ref,
            gai_ref,
            ale_ref,
            gae_ref,
            bee_ref,
            ge_ref,
            be_e_ref,
            o_ref,
        )
        hrefs = (sh_ref, mh_ref, uh_ref, sch_ref)
        sf, mf = jax.lax.fori_loop(
            0,
            num_chunks,
            lambda c, carry: _chunk_step_body(c, carry, refs, hrefs),
            (s0_ref[...].astype(jnp.float32), m0_ref[...].astype(jnp.float32)),
        )
        sf_ref[...] = sf
        mf_ref[...] = mf

    out_flat, s_final, m_final, sh_flat, mh_flat, u_flat, sc_hist = _run_kernel(
        _ker_hist,
        out_shape=(
            jax.ShapeDtypeStruct((bh, seq_len, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, head_dim, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, head_dim, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, ncd, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, ncd, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, seq_len, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, num_chunks), jnp.float32),
        ),
        out_specs=[
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, num_chunks), lambda i: (i, 0)),
        ],
        name="mnemos_emd_state_carry_hist",
    )
    return (
        out_flat.reshape(bh, num_chunks, c_len, head_dim),
        s_final,
        m_final,
        sh_flat.reshape(bh, num_chunks, head_dim, head_dim),
        mh_flat.reshape(bh, num_chunks, head_dim, head_dim),
        u_flat.reshape(bh, num_chunks, c_len, head_dim),
        sc_hist,
    )


def _stage2_pallas_bwd_impl(
    residuals: tuple[jax.Array, ...],
    cotangents: tuple[jax.Array, jax.Array, jax.Array],
    *,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
    tier: KernelTier,
) -> tuple[jax.Array, ...]:
    (
        qc,
        kc,
        ws,
        wm,
        ai,
        ali,
        gai,
        ale,
        gae,
        bee,
        ge,
        bee_e,
        s_hist,
        m_hist,
        u_chunk,
        sc_hist,
        sf,
        mf,
    ) = residuals
    do_c, dsf, dmf = cotangents
    bh, nc, c_len, head_dim = qc.shape
    seq_len = nc * c_len
    ncd = nc * head_dim
    use_bf16_mm = compute_dtype == jnp.bfloat16
    mm_dtype = jnp.dtype(jnp.bfloat16) if use_bf16_mm else jnp.dtype(jnp.float32)
    mm_prec = None if use_bf16_mm else jax.lax.Precision.HIGHEST
    cp = triton_compiler_params(tier, num_warps=4, num_stages=1)

    q_s = jnp.matmul(
        qc.astype(mm_dtype),
        s_hist.astype(mm_dtype).swapaxes(-1, -2),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    q_m = jnp.matmul(
        qc.astype(mm_dtype),
        m_hist.astype(mm_dtype).swapaxes(-1, -2),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    dai = jnp.matmul(
        do_c.astype(mm_dtype),
        u_chunk.astype(mm_dtype).swapaxes(-1, -2),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    dali = jnp.sum(do_c * q_s, axis=-1)
    dgai = jnp.sum(do_c * q_m, axis=-1)
    do_ali = (ali[..., None] * do_c).astype(mm_dtype)
    do_gai = (gai[..., None] * do_c).astype(mm_dtype)
    dq = (
        jnp.matmul(
            do_ali,
            s_hist.astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=jnp.float32,
        )
        + jnp.matmul(
            do_gai,
            m_hist.astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=jnp.float32,
        )
    )
    ds_o = jnp.matmul(
        do_ali.swapaxes(-1, -2),
        qc.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    dm_o = jnp.matmul(
        do_gai.swapaxes(-1, -2),
        qc.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    du_o = jnp.matmul(
        ai.astype(mm_dtype).swapaxes(-1, -2),
        do_c.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )

    s_after = jnp.concatenate([s_hist[:, 1:], sf[:, None]], axis=1).reshape(bh, ncd, head_dim)
    m_after = jnp.concatenate([m_hist[:, 1:], mf[:, None]], axis=1).reshape(bh, ncd, head_dim)

    def _bwd_ker(
        k_ref: jax.Array,
        ws_ref: jax.Array,
        wm_ref: jax.Array,
        ale_ref: jax.Array,
        gae_ref: jax.Array,
        bee_ref: jax.Array,
        ge_ref: jax.Array,
        bee_e_ref: jax.Array,
        sa_ref: jax.Array,
        ma_ref: jax.Array,
        sch_ref: jax.Array,
        duo_ref: jax.Array,
        dso_ref: jax.Array,
        dmo_ref: jax.Array,
        dsf_ref: jax.Array,
        dmf_ref: jax.Array,
        du_out_ref: jax.Array,
        dsr_out_ref: jax.Array,
        dmr_out_ref: jax.Array,
        ds0_ref: jax.Array,
        dm0_ref: jax.Array,
    ) -> None:
        def _rev_body(rev_c: int, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            ds, dm = carry
            c = nc - 1 - rev_c
            c0 = c * c_len
            d0 = c * head_dim
            if max_state_norm is not None:
                sc = sch_ref[c]
                sa_c = sa_ref[pl.ds(d0, head_dim), :]
                ma_c = ma_ref[pl.ds(d0, head_dim), :]
                proj = (jnp.sum(ds * sa_c) + jnp.sum(dm * ma_c)) / jnp.asarray(
                    float(max_state_norm) ** 2, dtype=jnp.float32
                )
                ds_r = jnp.where(sc < 1.0, sc * (ds - proj * sa_c), ds)
                dm_r = jnp.where(sc < 1.0, sc * dm, dm)
            else:
                ds_r = ds
                dm_r = dm
            dsr_out_ref[pl.ds(d0, head_dim), :] = ds_r
            dmr_out_ref[pl.ds(d0, head_dim), :] = dm_r
            if use_bf16_mm:
                k_c = k_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16)
                du_c = (
                    duo_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
                    + ge_ref[c, :][:, None]
                    * jnp.dot(k_c, ds_r.T.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                    + bee_e_ref[c, :][:, None]
                    * jnp.dot(k_c, dm_r.T.astype(jnp.bfloat16), preferred_element_type=jnp.float32)
                )
                du_c_mm = du_c.astype(jnp.bfloat16)
                ds_next = (
                    ale_ref[c] * ds_r
                    + dso_ref[pl.ds(d0, head_dim), :]
                    - jnp.dot(
                        du_c_mm.T,
                        ws_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16),
                        preferred_element_type=jnp.float32,
                    )
                )
                dm_next = (
                    gae_ref[c] * ds_r
                    + bee_ref[c] * dm_r
                    + dmo_ref[pl.ds(d0, head_dim), :]
                    - jnp.dot(
                        du_c_mm.T,
                        wm_ref[pl.ds(c0, c_len), :].astype(jnp.bfloat16),
                        preferred_element_type=jnp.float32,
                    )
                )
            else:
                k_c = k_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
                du_c = (
                    duo_ref[pl.ds(c0, c_len), :].astype(jnp.float32)
                    + ge_ref[c, :][:, None]
                    * jnp.dot(k_c, ds_r.T, precision=jax.lax.Precision.HIGHEST)
                    + bee_e_ref[c, :][:, None]
                    * jnp.dot(k_c, dm_r.T, precision=jax.lax.Precision.HIGHEST)
                )
                ds_next = (
                    ale_ref[c] * ds_r
                    + dso_ref[pl.ds(d0, head_dim), :]
                    - jnp.dot(
                        du_c.T,
                        ws_ref[pl.ds(c0, c_len), :].astype(jnp.float32),
                        precision=jax.lax.Precision.HIGHEST,
                    )
                )
                dm_next = (
                    gae_ref[c] * ds_r
                    + bee_ref[c] * dm_r
                    + dmo_ref[pl.ds(d0, head_dim), :]
                    - jnp.dot(
                        du_c.T,
                        wm_ref[pl.ds(c0, c_len), :].astype(jnp.float32),
                        precision=jax.lax.Precision.HIGHEST,
                    )
                )
            du_out_ref[pl.ds(c0, c_len), :] = du_c
            return ds_next, dm_next

        dsf_out, dmf_out = jax.lax.fori_loop(
            0,
            nc,
            _rev_body,
            (dsf_ref[...].astype(jnp.float32), dmf_ref[...].astype(jnp.float32)),
        )
        ds0_ref[...] = dsf_out
        dm0_ref[...] = dmf_out

    du_flat, dsr_flat, dmr_flat, ds0, dm0 = pl.pallas_call(
        _bwd_ker,
        out_shape=(
            jax.ShapeDtypeStruct((bh, seq_len, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, ncd, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, ncd, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, head_dim, head_dim), jnp.float32),
            jax.ShapeDtypeStruct((bh, head_dim, head_dim), jnp.float32),
        ),
        grid=(bh,),
        in_specs=[
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, nc), lambda i: (i, 0)),
            pl.BlockSpec((None, nc), lambda i: (i, 0)),
            pl.BlockSpec((None, nc), lambda i: (i, 0)),
            pl.BlockSpec((None, nc, c_len), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, nc, c_len), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, nc), lambda i: (i, 0)),
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
        ],
        out_specs=[
            pl.BlockSpec((None, seq_len, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, ncd, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
            pl.BlockSpec((None, head_dim, head_dim), lambda i: (i, 0, 0)),
        ],
        compiler_params=cp,
        name="mnemos_emd_bwd_carry",
    )(
        kc.reshape(bh, seq_len, head_dim),
        ws.reshape(bh, seq_len, head_dim),
        wm.reshape(bh, seq_len, head_dim),
        ale,
        gae,
        bee,
        ge,
        bee_e,
        s_after,
        m_after,
        sc_hist,
        du_o.reshape(bh, seq_len, head_dim),
        ds_o.reshape(bh, ncd, head_dim),
        dm_o.reshape(bh, ncd, head_dim),
        dsf,
        dmf,
    )
    du = du_flat.reshape(bh, nc, c_len, head_dim)
    ds_r_out = dsr_flat.reshape(bh, nc, head_dim, head_dim)
    dm_r_out = dmr_flat.reshape(bh, nc, head_dim, head_dim)
    duv = du
    dws = -jnp.matmul(
        du.astype(mm_dtype),
        s_hist.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    dwm = -jnp.matmul(
        du.astype(mm_dtype),
        m_hist.astype(mm_dtype),
        precision=mm_prec,
        preferred_element_type=jnp.float32,
    )
    ge_u = (ge[..., None] * u_chunk).astype(mm_dtype)
    be_u = (bee_e[..., None] * u_chunk).astype(mm_dtype)
    dk = (
        jnp.matmul(
            ge_u,
            ds_r_out.astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=jnp.float32,
        )
        + jnp.matmul(
            be_u,
            dm_r_out.astype(mm_dtype),
            precision=mm_prec,
            preferred_element_type=jnp.float32,
        )
    )
    dge = jnp.sum(
        u_chunk
        * jnp.matmul(
            kc.astype(mm_dtype),
            ds_r_out.astype(mm_dtype).swapaxes(-1, -2),
            precision=mm_prec,
            preferred_element_type=jnp.float32,
        ),
        axis=-1,
    )
    dbee_e = jnp.sum(
        u_chunk
        * jnp.matmul(
            kc.astype(mm_dtype),
            dm_r_out.astype(mm_dtype).swapaxes(-1, -2),
            precision=mm_prec,
            preferred_element_type=jnp.float32,
        ),
        axis=-1,
    )
    dale = jnp.sum(ds_r_out * s_hist, axis=(-2, -1))
    dgae = jnp.sum(ds_r_out * m_hist, axis=(-2, -1))
    dbee = jnp.sum(dm_r_out * m_hist, axis=(-2, -1))
    return (
        dq,
        dk,
        duv,
        dws,
        dwm,
        dai,
        dali,
        dgai,
        dale,
        dgae,
        dbee,
        dge,
        dbee_e,
        ds0,
        dm0,
    )


@partial(jax.custom_vjp, nondiff_argnums=(15, 16, 17, 18))
def _stage2_pallas(
    qc: jax.Array,
    kc: jax.Array,
    uv: jax.Array,
    ws: jax.Array,
    wm: jax.Array,
    a_intra: jax.Array,
    al_init: jax.Array,
    ga_init: jax.Array,
    al_end: jax.Array,
    ga_end: jax.Array,
    be_end: jax.Array,
    gamma_end: jax.Array,
    beta_end: jax.Array,
    init_s_bh: jax.Array,
    init_m_bh: jax.Array,
    chunk_size: int,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
    tier: KernelTier,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    out, sf, mf = _stage2_pallas_fwd_only(
        qc,
        kc,
        uv,
        ws,
        wm,
        a_intra,
        al_init,
        ga_init,
        al_end,
        ga_end,
        be_end,
        gamma_end,
        beta_end,
        init_s_bh,
        init_m_bh,
        chunk_size,
        max_state_norm,
        compute_dtype,
        tier,
        save_history=False,
    )
    return out, sf, mf


def _stage2_pallas_fwd(
    qc: jax.Array,
    kc: jax.Array,
    uv: jax.Array,
    ws: jax.Array,
    wm: jax.Array,
    a_intra: jax.Array,
    al_init: jax.Array,
    ga_init: jax.Array,
    al_end: jax.Array,
    ga_end: jax.Array,
    be_end: jax.Array,
    gamma_end: jax.Array,
    beta_end: jax.Array,
    init_s_bh: jax.Array,
    init_m_bh: jax.Array,
    chunk_size: int,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
    tier: KernelTier,
) -> tuple[tuple[jax.Array, jax.Array, jax.Array], tuple[jax.Array, ...]]:
    out, sf, mf, s_hist, m_hist, u_chunk, sc_hist = _stage2_pallas_fwd_only(
        qc,
        kc,
        uv,
        ws,
        wm,
        a_intra,
        al_init,
        ga_init,
        al_end,
        ga_end,
        be_end,
        gamma_end,
        beta_end,
        init_s_bh,
        init_m_bh,
        chunk_size,
        max_state_norm,
        compute_dtype,
        tier,
        save_history=True,
    )
    residuals = (
        qc,
        kc,
        ws,
        wm,
        a_intra,
        al_init,
        ga_init,
        al_end,
        ga_end,
        be_end,
        gamma_end,
        beta_end,
        s_hist,
        m_hist,
        u_chunk,
        sc_hist,
        sf,
        mf,
    )
    return (out, sf, mf), residuals


def _stage2_pallas_bwd(
    chunk_size: int,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
    tier: KernelTier,
    residuals: tuple[jax.Array, ...],
    cotangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, ...]:
    del chunk_size
    return _stage2_pallas_bwd_impl(
        residuals,
        cotangents,
        max_state_norm=max_state_norm,
        compute_dtype=compute_dtype,
        tier=tier,
    )


_stage2_pallas.defvjp(_stage2_pallas_fwd, _stage2_pallas_bwd)


def _chunkwise_wy_full_chunks(
    q_acc: jax.Array,
    k_acc: jax.Array,
    v_acc: jax.Array,
    w_acc: jax.Array,
    a_acc: jax.Array,
    e_acc: jax.Array,
    eta_acc: jax.Array,
    rst: jax.Array,
    init_state: EMDState,
    *,
    chunk_size: int,
    max_state_norm: float | None,
    compute_dtype: jnp.dtype,
    tier: KernelTier = "xla",
) -> tuple[jax.Array, EMDState]:
    """Exact 4-D chunkwise WY parallel-intra + Pallas/XLA state-carry for ``T % chunk_size == 0``."""
    batch, heads, seq_len, head_dim = q_acc.shape
    bh = batch * heads
    init_s_bh = init_state[0].reshape(bh, head_dim, head_dim)
    init_m_bh = init_state[1].reshape(bh, head_dim, head_dim)

    factors = _compute_wy_factors(
        q_acc,
        k_acc,
        v_acc,
        w_acc,
        a_acc,
        e_acc,
        eta_acc,
        rst,
        chunk_size=chunk_size,
        compute_dtype=compute_dtype,
    )
    can_pallas = (
        tier in ("mosaic", "triton")
        and q_acc.dtype == jnp.float32
        and chunk_size in (16, 32, 64)
        and head_dim in (16, 32, 64)
    )
    if can_pallas:
        out_chunks, s_final_bh, m_final_bh = _stage2_pallas(
            *factors,
            init_s_bh,
            init_m_bh,
            chunk_size,
            max_state_norm,
            compute_dtype,
            tier,
        )
    else:
        out_chunks, s_final_bh, m_final_bh = _stage2_xla(
            *factors,
            init_s_bh,
            init_m_bh,
            max_state_norm=max_state_norm,
            compute_dtype=compute_dtype,
        )

    out = out_chunks.reshape(batch, heads, seq_len, head_dim)
    s_final = s_final_bh.reshape(batch, heads, head_dim, head_dim)
    m_final = m_final_bh.reshape(batch, heads, head_dim, head_dim)
    return out, (s_final, m_final)


@partial(
    jax.jit,
    static_argnames=("chunk_size", "max_state_norm", "backend", "device_spec"),
)
def emd_rule_chunkwise(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    w: jax.Array,
    a: jax.Array,
    e: jax.Array,
    eta: jax.Array,
    *,
    chunk_size: int = 64,
    initial_state: EMDState | None = None,
    reset_mask: jax.Array | None = None,
    max_state_norm: float | None = 1e4,
    backend: KernelBackend = "auto",
    device_spec: DeviceSpec | None = None,
) -> tuple[jax.Array, EMDState]:
    """Chunkwise parallel WY EMD-Rule with dual Pallas Mosaic / XLA dispatch."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")

    out_dtype = q.dtype
    state_dtype = _state_dtype_for(q)
    batch, heads, seq_len, head_dim = q.shape
    tier = resolve_kernel_tier(backend, device_spec)

    q_acc = q.astype(state_dtype)
    k_acc = k.astype(state_dtype)
    v_acc = v.astype(state_dtype)
    w_acc = w.astype(state_dtype)
    a_acc = _normalize_scalar_gate(a, batch, heads, seq_len).astype(state_dtype)
    e_acc = _normalize_scalar_gate(e, batch, heads, seq_len).astype(state_dtype)
    eta_acc = _normalize_scalar_gate(eta, batch, heads, seq_len).astype(state_dtype)

    state = _prepare_initial_state(initial_state, batch, heads, head_dim, state_dtype)
    rst = _prepare_reset_mask(reset_mask, batch, seq_len)

    full_len = (seq_len // chunk_size) * chunk_size
    outputs: list[jax.Array] = []

    if full_len > 0:
        out_full, state = _chunkwise_wy_full_chunks(
            q_acc[:, :, :full_len, :],
            k_acc[:, :, :full_len, :],
            v_acc[:, :, :full_len, :],
            w_acc[:, :, :full_len, :],
            a_acc[:, :, :full_len],
            e_acc[:, :, :full_len],
            eta_acc[:, :, :full_len],
            rst[:, :full_len],
            state,
            chunk_size=chunk_size,
            max_state_norm=max_state_norm,
            compute_dtype=out_dtype,
            tier=tier,
        )
        outputs.append(out_full)

    if full_len < seq_len:
        out_tail, state = emd_rule_recurrent(
            q_acc[:, :, full_len:, :],
            k_acc[:, :, full_len:, :],
            v_acc[:, :, full_len:, :],
            w_acc[:, :, full_len:, :],
            a_acc[:, :, full_len:],
            e_acc[:, :, full_len:],
            eta_acc[:, :, full_len:],
            initial_state=state,
            reset_mask=rst[:, full_len:],
            max_state_norm=max_state_norm,
        )
        outputs.append(out_tail)

    combined = outputs[0] if len(outputs) == 1 else jnp.concatenate(outputs, axis=2)
    return combined.astype(out_dtype), state
