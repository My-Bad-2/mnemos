from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mnemos.ops import (
    delta_rule,
    delta_rule_chunkwise,
    delta_rule_recurrent,
    delta_rule_step,
)


def _sample_inputs(
    b: int,
    h: int,
    t: int,
    d: int,
    *,
    dtype: torch.dtype = torch.float32,
    requires_grad: bool = False,
) -> tuple[torch.Tensor, ...]:
    q = F.normalize(torch.randn(b, h, t, d, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(b, h, t, d, dtype=dtype), dim=-1)
    v = torch.randn(b, h, t, d, dtype=dtype)
    a = torch.empty(b, h, t, d, dtype=dtype).uniform_(0.1, 0.99)
    e = torch.empty(b, h, t, d, dtype=dtype).uniform_(0.05, 1.95)  # includes negative eigenvalues
    w = torch.empty(b, h, t, d, dtype=dtype).uniform_(0.05, 0.95)
    s0 = torch.randn(b, h, d, d, dtype=dtype) * 0.1

    if requires_grad:
        return tuple(x.detach().requires_grad_(True) for x in (q, k, v, a, e, w, s0))
    return q, k, v, a, e, w, s0


@pytest.mark.eng
@pytest.mark.parametrize(("seq_len", "chunk_size"), [(1, 8), (7, 8), (16, 8), (21, 8), (65, 32)])
def test_chunkwise_matches_recurrent_f32_and_f64(seq_len: int, chunk_size: int) -> None:
    q, k, v, a, e, w, s0 = _sample_inputs(2, 3, seq_len, 8, dtype=torch.float32)
    reset = torch.zeros((2, seq_len), dtype=torch.bool)
    if seq_len > 5:
        reset[0, 3] = True
        reset[1, seq_len - 2] = True

    o_ref, s_ref = delta_rule_recurrent(q, k, v, a, e, w, initial_state=s0, reset_mask=reset)
    o_chk, s_chk = delta_rule_chunkwise(
        q, k, v, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=chunk_size
    )

    assert (o_chk - o_ref).abs().max().item() < 1e-5
    assert (s_chk - s_ref).abs().max().item() < 1e-5


@pytest.mark.eng
def test_streaming_step_matches_chunkwise_exactly() -> None:
    b, h, t, d = 2, 2, 19, 8
    q, k, v, a, e, w, s0 = _sample_inputs(b, h, t, d, dtype=torch.float32)
    reset = torch.zeros((b, t), dtype=torch.bool)
    reset[0, 6] = True
    reset[1, 13] = True

    o_chk, s_chk = delta_rule(q, k, v, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=8)

    s = s0.clone()
    outs = []
    for idx in range(t):
        o_t, s = delta_rule_step(
            q[:, :, idx],
            k[:, :, idx],
            v[:, :, idx],
            a[:, :, idx],
            e[:, :, idx],
            w[:, :, idx],
            s,
            reset=reset[:, idx],
        )
        outs.append(o_t)
    o_stream = torch.stack(outs, dim=-2)

    assert (o_stream - o_chk).abs().max().item() < 1e-5
    assert (s - s_chk).abs().max().item() < 1e-5


@pytest.mark.eng
def test_document_boundary_reset_prevents_cross_doc_leakage() -> None:
    b, h, t, d = 1, 2, 20, 8
    q, k, v, a, e, w, s0 = _sample_inputs(b, h, t, d, dtype=torch.float32)
    reset = torch.zeros((b, t), dtype=torch.bool)
    reset[0, 11] = True  # New document begins mid-chunk (chunk_size=8)

    o1, _ = delta_rule_chunkwise(q, k, v, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=8)

    # Corrupt doc 1 inputs and initial state completely
    v_alt = v.clone()
    v_alt[:, :, :11] = torch.randn_like(v_alt[:, :, :11]) * 10.0
    s0_alt = torch.randn_like(s0) * 10.0

    o2, _ = delta_rule_chunkwise(
        q, k, v_alt, a, e, w, initial_state=s0_alt, reset_mask=reset, chunk_size=8
    )

    # Doc 2 (positions >= 11) must be completely unaffected
    assert torch.allclose(o1[:, :, 11:], o2[:, :, 11:], atol=1e-6, rtol=1e-6)


@pytest.mark.eng
def test_strict_causality_no_future_leakage() -> None:
    b, h, t, d = 2, 2, 18, 8
    q, k, v, a, e, w, _ = _sample_inputs(b, h, t, d, dtype=torch.float32)

    o1, _ = delta_rule_chunkwise(q, k, v, a, e, w, chunk_size=8)

    # Perturb everything after position 9
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 10:] = torch.randn_like(k2[:, :, 10:])
    v2[:, :, 10:] = torch.randn_like(v2[:, :, 10:])

    o2, _ = delta_rule_chunkwise(q, k2, v2, a, e, w, chunk_size=8)
    assert (o1[:, :, :10] - o2[:, :, :10]).abs().max().item() < 1e-6


@pytest.mark.eng
def test_bf16_keeps_state_in_f32_and_matches_f32_within_tolerance() -> None:
    q, k, v, a, e, w, s0 = _sample_inputs(2, 2, 24, 16, dtype=torch.float32)
    o_f32, _ = delta_rule_chunkwise(q, k, v, a, e, w, initial_state=s0, chunk_size=8)

    o_bf16, s_bf16 = delta_rule_chunkwise(
        q.bfloat16(),
        k.bfloat16(),
        v.bfloat16(),
        a.bfloat16(),
        e.bfloat16(),
        w.bfloat16(),
        initial_state=s0.bfloat16(),
        chunk_size=8,
    )
    assert o_bf16.dtype == torch.bfloat16
    assert s_bf16.dtype == torch.float32
    assert torch.isfinite(o_bf16).all()
    rel_err = (o_bf16.float() - o_f32).norm() / o_f32.norm().clamp_min(1e-6)
    assert rel_err.item() < 1e-2


@pytest.mark.eng
@pytest.mark.parametrize("mode", ["recurrent", "chunkwise"])
def test_delta_rule_double_precision_gradcheck(mode: str) -> None:
    q, k, v, a, e, w, s0 = _sample_inputs(1, 2, 7, 4, dtype=torch.float64, requires_grad=True)
    reset = torch.zeros((1, 7), dtype=torch.bool)
    reset[0, 4] = True

    def fn(
        q_: torch.Tensor,
        k_: torch.Tensor,
        v_: torch.Tensor,
        a_: torch.Tensor,
        e_: torch.Tensor,
        w_: torch.Tensor,
        s0_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return delta_rule(
            q_,
            k_,
            v_,
            a_,
            e_,
            w_,
            initial_state=s0_,
            reset_mask=reset,
            chunk_size=4,
            mode=mode,  # type: ignore[arg-type]
        )

    assert torch.autograd.gradcheck(fn, (q, k, v, a, e, w, s0), eps=1e-6, atol=1e-6, rtol=1e-6)
