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
    dev = torch.device("cuda")
    q = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=dtype), dim=-1)
    k = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=dtype), dim=-1)
    v = torch.randn(b, h, t, d, device=dev, dtype=dtype)
    a = torch.empty(b, h, t, d, device=dev, dtype=dtype).uniform_(0.1, 0.99)
    e = torch.empty(b, h, t, d, device=dev, dtype=dtype).uniform_(0.05, 1.95)  # includes negative eigenvalues
    w = torch.empty(b, h, t, d, device=dev, dtype=dtype).uniform_(0.05, 0.95)
    s0 = torch.randn(b, h, d, d, device=dev, dtype=dtype) * 0.1

    if requires_grad:
        return tuple(x.detach().requires_grad_(True) for x in (q, k, v, a, e, w, s0))
    return q, k, v, a, e, w, s0


@pytest.mark.eng
@pytest.mark.parametrize(("seq_len", "chunk_size"), [(1, 8), (7, 8), (16, 8), (21, 8), (65, 32)])
def test_chunkwise_matches_recurrent_f32_and_f64(seq_len: int, chunk_size: int) -> None:
    dev = torch.device("cuda")
    q, k, v, a, e, w, s0 = _sample_inputs(2, 3, seq_len, 8, dtype=torch.float32)
    reset = torch.zeros((2, seq_len), device=dev, dtype=torch.bool)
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
    reset = torch.zeros((b, t), device="cuda", dtype=torch.bool)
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
    reset = torch.zeros((b, t), device="cuda", dtype=torch.bool)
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
    reset = torch.zeros((1, 7), device="cuda", dtype=torch.bool)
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


@pytest.mark.eng
def test_scalar_ae_chunkwise_wy_parity_and_f64_gradcheck() -> None:
    torch.manual_seed(11)
    dev = torch.device("cuda")
    b, h, t, d = 2, 3, 25, 8
    q = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=torch.float32), dim=-1)
    k = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=torch.float32), dim=-1)
    v = torch.randn(b, h, t, d, device=dev, dtype=torch.float32)
    a = torch.empty(b, h, t, 1, device=dev, dtype=torch.float32).uniform_(0.5, 0.99)
    e = torch.empty(b, h, t, 1, device=dev, dtype=torch.float32).uniform_(0.05, 1.9)
    w = torch.empty(b, h, t, d, device=dev, dtype=torch.float32).uniform_(0.05, 0.95)
    s0 = torch.randn(b, h, d, d, device=dev, dtype=torch.float32) * 0.1
    reset = torch.zeros((b, t), device=dev, dtype=torch.bool)
    reset[0, 11] = True
    reset[1, 19] = True

    o_ref, s_ref = delta_rule_recurrent(q, k, v, a, e, w, initial_state=s0, reset_mask=reset)
    o_wy, s_wy = delta_rule_chunkwise(
        q, k, v, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=8
    )
    assert (o_wy - o_ref).abs().max().item() < 1e-5
    assert (s_wy - s_ref).abs().max().item() < 1e-5

    o_nr_ref, s_nr_ref = delta_rule_recurrent(q, k, v, a, e, w, initial_state=s0)
    o_nr_wy, s_nr_wy = delta_rule_chunkwise(q, k, v, a, e, w, initial_state=s0, chunk_size=8)
    assert (o_nr_wy - o_nr_ref).abs().max().item() < 1e-5
    assert (s_nr_wy - s_nr_ref).abs().max().item() < 1e-5

    # f64 exact gradcheck for scalar WY with initial_state and reset_mask
    qf = F.normalize(torch.randn(1, 2, 7, 4, device=dev, dtype=torch.float64), dim=-1).requires_grad_(True)
    kf = F.normalize(torch.randn(1, 2, 7, 4, device=dev, dtype=torch.float64), dim=-1).requires_grad_(True)
    vf = torch.randn(1, 2, 7, 4, device=dev, dtype=torch.float64, requires_grad=True)
    af = torch.empty(1, 2, 7, 1, device=dev, dtype=torch.float64).uniform_(0.5, 0.99).requires_grad_(True)
    ef = torch.empty(1, 2, 7, 1, device=dev, dtype=torch.float64).uniform_(0.05, 1.9).requires_grad_(True)
    wf = torch.empty(1, 2, 7, 4, device=dev, dtype=torch.float64).uniform_(0.05, 0.95).requires_grad_(True)
    sf = (torch.randn(1, 2, 4, 4, device=dev, dtype=torch.float64) * 0.1).requires_grad_(True)
    rf = torch.zeros((1, 7), device=dev, dtype=torch.bool)
    rf[0, 4] = True

    def wy_fn(
        q_: torch.Tensor,
        k_: torch.Tensor,
        v_: torch.Tensor,
        a_: torch.Tensor,
        e_: torch.Tensor,
        w_: torch.Tensor,
        s0_: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return delta_rule_chunkwise(
            q_, k_, v_, a_, e_, w_, initial_state=s0_, reset_mask=rf, chunk_size=4
        )

    assert torch.autograd.gradcheck(wy_fn, (qf, kf, vf, af, ef, wf, sf), eps=1e-6, atol=1e-6)


@pytest.mark.eng
def test_scalar_ae_cuda_fla_and_varlen_parity() -> None:
    from mnemos.ops.delta_rule import prepare_fla_varlen

    dev = torch.device("cuda")
    torch.manual_seed(21)
    b, h, t, d = 2, 4, 128, 32
    q = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=torch.bfloat16), dim=-1).requires_grad_(True)
    v = torch.randn(b, h, t, d, device=dev, dtype=torch.bfloat16, requires_grad=True)
    a = torch.empty(b, h, t, 1, device=dev, dtype=torch.bfloat16).uniform_(0.5, 0.99).requires_grad_(True)
    e = torch.empty(b, h, t, 1, device=dev, dtype=torch.bfloat16).uniform_(0.2, 1.8).requires_grad_(True)
    w = torch.empty(b, h, t, d, device=dev, dtype=torch.bfloat16).uniform_(0.1, 0.9).requires_grad_(True)
    reset = torch.zeros((b, t), device=dev, dtype=torch.bool)
    reset[0, 45] = True
    reset[1, 80] = True

    with torch.no_grad():
        o_ref, s_ref = delta_rule_recurrent(
            q.float(), k.float(), v.float(), a.float(), e.float(), w.float(), reset_mask=reset
        )
    meta = prepare_fla_varlen(reset)
    o_fla, s_fla = delta_rule_chunkwise(
        q, k, v, a, e, w, reset_mask=reset, chunk_size=64, fla_varlen=meta, output_final_state=True
    )
    assert ((o_fla.float() - o_ref).norm() / o_ref.norm().clamp_min(1e-6)).item() < 2e-2
    assert ((s_fla.float() - s_ref).norm() / s_ref.norm().clamp_min(1e-6)).item() < 2e-2
    (o_fla.float().sum() + 0.1 * s_fla.float().sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in (q, k, v, a, e, w))


@pytest.mark.eng
def test_scalar_wy_repeated_tokens_numerical_stability() -> None:
    from mnemos.config import Phase2ModelConfig
    from mnemos.models.mixer_lm import MnemosMixerLM
    from mnemos.ops.delta_rule import _delta_rule_wy_scalar, _exact_unit_tril_inv

    dev = torch.device("cuda")
    # 1. Verify Schur triangular inverse stays O(1)-accurate for repeated keys with e > 1
    c = 32
    eye = torch.eye(c, device=dev, dtype=torch.float32)
    idx = torch.arange(c, device=dev)
    diff = (idx[:, None] - idx[None, :]).clamp_min(0).float()
    for e_val in (1.0, 1.5, 1.95):
        n_mat = torch.where(idx[:, None] > idx[None, :], e_val * (0.98**diff), 0.0)
        inv_schur = _exact_unit_tril_inv(n_mat)
        inv_ref = torch.linalg.solve_triangular(eye + n_mat, eye, upper=False, unitriangular=True)
        assert (inv_schur - inv_ref).abs().max().item() < 1e-4

    # 2. Verify full WY chunkwise matches recurrent on 48 identical tokens with e=1.5
    b, h, t, d = 1, 2, 48, 8
    q = F.normalize(torch.ones(b, h, t, d, device=dev), dim=-1).requires_grad_(True)
    k = F.normalize(torch.ones(b, h, t, d, device=dev), dim=-1).requires_grad_(True)
    v = torch.ones(b, h, t, d, device=dev, requires_grad=True)
    a = torch.full((b, h, t, 1), 0.98, device=dev, requires_grad=True)
    e = torch.full((b, h, t, 1), 1.5, device=dev, requires_grad=True)
    w = torch.full((b, h, t, d), 0.5, device=dev, requires_grad=True)
    o_ref, s_ref = delta_rule_recurrent(q, k, v, a, e, w)
    o_wy, s_wy = delta_rule_chunkwise(q, k, v, a, e, w, chunk_size=32)
    assert (o_wy - o_ref).abs().max().item() < 1e-4
    assert (s_wy - s_ref).abs().max().item() < 1e-4
    (o_wy.sum() + 0.1 * s_wy.sum()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in (q, k, v, a, e, w))

    # 3. Verify CUDA WY and full MnemosMixerLM stay finite on 100 consecutive spaces under bf16 & fp16
    for amp_dtype in (torch.bfloat16, torch.float16):
        o_sp, s_sp = _delta_rule_wy_scalar(
            q.to(amp_dtype),
            k.to(amp_dtype),
            v.to(amp_dtype),
            a.to(amp_dtype),
            e.to(amp_dtype),
            w.to(amp_dtype),
            initial_state=None,
            reset_mask=None,
            chunk_size=32,
        )
        assert torch.isfinite(o_sp).all()
        assert torch.isfinite(s_sp).all()

    ids = torch.full((2, 128), 32, device=dev, dtype=torch.long)
    ids[:, 0] = 256
    tgts = ids.clone()
    rmask = ids == 256
    for amp_dtype in (torch.bfloat16, torch.float16):
        torch.manual_seed(1337)
        model = MnemosMixerLM(Phase2ModelConfig()).to(dev)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.compute_loss(ids, tgts, reset_mask=rmask, z_loss_weight=1e-4)
        out.total_loss.backward()
        assert torch.isfinite(out.bpb).all()
        assert torch.isfinite(out.z_loss).all()
        gmax = max(p.grad.abs().max().item() for p in model.parameters() if p.grad is not None)
        assert gmax < 20.0
