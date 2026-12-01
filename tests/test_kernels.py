from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from mnemos.config import Phase2ModelConfig, SpecialByte
from mnemos.kernels import (
    fla_chunk_delta_rule,
    fused_add_rms_norm,
    fused_ce_z_loss,
    fused_conv_silu_norm_gates,
    fused_delta_rule_step,
    fused_head_rms_gate,
    fused_ngram_hash,
    fused_rms_norm,
    fused_swiglu,
)
from mnemos.models.mixer_lm import MnemosMixerLM
from mnemos.nn.block import FastWeightBlock
from mnemos.nn.ngram_embed import (
    _LAG_PRIMES,
    _ORDER_SEEDS,
    NGramCache,
    compute_ngram_bucket_ids,
)
from mnemos.ops.delta_rule import delta_rule_chunkwise, delta_rule_recurrent, prepare_fla_varlen
from ref_ops import (
    add_rms_norm_ref,
    ce_z_loss_ref,
    conv_silu_norm_gates_ref,
    delta_rule_step_ref,
    head_rms_gate_ref,
    ngram_hash_ref,
    rms_norm_ref,
    swiglu_ref,
)


def _require_cuda() -> torch.device:
    assert torch.cuda.is_available(), "CUDA GPU is required for Triton kernel tests"
    return torch.device("cuda")


@pytest.mark.eng
def test_triton_kernels_fail_fast_on_cpu_tensors() -> None:
    x_cpu = torch.randn(2, 16)
    w_cpu = torch.ones(16)
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_rms_norm(x_cpu, w_cpu)
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_add_rms_norm(x_cpu, x_cpu, w_cpu)
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_head_rms_gate(torch.randn(1, 4, 2, 16), torch.ones(2, 16), torch.randn(1, 4, 32))
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_swiglu(x_cpu)
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_conv_silu_norm_gates(
            torch.randn(1, 8, 96),
            torch.randn(96, 1, 4),
            torch.randn(1, 8, 36),
            None,
            n_heads=2,
            head_dim=16,
        )
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_delta_rule_step(
            torch.randn(1, 2, 16),
            torch.randn(1, 2, 16),
            torch.randn(1, 2, 16),
            torch.ones(1, 2, 1),
            torch.ones(1, 2, 1),
            torch.ones(1, 2, 16),
            torch.zeros(1, 2, 16, 16),
        )
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_ce_z_loss(torch.randn(4, 256), torch.zeros(4, dtype=torch.long), torch.ones(4))
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fused_ngram_hash(
            torch.zeros((1, 8), dtype=torch.long),
            torch.ones((1, 8), dtype=torch.int32),
            torch.tensor([3], dtype=torch.long),
            torch.tensor([_ORDER_SEEDS[0]], dtype=torch.long),
            torch.tensor(_LAG_PRIMES[:3], dtype=torch.long),
            k_pad=2,
            num_buckets=64,
        )
    with pytest.raises(ValueError, match="Expected CUDA tensor"):
        fla_chunk_delta_rule(
            torch.randn(1, 16, 2, 16),
            torch.randn(1, 16, 2, 16),
            torch.randn(1, 16, 2, 16),
            torch.zeros(1, 16, 2),
            torch.ones(1, 16, 2),
        )


@pytest.mark.eng
@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [(torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-2, 2e-2), (torch.float16, 1e-2, 1e-2)],
)
def test_fused_conv_silu_norm_gates_parity_fwd_bwd(
    dtype: torch.dtype, atol: float, rtol: float
) -> None:
    dev = _require_cuda()
    torch.manual_seed(17)
    bsz, seq_len, n_heads, head_dim, k_len = 2, 37, 6, 64, 4

    for gate_dim in (2 * n_heads + n_heads * head_dim, 400):
        for use_reset in (False, True):
            qkv = torch.randn(bsz, seq_len, 3 * n_heads * head_dim, device=dev, dtype=dtype)
            w_conv = torch.randn(3 * n_heads * head_dim, 1, k_len, device=dev, dtype=dtype)
            gates = torch.randn(bsz, seq_len, gate_dim, device=dev, dtype=dtype)
            rmask = None
            if use_reset:
                rmask = torch.zeros(bsz, seq_len, device=dev, dtype=torch.bool)
                rmask[:, 0] = True
                rmask[0, 17] = True
                rmask[1, 11] = True

            qkv_t = qkv.detach().clone().requires_grad_(True)
            wc_t = w_conv.detach().clone().requires_grad_(True)
            g_t = gates.detach().clone().requires_grad_(True)

            qkv_r = qkv.detach().clone().requires_grad_(True)
            wc_r = w_conv.detach().clone().requires_grad_(True)
            g_r = gates.detach().clone().requires_grad_(True)

            outs_tri = fused_conv_silu_norm_gates(
                qkv_t, wc_t, g_t, rmask, n_heads=n_heads, head_dim=head_dim, eps=1e-6
            )
            outs_ref = conv_silu_norm_gates_ref(
                qkv_r, wc_r, g_r, rmask, n_heads=n_heads, head_dim=head_dim, eps=1e-6
            )
            for idx, (o_t, o_r) in enumerate(zip(outs_tri, outs_ref, strict=True)):
                assert torch.allclose(o_t, o_r, atol=atol, rtol=rtol), (
                    f"Output {idx} mismatch for {dtype}, reset={use_reset}, gate_dim={gate_dim}"
                )

            weights = [torch.randn_like(o_r) for o_r in outs_ref]
            loss_tri = sum((o_t * w).sum() for o_t, w in zip(outs_tri, weights, strict=True))
            loss_ref = sum((o_r * w).sum() for o_r, w in zip(outs_ref, weights, strict=True))
            assert isinstance(loss_tri, torch.Tensor)
            assert isinstance(loss_ref, torch.Tensor)
            loss_tri.backward()
            loss_ref.backward()

            assert qkv_t.grad is not None
            assert qkv_r.grad is not None
            assert wc_t.grad is not None
            assert wc_r.grad is not None
            assert g_t.grad is not None
            assert g_r.grad is not None
            grad_atol = atol * 4.0 if dtype != torch.float32 else 5e-4
            grad_rtol = rtol * 2.0 if dtype != torch.float32 else 5e-4
            assert torch.allclose(qkv_t.grad, qkv_r.grad, atol=grad_atol, rtol=grad_rtol)
            assert torch.allclose(g_t.grad, g_r.grad, atol=grad_atol, rtol=grad_rtol)
            rel_w = (wc_t.grad.float() - wc_r.grad.float()).norm() / wc_r.grad.float().norm().clamp_min(1e-6)
            assert rel_w.item() < (2e-2 if dtype != torch.float32 else 5e-4)


@pytest.mark.eng
@pytest.mark.parametrize(
    ("dtype", "atol", "rtol"),
    [(torch.float32, 1e-4, 1e-4), (torch.bfloat16, 2e-2, 2e-2), (torch.float16, 1e-2, 1e-2)],
)
def test_fused_norms_and_swiglu_parity_fwd_bwd(
    dtype: torch.dtype, atol: float, rtol: float
) -> None:
    dev = _require_cuda()
    torch.manual_seed(29)

    # 1. fused_rms_norm & fused_add_rms_norm
    x = torch.randn(4, 37, 256, device=dev, dtype=dtype)
    res = torch.randn(4, 37, 256, device=dev, dtype=dtype)
    w_rms = torch.randn(256, device=dev, dtype=torch.float32)

    for has_w in (False, True):
        xt = x.detach().clone().requires_grad_(True)
        xr = x.detach().clone().requires_grad_(True)
        wt = w_rms.detach().clone().requires_grad_(True) if has_w else None
        wr = w_rms.detach().clone().requires_grad_(True) if has_w else None
        yt = fused_rms_norm(xt, wt, eps=1e-6)
        yr = rms_norm_ref(xr, wr, eps=1e-6)
        assert torch.allclose(yt, yr, atol=atol, rtol=rtol)
        w_out = torch.randn_like(yr)
        (yt * w_out).sum().backward()
        (yr * w_out).sum().backward()
        assert xt.grad is not None
        assert xr.grad is not None
        assert torch.allclose(xt.grad, xr.grad, atol=atol * 2, rtol=rtol * 2)
        if has_w:
            assert wt is not None
            assert wr is not None
            assert wt.grad is not None
            assert wr.grad is not None
            rel = (wt.grad.float() - wr.grad.float()).norm() / wr.grad.float().norm().clamp_min(1e-6)
            assert rel.item() < (2e-2 if dtype != torch.float32 else 2e-4)

        xa_t = x.detach().clone().requires_grad_(True)
        ra_t = res.detach().clone().requires_grad_(True)
        wa_t = w_rms.detach().clone().requires_grad_(True) if has_w else None
        xa_r = x.detach().clone().requires_grad_(True)
        ra_r = res.detach().clone().requires_grad_(True)
        wa_r = w_rms.detach().clone().requires_grad_(True) if has_w else None

        norm_t, upd_t = fused_add_rms_norm(xa_t, ra_t, wa_t, eps=1e-6)
        norm_r, upd_r = add_rms_norm_ref(xa_r, ra_r, wa_r, eps=1e-6)
        assert torch.allclose(norm_t, norm_r, atol=atol, rtol=rtol)
        assert torch.allclose(upd_t, upd_r, atol=atol, rtol=rtol)
        wn, wu = torch.randn_like(norm_r), torch.randn_like(upd_r)
        ((norm_t * wn).sum() + (upd_t * wu).sum()).backward()
        ((norm_r * wn).sum() + (upd_r * wu).sum()).backward()
        assert xa_t.grad is not None
        assert xa_r.grad is not None
        assert ra_t.grad is not None
        assert ra_r.grad is not None
        assert torch.allclose(xa_t.grad, xa_r.grad, atol=atol * 3, rtol=rtol * 2)
        assert torch.allclose(ra_t.grad, ra_r.grad, atol=atol * 3, rtol=rtol * 2)

    # 2. fused_head_rms_gate
    o = torch.randn(2, 37, 6, 64, device=dev, dtype=dtype)
    hw = torch.randn(6, 64, device=dev, dtype=torch.float32)
    gate = torch.randn(2, 37, 384, device=dev, dtype=dtype)

    ot = o.detach().clone().requires_grad_(True)
    hwt = hw.detach().clone().requires_grad_(True)
    gt = gate.detach().clone().requires_grad_(True)
    or_ = o.detach().clone().requires_grad_(True)
    hwr = hw.detach().clone().requires_grad_(True)
    gr = gate.detach().clone().requires_grad_(True)

    yt = fused_head_rms_gate(ot, hwt, gt, eps=1e-6)
    yr = head_rms_gate_ref(or_, hwr, gr, eps=1e-6)
    assert torch.allclose(yt, yr, atol=atol, rtol=rtol)
    wg = torch.randn_like(yr)
    (yt * wg).sum().backward()
    (yr * wg).sum().backward()
    assert ot.grad is not None
    assert or_.grad is not None
    assert gt.grad is not None
    assert gr.grad is not None
    assert hwt.grad is not None
    assert hwr.grad is not None
    assert torch.allclose(ot.grad, or_.grad, atol=atol * 3, rtol=rtol * 2)
    assert torch.allclose(gt.grad, gr.grad, atol=atol * 2, rtol=rtol * 2)
    rel_hw = (hwt.grad.float() - hwr.grad.float()).norm() / hwr.grad.float().norm().clamp_min(1e-6)
    assert rel_hw.item() < (2e-2 if dtype != torch.float32 else 2e-4)

    # 3. fused_swiglu (2D-tiled block across M and H)
    gu = torch.randn(16, 48, 512, device=dev, dtype=dtype)
    gut = gu.detach().clone().requires_grad_(True)
    gur = gu.detach().clone().requires_grad_(True)
    st = fused_swiglu(gut)
    sr = swiglu_ref(gur)
    assert torch.allclose(st, sr, atol=atol, rtol=rtol)
    ws = torch.randn_like(sr)
    (st * ws).sum().backward()
    (sr * ws).sum().backward()
    assert gut.grad is not None
    assert gur.grad is not None
    assert torch.allclose(gut.grad, gur.grad, atol=atol * 2, rtol=rtol * 2)


@pytest.mark.eng
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_fused_delta_rule_step_parity_fwd_bwd(dtype: torch.dtype) -> None:
    dev = _require_cuda()
    torch.manual_seed(43)
    bsz, n_heads, head_dim = 4, 6, 64

    for use_reset in (False, True):
        for gate_dim in (1, head_dim):
            q = F.normalize(torch.randn(bsz, n_heads, head_dim, device=dev, dtype=dtype), dim=-1)
            k = F.normalize(torch.randn(bsz, n_heads, head_dim, device=dev, dtype=dtype), dim=-1)
            v = torch.randn(bsz, n_heads, head_dim, device=dev, dtype=dtype) * 0.5
            a = torch.sigmoid(torch.randn(bsz, n_heads, gate_dim, device=dev)).to(dtype)
            e = (2.0 * torch.sigmoid(torch.randn(bsz, n_heads, gate_dim, device=dev))).to(dtype)
            w = torch.sigmoid(torch.randn(bsz, n_heads, head_dim, device=dev)).to(dtype)
            st = torch.randn(bsz, n_heads, head_dim, head_dim, device=dev, dtype=torch.float32) * 0.2
            reset = torch.tensor([True, False, True, False], device=dev, dtype=torch.bool) if use_reset else None

            t_args = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a, e, w, st)]
            r_args = [t.detach().clone().requires_grad_(True) for t in (q, k, v, a, e, w, st)]

            ot, snt = fused_delta_rule_step(*t_args, reset=reset)
            orr, snr = delta_rule_step_ref(*r_args, reset=reset)

            tol = 1e-5 if dtype == torch.float32 else 2e-2
            assert torch.allclose(ot, orr, atol=tol, rtol=tol)
            assert torch.allclose(snt, snr, atol=tol, rtol=tol)

            wo = torch.randn_like(orr)
            ws = torch.randn_like(snr)
            ((ot * wo).sum() + (snt * ws).sum()).backward()
            ((orr * wo).sum() + (snr * ws).sum()).backward()

            grad_tol = 1e-4 if dtype == torch.float32 else 3e-2
            for idx, (tg, rg) in enumerate(zip(t_args, r_args, strict=True)):
                assert tg.grad is not None
                assert rg.grad is not None
                assert torch.allclose(tg.grad, rg.grad, atol=grad_tol, rtol=grad_tol), (
                    f"Delta step grad[{idx}] mismatch dtype={dtype} gate_dim={gate_dim} reset={use_reset}"
                )


@pytest.mark.eng
def test_triton_fp64_gradchecks_add_rms_delta_step_and_ce_z_loss() -> None:
    dev = _require_cuda()
    torch.manual_seed(51)

    # 1. fused_add_rms_norm fp64 gradcheck
    x = torch.randn(3, 8, device=dev, dtype=torch.float64, requires_grad=True)
    res = torch.randn(3, 8, device=dev, dtype=torch.float64, requires_grad=True)
    w = torch.randn(8, device=dev, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda xi, ri, wi: fused_add_rms_norm(xi, ri, wi, eps=1e-6),
        (x, res, w),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    # 2. fused_delta_rule_step fp64 gradcheck (vector & scalar gates + reset)
    for gate_dim in (1, 16):
        q = F.normalize(torch.randn(2, 2, 16, device=dev, dtype=torch.float64), dim=-1).requires_grad_(True)
        k = F.normalize(torch.randn(2, 2, 16, device=dev, dtype=torch.float64), dim=-1).requires_grad_(True)
        v = (torch.randn(2, 2, 16, device=dev, dtype=torch.float64) * 0.4).requires_grad_(True)
        a = torch.sigmoid(torch.randn(2, 2, gate_dim, device=dev, dtype=torch.float64)).requires_grad_(True)
        e = (2.0 * torch.sigmoid(torch.randn(2, 2, gate_dim, device=dev, dtype=torch.float64))).requires_grad_(True)
        w_g = torch.sigmoid(torch.randn(2, 2, 16, device=dev, dtype=torch.float64)).requires_grad_(True)
        st = (torch.randn(2, 2, 16, 16, device=dev, dtype=torch.float64) * 0.2).requires_grad_(True)
        reset = torch.tensor([True, False], device=dev, dtype=torch.bool)
        assert torch.autograd.gradcheck(
            lambda qi, ki, vi, ai, ei, wi, si, r=reset: fused_delta_rule_step(
                qi, ki, vi, ai, ei, wi, si, reset=r
            ),
            (q, k, v, a, e, w_g, st),
            eps=1e-6,
            atol=1e-6,
            rtol=1e-5,
        )

    # 3. fused_ce_z_loss fp64 gradcheck + zero-weight row zero-grad check
    logits = torch.randn(4, 32, device=dev, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([1, 5, 19, 3], device=dev, dtype=torch.long)
    weights = torch.tensor([1.0, 0.0, 0.5, 1.0], device=dev, dtype=torch.float64)
    assert torch.autograd.gradcheck(
        lambda lg: fused_ce_z_loss(lg, targets, weights)[:2],
        (logits,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )

    for dt in (torch.float32, torch.bfloat16, torch.float16):
        lg_t = torch.randn(6, 260, device=dev, dtype=dt, requires_grad=True)
        lg_r = lg_t.detach().clone().requires_grad_(True)
        tgt = torch.randint(0, 260, (6,), device=dev, dtype=torch.long)
        wgt = torch.tensor([1.0, 0.0, 1.0, 0.25, 0.0, 1.0], device=dev, dtype=torch.float32)

        ce_t, z_t, pt_t = fused_ce_z_loss(lg_t, tgt, wgt)
        ce_r, z_r, pt_r = ce_z_loss_ref(lg_r, tgt, wgt)
        tol = 1e-4 if dt == torch.float32 else 2e-2
        assert torch.allclose(ce_t, ce_r, atol=tol, rtol=tol)
        assert torch.allclose(z_t, z_r, atol=tol, rtol=tol)
        assert torch.allclose(pt_t, pt_r, atol=tol, rtol=tol)
        (ce_t + 1e-4 * z_t).backward()
        (ce_r + 1e-4 * z_r).backward()
        assert lg_t.grad is not None
        assert lg_r.grad is not None
        assert torch.equal(lg_t.grad[1], torch.zeros_like(lg_t.grad[1]))
        assert torch.equal(lg_t.grad[4], torch.zeros_like(lg_t.grad[4]))
        assert torch.allclose(lg_t.grad, lg_r.grad, atol=tol, rtol=tol)


@pytest.mark.eng
def test_fused_ngram_hash_and_fla_custom_op_parity() -> None:
    dev = _require_cuda()
    torch.manual_seed(67)
    bos = int(SpecialByte.BOS)

    # 1. fused_ngram_hash (pow2 and non-pow2 buckets, with reset_mask & streaming cache)
    ids = torch.randint(32, 127, (3, 45), device=dev, dtype=torch.long)
    ids[:, 0] = bos
    ids[0, 17] = bos
    ids[2, 23] = bos
    rmask = torch.zeros_like(ids, dtype=torch.bool)
    rmask[1, 12] = True
    orders = (3, 4, 5, 6)
    max_order = orders[-1]
    k_pad = max_order - 1
    for num_buckets in (256, 300):
        prev_bytes = torch.full((3, k_pad), bos, device=dev, dtype=torch.long)
        prev_resets = torch.ones((3, k_pad), device=dev, dtype=torch.bool)
        padded_ids = torch.cat((prev_bytes, ids), dim=1)
        padded_resets = torch.cat((prev_resets, (ids == bos) | rmask), dim=1)
        ref = ngram_hash_ref(padded_ids, padded_resets, orders=orders, num_buckets=num_buckets)
        got, cache = compute_ngram_bucket_ids(
            ids, orders=orders, num_buckets=num_buckets, reset_mask=rmask
        )
        assert torch.equal(got, ref)
        assert isinstance(cache, NGramCache)

        # Split streaming parity
        split = 19
        got_1, c1 = compute_ngram_bucket_ids(
            ids[:, :split], orders=orders, num_buckets=num_buckets, reset_mask=rmask[:, :split]
        )
        got_2, _ = compute_ngram_bucket_ids(
            ids[:, split:], orders=orders, num_buckets=num_buckets, reset_mask=rmask[:, split:], cache=c1
        )
        assert torch.equal(torch.cat((got_1, got_2), dim=1), got)

    # 2. fla_chunk_delta_rule & delta_rule_chunkwise fixed & varlen fwd+bwd parity
    for dt in (torch.float32, torch.bfloat16):
        b, h, t, d = 2, 3, 48, 32
        q = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=dt), dim=-1)
        k = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=dt), dim=-1)
        v = torch.randn(b, h, t, d, device=dev, dtype=dt) * 0.4
        a = torch.full((b, h, t, 1), 0.94, device=dev, dtype=dt)
        e = torch.full((b, h, t, 1), 0.72, device=dev, dtype=dt)
        w = torch.sigmoid(torch.randn(b, h, t, d, device=dev, dtype=dt))
        doc_reset = torch.zeros(b, t, device=dev, dtype=torch.bool)
        doc_reset[:, 0] = True
        doc_reset[0, 21] = True
        varlen = prepare_fla_varlen(doc_reset, chunk_size=16)

        t_args = [x.detach().clone().requires_grad_(True) for x in (q, k, v, a, e, w)]
        r_args = [x.detach().clone().float().requires_grad_(True) for x in (q, k, v, a, e, w)]

        o_fla, s_fla = delta_rule_chunkwise(
            *t_args, reset_mask=doc_reset, chunk_size=16, fla_varlen=varlen, output_final_state=True
        )
        o_ref, s_ref = delta_rule_recurrent(*r_args, reset_mask=doc_reset)
        tol = 2e-3 if dt == torch.float32 else 2.5e-2
        assert torch.allclose(o_fla.float(), o_ref, atol=tol, rtol=tol)
        assert torch.allclose(s_fla.float(), s_ref, atol=tol, rtol=tol)

        wo, ws = torch.randn_like(o_ref), torch.randn_like(s_ref)
        ((o_fla.float() * wo).sum() + (s_fla * ws).sum()).backward()
        ((o_ref * wo).sum() + (s_ref * ws).sum()).backward()
        for tg, rg in zip(t_args, r_args, strict=True):
            assert tg.grad is not None
            assert rg.grad is not None
            rel = (tg.grad.float() - rg.grad).norm() / rg.grad.norm().clamp_min(1e-4)
            assert rel.item() < (5e-3 if dt == torch.float32 else 4e-2)


@pytest.mark.eng
def test_fast_weight_block_and_mixer_lm_fullgraph_compile_parity() -> None:
    dev = _require_cuda()
    torch._dynamo.reset()
    torch.manual_seed(61)
    cfg = Phase2ModelConfig(
        d_model=128,
        n_layers=2,
        n_heads=4,
        head_dim=32,
        ffn_hidden=256,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
    )
    bos = int(SpecialByte.BOS)
    ids = torch.randint(32, 127, (2, 64), device=dev, dtype=torch.long)
    ids[:, 0] = bos
    ids[0, 29] = bos
    tgts = torch.roll(ids, shifts=-1, dims=1)
    rmask = ids == bos
    varlen = prepare_fla_varlen(rmask, chunk_size=cfg.chunk_size)

    # 1. FastWeightBlock fullgraph compile parity (fwd + bwd)
    blk_eager = FastWeightBlock.from_config(cfg).to(dev)
    blk_comp = FastWeightBlock.from_config(cfg).to(dev)
    blk_comp.load_state_dict(blk_eager.state_dict())
    compiled_blk = torch.compile(blk_comp, fullgraph=True, dynamic=False)

    for dt in (torch.bfloat16, torch.float32):
        x_e = torch.randn(2, 64, cfg.d_model, device=dev, dtype=dt, requires_grad=True)
        x_c = x_e.detach().clone().requires_grad_(True)
        with torch.amp.autocast("cuda", dtype=dt, enabled=(dt != torch.float32)):
            y_e, _ = blk_eager(x_e, reset_mask=rmask, scan_mode="chunkwise", fla_varlen=varlen, need_state=False)
            y_c, _ = compiled_blk(x_c, reset_mask=rmask, scan_mode="chunkwise", fla_varlen=varlen, need_state=False)
        tol = 5e-4 if dt == torch.float32 else 2.5e-2
        assert torch.allclose(y_e, y_c, atol=tol, rtol=tol)
        w = torch.randn_like(y_e)
        (y_e * w).sum().backward()
        (y_c * w).sum().backward()
        assert x_e.grad is not None
        assert x_c.grad is not None
        assert torch.allclose(x_e.grad, x_c.grad, atol=tol, rtol=tol)
        blk_eager.zero_grad(set_to_none=True)
        blk_comp.zero_grad(set_to_none=True)

    # 2. MnemosMixerLM fullgraph compile fwd+bwd parity in bf16
    m_eager = MnemosMixerLM(cfg).to(dev)
    m_comp = MnemosMixerLM(cfg).to(dev)
    m_comp.load_state_dict(m_eager.state_dict())

    def _loss_step(model: MnemosMixerLM, i: torch.Tensor, t: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            return model.compute_loss(i, t, reset_mask=r, z_loss_weight=1e-4).total_loss

    compiled_loss_fn = torch.compile(lambda i, t, r: _loss_step(m_comp, i, t, r), fullgraph=True, dynamic=False)
    l_e = _loss_step(m_eager, ids, tgts, rmask)
    l_c = compiled_loss_fn(ids, tgts, rmask)
    assert abs(l_e.item() - l_c.item()) < 2e-2
    l_e.backward()
    l_c.backward()
    for (name, p_e), (_, p_c) in zip(m_eager.named_parameters(), m_comp.named_parameters(), strict=True):
        if "surprise" in name:
            continue
        assert p_e.grad is not None
        assert p_c.grad is not None
        rel = (p_e.grad.float() - p_c.grad.float()).norm() / p_c.grad.float().norm().clamp_min(1e-4)
        assert rel.item() < 5e-2, f"Compiled grad drift on {name}: rel={rel.item():.4f}"

    # 3. MnemosMixerLM with grad_checkpointing=True compiles fullgraph cleanly (fwd + bwd)
    ckpt_cfg = cfg.model_copy(update={"grad_checkpointing": True})
    m_ckpt = MnemosMixerLM(ckpt_cfg).to(dev)
    compiled_ckpt_loss = torch.compile(lambda i, t, r: _loss_step(m_ckpt, i, t, r), fullgraph=True, dynamic=False)
    l_ckpt = compiled_ckpt_loss(ids, tgts, rmask)
    assert torch.isfinite(l_ckpt)
    l_ckpt.backward()
    for name, p_k in m_ckpt.named_parameters():
        if "surprise" in name:
            continue
        assert p_k.grad is not None
        assert torch.isfinite(p_k.grad).all(), f"Non-finite grad with compiled grad_ckpt on {name}"
