from __future__ import annotations

import math

import pytest
import torch
import torch.nn.functional as F

from mnemos.config import ModeFlag, SourceTag, SpecialByte
from mnemos.ops import (
    ByteLoss,
    RMSNorm,
    add_rms_norm,
    byte_cross_entropy_with_z_loss,
    qk_norm,
    rms_norm,
)


@pytest.mark.eng
@pytest.mark.parametrize("shape", [(1, 1, 16), (2, 7, 64), (3, 13, 384)])
def test_rms_norm_matches_explicit_f64_reference(shape: tuple[int, int, int]) -> None:
    dim = shape[-1]
    dev = torch.device("cuda")
    x = torch.randn(shape, device=dev, dtype=torch.float64)
    norm = RMSNorm(dim=dim, eps=1e-6).double().to(dev)
    with torch.no_grad():
        norm.weight.copy_(torch.randn(dim, device=dev, dtype=torch.float64))

    out = norm(x)
    ref = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm.weight
    assert torch.allclose(out, ref, rtol=1e-6, atol=1e-6)


@pytest.mark.eng
def test_rms_norm_bf16_and_f16_stability_with_f32_master_weight() -> None:
    dev = torch.device("cuda")
    norm = RMSNorm(64).to(dev)  # f32 master weight

    x_bf16 = torch.randn(2, 8, 64, device=dev, dtype=torch.bfloat16) * 500.0
    y_bf16 = norm(x_bf16)
    assert y_bf16.dtype == torch.bfloat16
    assert torch.isfinite(y_bf16).all()

    x_f16 = torch.randn(2, 8, 64, device=dev, dtype=torch.float16) * 500.0
    y_f16 = norm(x_f16)
    assert y_f16.dtype == torch.float16
    assert torch.isfinite(y_f16).all()


@pytest.mark.eng
def test_add_rms_norm_and_qk_norm_and_meta_reset() -> None:
    dev = torch.device("cuda")
    x = torch.randn(2, 5, 32, device=dev, dtype=torch.float64)
    res = torch.randn(2, 5, 32, device=dev, dtype=torch.float64)
    w = torch.randn(32, device=dev, dtype=torch.float64)

    normed, updated = add_rms_norm(x, res, w, eps=1e-6)
    assert torch.allclose(updated, x + res)
    assert torch.allclose(normed, rms_norm(x + res, w, eps=1e-6))

    q = torch.randn(2, 6, 8, 64, device=dev, dtype=torch.bfloat16)
    k = torch.randn(2, 6, 8, 64, device=dev, dtype=torch.bfloat16)
    qn, kn = qk_norm(q, k)
    assert qn.dtype == torch.bfloat16
    assert kn.dtype == torch.bfloat16

    with torch.device("meta"):
        meta_norm = RMSNorm(64)
    mat_norm = meta_norm.to_empty(device=dev)
    mat_norm.reset_parameters()
    assert torch.equal(mat_norm.weight, torch.ones(64, device=dev))


@pytest.mark.eng
def test_rms_norm_double_precision_gradcheck() -> None:
    dev = torch.device("cuda")
    x = torch.randn(2, 3, 8, device=dev, dtype=torch.float64, requires_grad=True)
    w = torch.randn(8, device=dev, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a, b: rms_norm(a, b, eps=1e-6),
        (x, w),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.eng
def test_byte_loss_module_matches_pytorch_ce_and_z_loss() -> None:
    dev = torch.device("cuda")
    b, t, v = 3, 11, 260
    logits = torch.randn(b, t, v, device=dev, dtype=torch.float64)
    targets = torch.randint(0, 256, (b, t), device=dev, dtype=torch.long)
    targets[0, -2:] = int(SpecialByte.PAD)

    loss_fn = ByteLoss(z_loss_weight=1e-4).to(dev)
    assert "mode_weight_table" not in loss_fn.state_dict()

    out = loss_fn(logits, targets)
    ref_ce = F.cross_entropy(
        logits.reshape(-1, v),
        targets.reshape(-1),
        ignore_index=int(SpecialByte.PAD),
    )

    valid = targets.ne(int(SpecialByte.PAD))
    ref_z = torch.logsumexp(logits, dim=-1)[valid].square().mean()
    ref_total = ref_ce + 1e-4 * ref_z

    assert torch.allclose(out.ce_loss, ref_ce, rtol=1e-6, atol=1e-6)
    assert torch.allclose(out.z_loss, 1e-4 * ref_z, rtol=1e-6, atol=1e-6)
    assert torch.allclose(out.total, out.ce_loss + out.z_loss, rtol=1e-6, atol=1e-6)
    assert torch.allclose(out.total, ref_total, rtol=1e-6, atol=1e-6)
    assert torch.allclose(out.bpb, ref_ce / math.log(2.0), rtol=1e-6, atol=1e-6)


@pytest.mark.eng
def test_byte_loss_zero_z_weight_skips_z_loss_and_all_masked_is_zero() -> None:
    dev = torch.device("cuda")
    loss_fn = ByteLoss(z_loss_weight=0.0).to(dev)
    logits = torch.randn(2, 5, 260, device=dev, dtype=torch.float32, requires_grad=True)
    targets = torch.full((2, 5), int(SpecialByte.PAD), device=dev, dtype=torch.long)

    out = loss_fn(logits, targets)
    out.total.backward()

    assert out.z_loss.item() == 0.0
    assert out.total.item() == 0.0
    assert out.active_weight.item() == 0.0
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert torch.count_nonzero(logits.grad).item() == 0


@pytest.mark.eng
def test_byte_loss_double_precision_gradcheck() -> None:
    dev = torch.device("cuda")
    logits = torch.randn(2, 4, 12, device=dev, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([[0, 3, 5, 258], [1, 2, 7, 4]], device=dev, dtype=torch.long)
    tags = torch.tensor(
        [
            [SourceTag.DOCUMENT, SourceTag.OWN_OUTPUT, SourceTag.USER, SourceTag.DOCUMENT],
            [SourceTag.IMAGINED, SourceTag.TOOL, SourceTag.VERIFIED, SourceTag.UNKNOWN],
        ],
        device=dev,
        dtype=torch.long,
    )

    assert torch.autograd.gradcheck(
        lambda x: (
            byte_cross_entropy_with_z_loss(
                x,
                targets,
                source_tags=tags,
                mode=ModeFlag.FACTUAL,
                z_loss_weight=1e-3,
            ).total
        ),
        (logits,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.halu
@pytest.mark.parametrize("mode_val", [ModeFlag.FACTUAL, ModeFlag.CREATIVE])
def test_source_tags_zero_weight_bytes_receive_exact_zero_gradient(mode_val: ModeFlag) -> None:
    dev = torch.device("cuda")
    loss_fn = ByteLoss(z_loss_weight=1e-4).to(dev)
    logits = torch.randn(1, 8, 32, device=dev, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 32, (1, 8), device=dev, dtype=torch.long)
    tags = torch.arange(8, device=dev, dtype=torch.long).unsqueeze(0)
    mode_tensor = torch.tensor(int(mode_val), device=dev, dtype=torch.long)

    out = loss_fn(logits, targets, source_tags=tags, mode=mode_tensor)
    out.total.backward()
    assert logits.grad is not None

    zero_tags = {SourceTag.OWN_OUTPUT, SourceTag.UNKNOWN}
    if mode_val is ModeFlag.FACTUAL:
        zero_tags.add(SourceTag.IMAGINED)

    for tag in SourceTag:
        grad_slice = logits.grad[0, int(tag)]
        if tag in zero_tags:
            assert torch.count_nonzero(grad_slice).item() == 0
        else:
            assert grad_slice.abs().sum().item() > 0.0
