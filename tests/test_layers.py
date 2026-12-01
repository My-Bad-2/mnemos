from __future__ import annotations

import math

import pytest
import torch

from mnemos.config import VOCAB_SIZE, ModeFlag, SourceTag, SpecialByte, UTF8Role
from mnemos.nn import ByteEmbedding, Linear, build_utf8_role_lut, utf8_roles


@pytest.mark.eng
def test_utf8_role_lut_rfc3629_exact_coverage() -> None:
    lut = build_utf8_role_lut()
    assert lut.shape == (VOCAB_SIZE,)

    # Spot-check boundary and illegal UTF-8 byte values
    assert lut[ord("A")] == UTF8Role.ASCII
    assert lut[0x7F] == UTF8Role.ASCII
    assert lut[0x80] == UTF8Role.CONTINUATION
    assert lut[0xBF] == UTF8Role.CONTINUATION
    assert lut[0xC0] == UTF8Role.INVALID  # illegal overlong
    assert lut[0xC1] == UTF8Role.INVALID  # illegal overlong
    assert lut[0xC2] == UTF8Role.LEAD_2
    assert lut[0xDF] == UTF8Role.LEAD_2
    assert lut[0xE0] == UTF8Role.LEAD_3
    assert lut[0xEF] == UTF8Role.LEAD_3
    assert lut[0xF0] == UTF8Role.LEAD_4
    assert lut[0xF4] == UTF8Role.LEAD_4
    assert lut[0xF5] == UTF8Role.INVALID  # > U+10FFFF
    assert lut[0xFF] == UTF8Role.INVALID
    assert lut[int(SpecialByte.BOS)] == UTF8Role.CONTROL
    assert lut[int(SpecialByte.SILENT)] == UTF8Role.CONTROL


@pytest.mark.eng
def test_utf8_roles_on_latin_accented_and_multibyte_text() -> None:
    # "café über € 😀": ASCII, 2-byte (é, ü), 3-byte (€), 4-byte (😀)
    raw = "é€😀".encode()
    ids = torch.tensor(list(raw), device="cuda", dtype=torch.long)
    roles = utf8_roles(ids).tolist()
    assert roles == [
        UTF8Role.LEAD_2,
        UTF8Role.CONTINUATION,
        UTF8Role.LEAD_3,
        UTF8Role.CONTINUATION,
        UTF8Role.CONTINUATION,
        UTF8Role.LEAD_4,
        UTF8Role.CONTINUATION,
        UTF8Role.CONTINUATION,
        UTF8Role.CONTINUATION,
    ]


@pytest.mark.eng
def test_linear_init_modes_meta_reset_and_gradcheck() -> None:
    lin = Linear(16, 32, bias=False, init_std=0.02)
    assert lin.bias is None
    assert lin.use_muon is True

    zero_lin = Linear(16, 16, zero_init=True)
    assert torch.count_nonzero(zero_lin.weight).item() == 0

    scaled_lin = Linear(256, 256, init_std=0.02, residual_depth=8)
    expected_std = 0.02 / math.sqrt(16.0)
    assert abs(scaled_lin.weight.std().item() - expected_std) < 0.002

    # Meta-device + reset_parameters check (FSDP2 readiness)
    with torch.device("meta"):
        meta_lin = Linear(8, 8, bias=True)
    mat_lin = meta_lin.to_empty(device="cuda")
    mat_lin.reset_parameters()
    assert torch.isfinite(mat_lin.weight).all()
    assert mat_lin.bias is not None
    assert torch.count_nonzero(mat_lin.bias).item() == 0

    # Double-precision gradcheck
    lin64 = Linear(6, 5, bias=True).double().cuda()
    x = torch.randn(2, 4, 6, device="cuda", dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda a: lin64(a),
        (x,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-6,
    )


@pytest.mark.eng
def test_byte_embedding_broadcast_parity_and_gradients() -> None:
    emb = ByteEmbedding(d_model=32).cuda()
    assert "utf8_role_lut" not in emb.state_dict()  # non-persistent buffer

    ids = torch.tensor([[ord("h"), ord("i"), int(SpecialByte.EOS)]], device="cuda", dtype=torch.long)
    explicit_doc = torch.full_like(ids, int(SourceTag.DOCUMENT))

    # Default (source_tags=None) must match explicit DOCUMENT tags identically
    out_default = emb(ids, mode=ModeFlag.FACTUAL)
    out_explicit = emb(
        ids,
        source_tags=explicit_doc,
        mode=torch.tensor(int(ModeFlag.FACTUAL), device="cuda"),
    )
    assert torch.equal(out_default, out_explicit)

    # All four embedding tables must receive gradients even when source/mode start at zero
    out_default.sum().backward()
    assert emb.byte_table.weight.grad is not None
    assert emb.role_table.weight.grad is not None
    assert emb.source_table.weight.grad is not None
    assert emb.mode_table.weight.grad is not None
    assert emb.source_table.weight.grad[int(SourceTag.DOCUMENT)].abs().sum().item() > 0.0
    assert emb.mode_table.weight.grad[int(ModeFlag.FACTUAL)].abs().sum().item() > 0.0

    # Unused tags/modes must keep exact zero gradient
    assert emb.source_table.weight.grad[int(SourceTag.OWN_OUTPUT)].abs().sum().item() == 0.0
    assert emb.mode_table.weight.grad[int(ModeFlag.CREATIVE)].abs().sum().item() == 0.0
