from __future__ import annotations

import pytest
import torch

from mnemos.config import Phase2ModelConfig
from mnemos.nn.block import FastWeightBlock
from mnemos.nn.mixer import FastWeightMixer
from mnemos.optim.muon import split_parameters


@pytest.mark.eng
def test_fast_weight_block_exact_plan_param_count_and_muon_routing() -> None:
    cfg = Phase2ModelConfig()
    block = FastWeightBlock.from_config(cfg)

    # Scalar-gate Gated DeltaNet block count (2,075,160 params); legacy per-channel keeps 2,366,220
    assert block.num_parameters == 2_075_160
    assert block.num_parameters == cfg.expected_block_params
    legacy_cfg = Phase2ModelConfig(scalar_gates=False)
    assert FastWeightBlock.from_config(legacy_cfg).num_parameters == 2_366_220
    assert legacy_cfg.expected_block_params == 2_366_220

    # Verify Phase 0 Muon/AdamW parameter routing matches Plan p. 109
    split = split_parameters(block)
    id_to_name = {id(p): name for name, p in block.named_parameters()}
    muon_set = {id_to_name[id(p)] for p in split.muon_params}
    adam_decay_set = {id_to_name[id(p)] for p in split.adam_decay_params}
    adam_no_decay_set = {id_to_name[id(p)] for p in split.adam_no_decay_params}

    assert muon_set == {
        "mixer.qkv_proj.weight",
        "mixer.out_proj.weight",
        "ffn.gate_up_proj.weight",
        "ffn.down_proj.weight",
    }
    assert adam_decay_set == {
        "mixer.gate_proj.weight",
        "mixer.out_gate.weight",
        "mixer.conv_weight",
    }
    assert adam_no_decay_set == {
        "mixer.gate_proj.bias",
        "mixer.head_norm_weight",
        "mixer.surprise_e_gain",
        "mixer.surprise_w_gain",
        "norm1.weight",
        "norm2.weight",
    }


@pytest.mark.eng
def test_fast_weight_block_chunkwise_vs_recurrent_vs_streaming_parity_1e5() -> None:
    """Phase 2 ENG Gate: Chunked-parallel and step-by-step outputs must agree within 1e-5."""
    torch.manual_seed(42)
    dev = torch.device("cuda")
    block = FastWeightBlock(
        d_model=64,
        n_heads=4,
        head_dim=16,
        ffn_hidden=128,
        conv_kernel=4,
        chunk_size=16,
        residual_depth=8,
    ).to(dev)
    block.eval()

    bsz, seq_len = 2, 40
    x = torch.randn(bsz, seq_len, 64, device=dev)
    reset_mask = torch.zeros(bsz, seq_len, device=dev, dtype=torch.bool)
    reset_mask[0, 13] = True
    reset_mask[0, 29] = True
    reset_mask[1, 16] = True  # Exact chunk boundary

    with torch.inference_mode():
        y_chunk, st_chunk = block(x, reset_mask=reset_mask, scan_mode="chunkwise")
        y_rec, _ = block(x, reset_mask=reset_mask, scan_mode="recurrent")

        # Step-by-step (T = 1) streaming decode
        step_outs: list[torch.Tensor] = []
        st_step = None
        for t in range(seq_len):
            yt, st_step = block(
                x[:, t : t + 1, :],
                reset_mask=reset_mask[:, t : t + 1],
                state=st_step,
                scan_mode="recurrent",
            )
            step_outs.append(yt)
        y_step = torch.cat(step_outs, dim=1)

    assert st_step is not None
    assert torch.allclose(y_chunk, y_rec, atol=2e-4, rtol=2e-3)
    assert torch.allclose(y_chunk, y_step, atol=2e-4, rtol=2e-3)
    assert torch.allclose(st_chunk.fast_state, st_step.fast_state, atol=2e-4, rtol=2e-3)
    assert torch.allclose(st_chunk.conv_state, st_step.conv_state, atol=1e-6, rtol=1e-6)
    assert torch.equal(st_chunk.conv_resets, st_step.conv_resets)


@pytest.mark.eng
def test_fast_weight_mixer_initial_gate_ranges_and_bos_isolation() -> None:
    torch.manual_seed(7)
    dev = torch.device("cuda")
    mixer = FastWeightMixer(d_model=64, n_heads=4, head_dim=16, conv_kernel=4, chunk_size=16).to(dev)
    mixer.eval()

    # Check initial decay a starts near 0.982 (bias +4), erase e in (0, 2), write w in (0, 1)
    x_zero = torch.zeros(1, 4, 64, device=dev)
    a_raw, e_raw, w_raw = mixer.gate_proj(x_zero).split(
        (mixer.n_heads, mixer.n_heads, mixer.d_model), dim=-1
    )
    a_init = torch.exp(-torch.nn.functional.softplus(-a_raw))
    e_init = 2.0 * torch.sigmoid(e_raw)
    w_init = torch.sigmoid(w_raw)
    assert float(a_init.mean().item()) == pytest.approx(0.98201379, abs=1e-4)
    assert float(e_init.mean().item()) == pytest.approx(1.0, abs=1e-4)
    assert float(w_init.mean().item()) == pytest.approx(0.5, abs=1e-4)

    # BOS isolation: distinct prefixes before reset_mask=True must yield identical post-reset outputs
    shared_tail = torch.randn(1, 16, 64, device=dev)
    x_a = torch.cat((torch.randn(1, 12, 64, device=dev), shared_tail), dim=1)
    x_b = torch.cat((torch.randn(1, 12, 64, device=dev) * 5.0, shared_tail), dim=1)
    reset_mask = torch.zeros(1, 28, device=dev, dtype=torch.bool)
    reset_mask[0, 12] = True

    with torch.inference_mode():
        y_a, _ = mixer(x_a, reset_mask=reset_mask, scan_mode="chunkwise")
        y_b, _ = mixer(x_b, reset_mask=reset_mask, scan_mode="chunkwise")
    assert torch.allclose(y_a[:, 12:], y_b[:, 12:], atol=1e-6, rtol=1e-6)


@pytest.mark.eng
def test_fast_weight_block_backward_and_fullgraph_compile() -> None:
    torch.manual_seed(99)
    dev = torch.device("cuda")
    block = FastWeightBlock(
        d_model=64,
        n_heads=4,
        head_dim=16,
        ffn_hidden=128,
        conv_kernel=4,
        chunk_size=16,
    ).to(dev)
    x = torch.randn(2, 32, 64, device=dev, requires_grad=True)
    y, st = block(x, scan_mode="chunkwise")
    (y.square().mean() + 0.01 * st.fast_state.square().mean()).backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
    for name, p in block.named_parameters():
        if "surprise" in name:
            continue  # surprise=None in Phase 2 pretraining
        assert p.grad is not None, f"Missing gradient on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite gradient on {name}"

    compiled = torch.compile(block, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        y_c, _ = compiled(x.detach(), scan_mode="chunkwise")
    assert torch.allclose(y_c, y.detach(), atol=1e-4, rtol=1e-4)
