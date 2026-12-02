from __future__ import annotations

import pytest
import torch

from mnemos.config import Phase2ModelConfig, SpecialByte
from mnemos.models.mixer_lm import MixerCache, MnemosMixerLM
from mnemos.optim.muon import split_parameters


@pytest.mark.eng
def test_mixer_lm_exact_plan_param_counts_flops_and_muon_split() -> None:
    cfg = Phase2ModelConfig()
    model = MnemosMixerLM(cfg)

    # Non-embedding count with scalar_gates=True (16.70M)
    assert model.non_embed_parameters == cfg.expected_non_embed_params == 16_701_504
    # Total includes 10 * 384 = 3,840 zero-init provenance/mode rows inside Phase 0 ByteEmbedding
    assert model.num_parameters == cfg.expected_total_params + 10 * cfg.d_model == 23_099_328

    # Analytical forward FLOPs/byte sits around ~33.6 MFLOP/byte
    flops = model.flops_per_byte()
    assert 30e6 <= flops <= 42e6

    # Muon must receive exactly 4 hidden 2-D matrices per block (qkv, out, gate_up, down) * 8 = 32
    split = split_parameters(model)
    assert len(split.muon_params) == 4 * cfg.n_layers


@pytest.mark.eng
def test_mixer_lm_chunkwise_vs_streaming_cache_parity_and_o1_state() -> None:
    torch.manual_seed(1337)
    cfg = Phase2ModelConfig(
        d_model=64,
        n_layers=3,
        n_heads=4,
        head_dim=16,
        ffn_hidden=128,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4, 5, 6),
        ngram_buckets=256,
    )
    dev = torch.device("cuda")
    model = MnemosMixerLM(cfg).to(dev)
    model.eval()

    bos = int(SpecialByte.BOS)
    seq = torch.tensor(
        [
            [bos, *b"Hello MNEMOS!", bos, *b"Second document!!"],
            [bos, *b"x = 1 + 2; y=3", bos, *b"Third doc test!!"],
        ],
        device=dev,
        dtype=torch.long,
    )
    reset_mask = seq == bos

    with torch.inference_mode():
        full_logits, full_cache = model(
            seq,
            reset_mask=reset_mask,
            scan_mode="chunkwise",
            return_cache=True,
        )
        assert isinstance(full_cache, MixerCache)

        # 1. Step-by-step (T = 1) decode carrying MixerCache
        step_logits: list[torch.Tensor] = []
        cache: MixerCache | None = None
        mem_sizes: list[int] = []
        for t in range(seq.shape[1]):
            lt, cache = model(
                seq[:, t : t + 1],
                reset_mask=reset_mask[:, t : t + 1],
                cache=cache,
                scan_mode="recurrent",
                return_cache=True,
            )
            step_logits.append(lt)
            assert isinstance(cache, MixerCache)
            mem_sizes.append(cache.memory_bytes())
        streamed_logits = torch.cat(step_logits, dim=1)

        # 2. Prefill (12 bytes) + chunk continuation
        p_logits, p_cache = model(
            seq[:, :12],
            reset_mask=reset_mask[:, :12],
            scan_mode="chunkwise",
            return_cache=True,
        )
        c_logits, _ = model(
            seq[:, 12:],
            reset_mask=reset_mask[:, 12:],
            cache=p_cache,
            scan_mode="chunkwise",
            return_cache=True,
        )
        prefill_logits = torch.cat((p_logits, c_logits), dim=1)

    assert torch.allclose(full_logits, streamed_logits, atol=5e-4, rtol=2e-3)
    assert torch.allclose(full_logits, prefill_logits, atol=5e-4, rtol=2e-3)
    # EFF gate: O(1) constant state size across every step
    assert len(set(mem_sizes)) == 1
    assert cache is not None
    assert cache.seq_pos == seq.shape[1]


@pytest.mark.eng
def test_mixer_lm_grad_checkpointing_parity_and_bos_target_masking() -> None:
    torch.manual_seed(7)
    base_cfg = Phase2ModelConfig(
        d_model=48,
        n_layers=2,
        n_heads=3,
        head_dim=16,
        ffn_hidden=96,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
        grad_checkpointing=False,
    )
    ckpt_cfg = base_cfg.model_copy(update={"grad_checkpointing": True})

    dev = torch.device("cuda")
    m_base = MnemosMixerLM(base_cfg).to(dev)
    m_ckpt = MnemosMixerLM(ckpt_cfg).to(dev)
    m_ckpt.load_state_dict(m_base.state_dict())

    bos = int(SpecialByte.BOS)
    ids = torch.randint(32, 127, (2, 32), device=dev, dtype=torch.long)
    ids[:, 0] = bos
    ids[:, 15] = bos
    targets = torch.roll(ids, shifts=-1, dims=1)
    reset_mask = ids == bos

    out_base = m_base.compute_loss(ids, targets, reset_mask=reset_mask, z_loss_weight=1e-4)
    out_base.total_loss.backward()

    out_ckpt = m_ckpt.compute_loss(ids, targets, reset_mask=reset_mask, z_loss_weight=1e-4)
    out_ckpt.total_loss.backward()

    # BOS positions in targets (2 per row = 4 total) must be excluded from pure-byte count
    assert out_base.num_tokens == (2 * 32) - int((targets == bos).sum().item())
    assert torch.allclose(out_base.total_loss, out_ckpt.total_loss, atol=1e-6, rtol=1e-6)
    for (n1, p1), (_, p2) in zip(
        m_base.named_parameters(), m_ckpt.named_parameters(), strict=True
    ):
        if p1.grad is None:
            assert p2.grad is None
            continue
        assert p2.grad is not None, f"Missing grad on {n1}"
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), f"Grad mismatch on {n1}"


@pytest.mark.eng
def test_mixer_lm_per_position_bpb_and_fullgraph_compile() -> None:
    torch.manual_seed(99)
    cfg = Phase2ModelConfig(
        d_model=48,
        n_layers=2,
        n_heads=3,
        head_dim=16,
        ffn_hidden=96,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
    )
    dev = torch.device("cuda")
    model = MnemosMixerLM(cfg).to(dev)
    model.eval()

    ids = torch.randint(32, 127, (2, 32), device=dev, dtype=torch.long)
    targets = torch.randint(32, 127, (2, 32), device=dev, dtype=torch.long)

    with torch.inference_mode():
        pos_bpb = model.per_position_bpb(ids, targets, scan_mode="chunkwise")
        loss_out = model.compute_loss(ids, targets, ignore_bos_targets=False, scan_mode="chunkwise")
    assert pos_bpb.shape == (2, 32)
    assert torch.allclose(pos_bpb.mean(), loss_out.bpb, atol=1e-5, rtol=1e-5)

    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    with torch.inference_mode():
        logits_eager = model(ids, scan_mode="chunkwise")
        logits_comp = compiled(ids, scan_mode="chunkwise")
    assert isinstance(logits_eager, torch.Tensor)
    assert isinstance(logits_comp, torch.Tensor)
    assert torch.allclose(logits_eager, logits_comp, atol=1e-4, rtol=1e-4)


@pytest.mark.eng
def test_mixer_lm_z_loss_scaling_provenance_mask_and_bos_isolation() -> None:
    from mnemos.config import ModeFlag, SourceTag

    torch.manual_seed(7)
    cfg = Phase2ModelConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        head_dim=16,
        ffn_hidden=64,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3,),
        ngram_buckets=64,
    )
    dev = torch.device("cuda")
    model = MnemosMixerLM(cfg).to(dev)
    model.eval()

    x = torch.tensor(
        [[int(SpecialByte.BOS), 65, 66, 67, int(SpecialByte.BOS), 68, 69, 70]],
        device=dev,
        dtype=torch.long,
    )
    tgt = torch.tensor([[65, 66, 67, int(SpecialByte.BOS), 68, 69, 70, 71]], device=dev, dtype=torch.long)

    # 1. Default z_loss_weight is 1e-4 and z_loss reports weighted z_loss_weight * mean(lse^2)
    out_def = model.compute_loss(x, tgt)
    valid = tgt.ne(int(SpecialByte.BOS)) & tgt.ne(int(SpecialByte.PAD))
    with torch.no_grad():
        logits_def = model(x)
        ref_z_raw = torch.logsumexp(logits_def.float(), dim=-1)[valid].square().mean()
    assert float(out_def.z_loss.item()) > 0.0
    assert torch.allclose(out_def.z_loss, 1e-4 * ref_z_raw, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_def.total_loss, out_def.ce_loss + out_def.z_loss, atol=1e-6, rtol=1e-6)

    out0 = model.compute_loss(x, tgt, z_loss_weight=0.0)
    assert float(out0.z_loss.item()) == 0.0
    assert torch.allclose(out0.total_loss, out0.ce_loss, atol=1e-6, rtol=1e-6)

    out_w = model.compute_loss(x, tgt, z_loss_weight=0.25)
    assert torch.allclose(out_w.z_loss, 2500.0 * out_def.z_loss, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_w.total_loss, out0.ce_loss + out_w.z_loss, atol=1e-6, rtol=1e-6)

    # 2. Automatic BOS state isolation when reset_mask=None matches explicit reset_mask
    logits_auto = model(x, reset_mask=None)
    logits_explicit = model(x, reset_mask=(x == int(SpecialByte.BOS)))
    assert torch.allclose(logits_auto, logits_explicit, atol=1e-6, rtol=1e-6)

    # 3. Source provenance gating zeros gradients for OWN_OUTPUT / IMAGINED in FACTUAL mode
    tags_own = torch.full_like(tgt, int(SourceTag.OWN_OUTPUT))
    out_own = model.compute_loss(x, tgt, source_tags=tags_own, mode=ModeFlag.FACTUAL)
    assert int(out_own.active_tokens.item()) == 0
    assert out_own.num_tokens == 0
    assert float(out_own.total_loss.item()) == 0.0

    tags_img = torch.full_like(tgt, int(SourceTag.IMAGINED))
    out_img_fact = model.compute_loss(x, tgt, source_tags=tags_img, mode=ModeFlag.FACTUAL)
    assert int(out_img_fact.active_tokens.item()) == 0
    out_img_creative = model.compute_loss(x, tgt, source_tags=tags_img, mode=ModeFlag.CREATIVE)
    assert int(out_img_creative.active_tokens.item()) > 0
