from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from mnemos.config import DataBucket, LicenseClass, Phase2ModelConfig
from mnemos.data.loader import ShardCorpus
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.device import configure_backend, probe_device, seed_everything
from mnemos.models.mixer_lm import MnemosMixerLM
from mnemos.train.probes import (
    evaluate_memory_utilization,
    evaluate_mixer_bpb,
    evaluate_phase2_gate,
    evaluate_running_parity,
    evaluate_sample_word_validity,
    generate_parity_batch,
    score_word_validity,
)

if TYPE_CHECKING:
    from pathlib import Path


def _build_repeated_english_shards(tmp_path: Path) -> Path:
    shard_dir = tmp_path / "p2_probe_shards"
    sentence = (
        "The MNEMOS fast-weight mixer remembers earlier context across long byte streams "
        "without attention or subword tokenization. "
    )
    builder = ByteShardBuilder(
        shard_dir,
        max_shard_bytes=16_384,
        min_doc_bytes=32,
        val_frac=0.0,
        test_frac=0.0,
    )
    for i in range(6):
        builder.add_document(
            RawDocument(
                doc_id=f"probe-val-{i}",
                text=f"[Doc {i}] {sentence * 12}\n",
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://probe-val-{i}",
                date="2026-11-30",
                bucket=DataBucket.ENGLISH,
                split="val",
            )
        )
    builder.finalize()
    return shard_dir


@pytest.mark.bpb
def test_evaluate_mixer_bpb_and_memory_utilization_report(tmp_path: Path) -> None:
    shard_dir = _build_repeated_english_shards(tmp_path)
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
    torch.manual_seed(42)
    model = MnemosMixerLM(cfg).cuda()
    model.train(True)

    with ShardCorpus(shard_dir, split="val") as corpus:
        res = evaluate_mixer_bpb(model, corpus, seq_len=128, batch_size=4, device="cuda")
        assert model.training is True
        assert res.num_bytes > 0
        assert res.bpb > 0.0

        mem = evaluate_memory_utilization(
            model,
            corpus,
            seq_len=128,
            early_range=(0, 32),
            late_range=(64, 128),
            batch_size=4,
            max_sequences=8,
            device="cuda",
        )
        assert mem.num_sequences > 0
        assert mem.early_bpb > 0.0
        assert mem.late_bpb > 0.0

        gate = evaluate_phase2_gate(model, corpus, seq_len=128, batch_size=4, device="cuda")
        assert gate.flops_per_byte == model.flops_per_byte()
        assert gate.cache_bytes_per_stream > 0


@pytest.mark.eng
def test_running_parity_probe_learns_1x_and_generalizes_to_4x() -> None:
    """Verify fast-weight delta-rule stack learns running parity (1x >= 95%, 4x >= 85%)."""
    prev_det = torch.are_deterministic_algorithms_enabled()
    prev_prec = torch.get_float32_matmul_precision()
    cuda_spec = probe_device("cuda")
    try:
        configure_backend(cuda_spec, allow_tf32=False)
        seed_everything(1337, deterministic=True)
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
            decay_bias_init=6.0,
        )
        model = MnemosMixerLM(cfg).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-2, weight_decay=0.0)

        model.train()
        # Stage 1: short T=16 breaks the XOR symmetry quickly; Stage 2: T=32 refines long-range decay
        for seq_len, n_steps in ((16, 200), (32, 200)):
            for step in range(n_steps):
                ids, tgts, rmask = generate_parity_batch(16, seq_len, seed=seq_len * 1000 + step, device="cuda")
                opt.zero_grad(set_to_none=True)
                out = model.compute_loss(ids, tgts, reset_mask=rmask, ignore_bos_targets=False)
                out.total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                if step >= 80 and float(out.ce_loss.item()) < 0.01:
                    break

        rep = evaluate_running_parity(model, len_1x=32, len_4x=128, num_sequences=16, seed=999, device="cuda")
        assert rep.acc_1x >= 0.95, f"1x parity accuracy {rep.acc_1x:.3f} < 0.95"
        assert rep.acc_4x >= 0.85, f"4x parity accuracy {rep.acc_4x:.3f} < 0.85"
        assert rep.passed is True
    finally:
        torch.use_deterministic_algorithms(prev_det)
        configure_backend(cuda_spec, allow_tf32=(prev_prec != "highest"))


@pytest.mark.bpb
def test_score_word_validity_and_sample_probe() -> None:
    mini_dict = frozenset({"the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog"})
    valid, total, ratio = score_word_validity(
        ["The quick brown fox jumps, over zzzqxx!"],
        dictionary=mini_dict,
    )
    assert valid == 6
    assert total == 7
    assert ratio == pytest.approx(6.0 / 7.0)

    cfg = Phase2ModelConfig(
        d_model=32,
        n_layers=1,
        n_heads=2,
        head_dim=16,
        ffn_hidden=64,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3,),
        ngram_buckets=64,
    )
    model = MnemosMixerLM(cfg).cuda()
    rep = evaluate_sample_word_validity(
        model,
        prompts=("The ",),
        sample_bytes=24,
        seed=7,
        dictionary=mini_dict,
        device="cuda",
    )
    assert rep.num_samples == 1
    assert len(rep.samples) == 1
