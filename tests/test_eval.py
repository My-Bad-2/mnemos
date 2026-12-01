from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F

from mnemos.config import DataBucket, LicenseClass, Phase1ModelConfig
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.models.bigram import LN2, ByteBigram
from mnemos.models.mlp import ByteMLP
from mnemos.train.eval import evaluate_mlp_bpb, evaluate_phase1_gate
from mnemos.viz.logger import JsonlMetricTailer, MetricsLogger

if TYPE_CHECKING:
    from pathlib import Path


def _build_eval_shards(tmp_path: Path) -> tuple[ShardCorpus, ShardCorpus]:
    prose = (
        "MNEMOS processes raw UTF-8 byte sequences with zero subword tokenization artifacts. "
        "Hierarchical byte-to-chunk compression unifies English prose, Python code, and math. "
    )
    builder = ByteShardBuilder(
        tmp_path,
        max_shard_bytes=4096,
        min_doc_bytes=16,
        val_frac=0.0,
        test_frac=0.0,
    )
    for i in range(6):
        builder.add_document(
            RawDocument(
                doc_id=f"tr-{i}",
                text=f"[Train {i}] {prose * 35}\n",
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://tr-{i}",
                date="2026-11-28",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    builder.add_document(
        RawDocument(
            doc_id="va-0",
            text=f"[Val 0] {prose * 5}\n",
            source="fixture",
            license=LicenseClass.PUBLIC_DOMAIN,
            url="local://va-0",
            date="2026-11-28",
            bucket=DataBucket.ENGLISH,
            split="val",
        )
    )
    builder.finalize()
    return ShardCorpus(tmp_path, split="train"), ShardCorpus(tmp_path, split="val")


@pytest.mark.bpb
def test_metrics_logger_and_incremental_tailer_handles_partial_writes(tmp_path: Path) -> None:
    log_path = tmp_path / "metrics.jsonl"
    tailer = JsonlMetricTailer(log_path)
    assert tailer.poll() == []

    with MetricsLogger(log_path) as logger:
        logger.log_baselines(unigram_bpb=4.5, bigram_bpb=3.4, target_bpb=3.06)
        logger.log_train(
            step=10,
            bytes_seen=2560,
            train_bpb=4.12,
            ce_loss=2.85,
            z_loss=0.04,
            lr=3e-3,
            grad_norm=0.82,
            bytes_per_sec=120_000.0,
            step_ms=2.1,
        )
        batch1 = tailer.poll()
        assert len(batch1) == 2
        assert batch1[0].event == "baseline"
        assert batch1[0].bigram_bpb == pytest.approx(3.4)
        assert batch1[1].event == "train"
        assert batch1[1].step == 10
        assert tailer.poll() == []

        # Simulate a half-flushed trailing JSON line (no newline yet)
        with log_path.open("a", encoding="utf-8") as raw_fh:
            raw_fh.write('{"event":"eval","step":20')
        assert tailer.poll() == []

        # Complete the line -> tailer should recover it cleanly
        with log_path.open("a", encoding="utf-8") as raw_fh:
            raw_fh.write(',"bytes_seen":5120,"wall_time_s":1.2,"val_bpb":3.21,"ce_loss":2.22}\n')
        batch2 = tailer.poll()
        assert len(batch2) == 1
        assert batch2[0].event == "eval"
        assert batch2[0].val_bpb == pytest.approx(3.21)


@pytest.mark.bpb
def test_evaluate_mlp_bpb_exact_weighted_average_and_restores_train_mode(tmp_path: Path) -> None:
    _, val_corpus = _build_eval_shards(tmp_path)
    torch.manual_seed(7)
    cfg = Phase1ModelConfig(vocab_size=256, context_len=8, embed_dim=16, hidden_dims=(32, 16))
    model = ByteMLP(cfg).cuda()
    model.train(True)

    # Deliberately pick batch_size=73 so the final batch is partial
    res = evaluate_mlp_bpb(model, val_corpus, batch_size=73, device="cuda")
    assert model.training is True
    assert res.num_bytes == val_corpus.total_bytes - cfg.context_len

    # Compare against exact single-shot full-split cross-entropy
    full_loader = ByteWindowLoader(
        val_corpus,
        batch_size=res.num_bytes,
        context_len=cfg.context_len,
        shuffle=False,
        loop=False,
        device="cuda",
    )
    only_batch = full_loader.next_batch()
    assert only_batch is not None
    with torch.inference_mode():
        model.eval()
        expected_nats = float(F.cross_entropy(model(only_batch.context), only_batch.target).item())
    assert res.ce_nats == pytest.approx(expected_nats, rel=1e-6, abs=1e-6)
    assert res.bpb == pytest.approx(expected_nats / LN2, rel=1e-6, abs=1e-6)

    # Verify max_bytes cap works deterministically
    capped = evaluate_mlp_bpb(model, val_corpus, batch_size=64, max_bytes=150, device="cuda")
    assert capped.num_bytes == 150


@pytest.mark.bpb
def test_evaluate_phase1_gate_report_passes_on_trained_mlp(tmp_path: Path) -> None:
    train_corpus, val_corpus = _build_eval_shards(tmp_path)
    bigram = ByteBigram(smoothing=1.0).fit_corpus(train_corpus)

    torch.manual_seed(1337)
    cfg = Phase1ModelConfig(vocab_size=256, context_len=8, embed_dim=32, hidden_dims=(128, 64))
    mlp = ByteMLP(cfg).cuda()
    loader = ByteWindowLoader(train_corpus, batch_size=128, context_len=8, shuffle=True, seed=1337, device="cuda")
    opt = torch.optim.AdamW(mlp.parameters(), lr=5e-3, betas=(0.9, 0.95), weight_decay=0.01)

    for _ in range(120):
        batch = loader.next_batch()
        assert batch is not None
        opt.zero_grad(set_to_none=True)
        loss = mlp.compute_loss(batch.context, batch.target, z_loss_weight=1e-4)
        loss.total_loss.backward()
        opt.step()

    report = evaluate_phase1_gate(bigram, mlp, val_corpus, batch_size=256, device="cuda")
    assert report.bigram_gate_passed is True
    assert report.mlp_gate_passed is True
    assert report.passed is True
    assert report.mlp_bpb < report.bigram_bpb < report.unigram_bpb
