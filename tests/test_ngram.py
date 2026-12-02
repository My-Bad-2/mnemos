from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mnemos.config import DataBucket, LicenseClass, Phase1ModelConfig
from mnemos.data.loader import ShardCorpus
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.models.bigram import ByteBigram
from mnemos.models.mlp import ByteMLP

if TYPE_CHECKING:
    from pathlib import Path


def _english_sample_text() -> str:
    return (
        "The MNEMOS architecture operates directly on raw UTF-8 byte streams without a fixed "
        "subword tokenizer. Hierarchical byte-to-chunk compression allows the model to process "
        "English prose, Python source code, and mathematical notation with a single unified "
        "vocabulary. Exact provenance tracking ensures every quoted span originates verbatim "
        "from a verified source document. "
    )


@pytest.mark.bpb
def test_byte_bigram_multishard_parity_bpb_and_safetensors_roundtrip(tmp_path: Path) -> None:
    prose = _english_sample_text()
    builder = ByteShardBuilder(
        tmp_path,
        max_shard_bytes=64,
        min_doc_bytes=16,
        val_frac=0.0,
        test_frac=0.0,
    )
    docs = [f"[Section {i}] {prose * 40}\n" for i in range(8)]
    for i, text in enumerate(docs):
        builder.add_document(
            RawDocument(
                doc_id=f"en-{i}",
                text=text,
                source="local_fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://en-{i}",
                date="2026-11-28",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    builder.finalize()

    corpus = ShardCorpus(tmp_path, split="train")
    full_bytes = "".join(docs).encode("utf-8")

    bigram_corpus = ByteBigram(smoothing=1.0).fit_corpus(corpus)
    bigram_direct = ByteBigram(smoothing=1.0).fit_bytes(full_bytes)
    assert np.array_equal(bigram_corpus.counts, bigram_direct.counts)
    assert bigram_corpus.total_transitions == len(full_bytes) - 1

    # Held-out bigram BPB must be strictly lower than unigram entropy on structured English
    heldout_arr = np.frombuffer(f"[Heldout] {prose}\n".encode(), dtype=np.uint8)
    unigram_bpb, _ = ByteBigram.unigram_entropy_arrays([heldout_arr])
    bigram_bpb, n_pairs = bigram_corpus.evaluate_bpb_arrays([heldout_arr])
    assert n_pairs == heldout_arr.size - 1
    assert bigram_bpb < unigram_bpb * 0.85

    # Safetensors save/load roundtrip preserves exact counts and BPB
    ckpt_path = tmp_path / "bigram.safetensors"
    bigram_corpus.save(ckpt_path)
    restored = ByteBigram.load(ckpt_path)
    assert np.array_equal(restored.counts, bigram_corpus.counts)
    restored_bpb, _ = restored.evaluate_bpb_arrays([heldout_arr])
    assert restored_bpb == pytest.approx(bigram_bpb, rel=1e-12)


@pytest.mark.bpb
def test_byte_mlp_exact_plan_parameter_count_and_shape_guards() -> None:
    cfg = Phase1ModelConfig()
    model = ByteMLP(cfg).cuda()
    assert model.num_parameters == 1_197_824
    assert model.num_parameters == cfg.expected_mlp_params

    context = torch.randint(0, 256, (16, 8), device="cuda", dtype=torch.long)
    logits = model(context)
    assert logits.shape == (16, 256)
    assert torch.isfinite(logits).all()

    with pytest.raises(ValueError, match="Expected context shape"):
        model(torch.randint(0, 256, (16, 4), device="cuda", dtype=torch.long))


@pytest.mark.eng
def test_byte_mlp_double_precision_gradcheck() -> None:
    torch.manual_seed(0)
    small_cfg = Phase1ModelConfig(vocab_size=256, context_len=4, embed_dim=8, hidden_dims=(16, 8))
    model = ByteMLP(small_cfg).double().cuda()
    context = torch.randint(0, 256, (4, 4), device="cuda", dtype=torch.long)
    target = torch.randint(0, 256, (4,), device="cuda", dtype=torch.long)

    # Gradcheck on embedded input + all linear weights/biases through GELU & logsumexp z-loss
    emb_in = model.embed(context).detach().requires_grad_(True)

    def _fn(x_emb: torch.Tensor) -> torch.Tensor:
        x = x_emb.reshape(x_emb.shape[0], -1)
        for layer in model.hidden:
            x = torch.nn.functional.gelu(layer(x), approximate="tanh")
        logits = model.lm_head(x)
        log_z = torch.logsumexp(logits, dim=-1)
        ce = (log_z - logits.gather(-1, target.unsqueeze(-1)).squeeze(-1)).mean()
        return ce + 1e-3 * log_z.square().mean()

    assert torch.autograd.gradcheck(_fn, (emb_in,), eps=1e-6, atol=1e-6, rtol=1e-5)


@pytest.mark.bpb
def test_byte_mlp_single_batch_overfit_under_0_1_bpb() -> None:
    """Phase 1 Gate #1: Overfit a single 256x9 batch to < 0.1 training BPB within 500 steps."""
    torch.manual_seed(1337)
    cfg = Phase1ModelConfig()
    model = ByteMLP(cfg).cuda()

    # Build 256 distinct 9-byte windows (unique 8-byte contexts -> 0.0 BPB achievable)
    rng = np.random.default_rng(1337)
    raw = rng.integers(32, 127, size=(256, 9), dtype=np.int64)
    context = torch.from_numpy(raw[:, :8]).cuda()
    target = torch.from_numpy(raw[:, 8]).cuda()

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, betas=(0.9, 0.95), weight_decay=0.0)
    final_bpb = float("inf")
    for _ in range(500):
        optimizer.zero_grad(set_to_none=True)
        out = model.compute_loss(context, target, z_loss_weight=1e-4)
        out.total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_bpb = float(out.bpb.item())
        if final_bpb < 0.05:
            break

    assert final_bpb < 0.1, f"Expected single-batch overfit BPB < 0.1, got {final_bpb:.4f}"


@pytest.mark.eng
def test_byte_mlp_default_weighted_z_loss_and_cli_flag(tmp_path: Path) -> None:
    from mnemos.cli.train import build_parser

    torch.manual_seed(7)
    dev = torch.device("cuda")
    model = ByteMLP(Phase1ModelConfig(embed_dim=16, hidden_dims=(32, 16))).to(dev)
    model.eval()
    context = torch.randint(0, 256, (8, 8), device=dev, dtype=torch.long)
    target = torch.randint(0, 256, (8,), device=dev, dtype=torch.long)

    with torch.no_grad():
        logits = model(context)
        ref_z_raw = torch.logsumexp(logits.float(), dim=-1).square().mean()

    out_def = model.compute_loss(context, target)
    assert float(out_def.z_loss.item()) > 0.0
    assert torch.allclose(out_def.z_loss, 1e-4 * ref_z_raw, atol=1e-6, rtol=1e-6)
    assert torch.allclose(out_def.total_loss, out_def.ce_loss + out_def.z_loss, atol=1e-6, rtol=1e-6)

    out_zero = model.compute_loss(context, target, z_loss_weight=0.0)
    assert float(out_zero.z_loss.item()) == 0.0
    assert torch.allclose(out_zero.total_loss, out_zero.ce_loss, atol=1e-6, rtol=1e-6)

    args = build_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--z-loss-weight", "0.002"]
    )
    assert args.z_loss_weight == pytest.approx(0.002)
