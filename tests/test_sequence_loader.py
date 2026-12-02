from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch
from pydantic import ValidationError

from mnemos.config import (
    DataBucket,
    LicenseClass,
    Phase2ModelConfig,
    Phase2TrainConfig,
    SpecialByte,
)
from mnemos.data.loader import ShardCorpus
from mnemos.data.sequence_loader import PackedSequenceLoader
from mnemos.data.sharding import ByteShardBuilder, RawDocument

if TYPE_CHECKING:
    from pathlib import Path


def _build_multidoc_shards(tmp_path: Path) -> tuple[Path, list[bytes]]:
    builder = ByteShardBuilder(
        tmp_path,
        max_shard_bytes=64,
        min_doc_bytes=8,
        val_frac=0.0,
        test_frac=0.0,
    )
    texts = [f"Doc {i:02d}: The quick brown fox jumps over the lazy dog #{i}.\n" for i in range(12)]
    for i, text in enumerate(texts):
        builder.add_document(
            RawDocument(
                doc_id=f"p2-doc-{i}",
                text=text,
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://p2-doc-{i}",
                date="2026-11-29",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    builder.finalize()
    return tmp_path, [t.encode("utf-8") for t in texts]


@pytest.mark.bpb
def test_phase2_configs_exact_plan_parameter_counts_and_guards() -> None:
    m_cfg = Phase2ModelConfig()
    assert m_cfg.expected_embed_params == 6_393_984
    assert m_cfg.expected_block_params == 2_075_160
    assert m_cfg.expected_non_embed_params == 16_701_504
    assert m_cfg.expected_total_params == 23_095_488

    t_cfg = Phase2TrainConfig()
    assert t_cfg.z_loss_weight == pytest.approx(1e-4)
    assert t_cfg.total_bytes is None
    assert t_cfg.epochs is None
    assert t_cfg.max_steps is None
    assert t_cfg.keep_last_checkpoints is None
    assert t_cfg.bytes_per_step == 65_536
    assert t_cfg.total_steps is None
    assert t_cfg.warmup_steps == 0
    assert Phase2TrainConfig.from_json(t_cfg.to_json()) == t_cfg
    assert t_cfg.config_hash() == Phase2TrainConfig().config_hash()

    capped = Phase2TrainConfig(total_bytes=500_000_000)
    assert capped.total_steps == 7_630
    assert capped.warmup_steps == int(7_630 * 0.02)

    with pytest.raises(ValidationError, match="d_model"):
        Phase2ModelConfig(d_model=384, n_heads=8, head_dim=64)
    with pytest.raises(ValidationError, match="chunk_size"):
        Phase2TrainConfig(seq_len=100, model=Phase2ModelConfig(chunk_size=64))


@pytest.mark.bpb
def test_packed_sequence_loader_bos_interleaving_and_reset_mask(tmp_path: Path) -> None:
    shard_dir, doc_bytes = _build_multidoc_shards(tmp_path)
    # Construct exact expected virtual packed stream: [BOS, *doc0, BOS, *doc1, ...]
    expected_stream: list[int] = []
    for raw in doc_bytes:
        expected_stream.append(int(SpecialByte.BOS))
        expected_stream.extend(raw)

    with (
        ShardCorpus(shard_dir, split="train") as corpus,
        PackedSequenceLoader(
            corpus,
            batch_size=4,
            seq_len=32,
            shuffle=False,
            loop=False,
            prefetch_batches=0,
        ) as loader,
    ):
        assert loader.total_packed_tokens == len(expected_stream)
        pos = 0
        for batch in loader:
            b, t = batch.input_ids.shape
            assert t == 32
            assert batch.targets.shape == (b, 32)
            assert batch.reset_mask.shape == (b, 32)
            assert torch.equal(batch.reset_mask, batch.input_ids == int(SpecialByte.BOS))
            assert batch.num_bytes == int((batch.targets < int(SpecialByte.BOS)).sum().item())

            for row in range(b):
                exp_in = expected_stream[pos : pos + 32]
                exp_tgt = expected_stream[pos + 1 : pos + 33]
                assert batch.input_ids[row].tolist() == exp_in
                assert batch.targets[row].tolist() == exp_tgt
                pos += 32


@pytest.mark.bpb
@pytest.mark.parametrize("prefetch_batches", [0, 2])
def test_packed_sequence_loader_bit_exact_resume_sync_and_async(
    tmp_path: Path,
    prefetch_batches: int,
) -> None:
    shard_dir, _ = _build_multidoc_shards(tmp_path)
    with ShardCorpus(shard_dir, split="train") as corpus:
        with PackedSequenceLoader(
            corpus,
            batch_size=8,
            seq_len=64,
            shuffle=True,
            seed=2026,
            prefetch_batches=prefetch_batches,
        ) as loader_a:
            for _ in range(4):
                assert loader_a.next_batch() is not None
            saved_state = loader_a.state_dict()
            expected_tail = [loader_a.next_batch() for _ in range(5)]

        with PackedSequenceLoader(
            corpus,
            batch_size=8,
            seq_len=64,
            shuffle=True,
            seed=9999,
            prefetch_batches=prefetch_batches,
        ) as loader_b:
            loader_b.load_state_dict(saved_state)
            assert loader_b.step == 4
            for exp in expected_tail:
                got = loader_b.next_batch()
                assert exp is not None
                assert got is not None
                assert torch.equal(got.input_ids, exp.input_ids)
                assert torch.equal(got.targets, exp.targets)
                assert torch.equal(got.reset_mask, exp.reset_mask)
                assert got.num_bytes == exp.num_bytes
