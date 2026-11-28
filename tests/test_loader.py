from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch

from mnemos.config import DataBucket, LicenseClass
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.data.sharding import ByteShardBuilder, RawDocument

if TYPE_CHECKING:
    from pathlib import Path


def _build_tiny_multishard_corpus(tmp_path: Path, *, max_shard_bytes: int = 32) -> tuple[Path, bytes]:
    """Create a multi-shard `train` split and return `(shard_dir, concatenated_raw_bytes)`."""
    builder = ByteShardBuilder(
        tmp_path,
        max_shard_bytes=max_shard_bytes,
        min_doc_bytes=8,
        val_frac=0.0,
        test_frac=0.0,
    )
    texts = [
        f"Document {i:02d}: The quick brown fox jumps over the lazy dog!\n" for i in range(6)
    ]
    for i, text in enumerate(texts):
        builder.add_document(
            RawDocument(
                doc_id=f"doc-{i}",
                text=text,
                source="test_fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://doc-{i}",
                date="2026-11-28",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    builder.finalize()
    return tmp_path, "".join(texts).encode("utf-8")


@pytest.mark.bpb
def test_shard_corpus_cross_shard_window_stitching(tmp_path: Path) -> None:
    shard_dir, full_bytes = _build_tiny_multishard_corpus(tmp_path, max_shard_bytes=32)
    corpus = ShardCorpus(shard_dir, split="train")
    assert corpus.num_shards >= 4
    assert corpus.total_bytes == len(full_bytes)
    assert corpus.total_docs == 6

    window_bytes = 9
    all_starts = np.arange(corpus.total_bytes - window_bytes + 1, dtype=np.int64)
    extracted = corpus.read_windows(all_starts, window_bytes)
    assert extracted.shape == (len(all_starts), window_bytes)
    assert extracted.dtype == np.uint8

    # Every single window — including every shard boundary — must match raw bytes verbatim
    for pos in range(len(all_starts)):
        assert extracted[pos].tobytes() == full_bytes[pos : pos + window_bytes]


@pytest.mark.bpb
def test_window_loader_shuffled_exact_resume_and_no_aliasing(tmp_path: Path) -> None:
    shard_dir, _ = _build_tiny_multishard_corpus(tmp_path, max_shard_bytes=48)
    corpus = ShardCorpus(shard_dir, split="train")

    loader = ByteWindowLoader(
        corpus,
        batch_size=32,
        context_len=8,
        shuffle=True,
        seed=42,
    )

    # Advance 5 steps, snapshot state, then collect steps 6..10
    prior_batches = [loader.next_batch() for _ in range(5)]
    assert all(b is not None for b in prior_batches)
    # Verify reused uint8 scratch buffer does not alias earlier batches
    assert not torch.equal(prior_batches[0].context, prior_batches[1].context)  # type: ignore[union-attr]

    saved_state = loader.state_dict()
    expected_tail = [loader.next_batch() for _ in range(5)]

    # Restore into a fresh loader with a different initial seed and verify bit-identical tail
    resumed = ByteWindowLoader(
        corpus,
        batch_size=32,
        context_len=8,
        shuffle=True,
        seed=9999,
    )
    resumed.load_state_dict(saved_state)
    assert resumed.step == 5
    assert resumed.bytes_seen == 5 * 32

    for exp in expected_tail:
        got = resumed.next_batch()
        assert exp is not None
        assert got is not None
        assert got.context.shape == (32, 8)
        assert got.target.shape == (32,)
        assert torch.equal(got.context, exp.context)
        assert torch.equal(got.target, exp.target)


@pytest.mark.bpb
def test_window_loader_sequential_eval_exact_coverage_and_partial_tail(tmp_path: Path) -> None:
    shard_dir, full_bytes = _build_tiny_multishard_corpus(tmp_path, max_shard_bytes=64)
    corpus = ShardCorpus(shard_dir, split="train")

    context_len = 8
    loader = ByteWindowLoader(
        corpus,
        batch_size=50,
        context_len=context_len,
        shuffle=False,
        loop=False,
    )

    collected_targets: list[int] = []
    batch_sizes: list[int] = []
    for batch in loader:
        assert batch.context.shape == (batch.num_bytes, context_len)
        assert batch.target.shape == (batch.num_bytes,)
        collected_targets.extend(batch.target.tolist())
        batch_sizes.append(batch.num_bytes)

    expected_targets = list(full_bytes[context_len:])
    assert collected_targets == expected_targets
    assert loader.bytes_seen == len(expected_targets)
    assert batch_sizes[-1] < 50  # Final partial tail batch preserved when drop_last=False


@pytest.mark.bpb
def test_window_loader_guards_short_corpus_and_mismatched_state(tmp_path: Path) -> None:
    shard_dir, _ = _build_tiny_multishard_corpus(tmp_path, max_shard_bytes=64)
    corpus = ShardCorpus(shard_dir, split="train")

    with pytest.raises(FileNotFoundError, match=r"val_\*\.idx"):
        ShardCorpus(shard_dir, split="val")

    with pytest.raises(ValueError, match="need at least"):
        ByteWindowLoader(corpus, batch_size=8, context_len=corpus.total_bytes)

    loader = ByteWindowLoader(corpus, batch_size=8, context_len=8)
    bad_state = loader.state_dict()
    bad_state["split"] = "val"
    with pytest.raises(ValueError, match="split"):
        loader.load_state_dict(bad_state)
