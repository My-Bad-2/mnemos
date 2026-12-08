"""
Copyright [2026] [Yash Verma]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
   limitations under the License.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from mnemos.config import DataBucket, LicenseClass, SpecialByte
from mnemos.data.loader import (
    ByteWindowLoader,
    PackedSequenceLoader,
    ShardCorpus,
    _feistel_permute,
)
from mnemos.data.sharding import ShardSourceSpec, build_shards

if TYPE_CHECKING:
    from pathlib import Path


def _build_multi_shard_corpus(tmp_path: Path) -> Path:
    src = tmp_path / "corpus.txt"
    docs = [f"Document {i:03d}: alpha beta gamma delta epsilon.\n" for i in range(80)]
    src.write_text("\n\n".join(docs), encoding="utf-8")
    shard_dir = tmp_path / "shards"
    build_shards(
        [ShardSourceSpec(path=src, bucket=DataBucket.ENGLISH, license=LicenseClass.PUBLIC_DOMAIN)],
        shard_dir,
        val_frac=0.1,
        test_frac=0.1,
        shard_max_bytes=256,
    )
    return shard_dir


@pytest.mark.bpb
def test_shard_corpus_cross_shard_reads_and_eval_loader(tmp_path: Path) -> None:
    shard_dir = _build_multi_shard_corpus(tmp_path)
    with ShardCorpus(shard_dir, "train") as corpus:
        assert corpus.num_shards >= 2
        assert corpus.total_bytes > 500
        full = corpus.read_slice(0, corpus.total_bytes)

        # Force cross-shard window reads right across shard boundary 0 -> 1.
        boundary = int(corpus._shard_starts[1])
        starts = np.array([0, max(0, boundary - 4), corpus.total_bytes - 9], dtype=np.int64)
        wins = corpus.read_windows(starts, 9)
        assert wins.shape == (3, 9)
        for row_i, s in enumerate(starts):
            assert np.array_equal(wins[row_i], full[s : s + 9])

        # Sequential eval loader covers every single window exactly once, handling tail padding.
        loader = ByteWindowLoader(
            corpus,
            batch_size=32,
            context_len=8,
            shuffle=False,
            prefetch_batches=2,
        )
        collected: list[np.ndarray] = []
        total_valid = 0
        for batch_u8, valid in loader.iter_batches():
            assert tuple(batch_u8.shape) == (32, 9)
            assert str(batch_u8.dtype) == "uint8"
            collected.append(np.asarray(batch_u8)[:valid])
            total_valid += valid
        assert total_valid == loader.num_windows
        stacked = np.concatenate(collected, axis=0)
        assert np.array_equal(stacked[0], full[:9])
        assert np.array_equal(stacked[-1], full[loader.num_windows - 1 : loader.num_windows + 8])


@pytest.mark.bpb
def test_shuffled_prefetch_resume_and_packed_loader(tmp_path: Path) -> None:
    shard_dir = _build_multi_shard_corpus(tmp_path)
    with ShardCorpus(shard_dir, "train") as corpus:
        l_sync = ByteWindowLoader(
            corpus, batch_size=16, context_len=8, seed=77, shuffle=True, prefetch_batches=0
        )
        l_async = ByteWindowLoader(
            corpus, batch_size=16, context_len=8, seed=77, shuffle=True, prefetch_batches=2
        )

        ref_batches = [np.asarray(b) for b, _ in l_sync.iter_batches(num_steps=8)]
        async_first4 = [np.asarray(b) for b, _ in l_async.iter_batches(num_steps=4)]
        saved_state = l_async.state_dict()
        assert saved_state["step"] == 4

        l_resumed = ByteWindowLoader(
            corpus, batch_size=16, context_len=8, seed=77, shuffle=True, prefetch_batches=2
        )
        l_resumed.load_state_dict(saved_state)
        async_next4 = [np.asarray(b) for b, _ in l_resumed.iter_batches(num_steps=4)]

        for idx in range(4):
            assert np.array_equal(async_first4[idx], ref_batches[idx])
            assert np.array_equal(async_next4[idx], ref_batches[idx + 4])

        # PackedSequenceLoader emits BOS-interleaved static (B, T) tensors and resumes exactly.
        packer = PackedSequenceLoader(corpus, batch_size=4, seq_len=32, seed=99)
        b1_in, b1_tgt, b1_rst = next(packer.iter_batches(num_steps=1))
        assert tuple(b1_in.shape) == (4, 32)
        assert tuple(b1_tgt.shape) == (4, 32)
        assert tuple(b1_rst.shape) == (4, 32)
        in_np = np.asarray(b1_in)
        rst_np = np.asarray(b1_rst)
        assert np.all(in_np[:, 0] == int(SpecialByte.BOS))
        assert np.all(rst_np[:, 0])
        assert np.all(in_np[rst_np] == int(SpecialByte.BOS))

        packer_state = packer.state_dict()
        b2_in, _, _ = next(packer.iter_batches(num_steps=1))
        packer2 = PackedSequenceLoader(corpus, batch_size=4, seq_len=32, seed=99)
        packer2.load_state_dict(packer_state)
        b2_res_in, _, _ = next(packer2.iter_batches(num_steps=1))
        assert np.array_equal(np.asarray(b2_in), np.asarray(b2_res_in))


@pytest.mark.bpb
def test_byte_window_loader_iter_chunks_matches_iter_batches(tmp_path: Path) -> None:
    shard_dir = _build_multi_shard_corpus(tmp_path)
    with ShardCorpus(shard_dir, "train") as corpus:
        ref = ByteWindowLoader(
            corpus, batch_size=8, context_len=8, seed=123, shuffle=True, prefetch_batches=0
        )
        expected = [np.asarray(b) for b, _ in ref.iter_batches(num_steps=6)]

        for prefetch in (0, 2):
            chunked = ByteWindowLoader(
                corpus,
                batch_size=8,
                context_len=8,
                seed=123,
                shuffle=True,
                prefetch_batches=prefetch,
            )
            chunks = list(chunked.iter_chunks(chunk_steps=3, num_chunks=2))
            assert len(chunks) == 2
            assert chunked.state_dict()["step"] == 6
            for chunk_idx, (chunk_dev, valid_total) in enumerate(chunks):
                assert tuple(chunk_dev.shape) == (3, 8, 9)
                assert str(chunk_dev.dtype) == "uint8"
                assert valid_total == 24
                chunk_np = np.asarray(chunk_dev)
                for inner_idx in range(3):
                    assert np.array_equal(chunk_np[inner_idx], expected[chunk_idx * 3 + inner_idx])


@pytest.mark.bpb
def test_feistel_epoch_shuffle_bijection_and_resume(tmp_path: Path) -> None:
    for domain_size in (1, 2, 3, 4, 7, 16, 17, 1000):
        idx = np.arange(domain_size, dtype=np.int64)
        ep0 = _feistel_permute(idx, domain_size, seed=1337, epoch=0)
        ep1 = _feistel_permute(idx, domain_size, seed=1337, epoch=1)
        assert sorted(ep0.tolist()) == list(range(domain_size))
        assert sorted(ep1.tolist()) == list(range(domain_size))
        if domain_size >= 16:
            assert not np.array_equal(ep0, ep1)
            assert not np.array_equal(ep0, idx)

    shard_dir = _build_multi_shard_corpus(tmp_path)
    with ShardCorpus(shard_dir, "train") as corpus:
        l_sync = ByteWindowLoader(
            corpus,
            batch_size=16,
            context_len=8,
            seed=99,
            shuffle=True,
            epoch_shuffle=True,
            prefetch_batches=0,
        )
        ref = [np.asarray(b) for b, _ in l_sync.iter_batches(num_steps=6)]

        l_chunk = ByteWindowLoader(
            corpus,
            batch_size=16,
            context_len=8,
            seed=99,
            shuffle=True,
            epoch_shuffle=True,
            prefetch_batches=2,
        )
        first_chunk, _ = next(l_chunk.iter_chunks(chunk_steps=3, num_chunks=1))
        saved = l_chunk.state_dict()
        assert saved["epoch_shuffle"] is True
        assert saved["step"] == 3

        l_resumed = ByteWindowLoader(
            corpus,
            batch_size=16,
            context_len=8,
            seed=99,
            shuffle=True,
            epoch_shuffle=True,
            prefetch_batches=2,
        )
        l_resumed.load_state_dict(saved)
        second_batches = [np.asarray(b) for b, _ in l_resumed.iter_batches(num_steps=3)]
        for idx in range(3):
            assert np.array_equal(np.asarray(first_chunk)[idx], ref[idx])
            assert np.array_equal(second_batches[idx], ref[idx + 3])
