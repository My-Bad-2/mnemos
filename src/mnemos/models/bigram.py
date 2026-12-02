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

import math
import os
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file as save_safetensors_np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    from mnemos.data.loader import ShardCorpus

LN2: float = math.log(2.0)
_BIGRAM_CHUNK_BYTES: int = 8 * 1024 * 1024  # 8 MiB chunks bound NumPy peak RAM to ~24 MiB on multi-GB shards


def _accumulate_transitions(
    data: np.ndarray,
    *,
    vocab_size: int,
    out_counts: np.ndarray,
    prev_byte: int | None,
) -> tuple[int | None, int]:
    """Stream consecutive pair counts into `out_counts` in bounded RAM chunks."""
    raw = np.asarray(data)
    if prev_byte is not None and not (0 <= prev_byte < vocab_size):
        raise ValueError(f"prev_byte {prev_byte} out of range [0, {vocab_size}).")

    n = int(raw.shape[0])
    if n == 0:
        return prev_byte, 0

    is_u8 = vocab_size == 256 and raw.dtype == np.uint8
    if not is_u8:
        first_sym = int(raw[0])
        last_sym = int(raw[-1])
        if not (0 <= first_sym < vocab_size and 0 <= last_sym < vocab_size):
            raise ValueError(f"Byte IDs out of range [0, {vocab_size}).")
    else:
        first_sym = int(raw[0])
        last_sym = int(raw[-1])

    added = 0
    if prev_byte is not None:
        out_counts[prev_byte, first_sym] += 1
        added += 1

    if n > 1:
        num_bins = vocab_size * vocab_size
        flat_counts = out_counts.reshape(-1)
        for lo in range(0, n - 1, _BIGRAM_CHUNK_BYTES):
            hi = min(n, lo + _BIGRAM_CHUNK_BYTES + 1)
            chunk = raw[lo:hi]
            if is_u8:
                prev = chunk[:-1].astype(np.uint16)
                prev <<= np.uint16(8)
                prev |= chunk[1:]
                pairs = prev
            else:
                chunk_i64 = np.asarray(chunk, dtype=np.int64)
                if int(chunk_i64.min()) < 0 or int(chunk_i64.max()) >= vocab_size:
                    raise ValueError(f"Byte IDs out of range [0, {vocab_size}).")
                pairs = chunk_i64[:-1] * vocab_size + chunk_i64[1:]
            flat_counts += np.bincount(pairs, minlength=num_bins)
        added += n - 1

    return last_sym, added


class ByteBigram:
    """Model A: Single-pass VxV byte bigram table with add-alpha smoothing.

    Uses vectorized `np.bincount` over packed `(prev * V + next)` pairs and stores counts as
    `int64` with atomic `safetensors` persistence.
    """

    __slots__ = (
        "_cached_torch_log_p",
        "_counts",
        "_log2_probs",
        "_smoothing",
        "_total_transitions",
        "_vocab_size",
    )

    def __init__(self, *, vocab_size: int = 256, smoothing: float = 1.0) -> None:
        if vocab_size < 256:
            raise ValueError(f"`vocab_size` must be >= 256, got {vocab_size}.")
        if smoothing <= 0.0 or not math.isfinite(smoothing):
            raise ValueError(f"`smoothing` must be finite and positive, got {smoothing}.")

        self._vocab_size = vocab_size
        self._smoothing = smoothing
        self._counts = np.zeros((vocab_size, vocab_size), dtype=np.int64)
        self._total_transitions = 0
        self._log2_probs: np.ndarray | None = None
        self._cached_torch_log_p: tuple[torch.device, Tensor] | None = None

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    @property
    def smoothing(self) -> float:
        return self._smoothing

    @property
    def counts(self) -> np.ndarray:
        return self._counts

    @property
    def total_transitions(self) -> int:
        return self._total_transitions

    def _invalidate_cache(self) -> None:
        self._log2_probs = None
        self._cached_torch_log_p = None

    def update_from_array(self, data: np.ndarray, *, prev_byte: int | None = None) -> int | None:
        """Accumulate bigram counts from a 1-D byte/symbol array in bounded-RAM chunks.

        Pass `prev_byte` from the tail of the previous shard to preserve exact cross-shard counts.
        Returns the last symbol of `data` (or `prev_byte` if `data` is empty).
        """
        last_sym, added = _accumulate_transitions(
            data,
            vocab_size=self._vocab_size,
            out_counts=self._counts,
            prev_byte=prev_byte,
        )
        if added > 0:
            self._invalidate_cache()
            self._total_transitions += added
        return last_sym

    def fit_bytes(self, raw: bytes | bytearray | memoryview | np.ndarray) -> ByteBigram:
        """Count all consecutive byte transitions in a contiguous byte buffer."""
        arr = raw if isinstance(raw, np.ndarray) else np.frombuffer(raw, dtype=np.uint8)
        self.update_from_array(arr)
        return self

    def fit_corpus(self, corpus: ShardCorpus) -> ByteBigram:
        """Count all consecutive byte transitions across every shard of `corpus` in one pass."""
        prev_byte: int | None = None
        for shard in corpus.iter_shard_arrays():
            prev_byte = self.update_from_array(shard, prev_byte=prev_byte)
        return self

    @property
    def log2_probs(self) -> np.ndarray:
        """Cached `(V, V)` `float64` matrix of `log2 P(next | prev)` with add-alpha smoothing."""
        if self._log2_probs is None:
            smoothed = self._counts.astype(np.float64) + self._smoothing
            row_sums = smoothed.sum(axis=1, keepdims=True)
            self._log2_probs = np.log2(smoothed) - np.log2(row_sums)
        return self._log2_probs

    def evaluate_bpb_arrays(self, arrays: Iterable[np.ndarray]) -> tuple[float, int]:
        """Compute exact held-out bigram BPB across an iterable of symbol arrays in bounded RAM.

        Returns `(bpb, num_transitions)`.
        """
        v = self._vocab_size
        eval_counts = np.zeros((v, v), dtype=np.int64)
        total_pairs = 0
        prev_byte: int | None = None

        for raw in arrays:
            prev_byte, added = _accumulate_transitions(
                raw,
                vocab_size=v,
                out_counts=eval_counts,
                prev_byte=prev_byte,
            )
            total_pairs += added

        if total_pairs == 0:
            raise ValueError("Cannot evaluate bigram BPB on fewer than 2 total bytes.")
        total_bits = -float(np.sum(eval_counts * self.log2_probs, dtype=np.float64))
        return total_bits / total_pairs, total_pairs

    def evaluate_corpus_bpb(self, corpus: ShardCorpus) -> tuple[float, int]:
        """Compute exact held-out bigram BPB over all shards of `corpus`."""
        return self.evaluate_bpb_arrays(corpus.iter_shard_arrays())

    @staticmethod
    def unigram_entropy_arrays(
        arrays: Iterable[np.ndarray], *, vocab_size: int = 256
    ) -> tuple[float, int]:
        """Compute empirical unigram Shannon entropy (BPB) of an evaluation split."""
        if vocab_size < 256:
            raise ValueError(f"`vocab_size` must be >= 256, got {vocab_size}.")

        counts = np.zeros(vocab_size, dtype=np.int64)
        total_bytes = 0
        for raw in arrays:
            raw_arr = np.asarray(raw)
            n = int(raw_arr.size)
            if n == 0:
                continue
            is_u8 = vocab_size == 256 and raw_arr.dtype == np.uint8
            for lo in range(0, n, _BIGRAM_CHUNK_BYTES):
                chunk = raw_arr[lo : lo + _BIGRAM_CHUNK_BYTES]
                if not is_u8:
                    chunk = np.asarray(chunk, dtype=np.int64)
                    if int(chunk.min()) < 0 or int(chunk.max()) >= vocab_size:
                        raise ValueError(f"Byte IDs out of range [0, {vocab_size}).")
                counts += np.bincount(chunk, minlength=vocab_size)
            total_bytes += n

        if total_bytes == 0:
            raise ValueError("Cannot compute unigram entropy on 0 bytes.")

        nz = counts[counts > 0].astype(np.float64)
        probs = nz / float(total_bytes)
        entropy_bpb = float(-np.sum(probs * np.log2(probs)))
        return entropy_bpb, total_bytes

    @staticmethod
    def unigram_entropy_corpus(corpus: ShardCorpus) -> tuple[float, int]:
        """Compute empirical unigram Shannon entropy (BPB) of `corpus`."""
        return ByteBigram.unigram_entropy_arrays(corpus.iter_shard_arrays())

    def forward_logits(self, context: Tensor) -> Tensor:
        """Return `(B, V)` natural-log probabilities conditioned on `context[:, -1]`."""
        if context.ndim != 2 or context.shape[1] < 1:
            raise ValueError(f"Expected 2-D context (B, T>=1), got {tuple(context.shape)}.")

        if self._cached_torch_log_p is None or self._cached_torch_log_p[0] != context.device:
            log_p_nats = torch.from_numpy(np.ascontiguousarray(self.log2_probs * LN2)).to(
                device=context.device,
                dtype=torch.float32,
            )
            self._cached_torch_log_p = (context.device, log_p_nats)

        return self._cached_torch_log_p[1][context[:, -1].to(torch.long)]

    def save(self, path: Path | str) -> Path:
        """Atomically save count table and smoothing hyperparameter to a `safetensors` file."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{out_path.name}.tmp.", dir=str(out_path.parent)
        )
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            save_safetensors_np(
                {"counts": np.ascontiguousarray(self._counts, dtype=np.int64)},
                str(tmp_path),
                metadata={
                    "vocab_size": str(self._vocab_size),
                    "smoothing": repr(self._smoothing),
                    "total_transitions": str(self._total_transitions),
                },
            )
            os.replace(tmp_path, out_path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return out_path

    @classmethod
    def load(cls, path: Path | str) -> ByteBigram:
        """Load a `ByteBigram` from a `safetensors` file in a single validated open."""
        in_path = Path(path)
        with safe_open(str(in_path), framework="numpy") as fh:
            meta = fh.metadata() or {}
            counts = fh.get_tensor("counts")

        if counts.ndim != 2 or counts.shape[0] != counts.shape[1]:
            raise ValueError(f"Corrupt bigram counts shape {counts.shape} in {in_path}.")

        vocab_size = int(meta.get("vocab_size", counts.shape[0]))
        if counts.shape != (vocab_size, vocab_size):
            raise ValueError(
                f"Bigram counts shape {counts.shape} != expected {(vocab_size, vocab_size)}."
            )
        if np.any(counts < 0):
            raise ValueError(f"Bigram counts contain negative entries in {in_path}.")

        smoothing = float(meta.get("smoothing", 1.0))
        model = cls(vocab_size=vocab_size, smoothing=smoothing)
        model._counts = counts.astype(np.int64, copy=True)
        model._total_transitions = int(model._counts.sum())
        return model
