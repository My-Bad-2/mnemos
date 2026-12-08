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

import queue
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from mnemos.config.constants import SpecialByte
from mnemos.data.sharding import SplitName, read_shard_index

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import TracebackType


class ShardCorpus:
    """Zero-copy ``np.memmap`` view over a split's ``.bin`` / ``.idx`` shards."""

    def __init__(self, shard_dir: Path | str, split: SplitName = "train") -> None:
        self.root_dir = Path(shard_dir)
        self.split: SplitName = split
        split_dir = self.root_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Shard split directory not found: {split_dir}")

        idx_paths = sorted(split_dir.glob("*.idx"))
        if not idx_paths:
            raise FileNotFoundError(f"No .idx shard files found in {split_dir}")

        self._memmaps: list[np.memmap] = []
        shard_lengths: list[int] = []
        doc_offset_chunks: list[np.ndarray] = [np.zeros((1,), dtype=np.uint64)]
        byte_base = 0

        for idx_path in idx_paths:
            index = read_shard_index(idx_path, verify_bin=True)
            bin_path = idx_path.with_suffix(".bin")
            mm = np.memmap(bin_path, dtype=np.uint8, mode="r")
            if mm.shape[0] != index.total_bytes:
                raise ValueError(
                    f"Memmap size {mm.shape[0]} != index total_bytes {index.total_bytes}"
                )
            self._memmaps.append(mm)
            shard_lengths.append(index.total_bytes)
            shifted = index.offsets[1:] + np.uint64(byte_base)
            doc_offset_chunks.append(shifted)
            byte_base += index.total_bytes

        self._shard_lengths = np.asarray(shard_lengths, dtype=np.int64)
        self._shard_starts = np.zeros((len(shard_lengths) + 1,), dtype=np.int64)
        np.cumsum(self._shard_lengths, out=self._shard_starts[1:])
        self.total_bytes = int(self._shard_starts[-1])
        self.doc_offsets = np.concatenate(doc_offset_chunks, axis=0)
        self.num_docs = int(self.doc_offsets.shape[0] - 1)
        self.num_shards = len(self._memmaps)
        self._closed = False

    def read_slice(self, start: int, length: int, out: np.ndarray | None = None) -> np.ndarray:
        """Read a contiguous ``[start, start + length)`` slice across shard boundaries."""
        if start < 0 or length < 0 or start + length > self.total_bytes:
            raise IndexError(
                f"Slice [{start}, {start + length}) out of bounds for total_bytes={self.total_bytes}"
            )
        dst = np.empty((length,), dtype=np.uint8) if out is None else out
        if dst.shape != (length,) or dst.dtype != np.uint8:
            raise ValueError(f"Expected uint8 buffer of shape {(length,)}, got {dst.shape}")
        if length == 0:
            return dst

        pos = start
        written = 0
        shard_idx = int(np.searchsorted(self._shard_starts[1:], pos, side="right"))
        while written < length:
            shard_base = int(self._shard_starts[shard_idx])
            shard_end = int(self._shard_starts[shard_idx + 1])
            local_start = pos - shard_base
            take = min(length - written, shard_end - pos)
            dst[written : written + take] = self._memmaps[shard_idx][
                local_start : local_start + take
            ]
            pos += take
            written += take
            shard_idx += 1
        return dst

    def read_windows(
        self,
        starts: np.ndarray,
        window_bytes: int,
        out: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized 2-D gather of ``(B, window_bytes)`` uint8 windows across shards."""
        batch_size = int(starts.shape[0])
        dst = np.empty((batch_size, window_bytes), dtype=np.uint8) if out is None else out
        if dst.shape != (batch_size, window_bytes) or dst.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 buffer of shape {(batch_size, window_bytes)}, got {dst.shape}"
            )
        if batch_size == 0 or window_bytes == 0:
            return dst

        ends = starts + window_bytes
        if int(np.min(starts)) < 0 or int(np.max(ends)) > self.total_bytes:
            raise IndexError("Window start/end exceeds corpus total_bytes.")

        shard_ids = np.searchsorted(self._shard_starts[1:], starts, side="right")
        end_shards = np.searchsorted(self._shard_starts[1:], ends - 1, side="right")
        offsets_w = np.arange(window_bytes, dtype=np.int64)[None, :]

        if self.num_shards == 1:
            mm = self._memmaps[0]
            dst[:] = mm[starts[:, None] + offsets_w]
            return dst

        same_shard = shard_ids == end_shards
        if bool(np.all(same_shard)):
            for s_idx in np.unique(shard_ids):
                mask = shard_ids == s_idx
                rel = starts[mask] - self._shard_starts[s_idx]
                dst[mask] = self._memmaps[int(s_idx)][rel[:, None] + offsets_w]
            return dst

        for s_idx in np.unique(shard_ids[same_shard]):
            mask = same_shard & (shard_ids == s_idx)
            rel = starts[mask] - self._shard_starts[s_idx]
            dst[mask] = self._memmaps[int(s_idx)][rel[:, None] + offsets_w]

        for row_idx in np.flatnonzero(~same_shard):
            self.read_slice(int(starts[row_idx]), window_bytes, out=dst[row_idx])
        return dst

    def iter_byte_chunks(self, chunk_bytes: int = 4 * 1024 * 1024) -> Iterator[np.ndarray]:
        """Yield zero-copy or contiguous uint8 byte chunks across the entire corpus."""
        pos = 0
        while pos < self.total_bytes:
            take = min(chunk_bytes, self.total_bytes - pos)
            yield self.read_slice(pos, take)
            pos += take

    def close(self) -> None:
        """Close all underlying memory maps."""
        if not self._closed:
            for mm in self._memmaps:
                if getattr(mm, "_mmap", None) is not None:
                    mm._mmap.close()  # type: ignore[union-attr]
            self._memmaps.clear()
            self._closed = True

    def __enter__(self) -> ShardCorpus:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


def _feistel_permute(
    indices: np.ndarray,
    domain_size: int,
    seed: int,
    epoch: int,
) -> np.ndarray:
    """Bijectively permute ``indices`` in ``[0, domain_size)`` via cycle-walking Feistel."""
    if domain_size <= 1:
        return np.zeros(indices.shape, dtype=np.int64)

    half_bits = max(1, (domain_size.bit_length() + 1) // 2)
    half_shift = np.uint64(half_bits)
    half_mask = np.uint64((1 << half_bits) - 1)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    shift30 = np.uint64(30)

    round_rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    round_keys = round_rng.integers(0, 1 << 63, size=4, dtype=np.uint64)

    x = np.asarray(indices, dtype=np.uint64).copy()
    mask = np.ones(x.shape, dtype=np.bool_)
    domain_u64 = np.uint64(domain_size)

    with np.errstate(over="ignore"):
        while bool(np.any(mask)):
            vals = x[mask]
            left = (vals >> half_shift) & half_mask
            right = vals & half_mask
            for rk in round_keys:
                mixed = (right ^ rk) * c1
                mixed = (mixed ^ (mixed >> shift30)) * c2
                new_right = left ^ (mixed & half_mask)
                left = right
                right = new_right
            perm = (left << half_shift) | right
            x[mask] = perm
            mask[mask] = perm >= domain_u64

    return x.astype(np.int64)


class ByteWindowLoader:
    """O(1)-RAM shuffled or exact 1-pass sequential byte-window loader with async prefetch."""

    def __init__(
        self,
        corpus: ShardCorpus,
        *,
        batch_size: int,
        context_len: int,
        seed: int = 1337,
        shuffle: bool = True,
        epoch_shuffle: bool = False,
        prefetch_batches: int = 2,
        max_bytes: int | None = None,
        device: Any = None,
    ) -> None:
        self.corpus = corpus
        self.batch_size = batch_size
        self.context_len = context_len
        self.window_bytes = context_len + 1
        self.seed = seed
        self.shuffle = shuffle
        self.epoch_shuffle = epoch_shuffle
        self.prefetch_batches = max(0, prefetch_batches)
        self.max_bytes = max_bytes
        self.device = device

        if corpus.total_bytes < self.window_bytes:
            raise ValueError(
                f"Corpus has {corpus.total_bytes} bytes, need >= window_bytes={self.window_bytes}"
            )
        self._num_windows = corpus.total_bytes - self.window_bytes + 1
        if not shuffle and max_bytes is not None:
            self._num_windows = min(self._num_windows, max_bytes)

        self._committed_step = 0
        self._total_eval_steps = (self._num_windows + batch_size - 1) // batch_size

        pool_size = max(1, self.prefetch_batches) + 2
        self._scratch_pool = [
            np.empty((batch_size, self.window_bytes), dtype=np.uint8)
            for _ in range(pool_size)
        ]

    @property
    def num_windows(self) -> int:
        """Total available training/eval windows."""
        return self._num_windows

    @property
    def num_eval_batches(self) -> int:
        """Number of batches emitted in sequential ``shuffle=False`` mode."""
        return self._total_eval_steps

    def state_dict(self) -> dict[str, Any]:
        """Return consumer-committed cursor state for bit-exact resume."""
        return {
            "step": self._committed_step,
            "seed": self.seed,
            "shuffle": self.shuffle,
            "epoch_shuffle": self.epoch_shuffle,
            "batch_size": self.batch_size,
            "context_len": self.context_len,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore consumer-committed cursor state."""
        self._committed_step = int(state["step"])

    def _fill_batch(self, step_idx: int, buf: np.ndarray) -> int:
        if self.shuffle:
            if self.epoch_shuffle:
                global_ids = step_idx * self.batch_size + np.arange(self.batch_size, dtype=np.int64)
                epochs = global_ids // self._num_windows
                pos_in_epoch = global_ids % self._num_windows
                starts = np.empty((self.batch_size,), dtype=np.int64)
                for ep in np.unique(epochs):
                    mask = epochs == ep
                    starts[mask] = _feistel_permute(
                        pos_in_epoch[mask],
                        self._num_windows,
                        self.seed,
                        int(ep),
                    )
                self.corpus.read_windows(starts, self.window_bytes, out=buf)
                return self.batch_size
            step_rng = np.random.default_rng(np.random.SeedSequence([self.seed, step_idx]))
            starts = step_rng.integers(
                0,
                self._num_windows,
                size=(self.batch_size,),
                dtype=np.int64,
            )
            self.corpus.read_windows(starts, self.window_bytes, out=buf)
            return self.batch_size

        start_pos = step_idx * self.batch_size
        valid = min(self.batch_size, self._num_windows - start_pos)
        if valid <= 0:
            return 0
        starts = np.arange(start_pos, start_pos + valid, dtype=np.int64)
        if valid == self.batch_size:
            self.corpus.read_windows(starts, self.window_bytes, out=buf)
        else:
            self.corpus.read_windows(starts, self.window_bytes, out=buf[:valid])
            buf[valid:] = 0
        return valid

    def iter_batches(
        self,
        num_steps: int | None = None,
    ) -> Iterator[tuple[jax.Array, int]]:
        """Yield ``(batch_u8_on_device, valid_count)`` using reusable scratch buffers."""
        start_step = self._committed_step
        if self.shuffle:
            end_step = None if num_steps is None else start_step + num_steps
        else:
            max_end = self._total_eval_steps
            end_step = max_end if num_steps is None else min(max_end, start_step + num_steps)

        if end_step is not None and start_step >= end_step:
            return

        if self.prefetch_batches == 0:
            buf = self._scratch_pool[0]
            step_idx = start_step
            while end_step is None or step_idx < end_step:
                valid = self._fill_batch(step_idx, buf)
                if valid == 0:
                    break
                arr_dev = jax.device_put(buf, device=self.device)
                self._committed_step = step_idx + 1
                yield arr_dev, valid
                step_idx += 1
            return

        free_q: queue.Queue[int] = queue.Queue()
        ready_q: queue.Queue[tuple[int, int, int] | BaseException | None] = queue.Queue(
            maxsize=self.prefetch_batches
        )
        for idx in range(len(self._scratch_pool)):
            free_q.put(idx)

        stop_event = threading.Event()

        def _producer() -> None:
            try:
                step_idx = start_step
                while not stop_event.is_set() and (end_step is None or step_idx < end_step):
                    try:
                        buf_idx = free_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    valid = self._fill_batch(step_idx, self._scratch_pool[buf_idx])
                    if valid == 0:
                        free_q.put(buf_idx)
                        break
                    while not stop_event.is_set():
                        try:
                            ready_q.put((step_idx, buf_idx, valid), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    step_idx += 1
            except BaseException as exc:
                ready_q.put(exc)
            finally:
                ready_q.put(None)

        thread = threading.Thread(target=_producer, daemon=True, name="mnemos-prefetch")
        thread.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                step_idx, buf_idx, valid = item
                arr_dev = jax.device_put(self._scratch_pool[buf_idx], device=self.device)
                free_q.put(buf_idx)
                self._committed_step = step_idx + 1
                yield arr_dev, valid
        finally:
            stop_event.set()
            thread.join(timeout=2.0)

    def _fill_chunk(self, step_base: int, chunk_buf: np.ndarray) -> tuple[int, int]:
        chunk_steps = int(chunk_buf.shape[0])
        valid_total = 0
        steps_used = 0
        for offset in range(chunk_steps):
            valid = self._fill_batch(step_base + offset, chunk_buf[offset])
            if valid == 0:
                if offset == 0:
                    return 0, 0
                chunk_buf[offset:] = 0
                break
            valid_total += valid
            steps_used += 1
        return valid_total, steps_used

    def iter_chunks(
        self,
        chunk_steps: int,
        num_chunks: int | None = None,
    ) -> Iterator[tuple[jax.Array, int]]:
        """Yield ``(chunk_u8_on_device, valid_count)`` of static shape ``(chunk_steps, B, W)``."""
        if chunk_steps < 1:
            raise ValueError(f"chunk_steps must be >= 1, got {chunk_steps}")
        if num_chunks is not None and num_chunks <= 0:
            return

        start_step = self._committed_step
        if self.prefetch_batches == 0:
            chunk_buf = np.empty(
                (chunk_steps, self.batch_size, self.window_bytes),
                dtype=np.uint8,
            )
            chunk_idx = 0
            while num_chunks is None or chunk_idx < num_chunks:
                step_base = start_step + chunk_idx * chunk_steps
                valid_total, steps_used = self._fill_chunk(step_base, chunk_buf)
                if valid_total == 0:
                    break
                arr_dev = jax.device_put(chunk_buf, device=self.device)
                self._committed_step = step_base + steps_used
                yield arr_dev, valid_total
                if not self.shuffle and steps_used < chunk_steps:
                    break
                chunk_idx += 1
            return

        pool_size = max(1, self.prefetch_batches) + 2
        chunk_pool = [
            np.empty((chunk_steps, self.batch_size, self.window_bytes), dtype=np.uint8)
            for _ in range(pool_size)
        ]
        free_q: queue.Queue[int] = queue.Queue()
        ready_q: queue.Queue[tuple[int, int, int, int] | BaseException | None] = queue.Queue(
            maxsize=self.prefetch_batches
        )
        for idx in range(pool_size):
            free_q.put(idx)

        stop_event = threading.Event()

        def _producer() -> None:
            try:
                chunk_idx = 0
                while not stop_event.is_set() and (num_chunks is None or chunk_idx < num_chunks):
                    try:
                        buf_idx = free_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    step_base = start_step + chunk_idx * chunk_steps
                    valid_total, steps_used = self._fill_chunk(step_base, chunk_pool[buf_idx])
                    if valid_total == 0:
                        free_q.put(buf_idx)
                        break
                    while not stop_event.is_set():
                        try:
                            ready_q.put(
                                (step_base + steps_used, buf_idx, valid_total, steps_used),
                                timeout=0.05,
                            )
                            break
                        except queue.Full:
                            continue
                    if not self.shuffle and steps_used < chunk_steps:
                        break
                    chunk_idx += 1
            except BaseException as exc:
                ready_q.put(exc)
            finally:
                ready_q.put(None)

        thread = threading.Thread(target=_producer, daemon=True, name="mnemos-chunk-prefetch")
        thread.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                next_committed, buf_idx, valid_total, _steps_used = item
                arr_dev = jax.device_put(chunk_pool[buf_idx], device=self.device)
                free_q.put(buf_idx)
                self._committed_step = next_committed
                yield arr_dev, valid_total
        finally:
            stop_event.set()
            thread.join(timeout=2.0)


class PackedSequenceLoader:
    """BOS-interleaved O(1)-RAM static-shape ``(B, T)`` packer with async chunk prefetch."""

    def __init__(
        self,
        corpus: ShardCorpus,
        *,
        batch_size: int,
        seq_len: int,
        seed: int = 1337,
        prefetch_batches: int = 2,
        device: Any = None,
    ) -> None:
        if corpus.num_docs < 1:
            raise ValueError("ShardCorpus contains zero documents.")
        self.corpus = corpus
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.seed = seed
        self.prefetch_batches = max(0, prefetch_batches)
        self.device = device
        self._committed_step = 0

        # Precompute O(1) shard lookups for all corpus documents once up front.
        self._doc_starts = corpus.doc_offsets[:-1].astype(np.int64)
        self._doc_lengths = (corpus.doc_offsets[1:] - corpus.doc_offsets[:-1]).astype(np.int64)
        self._doc_shards = np.searchsorted(
            corpus._shard_starts[1:], self._doc_starts, side="right"
        ).astype(np.int64)
        doc_ends = np.maximum(self._doc_starts, corpus.doc_offsets[1:].astype(np.int64) - 1)
        doc_end_shards = np.searchsorted(corpus._shard_starts[1:], doc_ends, side="right")
        self._doc_single_shard = self._doc_shards == doc_end_shards
        self._doc_local_starts = self._doc_starts - corpus._shard_starts[self._doc_shards]

        mean_span = float(np.mean(self._doc_lengths)) + 1.0
        self._draw_cols = max(8, min(seq_len + 1, int(np.ceil(((seq_len + 1) / max(mean_span, 1.0)) * 2.5)) + 6))

        pool_size = max(1, self.prefetch_batches) + 2
        self._stream_scratch = np.empty((batch_size, seq_len + 1), dtype=np.uint16)
        self._in_pool = [np.empty((batch_size, seq_len), dtype=np.uint16) for _ in range(pool_size)]
        self._tgt_pool = [np.empty((batch_size, seq_len), dtype=np.uint16) for _ in range(pool_size)]
        self._rst_pool = [np.empty((batch_size, seq_len), dtype=np.bool_) for _ in range(pool_size)]

    def state_dict(self) -> dict[str, Any]:
        """Return committed step cursor for deterministic resume."""
        return {
            "step": self._committed_step,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "seq_len": self.seq_len,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore committed step cursor."""
        self._committed_step = int(state["step"])

    def _fill_batch(
        self,
        step_idx: int,
        in_buf: np.ndarray,
        tgt_buf: np.ndarray,
        rst_buf: np.ndarray,
        stream_buf: np.ndarray | None = None,
    ) -> None:
        need = self.seq_len + 1
        bos = int(SpecialByte.BOS)
        rng = np.random.default_rng(np.random.SeedSequence([self.seed, step_idx]))
        doc_ids_mat = rng.integers(
            0,
            self.corpus.num_docs,
            size=(self.batch_size, self._draw_cols),
            dtype=np.int64,
        )

        tokens = self._stream_scratch if stream_buf is None else stream_buf
        rst_buf.fill(False)
        memmaps = self.corpus._memmaps
        doc_starts = self._doc_starts
        doc_lengths = self._doc_lengths
        doc_shards = self._doc_shards
        doc_single = self._doc_single_shard
        doc_local = self._doc_local_starts
        num_docs = self.corpus.num_docs

        for row_idx in range(self.batch_size):
            row_tok = tokens[row_idx]
            row_rst = rst_buf[row_idx]
            row_docs = doc_ids_mat[row_idx]
            cursor = 0
            col = 0
            n_pre = self._draw_cols

            while cursor < need:
                if col < n_pre:
                    doc_id = int(row_docs[col])
                    col += 1
                else:
                    doc_id = int(rng.integers(0, num_docs))

                row_tok[cursor] = bos
                if cursor < self.seq_len:
                    row_rst[cursor] = True
                cursor += 1
                if cursor >= need:
                    break

                doc_len = int(doc_lengths[doc_id])
                take = min(doc_len, need - cursor)
                if doc_single[doc_id]:
                    s_idx = int(doc_shards[doc_id])
                    loc = int(doc_local[doc_id])
                    row_tok[cursor : cursor + take] = memmaps[s_idx][loc : loc + take]
                else:
                    row_tok[cursor : cursor + take] = self.corpus.read_slice(
                        int(doc_starts[doc_id]), take
                    )
                cursor += take

        np.copyto(in_buf, tokens[:, :-1])
        np.copyto(tgt_buf, tokens[:, 1:])

    def iter_batches(
        self,
        num_steps: int | None = None,
    ) -> Iterator[tuple[jax.Array, jax.Array, jax.Array]]:
        """Yield static ``(input_ids_u16, target_ids_u16, reset_mask_bool)`` on device."""
        start_step = self._committed_step
        end_step = None if num_steps is None else start_step + num_steps
        if end_step is not None and start_step >= end_step:
            return

        if self.prefetch_batches == 0:
            in_buf = self._in_pool[0]
            tgt_buf = self._tgt_pool[0]
            rst_buf = self._rst_pool[0]
            step_idx = start_step
            while end_step is None or step_idx < end_step:
                self._fill_batch(step_idx, in_buf, tgt_buf, rst_buf)
                in_dev = jax.device_put(in_buf, device=self.device)
                tgt_dev = jax.device_put(tgt_buf, device=self.device)
                rst_dev = jax.device_put(rst_buf, device=self.device)
                self._committed_step = step_idx + 1
                yield in_dev, tgt_dev, rst_dev
                step_idx += 1
            return

        pool_size = len(self._in_pool)
        free_q: queue.Queue[int] = queue.Queue()
        ready_q: queue.Queue[tuple[int, int] | BaseException | None] = queue.Queue(
            maxsize=self.prefetch_batches
        )
        for idx in range(pool_size):
            free_q.put(idx)

        stop_event = threading.Event()
        stream_buf = np.empty((self.batch_size, self.seq_len + 1), dtype=np.uint16)

        def _producer() -> None:
            try:
                step_idx = start_step
                while not stop_event.is_set() and (end_step is None or step_idx < end_step):
                    try:
                        buf_idx = free_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    self._fill_batch(
                        step_idx,
                        self._in_pool[buf_idx],
                        self._tgt_pool[buf_idx],
                        self._rst_pool[buf_idx],
                        stream_buf=stream_buf,
                    )
                    while not stop_event.is_set():
                        try:
                            ready_q.put((step_idx, buf_idx), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    step_idx += 1
            except BaseException as exc:
                ready_q.put(exc)
            finally:
                ready_q.put(None)

        thread = threading.Thread(target=_producer, daemon=True, name="mnemos-pack-prefetch")
        thread.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                step_idx, buf_idx = item
                in_dev = jax.device_put(self._in_pool[buf_idx], device=self.device)
                tgt_dev = jax.device_put(self._tgt_pool[buf_idx], device=self.device)
                rst_dev = jax.device_put(self._rst_pool[buf_idx], device=self.device)
                free_q.put(buf_idx)
                self._committed_step = step_idx + 1
                yield in_dev, tgt_dev, rst_dev
        finally:
            stop_event.set()
            thread.join(timeout=2.0)

    def iter_chunks(
        self,
        chunk_steps: int,
        num_chunks: int | None = None,
    ) -> Iterator[tuple[jax.Array, jax.Array, jax.Array]]:
        """Yield static ``(K, B, T)`` ``uint16``/``bool`` super-batches staged in one H2D put."""
        if chunk_steps < 1:
            raise ValueError(f"chunk_steps must be >= 1, got {chunk_steps}")
        if num_chunks is not None and num_chunks <= 0:
            return

        start_step = self._committed_step
        if self.prefetch_batches == 0:
            in_chunk = np.empty((chunk_steps, self.batch_size, self.seq_len), dtype=np.uint16)
            tgt_chunk = np.empty((chunk_steps, self.batch_size, self.seq_len), dtype=np.uint16)
            rst_chunk = np.empty((chunk_steps, self.batch_size, self.seq_len), dtype=np.bool_)
            stream_buf = np.empty((self.batch_size, self.seq_len + 1), dtype=np.uint16)
            chunk_idx = 0
            while num_chunks is None or chunk_idx < num_chunks:
                step_base = start_step + chunk_idx * chunk_steps
                for off in range(chunk_steps):
                    self._fill_batch(
                        step_base + off,
                        in_chunk[off],
                        tgt_chunk[off],
                        rst_chunk[off],
                        stream_buf=stream_buf,
                    )
                in_dev = jax.device_put(in_chunk, device=self.device)
                tgt_dev = jax.device_put(tgt_chunk, device=self.device)
                rst_dev = jax.device_put(rst_chunk, device=self.device)
                self._committed_step = step_base + chunk_steps
                yield in_dev, tgt_dev, rst_dev
                chunk_idx += 1
            return

        pool_size = max(1, self.prefetch_batches) + 2
        in_pool = [
            np.empty((chunk_steps, self.batch_size, self.seq_len), dtype=np.uint16)
            for _ in range(pool_size)
        ]
        tgt_pool = [
            np.empty((chunk_steps, self.batch_size, self.seq_len), dtype=np.uint16)
            for _ in range(pool_size)
        ]
        rst_pool = [
            np.empty((chunk_steps, self.batch_size, self.seq_len), dtype=np.bool_)
            for _ in range(pool_size)
        ]
        free_q: queue.Queue[int] = queue.Queue()
        ready_q: queue.Queue[tuple[int, int] | BaseException | None] = queue.Queue(
            maxsize=self.prefetch_batches
        )
        for idx in range(pool_size):
            free_q.put(idx)

        stop_event = threading.Event()
        stream_buf = np.empty((self.batch_size, self.seq_len + 1), dtype=np.uint16)

        def _producer() -> None:
            try:
                chunk_idx = 0
                while not stop_event.is_set() and (num_chunks is None or chunk_idx < num_chunks):
                    try:
                        buf_idx = free_q.get(timeout=0.05)
                    except queue.Empty:
                        continue
                    step_base = start_step + chunk_idx * chunk_steps
                    for off in range(chunk_steps):
                        self._fill_batch(
                            step_base + off,
                            in_pool[buf_idx][off],
                            tgt_pool[buf_idx][off],
                            rst_pool[buf_idx][off],
                            stream_buf=stream_buf,
                        )
                    while not stop_event.is_set():
                        try:
                            ready_q.put((step_base + chunk_steps, buf_idx), timeout=0.05)
                            break
                        except queue.Full:
                            continue
                    chunk_idx += 1
            except BaseException as exc:
                ready_q.put(exc)
            finally:
                ready_q.put(None)

        thread = threading.Thread(target=_producer, daemon=True, name="mnemos-pack-chunk-prefetch")
        thread.start()
        try:
            while True:
                item = ready_q.get()
                if item is None:
                    break
                if isinstance(item, BaseException):
                    raise item
                next_committed, buf_idx = item
                in_dev = jax.device_put(in_pool[buf_idx], device=self.device)
                tgt_dev = jax.device_put(tgt_pool[buf_idx], device=self.device)
                rst_dev = jax.device_put(rst_pool[buf_idx], device=self.device)
                free_q.put(buf_idx)
                self._committed_step = next_committed
                yield in_dev, tgt_dev, rst_dev
        finally:
            stop_event.set()
            thread.join(timeout=2.0)
