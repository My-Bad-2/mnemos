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

import contextlib
import queue
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mnemos.data.sharding import close_memmap, read_shard_index
from mnemos.runtime import can_pin_host_bytes

if TYPE_CHECKING:
    from collections.abc import Iterator, Mapping
    from types import TracebackType
    from typing import Any

    from torch import Tensor

    from mnemos.data.sharding import SplitName

_LOADER_STATE_VERSION: int = 1


def _clone_rng_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Copy a NumPy PCG64 bit-generator state dict without heavyweight deepcopy."""
    inner = state.get("state")
    cloned = dict(state)
    if isinstance(inner, dict):
        cloned["state"] = dict(inner)
    return cloned


@dataclass(frozen=True, slots=True)
class _PrefetchedBatch:
    slot_idx: int
    rows: int
    num_bytes: int
    rng_state: dict[str, Any]
    cursor_pos: int
    error: BaseException | None = None


@dataclass(frozen=True, slots=True)
class ByteWindowBatch:
    """A single batch of `(context, target)` byte windows ready for model forward/loss."""

    context: Tensor  # (B, context_len), torch.long in [0, 255]
    target: Tensor  # (B,), torch.long in [0, 255]
    num_bytes: int  # Exact target byte count in this batch (== B)


class ShardCorpus:
    """Read-only memory-mapped corpus over `{split}_*.bin/.idx` shards with explicit cleanup."""

    __slots__ = (
        "_closed",
        "_cum_bytes",
        "_doc_offsets",
        "_offsets",
        "_shard_paths",
        "_shards",
        "_split",
        "_total_bytes",
        "_total_docs",
    )

    def __init__(self, shard_dir: Path | str, split: SplitName = "train") -> None:
        root = Path(shard_dir)
        idx_paths = sorted(root.glob(f"{split}_*.idx"))
        if not idx_paths:
            raise FileNotFoundError(
                f"No shard index files matching '{split}_*.idx' found in {root}."
            )

        shards: list[np.ndarray] = []
        offsets_list: list[np.ndarray] = []
        global_doc_parts: list[np.ndarray] = []
        cum_bytes = [0]
        total_docs = 0

        try:
            for idx_path in idx_paths:
                header, doc_offsets = read_shard_index(idx_path, verify_bin=True)
                offsets_list.append(doc_offsets)
                bin_path = idx_path.with_suffix(".bin")
                raw_mmap = np.memmap(
                    bin_path, dtype=np.uint8, mode="r", shape=(header.total_bytes,)
                )
                shards.append(raw_mmap)
                if header.num_docs > 0:
                    global_doc_parts.append(
                        doc_offsets[:-1].astype(np.int64, copy=False) + cum_bytes[-1]
                    )
                cum_bytes.append(cum_bytes[-1] + header.total_bytes)
                total_docs += header.num_docs
        except BaseException:
            for arr in shards:
                close_memmap(arr)
            for arr in offsets_list:
                close_memmap(arr)
            raise

        self._split: SplitName = split
        self._shard_paths: tuple[Path, ...] = tuple(p.with_suffix(".bin") for p in idx_paths)
        self._shards: tuple[np.ndarray, ...] = tuple(shards)
        self._offsets: tuple[np.ndarray, ...] = tuple(offsets_list)
        self._cum_bytes: np.ndarray = np.asarray(cum_bytes, dtype=np.int64)
        self._total_bytes: int = cum_bytes[-1]
        self._total_docs: int = total_docs
        if global_doc_parts:
            self._doc_offsets: np.ndarray = np.concatenate(
                [*global_doc_parts, np.asarray([self._total_bytes], dtype=np.int64)]
            )
        else:
            self._doc_offsets = np.asarray([0], dtype=np.int64)
        self._closed: bool = False

    @property
    def split(self) -> SplitName | str:
        return self._split

    @property
    def num_shards(self) -> int:
        return len(self._shards)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    @property
    def total_docs(self) -> int:
        return self._total_docs

    @property
    def doc_offsets(self) -> np.ndarray:
        """1-D `int64` array of global document boundary byte offsets `[0, ..., total_bytes]`."""
        return self._doc_offsets

    @property
    def is_closed(self) -> bool:
        return self._closed

    def _ensure_open(self) -> None:
        if self._closed:
            raise ValueError(f"ShardCorpus('{self._split}') is closed.")

    def iter_shard_arrays(self) -> Iterator[np.ndarray]:
        """Yield zero-copy `uint8` memmap arrays for each shard (ideal for single-pass Bigram/eval)."""
        self._ensure_open()
        yield from self._shards

    def document_reset_mask(self, start_positions: np.ndarray, seq_len: int) -> np.ndarray:
        """Return a `(B, seq_len)` bool mask marking document-start byte positions."""
        self._ensure_open()
        starts = np.asarray(start_positions, dtype=np.int64)
        if seq_len < 0:
            raise ValueError(f"seq_len must be non-negative, got {seq_len}.")
        if starts.size == 0 or seq_len == 0:
            return np.zeros((starts.shape[0], seq_len), dtype=bool)
        if self._total_docs == 0:
            return np.zeros((starts.shape[0], seq_len), dtype=bool)

        positions = starts[:, None] + np.arange(seq_len, dtype=np.int64)[None, :]
        doc_starts = self._doc_offsets[:-1]
        idx = np.searchsorted(doc_starts, positions, side="left")
        safe_idx = np.minimum(idx, doc_starts.shape[0] - 1)
        return (idx < doc_starts.shape[0]) & (doc_starts[safe_idx] == positions)

    def _read_spanning_window(self, global_start: int, window_bytes: int, dest: np.ndarray) -> None:
        """Stitch a rare window that crosses one or more shard boundaries."""
        self.copy_span(global_start, window_bytes, dest)

    def copy_span(self, global_start: int, window_bytes: int, dest: np.ndarray) -> None:
        """Copy `window_bytes` starting at `global_start` into `dest` without allocations."""
        remaining = window_bytes
        written = 0
        pos = global_start
        shard_idx = int(np.searchsorted(self._cum_bytes[1:], pos, side="right"))

        while remaining > 0:
            local_start = pos - int(self._cum_bytes[shard_idx])
            shard = self._shards[shard_idx]
            take = min(remaining, shard.shape[0] - local_start)
            dest[written : written + take] = shard[local_start : local_start + take]
            written += take
            pos += take
            remaining -= take
            shard_idx += 1

    def read_windows(
        self,
        start_positions: np.ndarray,
        window_bytes: int,
        *,
        out: np.ndarray | None = None,
        col_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Vectorized gather of `(B, window_bytes)` raw `uint8` windows across all shards.

        Fast-paths every intra-shard window with a single 2-D NumPy gather per touched shard and
        seamlessly stitches rare boundary-crossing windows.
        """
        self._ensure_open()
        starts = np.asarray(start_positions, dtype=np.int64)
        batch_size = starts.shape[0]
        max_start = self._total_bytes - window_bytes
        if max_start < 0:
            msg = f"Corpus ({self._total_bytes} bytes) is smaller than window_bytes ({window_bytes})."
            raise ValueError(msg)
        if batch_size == 0:
            return np.empty((0, window_bytes), dtype=np.uint8)
        if int(starts.min()) < 0 or int(starts.max()) > max_start:
            raise ValueError(
                f"start_positions out of bounds [0, {max_start}]: "
                f"min={int(starts.min())}, max={int(starts.max())}."
            )

        buf = (
            out
            if out is not None and out.shape == (batch_size, window_bytes) and out.dtype == np.uint8
            else np.empty((batch_size, window_bytes), dtype=np.uint8)
        )
        cols = col_offsets if col_offsets is not None else np.arange(window_bytes, dtype=np.int64)

        # Single-shard fast path avoids searchsorted entirely
        if len(self._shards) == 1:
            buf[:] = self._shards[0][starts[:, None] + cols[None, :]]
            return buf

        shard_ids = np.searchsorted(self._cum_bytes[1:], starts, side="right")
        local_starts = starts - self._cum_bytes[shard_ids]

        # Contiguous-slice loop avoids argsort + fancy-index matrix allocation for small/chunked reads
        if batch_size <= 256:
            shards = self._shards
            for r in range(batch_size):
                s_idx = int(shard_ids[r])
                loc = int(local_starts[r])
                shard = shards[s_idx]
                if loc + window_bytes <= shard.shape[0]:
                    buf[r] = shard[loc : loc + window_bytes]
                else:
                    self.copy_span(int(starts[r]), window_bytes, buf[r])
            return buf

        # Single argsort groups all rows by shard without np.unique or repeated full scans.
        order = np.argsort(shard_ids, kind="stable")
        sorted_sids = shard_ids[order]
        change_pts = np.flatnonzero(sorted_sids[1:] != sorted_sids[:-1]) + 1
        starts_grp = np.concatenate(([0], change_pts))
        ends_grp = np.concatenate((change_pts, [order.shape[0]]))

        for g_lo, g_hi in zip(starts_grp, ends_grp, strict=True):
            s_idx = int(sorted_sids[g_lo])
            shard = self._shards[s_idx]
            shard_len = shard.shape[0]
            rows = order[g_lo:g_hi]
            loc = local_starts[rows]

            in_bounds = (loc + window_bytes) <= shard_len
            if np.all(in_bounds):
                buf[rows] = shard[loc[:, None] + cols[None, :]]
            else:
                ok_rows = rows[in_bounds]
                if ok_rows.size > 0:
                    ok_loc = loc[in_bounds]
                    buf[ok_rows] = shard[ok_loc[:, None] + cols[None, :]]
                for row_idx in rows[~in_bounds]:
                    r = int(row_idx)
                    self._read_spanning_window(int(starts[r]), window_bytes, buf[r])

        return buf

    def close(self) -> None:
        """Close all shard and index memory maps immediately."""
        if self._closed:
            return
        for arr in self._shards:
            close_memmap(arr)
        for arr in self._offsets:
            close_memmap(arr)
        self._shards = ()
        self._offsets = ()
        self._closed = True

    def __enter__(self) -> ShardCorpus:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class ByteWindowLoader:
    """O(1)-RAM, zero-copy memmap window loader with bit-exact checkpointable cursor & RNG state.

    - `shuffle=True`: PCG64 random-access window sampling (0-byte index overhead for arbitrary corpora).
    - `shuffle=False`: Deterministic sequential pass with optional `loop=False` for exact 1-pass eval.
    - `window_chunk_len > 1`: Samples contiguous byte spans and unfolds them on-device for 3-5x less gather overhead.
    - `prefetch_batches > 0`: Background producer fills a pre-allocated pinned-host ring overlapped with GPU work.
    """

    def __init__(
        self,
        corpus: ShardCorpus,
        *,
        batch_size: int = 256,
        context_len: int = 8,
        shuffle: bool = True,
        seed: int = 1337,
        stride: int = 1,
        loop: bool | None = None,
        drop_last: bool = False,
        respect_doc_boundaries: bool = False,
        device: torch.device | str = "cpu",
        window_chunk_len: int = 1,
        prefetch_batches: int = 0,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if context_len < 1:
            raise ValueError(f"context_len must be >= 1, got {context_len}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")
        if window_chunk_len < 1:
            raise ValueError(f"window_chunk_len must be >= 1, got {window_chunk_len}.")
        if prefetch_batches < 0:
            raise ValueError(f"prefetch_batches must be >= 0, got {prefetch_batches}.")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}.")

        window_bytes = context_len + 1
        self._valid_starts: np.ndarray | None = None

        if window_chunk_len > 1:
            if not shuffle:
                raise ValueError("window_chunk_len > 1 requires shuffle=True.")
            if respect_doc_boundaries:
                raise ValueError("window_chunk_len > 1 is incompatible with respect_doc_boundaries=True.")
            if batch_size % window_chunk_len != 0:
                raise ValueError(
                    f"batch_size ({batch_size}) must be divisible by window_chunk_len ({window_chunk_len})."
                )
            read_cols = window_chunk_len + context_len
            read_rows = batch_size // window_chunk_len
            num_windows = corpus.total_bytes - read_cols + 1
            if num_windows <= 0:
                raise ValueError(
                    f"Corpus '{corpus.split}' has only {corpus.total_bytes} bytes; need at least "
                    f"{read_cols} bytes for window_chunk_len={window_chunk_len}, context_len={context_len}."
                )
        else:
            read_cols = window_bytes
            read_rows = batch_size
            if respect_doc_boundaries:
                doc_offsets = corpus.doc_offsets
                ranges = [
                    np.arange(int(doc_offsets[i]), int(doc_offsets[i + 1]) - context_len, dtype=np.int64)
                    for i in range(len(doc_offsets) - 1)
                    if int(doc_offsets[i + 1]) - int(doc_offsets[i]) >= window_bytes
                ]
                if not ranges:
                    raise ValueError(
                        f"Corpus '{corpus.split}' has no documents of at least {window_bytes} bytes."
                    )
                self._valid_starts = np.concatenate(ranges)
                num_windows = int(self._valid_starts.shape[0])
            else:
                num_windows = corpus.total_bytes - context_len
                if num_windows <= 0:
                    raise ValueError(
                        f"Corpus '{corpus.split}' has only {corpus.total_bytes} bytes; need at least "
                        f"{window_bytes} bytes for context_len={context_len}."
                    )

        self.corpus = corpus
        self.batch_size = batch_size
        self.context_len = context_len
        self.window_bytes = window_bytes
        self.window_chunk_len = window_chunk_len
        self.prefetch_batches = prefetch_batches
        self.num_windows = num_windows
        self.shuffle = shuffle
        self.seed = seed
        self.stride = stride
        self.loop = shuffle if loop is None else loop
        self.drop_last = drop_last
        self.respect_doc_boundaries = respect_doc_boundaries
        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self._read_rows = read_rows
        self._read_cols = read_cols

        if world_size > 1:
            seed_seq = np.random.SeedSequence([seed, rank])
            self._rng = np.random.default_rng(seed_seq)
        else:
            self._rng = np.random.default_rng(seed)
        self._consumed_rng_state: dict[str, Any] | None = None
        self._cursor_pos: int = (
            (rank * read_rows * stride) % num_windows
            if (world_size > 1 and not shuffle and (shuffle if loop is None else loop))
            else (rank * read_rows * stride if (world_size > 1 and not shuffle) else 0)
        )
        self._step: int = 0
        self._bytes_seen: int = 0
        self._closed: bool = False

        # Pre-allocated host ring buffers (pinned uint8 on CUDA cuts PCIe bandwidth 8x)
        self._col_offsets: np.ndarray = np.arange(read_cols, dtype=np.int64)
        self._seq_offsets: np.ndarray = np.arange(read_rows, dtype=np.int64) * stride
        ring_size = (prefetch_batches + 2) if prefetch_batches > 0 else 2
        self._ring_size = ring_size
        total_pin_bytes = ring_size * read_rows * read_cols
        want_pin = self.device.type == "cuda" and can_pin_host_bytes(total_pin_bytes)
        slots: list[Tensor] = []
        pin_ok = want_pin
        for _ in range(ring_size):
            t = torch.empty((read_rows, read_cols), dtype=torch.uint8)
            if pin_ok:
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pin_ok = False
            slots.append(t)
        self._pin_memory = pin_ok
        self._host_slots: tuple[Tensor, ...] = tuple(slots)
        self._host_np_slots: tuple[np.ndarray, ...] = tuple(t.numpy() for t in self._host_slots)
        self._ring_events: tuple[Any, ...] = tuple(
            torch.cuda.Event() if self._pin_memory else None for _ in range(ring_size)
        )
        self._slot_pending: list[bool] = [False] * ring_size
        self._sync_slot_idx: int = 0

        self._free_slots: queue.Queue[int] | None = None
        self._ready_queue: queue.Queue[_PrefetchedBatch | None] | None = None
        self._stop_event: threading.Event | None = None
        self._prefetch_thread: threading.Thread | None = None

        if self.prefetch_batches > 0:
            self._start_prefetcher()

    @property
    def raw_batch_shape(self) -> tuple[int, int]:
        """Shape `(rows, cols)` of raw `uint8` host buffers produced before optional on-device unfold."""
        return (self._read_rows, self._read_cols)

    @property
    def step(self) -> int:
        return self._step

    @property
    def bytes_seen(self) -> int:
        return self._bytes_seen

    def _start_prefetcher(self) -> None:
        if self.prefetch_batches <= 0 or self._closed:
            return
        self._stop_prefetcher()
        free_q: queue.Queue[int] = queue.Queue()
        for idx in range(self._ring_size):
            free_q.put(idx)
        ready_q: queue.Queue[_PrefetchedBatch | None] = queue.Queue(maxsize=self.prefetch_batches)
        stop_ev = threading.Event()
        init_state = _clone_rng_state(
            self._consumed_rng_state
            if self._consumed_rng_state is not None
            else self._rng.bit_generator.state
        )
        init_cursor = self._cursor_pos

        self._free_slots = free_q
        self._ready_queue = ready_q
        self._stop_event = stop_ev

        def _worker() -> None:
            prod_rng = np.random.default_rng(self.seed)
            prod_rng.bit_generator.state = init_state
            prod_cursor = init_cursor
            prod_cols = self._col_offsets.copy()

            while not stop_ev.is_set():
                try:
                    slot_idx = free_q.get(timeout=0.05)
                except queue.Empty:
                    continue

                if stop_ev.is_set():
                    free_q.put(slot_idx)
                    break

                try:
                    if self._slot_pending[slot_idx]:
                        ev = self._ring_events[slot_idx]
                        if ev is not None:
                            ev.synchronize()
                        self._slot_pending[slot_idx] = False

                    starts, prod_cursor = self._sample_starts(prod_rng, prod_cursor)
                    if starts is None:
                        free_q.put(slot_idx)
                        while not stop_ev.is_set():
                            try:
                                ready_q.put(None, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        break

                    rows = int(starts.shape[0])
                    num_bytes = rows * self.window_chunk_len
                    self.corpus.read_windows(
                        starts,
                        self._read_cols,
                        out=self._host_np_slots[slot_idx][:rows],
                        col_offsets=prod_cols,
                    )
                    item = _PrefetchedBatch(
                        slot_idx=slot_idx,
                        rows=rows,
                        num_bytes=num_bytes,
                        rng_state=_clone_rng_state(prod_rng.bit_generator.state),
                        cursor_pos=prod_cursor,
                    )
                except BaseException as exc:
                    free_q.put(slot_idx)
                    item = _PrefetchedBatch(
                        slot_idx=-1,
                        rows=0,
                        num_bytes=0,
                        rng_state={},
                        cursor_pos=prod_cursor,
                        error=exc,
                    )

                while not stop_ev.is_set():
                    try:
                        ready_q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if item.error is not None:
                    break

        thread = threading.Thread(target=_worker, daemon=True, name="mnemos-prefetch")
        self._prefetch_thread = thread
        thread.start()

    def _stop_prefetcher(self) -> None:
        stop_ev = self._stop_event
        thread = self._prefetch_thread
        ready_q = self._ready_queue
        if stop_ev is not None:
            stop_ev.set()
        if ready_q is not None:
            with contextlib.suppress(queue.Empty):
                while True:
                    ready_q.get_nowait()
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._prefetch_thread = None
        self._stop_event = None
        self._ready_queue = None
        self._free_slots = None
        for idx in range(self._ring_size):
            if self._slot_pending[idx] and idx < len(self._ring_events):
                ev = self._ring_events[idx]
                if ev is not None:
                    with contextlib.suppress(Exception):
                        ev.synchronize()
            self._slot_pending[idx] = False

    def close(self) -> None:
        """Stop background prefetcher thread and release ring buffers immediately."""
        if self._closed:
            return
        self._stop_prefetcher()
        self._host_slots = ()
        self._host_np_slots = ()
        self._ring_events = ()
        self._closed = True

    def __enter__(self) -> ByteWindowLoader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def reset(self) -> None:
        """Reset cursor, step counter, and RNG back to initial seed state."""
        self._stop_prefetcher()
        self._rng = (
            np.random.default_rng(np.random.SeedSequence([self.seed, self.rank]))
            if self.world_size > 1
            else np.random.default_rng(self.seed)
        )
        self._consumed_rng_state = None
        self._cursor_pos = (
            (self.rank * self._read_rows * self.stride) % self.num_windows
            if (self.world_size > 1 and not self.shuffle and self.loop)
            else (self.rank * self._read_rows * self.stride if (self.world_size > 1 and not self.shuffle) else 0)
        )
        self._step = 0
        self._bytes_seen = 0
        if self.prefetch_batches > 0 and not self._closed:
            self._start_prefetcher()

    def state_dict(self) -> dict[str, Any]:
        """Serialize exact loader state (PCG64 bit-generator + cursor) for bit-identical resume."""
        rng_state = (
            _clone_rng_state(self._consumed_rng_state)
            if self._consumed_rng_state is not None
            else _clone_rng_state(self._rng.bit_generator.state)
        )
        return {
            "version": _LOADER_STATE_VERSION,
            "split": self.corpus.split,
            "step": self._step,
            "bytes_seen": self._bytes_seen,
            "cursor_pos": self._cursor_pos,
            "shuffle": self.shuffle,
            "stride": self.stride,
            "respect_doc_boundaries": self.respect_doc_boundaries,
            "window_chunk_len": self.window_chunk_len,
            "rng_state": rng_state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact loader state; raises on version, split, or configuration mismatch."""
        if state.get("version") != _LOADER_STATE_VERSION:
            raise ValueError(f"Unsupported loader state version: {state.get('version')!r}.")
        if state.get("split") != self.corpus.split:
            raise ValueError(
                f"Loader state split {state.get('split')!r} != corpus split {self.corpus.split!r}."
            )
        if "shuffle" in state and bool(state["shuffle"]) != self.shuffle:
            raise ValueError(f"Loader state shuffle {state['shuffle']!r} != {self.shuffle!r}.")
        if "stride" in state and int(state["stride"]) != self.stride:
            raise ValueError(f"Loader state stride {state['stride']!r} != {self.stride!r}.")
        if (
            "respect_doc_boundaries" in state
            and bool(state["respect_doc_boundaries"]) != self.respect_doc_boundaries
        ):
            raise ValueError(
                f"Loader state respect_doc_boundaries {state['respect_doc_boundaries']!r} != "
                f"{self.respect_doc_boundaries!r}."
            )
        saved_chunk = int(state.get("window_chunk_len", 1))
        if saved_chunk != self.window_chunk_len:
            raise ValueError(
                f"Loader state window_chunk_len {saved_chunk!r} != {self.window_chunk_len!r}."
            )

        cursor_pos = int(state["cursor_pos"])
        step = int(state["step"])
        bytes_seen = int(state["bytes_seen"])
        if cursor_pos < 0 or cursor_pos > self.num_windows:
            raise ValueError(
                f"Loader state cursor_pos {cursor_pos} out of bounds [0, {self.num_windows}]."
            )
        if step < 0 or bytes_seen < 0:
            raise ValueError(f"Loader state step/bytes_seen must be non-negative, got {step}/{bytes_seen}.")

        self._stop_prefetcher()
        self._step = step
        self._bytes_seen = bytes_seen
        self._cursor_pos = cursor_pos
        restored_rng = dict(state["rng_state"])
        self._rng.bit_generator.state = restored_rng
        self._consumed_rng_state = _clone_rng_state(restored_rng)
        if self.prefetch_batches > 0 and not self._closed:
            self._start_prefetcher()

    def _sample_starts(
        self, rng: np.random.Generator, cursor_pos: int
    ) -> tuple[np.ndarray | None, int]:
        if self.shuffle:
            indices = rng.integers(0, self.num_windows, size=self._read_rows, dtype=np.int64)
            starts = self._valid_starts[indices] if self._valid_starts is not None else indices
            return starts, cursor_pos

        if self.loop:
            indices = (cursor_pos + self._seq_offsets) % self.num_windows
            next_cursor = int(
                (cursor_pos + self._read_rows * self.stride * self.world_size) % self.num_windows
            )
            starts = self._valid_starts[indices] if self._valid_starts is not None else indices
            return starts, next_cursor

        if cursor_pos >= self.num_windows:
            return None, cursor_pos

        remaining = (self.num_windows - 1 - cursor_pos) // self.stride + 1
        count = min(self._read_rows, remaining)
        if self.drop_last and count < self._read_rows:
            return None, cursor_pos

        indices = cursor_pos + self._seq_offsets[:count]
        next_cursor = cursor_pos + count * self.stride * self.world_size
        starts = self._valid_starts[indices] if self._valid_starts is not None else indices
        return starts, next_cursor

    def acquire_raw_u8(self) -> tuple[Tensor, int, int] | None:
        """Acquire next raw `uint8` host tensor `(raw_u8, num_bytes, slot_idx)`.

        Callers must pass `slot_idx` to `release_raw_slot()` after H2D copy / consumption.
        """
        if self._closed:
            raise ValueError("ByteWindowLoader is closed.")

        if self._ready_queue is not None:
            item = self._ready_queue.get()
            if item is None:
                return None
            if item.error is not None:
                raise item.error
            self._consumed_rng_state = item.rng_state
            self._rng.bit_generator.state = _clone_rng_state(item.rng_state)
            self._cursor_pos = item.cursor_pos
            self._step += 1
            self._bytes_seen += item.num_bytes
            return self._host_slots[item.slot_idx][: item.rows], item.num_bytes, item.slot_idx

        starts, next_cursor = self._sample_starts(self._rng, self._cursor_pos)
        if starts is None:
            return None

        rows = int(starts.shape[0])
        num_bytes = rows * self.window_chunk_len
        slot_idx = self._sync_slot_idx
        self._sync_slot_idx = (slot_idx + 1) % self._ring_size

        if self._slot_pending[slot_idx]:
            ev = self._ring_events[slot_idx]
            if ev is not None:
                ev.synchronize()
            self._slot_pending[slot_idx] = False

        self.corpus.read_windows(
            starts,
            self._read_cols,
            out=self._host_np_slots[slot_idx][:rows],
            col_offsets=self._col_offsets,
        )
        self._cursor_pos = next_cursor
        self._step += 1
        self._bytes_seen += num_bytes
        return self._host_slots[slot_idx][:rows], num_bytes, slot_idx

    def release_raw_slot(self, slot_idx: int, *, record_cuda_event: bool = False) -> None:
        """Release a raw host ring slot, optionally guarding async H2D DMA with a CUDA event."""
        if record_cuda_event and self._pin_memory and slot_idx < len(self._ring_events):
            ev = self._ring_events[slot_idx]
            if ev is not None:
                ev.record()
                self._slot_pending[slot_idx] = True
        if self._free_slots is not None:
            self._free_slots.put(slot_idx)

    def next_batch(self) -> ByteWindowBatch | None:
        """Fetch the next `(context, target)` batch, or `None` if a non-looping pass finished."""
        acquired = self.acquire_raw_u8()
        if acquired is None:
            return None

        raw_u8, num_bytes, slot_idx = acquired
        try:
            if self.device.type != "cpu":
                dev_u8 = raw_u8.to(self.device, non_blocking=self._pin_memory)
            else:
                dev_u8 = raw_u8
            if self.window_chunk_len > 1:
                windows_t = (
                    dev_u8.unfold(1, self.window_bytes, 1)
                    .reshape(num_bytes, self.window_bytes)
                    .to(dtype=torch.long)
                )
            else:
                windows_t = dev_u8.to(dtype=torch.long)
        finally:
            self.release_raw_slot(slot_idx, record_cuda_event=self._pin_memory)

        context = windows_t[:, : self.context_len]
        target = windows_t[:, self.context_len]
        return ByteWindowBatch(context=context, target=target, num_bytes=num_bytes)

    def __iter__(self) -> Iterator[ByteWindowBatch]:
        while True:
            batch = self.next_batch()
            if batch is None:
                return
            yield batch
