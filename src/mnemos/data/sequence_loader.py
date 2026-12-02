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

from collections.abc import Mapping
import contextlib
from dataclasses import dataclass
import math
import queue
import threading
from typing import TYPE_CHECKING

import numpy as np
import torch

from mnemos.config import SpecialByte
from mnemos.runtime import can_pin_host_bytes

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType
    from typing import Any

    from torch import Tensor

    from mnemos.data.loader import ShardCorpus

_PACKED_STATE_VERSION: int = 1
_BOS_ID: int = int(SpecialByte.BOS)  # 256


def build_varlen_numpy(
    reset_mask_np: np.ndarray, chunk_size: int
) -> tuple[np.ndarray, np.ndarray]:
    """Build FLA `cu_seqlens` and `chunk_indices` on CPU without CUDA stream syncs."""
    b, t = reset_mask_np.shape
    doc_starts = reset_mask_np.copy()
    doc_starts[:, 0] = True
    start_idx = np.flatnonzero(doc_starts.reshape(-1)).astype(np.int64)
    cu_seqlens = np.empty(start_idx.shape[0] + 1, dtype=np.int64)
    cu_seqlens[:-1] = start_idx
    cu_seqlens[-1] = b * t

    eff_chunk = chunk_size if chunk_size in (16, 32, 64) else 64
    lens = np.diff(cu_seqlens)
    chunk_counts = (lens + (eff_chunk - 1)) // eff_chunk
    total_chunks = int(chunk_counts.sum())
    seg_id = np.repeat(np.arange(chunk_counts.shape[0], dtype=np.int64), chunk_counts)
    seg_start = np.empty(chunk_counts.shape[0], dtype=np.int64)
    seg_start[0] = 0
    if chunk_counts.shape[0] > 1:
        np.cumsum(chunk_counts[:-1], out=seg_start[1:])
    intra_chunk_idx = np.arange(total_chunks, dtype=np.int64) - seg_start[seg_id]
    chunk_indices = np.ascontiguousarray(np.stack((seg_id, intra_chunk_idx), axis=1))
    return cu_seqlens, chunk_indices


@dataclass(frozen=True, slots=True)
class PackedSequenceBatch:
    """A packed batch of BOS-delimited byte sequences ready for Phase 2+ models."""

    input_ids: Tensor  # (B, T), torch.long in [0, 260)
    targets: Tensor  # (B, T), torch.long in [0, 260)
    reset_mask: Tensor  # (B, T), torch.bool; True at every BOS document boundary
    num_tokens: int  # B * T total sequence positions
    num_bytes: int  # Exact count of real UTF-8 byte targets (targets < 256)
    cu_seqlens: Tensor | None = None
    chunk_indices: Tensor | None = None


@dataclass(slots=True)
class _CursorSnapshot:
    step: int
    tokens_seen: int
    bytes_seen: int
    cursor_pos: int
    rng_state: dict[str, Any]


@dataclass(slots=True)
class _PrefetchItem:
    slot_idx: int
    rows: int
    num_tokens: int
    num_bytes: int
    snapshot: _CursorSnapshot | None
    n_cu: int = 0
    n_ci: int = 0
    error: BaseException | None = None


def _clone_rng_state(state: Mapping[str, Any]) -> dict[str, Any]:
    inner = state.get("state")
    cloned = dict(state)
    if isinstance(inner, Mapping):
        cloned["state"] = dict(inner)
    return cloned


class PackedSequenceLoader:
    """Zero-copy virtual BOS-interleaved sequence packer over `ShardCorpus`.

    Maps every document `d` of length `L_d` to `[BOS, b_0, ..., b_{L_d-1}]` in a virtual
    packed coordinate space (`packed_doc_offsets = doc_offsets + arange(N + 1)`) without
    duplicating a single byte on disk.

    Features:
      - O(1)-RAM PCG64 random sampling (`shuffle=True`) or exact 1-pass sequential eval (`shuffle=False`).
      - Pre-allocated `int16` pinned-host ring buffers overlapped with CUDA H2D DMA via events
        (`prefetch_batches=2`, 4x less PCIe bandwidth than `int64`).
      - Bit-exact `state_dict()` / `load_state_dict()` under both sync and async prefetching.
    """

    def __init__(
        self,
        corpus: ShardCorpus,
        *,
        batch_size: int = 64,
        seq_len: int = 1024,
        shuffle: bool = True,
        seed: int = 1337,
        loop: bool | None = None,
        drop_last: bool = False,
        prefetch_batches: int = 2,
        device: torch.device | str = "cpu",
        rank: int = 0,
        world_size: int = 1,
        chunk_size: int | None = None,
        stratified_max_bytes: int | None = None,
    ) -> None:
        if batch_size < 1:
            msg = f"batch_size must be >= 1, got {batch_size}."
            raise ValueError(msg)
        if seq_len < 1:
            msg = f"seq_len must be >= 1, got {seq_len}."
            raise ValueError(msg)
        if prefetch_batches < 0:
            msg = f"prefetch_batches must be >= 0, got {prefetch_batches}."
            raise ValueError(msg)
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}.")
        if corpus.total_docs < 1:
            msg = f"Corpus '{corpus.split}' contains 0 documents."
            raise ValueError(msg)
        if chunk_size is not None and chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1 when specified, got {chunk_size}.")
        eff_loop = shuffle if loop is None else loop
        if stratified_max_bytes is not None:
            if stratified_max_bytes < 1:
                raise ValueError(
                    f"stratified_max_bytes must be >= 1 when specified, got {stratified_max_bytes}."
                )
            if shuffle or eff_loop:
                raise ValueError("stratified_max_bytes requires shuffle=False and loop=False.")

        doc_offsets = corpus.doc_offsets
        packed_offsets = doc_offsets + np.arange(corpus.total_docs + 1, dtype=np.int64)
        total_packed = int(packed_offsets[-1])
        span = seq_len + 1
        num_starts = total_packed - seq_len
        if num_starts <= 0:
            msg = (
                f"Packed corpus '{corpus.split}' has only {total_packed} tokens; "
                f"need at least {span} tokens for seq_len={seq_len}."
            )
            raise ValueError(msg)

        self.corpus = corpus
        self.batch_size = batch_size
        self.seq_len = seq_len
        self.span = span
        self.shuffle = shuffle
        self.seed = seed
        self.loop = eff_loop
        self.drop_last = drop_last
        self.prefetch_batches = prefetch_batches
        self.device = torch.device(device)
        self.rank = rank
        self.world_size = world_size
        self.chunk_size = chunk_size
        self.stratified_max_bytes = stratified_max_bytes

        self._doc_offsets: np.ndarray = doc_offsets
        self._packed_offsets: np.ndarray = packed_offsets
        self._total_packed: int = total_packed
        self._num_starts: int = num_starts

        # Stratified window starts spanning 0%..100% of the split when evaluating with a byte cap
        self._stratified_starts: np.ndarray | None = None
        if stratified_max_bytes is not None and stratified_max_bytes < corpus.total_bytes:
            total_windows = (num_starts - 1) // seq_len + 1
            est_windows = math.ceil(
                (stratified_max_bytes / seq_len) * (total_packed / max(1, corpus.total_bytes))
            ) + 1
            target_windows = min(total_windows, max(1, est_windows))
            if target_windows < total_windows:
                win_ids = np.floor(
                    np.linspace(0, total_windows - 1, num=target_windows, endpoint=True)
                ).astype(np.int64)
                self._stratified_starts = win_ids * seq_len

        # Worker-side mutable cursor & RNG (advanced by producer)
        self._rng: np.random.Generator = (
            np.random.default_rng(np.random.SeedSequence([seed, rank]))
            if world_size > 1
            else np.random.default_rng(seed)
        )
        if self._stratified_starts is not None:
            self._cursor_pos = rank * batch_size
        elif world_size > 1 and not shuffle:
            self._cursor_pos: int = (
                (rank * batch_size * seq_len) % num_starts
                if self.loop
                else rank * batch_size * seq_len
            )
        else:
            self._cursor_pos = 0
        self._prod_step: int = 0
        self._prod_tokens: int = 0
        self._prod_bytes: int = 0

        # Consumer-committed snapshot (returned by state_dict -> bit-exact under async prefetch)
        self._committed = _CursorSnapshot(
            step=0,
            tokens_seen=0,
            bytes_seen=0,
            cursor_pos=self._cursor_pos,
            rng_state=_clone_rng_state(self._rng.bit_generator.state),
        )

        # Pre-allocated host ring buffers (pinned int16 on CUDA avoids per-step cudaHostAlloc)
        ring_size = (prefetch_batches + 2) if prefetch_batches > 0 else 2
        self._ring_size = ring_size
        max_tokens = batch_size * seq_len
        varlen_bytes_per_slot = ((max_tokens + 1) + (max_tokens * 2)) * 8 if chunk_size is not None else 0
        total_pin_bytes = ring_size * (batch_size * span * 2 + varlen_bytes_per_slot)
        want_pin = self.device.type == "cuda" and can_pin_host_bytes(total_pin_bytes)
        slots: list[Tensor] = []
        cu_slots: list[Tensor] = []
        ci_slots: list[Tensor] = []
        pin_ok = want_pin
        for _ in range(ring_size):
            t = torch.empty((batch_size, span), dtype=torch.int16)
            if pin_ok:
                try:
                    t = t.pin_memory()
                except RuntimeError:
                    pin_ok = False
            slots.append(t)
            if chunk_size is not None:
                cu = torch.empty((max_tokens + 1,), dtype=torch.int64)
                ci = torch.empty((max_tokens, 2), dtype=torch.int64)
                if pin_ok:
                    try:
                        cu = cu.pin_memory()
                        ci = ci.pin_memory()
                    except RuntimeError:
                        pin_ok = False
                cu_slots.append(cu)
                ci_slots.append(ci)
        self._pin_memory = pin_ok
        self._host_slots: tuple[Tensor, ...] = tuple(slots)
        self._host_np_slots: tuple[np.ndarray, ...] = tuple(t.numpy() for t in self._host_slots)
        self._cu_slots: tuple[Tensor, ...] | None = tuple(cu_slots) if chunk_size is not None else None
        self._ci_slots: tuple[Tensor, ...] | None = tuple(ci_slots) if chunk_size is not None else None
        self._cu_np_slots: tuple[np.ndarray, ...] | None = (
            tuple(t.numpy() for t in self._cu_slots) if self._cu_slots is not None else None
        )
        self._ci_np_slots: tuple[np.ndarray, ...] | None = (
            tuple(t.numpy() for t in self._ci_slots) if self._ci_slots is not None else None
        )
        self._ring_events: tuple[Any, ...] = tuple(
            torch.cuda.Event() if self._pin_memory else None for _ in range(ring_size)
        )
        self._slot_pending: list[bool] = [False] * ring_size
        self._sync_slot_idx: int = 0

        # Async prefetcher state
        self._free_slots: queue.Queue[int] | None = None
        self._queue: queue.Queue[_PrefetchItem | None] | None = None
        self._stop_event: threading.Event | None = None
        self._worker: threading.Thread | None = None
        self._closed = False

        if self.prefetch_batches > 0:
            self._start_prefetcher()

    @property
    def total_packed_tokens(self) -> int:
        return self._total_packed

    @property
    def step(self) -> int:
        return self._committed.step

    @property
    def tokens_seen(self) -> int:
        return self._committed.tokens_seen

    @property
    def bytes_seen(self) -> int:
        return self._committed.bytes_seen

    def _pack_batch(self, starts: np.ndarray, dest: np.ndarray) -> None:
        """Pack `starts.shape[0]` BOS-interleaved sequences directly into pre-allocated `dest`."""
        count = int(starts.shape[0])
        packed_offs = self._packed_offsets
        doc_offs = self._doc_offsets
        span = self.span
        corpus = self.corpus

        # Single vectorized searchsorted across all rows in the batch
        init_docs = np.searchsorted(packed_offs, starts, side="right") - 1

        for row_idx in range(count):
            pos = int(starts[row_idx])
            doc_idx = int(init_docs[row_idx])
            row_dest = dest[row_idx]
            written = 0
            remaining = span

            while remaining > 0:
                doc_packed_start = int(packed_offs[doc_idx])
                doc_packed_end = int(packed_offs[doc_idx + 1])

                if pos == doc_packed_start:
                    row_dest[written] = _BOS_ID
                    written += 1
                    pos += 1
                    remaining -= 1
                    if remaining == 0:
                        break

                avail_bytes = doc_packed_end - pos
                if avail_bytes > 0:
                    take = remaining if remaining < avail_bytes else avail_bytes
                    raw_start = int(doc_offs[doc_idx]) + (pos - doc_packed_start - 1)
                    corpus.copy_span(raw_start, take, row_dest[written : written + take])
                    written += take
                    pos += take
                    remaining -= take

                doc_idx += 1

    def _next_starts(self) -> np.ndarray | None:
        if self._stratified_starts is not None:
            total = int(self._stratified_starts.shape[0])
            if self._cursor_pos >= total:
                return None
            count = min(self.batch_size, total - self._cursor_pos)
            if self.drop_last and count < self.batch_size:
                return None
            starts = self._stratified_starts[self._cursor_pos : self._cursor_pos + count]
            self._cursor_pos += count * self.world_size
            return starts

        if self.shuffle:
            return self._rng.integers(0, self._num_starts, size=self.batch_size, dtype=np.int64)

        stride = self.seq_len
        if self.loop:
            offsets = np.arange(self.batch_size, dtype=np.int64) * stride
            starts = (self._cursor_pos + offsets) % self._num_starts
            self._cursor_pos = int(
                (self._cursor_pos + self.batch_size * stride * self.world_size) % self._num_starts
            )
            return starts

        if self._cursor_pos >= self._num_starts:
            return None

        remaining = (self._num_starts - 1 - self._cursor_pos) // stride + 1
        count = min(self.batch_size, remaining)
        if self.drop_last and count < self.batch_size:
            return None

        starts = self._cursor_pos + np.arange(count, dtype=np.int64) * stride
        self._cursor_pos += count * stride * self.world_size
        return starts

    def _fill_slot(self, slot_idx: int) -> _PrefetchItem | None:
        starts = self._next_starts()
        if starts is None:
            return None

        count = int(starts.shape[0])
        host_np = self._host_np_slots[slot_idx][:count]
        self._pack_batch(starts, host_np)

        num_tokens = count * self.seq_len
        num_bytes = int(np.count_nonzero(host_np[:, 1:] < _BOS_ID))
        n_cu = 0
        n_ci = 0
        if (
            self.chunk_size is not None
            and self._cu_np_slots is not None
            and self._ci_np_slots is not None
        ):
            cu_np, ci_np = build_varlen_numpy(host_np[:, :-1] == _BOS_ID, self.chunk_size)
            n_cu = int(cu_np.shape[0])
            n_ci = int(ci_np.shape[0])
            self._cu_np_slots[slot_idx][:n_cu] = cu_np
            self._ci_np_slots[slot_idx][:n_ci] = ci_np

        self._prod_step += 1
        self._prod_tokens += num_tokens
        self._prod_bytes += num_bytes

        snapshot = _CursorSnapshot(
            step=self._prod_step,
            tokens_seen=self._prod_tokens,
            bytes_seen=self._prod_bytes,
            cursor_pos=self._cursor_pos,
            rng_state=_clone_rng_state(self._rng.bit_generator.state),
        )
        return _PrefetchItem(
            slot_idx=slot_idx,
            rows=count,
            num_tokens=num_tokens,
            num_bytes=num_bytes,
            snapshot=snapshot,
            n_cu=n_cu,
            n_ci=n_ci,
        )

    def _release_slot(self, slot_idx: int, *, record_cuda_event: bool) -> None:
        if record_cuda_event and self._pin_memory and slot_idx < len(self._ring_events):
            ev = self._ring_events[slot_idx]
            if ev is not None:
                ev.record()
                self._slot_pending[slot_idx] = True
        if self._free_slots is not None:
            self._free_slots.put(slot_idx)

    def _finalize_slot(self, item: _PrefetchItem) -> PackedSequenceBatch:
        host_t = self._host_slots[item.slot_idx][: item.rows]
        cu_t: Tensor | None = None
        ci_t: Tensor | None = None
        try:
            if self.device.type != "cpu":
                dev_i16 = host_t.to(self.device, non_blocking=self._pin_memory)
                seq_t = dev_i16.to(dtype=torch.long)
                if self._cu_slots is not None and self._ci_slots is not None:
                    cu_t = self._cu_slots[item.slot_idx][: item.n_cu].to(
                        self.device, non_blocking=self._pin_memory
                    )
                    ci_t = self._ci_slots[item.slot_idx][: item.n_ci].to(
                        self.device, non_blocking=self._pin_memory
                    )
            else:
                seq_t = host_t.to(dtype=torch.long).clone()
                if self._cu_slots is not None and self._ci_slots is not None:
                    cu_t = self._cu_slots[item.slot_idx][: item.n_cu].clone()
                    ci_t = self._ci_slots[item.slot_idx][: item.n_ci].clone()
        finally:
            self._release_slot(item.slot_idx, record_cuda_event=self._pin_memory)

        return PackedSequenceBatch(
            input_ids=seq_t[:, :-1],
            targets=seq_t[:, 1:],
            reset_mask=seq_t[:, :-1] == _BOS_ID,
            num_tokens=item.num_tokens,
            num_bytes=item.num_bytes,
            cu_seqlens=cu_t,
            chunk_indices=ci_t,
        )

    def _start_prefetcher(self) -> None:
        if self.prefetch_batches <= 0 or self._closed:
            return
        self._stop_prefetcher()
        free_q: queue.Queue[int] = queue.Queue()
        for idx in range(self._ring_size):
            free_q.put(idx)
        ready_q: queue.Queue[_PrefetchItem | None] = queue.Queue(maxsize=self.prefetch_batches)
        stop_ev = threading.Event()
        self._free_slots = free_q
        self._queue = ready_q
        self._stop_event = stop_ev

        def _worker_loop() -> None:
            while not stop_ev.is_set():
                try:
                    slot_idx = free_q.get(timeout=0.05)
                except queue.Empty:
                    continue

                if stop_ev.is_set():
                    free_q.put(slot_idx)
                    return

                try:
                    if self._slot_pending[slot_idx]:
                        ev = self._ring_events[slot_idx]
                        if ev is not None:
                            ev.synchronize()
                        self._slot_pending[slot_idx] = False

                    item = self._fill_slot(slot_idx)
                    if item is None:
                        free_q.put(slot_idx)
                        while not stop_ev.is_set():
                            try:
                                ready_q.put(None, timeout=0.05)
                                break
                            except queue.Full:
                                continue
                        return
                except BaseException as exc:
                    free_q.put(slot_idx)
                    item = _PrefetchItem(
                        slot_idx=-1,
                        rows=0,
                        num_tokens=0,
                        num_bytes=0,
                        snapshot=None,
                        error=exc,
                    )

                while not stop_ev.is_set():
                    try:
                        ready_q.put(item, timeout=0.05)
                        break
                    except queue.Full:
                        continue
                if item.error is not None:
                    return

        self._worker = threading.Thread(
            target=_worker_loop,
            name=f"mnemos-pack-prefetch-{self.corpus.split}",
            daemon=True,
        )
        self._worker.start()

    def _stop_prefetcher(self) -> None:
        stop_ev = self._stop_event
        worker = self._worker
        ready_q = self._queue
        if stop_ev is not None:
            stop_ev.set()
        if ready_q is not None:
            with contextlib.suppress(queue.Empty):
                while True:
                    ready_q.get_nowait()
        if worker is not None and worker.is_alive():
            worker.join(timeout=2.0)
        self._worker = None
        self._queue = None
        self._free_slots = None
        self._stop_event = None
        for idx in range(self._ring_size):
            if self._slot_pending[idx] and idx < len(self._ring_events):
                ev = self._ring_events[idx]
                if ev is not None:
                    with contextlib.suppress(Exception):
                        ev.synchronize()
            self._slot_pending[idx] = False

    def next_batch(self) -> PackedSequenceBatch | None:
        """Fetch the next BOS-packed `(input_ids, targets, reset_mask)` batch, or `None` at EOF."""
        if self._closed:
            msg = f"PackedSequenceLoader('{self.corpus.split}') is closed."
            raise ValueError(msg)

        if self._queue is not None:
            item = self._queue.get()
            if item is None:
                return None
            if item.error is not None:
                raise item.error
            if item.snapshot is not None:
                self._committed = item.snapshot
            return self._finalize_slot(item)

        slot_idx = self._sync_slot_idx
        self._sync_slot_idx = (slot_idx + 1) % self._ring_size
        if self._slot_pending[slot_idx]:
            ev = self._ring_events[slot_idx]
            if ev is not None:
                ev.synchronize()
            self._slot_pending[slot_idx] = False

        item = self._fill_slot(slot_idx)
        if item is None:
            return None
        if item.snapshot is not None:
            self._committed = item.snapshot
        return self._finalize_slot(item)

    def state_dict(self) -> dict[str, Any]:
        """Serialize exact consumer-committed cursor & PCG64 state for bit-identical resume."""
        snap = self._committed
        return {
            "version": _PACKED_STATE_VERSION,
            "split": self.corpus.split,
            "step": snap.step,
            "tokens_seen": snap.tokens_seen,
            "bytes_seen": snap.bytes_seen,
            "cursor_pos": snap.cursor_pos,
            "seq_len": self.seq_len,
            "shuffle": self.shuffle,
            "rng_state": _clone_rng_state(snap.rng_state),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact loader state; safely restarts background prefetcher if enabled."""
        if state.get("version") != _PACKED_STATE_VERSION:
            msg = f"Unsupported PackedSequenceLoader state version: {state.get('version')!r}."
            raise ValueError(msg)
        if state.get("split") != self.corpus.split:
            msg = f"Loader state split {state.get('split')!r} != corpus split {self.corpus.split!r}."
            raise ValueError(msg)

        was_running = self._worker is not None
        if was_running:
            self._stop_prefetcher()

        self._prod_step = int(state["step"])
        self._prod_tokens = int(state["tokens_seen"])
        self._prod_bytes = int(state["bytes_seen"])
        self._cursor_pos = int(state["cursor_pos"])
        restored_rng = _clone_rng_state(state["rng_state"])
        self._rng.bit_generator.state = restored_rng
        self._committed = _CursorSnapshot(
            step=self._prod_step,
            tokens_seen=self._prod_tokens,
            bytes_seen=self._prod_bytes,
            cursor_pos=self._cursor_pos,
            rng_state=_clone_rng_state(restored_rng),
        )

        if was_running and not self._closed:
            self._start_prefetcher()

    def close(self) -> None:
        if not self._closed:
            self._stop_prefetcher()
            self._host_slots = ()
            self._host_np_slots = ()
            self._cu_slots = None
            self._ci_slots = None
            self._cu_np_slots = None
            self._ci_np_slots = None
            self._ring_events = ()
            self._closed = True

    def __enter__(self) -> PackedSequenceLoader:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __iter__(self) -> Iterator[PackedSequenceBatch]:
        while True:
            batch = self.next_batch()
            if batch is None:
                return
            yield batch
