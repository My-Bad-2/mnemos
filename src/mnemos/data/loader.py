"""
Copyright [2026] [Yash Verms]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from mnemos.data.sharding import read_shard_index

if TYPE_CHECKING:
    from collections.abc import Iterator
    from typing import Any

    from torch import Tensor

    from mnemos.data.sharding import SplitName

_LOADER_STATE_VERSION: int = 1

@dataclass(frozen=True, slots=True)
class ByteWindowBatch:
    """A single batch of `(context, target)` byte windows ready for model forward/loss."""

    context: Tensor # (B, context_len), torch.long in [0, 255]
    target: Tensor # (B,), torch.long in [0, 255]
    num_bytes: int # Exact target byte count in this batch (== B)


class ShardCorpus:

    __slots__ = (
        "_cum_bytes",
        "_offsets",
        "_shard_paths",
        "_shards",
        "_split",
        "_total_bytes",
        "_total_docs",
    )

    def __init__(self, shard_dir: Path | str, split : SplitName = "train") -> None:
        root = Path(shard_dir)
        idx_paths = sorted(root.glob(f"{split}_*.idx"))
        if not idx_paths:
            raise FileNotFoundError(f"No shard index files matching '{split}_*.idx' found in {root}.")

        shards: list[np.ndarray] = []
        offsets_list: list[np.ndarray] = []
        cum_bytes = [0]
        total_docs = 0

        for idx_path in idx_paths:
            header, doc_offsets = read_shard_index(idx_path, verify_bin=True)
            bin_path = idx_path.with_suffix(".bin")
            raw_mmap = np.memmap(bin_path, dtype=np.uint8, mode="r", shape=(header.total_bytes,))
            shards.append(raw_mmap)
            offsets_list.append(doc_offsets)
            cum_bytes.append(cum_bytes[-1] + header.total_bytes)
            total_docs += header.num_docs

        self._split: SplitName = split
        self._shard_paths: tuple[Path, ...] = tuple(p.with_suffix(".bin") for p in idx_paths)
        self._shards: tuple[np.ndarray, ...] = tuple(shards)
        self._offsets: tuple[np.ndarray, ...] = tuple(offsets_list)
        self._cum_bytes: np.ndarray = np.asarray(cum_bytes, dtype=np.int64)
        self._total_bytes: int = cum_bytes[-1]
        self._total_docs: int = total_docs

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

    def iter_shard_arrays(self) -> Iterator[np.ndarray]:
        """Yield zero-copy `uint8` memmap arrays for each shard (ideal for single-pass Bigram/eval)."""
        yield from self._shards

    def _read_spanning_window(self, global_start: int, window_bytes: int, dest: np.ndarray) -> None:
        """Stitch a rare window that crosses one or more shard boundaries."""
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
        starts = np.asarray(start_positions, dtype=np.int64)
        batch_size = starts.shape[0]
        max_start = self._total_bytes - window_bytes
        if max_start < 0:
            msg = f"Corpus ({self._total_bytes} bytes) is smaller than window_bytes ({window_bytes})."
            raise ValueError(msg)
        if batch_size == 0:
            return np.empty((0, window_bytes), dtype=np.uint8)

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

        for shard_idx in np.unique(shard_ids):
            s_idx = int(shard_idx)
            shard = self._shards[s_idx]
            shard_len = shard.shape[0]
            rows = np.flatnonzero(shard_ids == s_idx)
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


class ByteWindowLoader:
    """O(1)-RAM, zero-copy memmap window loader with bit-exact checkpointable cursor & RNG state.

    - `shuffle=True`: PCG64 random-access window sampling (0-byte index overhead for arbitrary corpora).
    - `shuffle=False`: Deterministic sequential pass with optional `loop=False` for exact 1-pass eval.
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
            device: torch.device | str = "cpu",
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if context_len < 1:
            raise ValueError(f"context_len must be >= 1, got {context_len}.")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}.")

        window_bytes = context_len + 1
        num_windows = corpus.total_bytes - context_len
        if num_windows <= 0:
            raise ValueError(f"Corpus '{corpus.split}' has only {corpus.total_bytes} bytes; need at least {window_bytes} bytes for context_len={context_len}.")

        self.corpus = corpus
        self.batch_size = batch_size
        self.context_len = context_len
        self.window_bytes = window_bytes
        self.num_windows = num_windows
        self.shuffle = shuffle
        self.seed = seed
        self.stride = stride
        self.loop = shuffle if loop is None else loop
        self.drop_last = drop_last
        self.device = torch.device(device)
        self._pin_memory = self.device.type == "cuda"

        self._rng: np.random.Generator = np.random.default_rng(seed)
        self._cursor_pos: int = 0
        self._step: int = 0
        self._bytes_seen: int = 0

        # Reusable scratch buffers (zero per-step NumPy allocation; safe because uint8->int64 copies)
        self._col_offsets: np.ndarray = np.arange(window_bytes, dtype=np.int64)
        self._scratch_buf: np.ndarray = np.empty((batch_size, window_bytes), dtype=np.uint8)
        self._seq_offsets: np.ndarray = np.arange(batch_size, dtype=np.int64) * stride

    @property
    def step(self) -> int:
        return self._step

    @property
    def bytes_seen(self) -> int:
        return self._bytes_seen

    def reset(self) -> None:
        """Reset cursor, step counter, and RNG back to initial seed state."""
        self._rng = np.random.default_rng(self.seed)
        self._cursor_pos = 0
        self._step = 0
        self._bytes_seen = 0

    def state_dict(self) -> dict[str, Any]:
        """Serialize exact loader state (PCG64 bit-generator + cursor) for bit-identical resume."""
        return {
            "version": _LOADER_STATE_VERSION,
            "split": self.corpus.split,
            "step": self._step,
            "bytes_seen": self._bytes_seen,
            "cursor_pos": self._cursor_pos,
            "shuffle": self.shuffle,
            "stride": self.stride,
            "rng_state": self._rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact loader state; raises on version or split mismatch."""
        if state.get("version") != _LOADER_STATE_VERSION:
            raise ValueError(f"Unsupported loader state version: {state.get('version')!r}.")
        if state.get("split") != self.corpus.split:
            raise ValueError(f"Loader state split {state.get('split')!r} != corpus split {self.corpus.split!r}.")

        self._step = int(state["step"])
        self._bytes_seen = int(state["bytes_seen"])
        self._cursor_pos = int(state["cursor_pos"])
        self._rng.bit_generator.state = state["rng_state"]

    def _next_starts(self) -> np.ndarray | None:
        if self.shuffle:
            return self._rng.integers(0, self.num_windows, size=self.batch_size, dtype=np.int64)

        if self.loop:
            starts = (self._cursor_pos + self._seq_offsets) % self.num_windows
            self._cursor_pos = int((self._cursor_pos + self.batch_size * self.stride) % self.num_windows)
            return starts

        if self._cursor_pos >= self.num_windows:
            return None

        remaining = (self.num_windows - 1 - self._cursor_pos) // self.stride + 1
        count = min(self.batch_size, remaining)
        if self.drop_last and count < self.batch_size:
            return None

        starts = self._cursor_pos + self._seq_offsets[:count]
        self._cursor_pos += count * self.stride
        return starts

    def next_batch(self) -> ByteWindowBatch | None:
        """Fetch the next `(context, target)` batch, or `None` if a non-looping pass finished."""
        starts = self._next_starts()
        if starts is None:
            return None

        count = int(starts.shape[0])
        out_buf = self._scratch_buf if count == self.batch_size else None
        raw_windows = self.corpus.read_windows(
            starts,
            self.window_bytes,
            out=out_buf,
            col_offsets=self._col_offsets,
        )

        # Convert u8 -> i64 (allocates independent tensor; safe with reused _scratch_buf)
        windows_t = torch.from_numpy(raw_windows).to(dtype=torch.long)
        if self._pin_memory:
            windows_t = windows_t.pin_memory().to(self.device, non_blocking=True)
        elif self.device.type != "cpu":
            windows_t = windows_t.to(self.device)

        context = windows_t[:, : self.context_len]
        target = windows_t[:, self.context_len]

        self._step += 1
        self._bytes_seen += count
        return ByteWindowBatch(context=context, target=target, num_bytes=count)

    def __iter__(self) -> Iterator[ByteWindowBatch]:
        while True:
            batch = self.next_batch()
            if batch is None:
                return
            yield batch