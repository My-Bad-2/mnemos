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

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mnemos.config import VOCAB_SIZE

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

DEFAULT_CLOSE_BYTES: tuple[int, ...] = (ord('"'),)


class QuoteAutomaton:
    """Linear-time byte-level Suffix Automaton for exact-by-construction quoting."""

    __slots__ = ("_last", "_length", "_link", "_source_count", "_total_bytes", "_trans")

    def __init__(self, source: bytes | bytearray | memoryview | str | None = None) -> None:
        self._length: list[int] = [0]
        self._link: list[int] = [-1]
        self._trans: list[dict[int, int]] = [{}]
        self._last: int = 0
        self._source_count: int = 0
        self._total_bytes: int = 0
        if source is not None:
            self.add_source(source)

    @property
    def num_states(self) -> int:
        return len(self._length)

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def _validate_state(self, state: int) -> None:
        if state < 0 or state >= len(self._trans):
            raise IndexError(f"Automaton state {state} out of range [0, {len(self._trans)}).")

    def _append_symbol(self, symbol: int) -> None:
        length = self._length
        link = self._link
        trans = self._trans

        cur = len(length)
        length.append(length[self._last] + 1)
        link.append(0)
        trans.append({})

        p = self._last
        while p != -1 and symbol not in trans[p]:
            trans[p][symbol] = cur
            p = link[p]

        if p == -1:
            link[cur] = 0
        else:
            q = trans[p][symbol]
            if length[p] + 1 == length[q]:
                link[cur] = q
            else:
                clone = len(length)
                length.append(length[p] + 1)
                link.append(link[q])
                trans.append(trans[q].copy())
                while p != -1 and trans[p].get(symbol) == q:
                    trans[p][symbol] = clone
                    p = link[p]
                link[q] = clone
                link[cur] = clone

        self._last = cur

    def add_source(self, source: bytes | bytearray | memoryview | str) -> None:
        """Index a new source document in O(len(source)) time without allowing cross-source quotes."""
        raw = source.encode("utf-8") if isinstance(source, str) else bytes(source)
        if not raw:
            return
        if self._source_count > 0:
            # Unique negative sentinel prevents bridging the end of one source to the start of the next
            self._append_symbol(-self._source_count)
        self._source_count += 1
        self._total_bytes += len(raw)
        for byte in raw:
            self._append_symbol(byte)

    def accepts(self, candidate: bytes | bytearray | memoryview | str) -> bool:
        """Return True iff `candidate` occurs verbatim as a contiguous byte span in any source."""
        raw = candidate.encode("utf-8") if isinstance(candidate, str) else bytes(candidate)
        trans = self._trans
        state = 0
        for byte in raw:
            nxt = trans[state].get(byte)
            if nxt is None:
                return False
            state = nxt
        return True

    def next_state(self, state: int, byte: int) -> int | None:
        """Advance one byte in O(1); returns None if `byte` cannot continue a verbatim quote."""
        self._validate_state(state)
        if byte < 0 or byte > 255:
            return None
        return self._trans[state].get(byte)

    def allowed_bytes(
        self,
        state: int,
        *,
        close_bytes: Iterable[int] = DEFAULT_CLOSE_BYTES,
        vocab_size: int = VOCAB_SIZE,
    ) -> list[int]:
        """Return deduplicated valid next byte IDs from `state`, including closing quote byte(s)."""
        self._validate_state(state)
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}.")

        trans = self._trans[state]
        allowed = [b for b in trans if 0 <= b < min(256, vocab_size)]
        seen = set(allowed)
        for cb in close_bytes:
            if 0 <= cb < vocab_size and cb not in seen:
                seen.add(cb)
                allowed.append(cb)
        return allowed

    def allowed_mask(
        self,
        state: int,
        *,
        vocab_size: int = VOCAB_SIZE,
        close_bytes: Iterable[int] = DEFAULT_CLOSE_BYTES,
        device: torch.device | None = None,
    ) -> Tensor:
        """Return a boolean `(vocab_size,)` mask of valid next bytes at `state`."""
        valid = self.allowed_bytes(state, close_bytes=close_bytes, vocab_size=vocab_size)
        mask = torch.zeros(vocab_size, dtype=torch.bool)
        if valid:
            mask[valid] = True
        return mask if device is None else mask.to(device=device)

    def cursor(
        self,
        *,
        close_bytes: tuple[int, ...] = DEFAULT_CLOSE_BYTES,
        close_precedence: bool = True,
    ) -> QuoteCursor:
        """Create a lightweight per-stream cursor starting at the root state."""
        return QuoteCursor(
            automaton=self,
            close_bytes=close_bytes,
            close_precedence=close_precedence,
        )


@dataclass(slots=True)
class QuoteCursor:
    """Per-stream O(1) decoding cursor enforcing exact quotes on next-byte logits."""

    automaton: QuoteAutomaton
    close_bytes: tuple[int, ...] = DEFAULT_CLOSE_BYTES
    close_precedence: bool = True
    state: int = 0
    closed: bool = False

    def reset(self) -> None:
        self.state = 0
        self.closed = False

    def step(self, byte: int) -> bool:
        """Consume one emitted byte; returns True if valid (or closing quote), False otherwise."""
        if self.closed:
            return False
        if self.close_precedence and byte in self.close_bytes:
            self.closed = True
            return True
        nxt = self.automaton.next_state(self.state, byte)
        if nxt is not None:
            self.state = nxt
            return True
        if not self.close_precedence and byte in self.close_bytes:
            self.closed = True
            return True
        return False

    def apply_logit_mask(self, logits: Tensor) -> Tensor:
        """Mask forbidden next-byte logits to `-inf` (expects 1-D `(V,)` logits)."""
        if logits.ndim != 1:
            msg = f"Expected 1-D logits (V,), got {tuple(logits.shape)}."
            raise ValueError(msg)

        if self.closed:
            return logits

        mask = self.automaton.allowed_mask(
            self.state,
            vocab_size=logits.shape[0],
            close_bytes=self.close_bytes,
            device=logits.device,
        )
        if not bool(mask.any()):
            raise ValueError("QuoteCursor has no valid next bytes (empty allowed mask).")
        return torch.where(mask, logits, float("-inf"))
