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

import jax.numpy as jnp
import numpy as np

from mnemos.config.constants import VOCAB_SIZE

if TYPE_CHECKING:
    from collections.abc import Sequence

    import jax


class _SAMState:
    __slots__ = ("length", "link", "transitions")

    def __init__(self, length: int = 0, link: int = -1) -> None:
        self.length: int = length
        self.link: int = link
        self.transitions: dict[int, int] = {}


def _to_bytes(source: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(source, str):
        return source.encode("utf-8")
    return bytes(source)


class QuoteCursor:
    """Immutable cursor over a ``QuoteAutomaton`` emitting allowed next-byte masks."""

    __slots__ = ("_automaton", "_state")

    def __init__(self, automaton: QuoteAutomaton, state: int = 0) -> None:
        self._automaton = automaton
        self._state = state

    @property
    def is_alive(self) -> bool:
        """Whether the cursor currently resides in a valid substring state."""
        return self._state >= 0

    def can_advance(self, byte: int) -> bool:
        """Return True iff raw byte ``0 <= byte <= 255`` continues a valid source substring."""
        if self._state < 0 or not (0 <= byte <= 255):
            return False
        return byte in self._automaton._states[self._state].transitions

    def advance(self, byte: int) -> QuoteCursor:
        """Return a new cursor advanced by ``byte`` (or a dead cursor if invalid)."""
        if self._state < 0 or not (0 <= byte <= 255):
            return QuoteCursor(self._automaton, -1)
        next_state = self._automaton._states[self._state].transitions.get(byte, -1)
        return QuoteCursor(self._automaton, next_state)

    def advance_bytes(self, seq: bytes | bytearray | memoryview | str) -> QuoteCursor:
        """Advance across an entire byte sequence."""
        cursor = self
        for byte in _to_bytes(seq):
            cursor = cursor.advance(byte)
            if not cursor.is_alive:
                break
        return cursor

    def allowed_bytes(self) -> frozenset[int]:
        """Return the set of raw bytes ``0..255`` permitted at the current cursor state."""
        if self._state < 0:
            return frozenset()
        transitions = self._automaton._states[self._state].transitions
        return frozenset(sym for sym in transitions if 0 <= sym <= 255)

    def allowed_mask(
        self,
        vocab_size: int = VOCAB_SIZE,
        *,
        allow_special: Sequence[int] = (),
    ) -> jax.Array:
        """Return a JAX boolean mask of shape ``(vocab_size,)`` for constrained decoding."""
        mask = np.zeros((vocab_size,), dtype=np.bool_)
        for sym in self.allowed_bytes():
            if sym < vocab_size:
                mask[sym] = True
        for special_id in allow_special:
            if 0 <= special_id < vocab_size:
                mask[special_id] = True
        return jnp.asarray(mask, dtype=jnp.bool_)


class QuoteAutomaton:
    """Linear-time Suffix Automaton over multiple sources with negative-sentinel isolation."""

    def __init__(self, sources: Sequence[bytes | bytearray | memoryview | str]) -> None:
        self._states: list[_SAMState] = [_SAMState(length=0, link=-1)]
        self._last: int = 0
        self._num_sources: int = len(sources)

        for idx, raw_src in enumerate(sources):
            src_bytes = _to_bytes(raw_src)
            for byte in src_bytes:
                self._extend(byte)
            # Negative sentinel per document prevents bridging across distinct sources.
            self._extend(-1 - idx)

    @classmethod
    def from_sources(
        cls,
        sources: Sequence[bytes | bytearray | memoryview | str],
    ) -> QuoteAutomaton:
        """Construct a ``QuoteAutomaton`` from a sequence of byte/text sources."""
        return cls(sources)

    @property
    def num_states(self) -> int:
        """Total number of suffix-automaton states."""
        return len(self._states)

    @property
    def num_sources(self) -> int:
        """Number of isolated source documents indexed."""
        return self._num_sources

    def _extend(self, symbol: int) -> None:
        cur = len(self._states)
        self._states.append(_SAMState(length=self._states[self._last].length + 1))
        p = self._last

        while p != -1 and symbol not in self._states[p].transitions:
            self._states[p].transitions[symbol] = cur
            p = self._states[p].link

        if p == -1:
            self._states[cur].link = 0
        else:
            q = self._states[p].transitions[symbol]
            if self._states[p].length + 1 == self._states[q].length:
                self._states[cur].link = q
            else:
                clone = len(self._states)
                cloned = _SAMState(
                    length=self._states[p].length + 1,
                    link=self._states[q].link,
                )
                cloned.transitions = self._states[q].transitions.copy()
                self._states.append(cloned)
                while p != -1 and self._states[p].transitions.get(symbol) == q:
                    self._states[p].transitions[symbol] = clone
                    p = self._states[p].link
                self._states[q].link = clone
                self._states[cur].link = clone
        self._last = cur

    def cursor(self) -> QuoteCursor:
        """Return a fresh cursor at the automaton root state."""
        return QuoteCursor(self, 0)

    def contains(self, substring: bytes | bytearray | memoryview | str) -> bool:
        """Return True iff ``substring`` occurs contiguously inside a single source."""
        return self.cursor().advance_bytes(substring).is_alive


def apply_quote_mask(logits: jax.Array, mask: jax.Array) -> jax.Array:
    """Mask forbidden next-byte logits to ``-inf`` while preserving allowed logits."""
    return jnp.where(mask, logits, jnp.asarray(-jnp.inf, dtype=logits.dtype))
