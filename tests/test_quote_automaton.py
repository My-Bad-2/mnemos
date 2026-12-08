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

import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.config import VOCAB_SIZE, SpecialByte
from mnemos.ops.quote_automaton import QuoteAutomaton, apply_quote_mask


@pytest.mark.halu
def test_quote_automaton_100_docs_10000_non_substrings() -> None:
    rng = np.random.default_rng(2026)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789 ", dtype=np.uint8)
    docs: list[bytes] = []
    for _ in range(100):
        length = int(rng.integers(40, 100))
        docs.append(bytes(rng.choice(alphabet, size=length, replace=True).tolist()))

    sam = QuoteAutomaton.from_sources(docs)
    assert sam.num_sources == 100
    assert sam.num_states > 0

    for doc in docs:
        for _ in range(5):
            start = int(rng.integers(0, len(doc) - 10))
            end = int(rng.integers(start + 1, len(doc) + 1))
            assert sam.contains(doc[start:end])

    rejected = 0
    while rejected < 10_000:
        cand = bytes(rng.integers(0, 256, size=10, dtype=np.uint8).tolist())
        if any(cand in doc for doc in docs):
            continue
        assert not sam.contains(cand)
        rejected += 1


@pytest.mark.halu
def test_quote_automaton_cross_source_isolation_and_mask() -> None:
    sam = QuoteAutomaton(["alpha_beta", "gamma_delta"])
    assert sam.contains("alpha_beta")
    assert sam.contains("gamma_delta")
    assert not sam.contains("betagamma")
    assert not sam.contains("a_g")

    cursor = sam.cursor().advance_bytes("alpha_")
    assert cursor.is_alive
    assert cursor.can_advance(ord("b"))
    assert not cursor.can_advance(ord("g"))
    assert cursor.allowed_bytes() == frozenset({ord("b")})

    mask = cursor.allowed_mask(VOCAB_SIZE, allow_special=(int(SpecialByte.EOS),))
    assert mask.shape == (VOCAB_SIZE,)
    assert mask.dtype == jnp.bool_
    assert bool(mask[ord("b")]) is True
    assert bool(mask[int(SpecialByte.EOS)]) is True
    assert bool(mask[ord("g")]) is False

    logits = jnp.zeros((VOCAB_SIZE,), dtype=jnp.float32)
    masked = apply_quote_mask(logits, mask)
    assert float(masked[ord("b")]) == 0.0
    assert float(masked[int(SpecialByte.EOS)]) == 0.0
    assert jnp.isneginf(masked[ord("g")])

    dead = cursor.advance(ord("g"))
    assert not dead.is_alive
    assert dead.allowed_bytes() == frozenset()
