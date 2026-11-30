from __future__ import annotations

import numpy as np
import pytest
import torch
from hypothesis import given, settings, strategies as st

from mnemos.config import VOCAB_SIZE
from mnemos.ops import QuoteAutomaton


@pytest.mark.halu
def test_halu_gate_100_random_sources_and_10000_non_substrings() -> None:
    """
    - Accepts every substring of 100 random sources.
    - Rejects 10,000 random non-substrings.
    """
    rng = np.random.default_rng(2026)

    # Exhaustive substring acceptance across 100 random sources (lengths 8..40)
    for _ in range(100):
        src_len = int(rng.integers(8, 41))
        # Small alphabet (6 symbols) stresses SAM clone/split paths heavily
        src = bytes(rng.integers(ord("a"), ord("g"), size=src_len, dtype=np.uint8).tolist())
        sam = QuoteAutomaton(src)

        # SAM linear state bound: at most max(1, 2*N - 1) states
        assert sam.num_states <= max(1, 2 * src_len - 1)
        assert sam.accepts(b"")

        for i in range(src_len):
            for j in range(i + 1, src_len + 1):
                assert sam.accepts(src[i:j])

    # Reject 10,000 verified non-substrings against a 2 KB random source
    big_src = bytes(rng.integers(32, 127, size=2048, dtype=np.uint8).tolist())
    big_sam = QuoteAutomaton(big_src)

    rejected = 0
    while rejected < 10_000:
        q_len = int(rng.integers(2, 24))
        cand = bytes(rng.integers(32, 127, size=q_len, dtype=np.uint8).tolist())
        if cand in big_src:
            continue
        assert not big_sam.accepts(cand)
        rejected += 1


@pytest.mark.halu
@given(src=st.binary(min_size=0, max_size=64))
@settings(max_examples=100)
def test_quote_automaton_hypothesis_roundtrip(src: bytes) -> None:
    sam = QuoteAutomaton(src)
    assert sam.accepts(b"")
    if src:
        mid = len(src) // 2
        assert sam.accepts(src)
        assert sam.accepts(src[:mid])
        assert sam.accepts(src[mid:])
        # Guaranteed non-substring: length > len(src)
        assert not sam.accepts(src + b"x")


@pytest.mark.halu
def test_multi_source_isolation_blocks_cross_document_quotes() -> None:
    sam = QuoteAutomaton()
    sam.add_source("Alpha beta gamma.")
    sam.add_source("Delta epsilon zeta.")

    assert sam.accepts("beta gamma.")
    assert sam.accepts("Delta epsilon")
    # Bridging end of doc 1 into start of doc 2 must be rejected
    assert not sam.accepts("gamma.Delta")
    assert not sam.accepts(".Delta")


@pytest.mark.halu
def test_quote_cursor_logit_masking_and_closing_quote() -> None:
    sam = QuoteAutomaton("exact quote")
    cursor = sam.cursor(close_bytes=(ord('"'),))

    logits = torch.zeros(VOCAB_SIZE, dtype=torch.float32)

    # Step through "exact"
    for byte in b"exact":
        masked = cursor.apply_logit_mask(logits)
        assert torch.isfinite(masked[byte])
        assert torch.isfinite(masked[ord('"')])  # closing quote always allowed
        assert torch.isneginf(masked[ord("z")])  # 'z' never appears in source
        assert cursor.step(byte) is True

    # At "exact", only ' ' (continue) and '"' (close) are valid
    masked_after = cursor.apply_logit_mask(logits)
    assert torch.isfinite(masked_after[ord(" ")])
    assert torch.isfinite(masked_after[ord('"')])
    assert torch.isneginf(masked_after[ord("e")])

    # Closing the quote transitions cursor to closed state
    assert cursor.step(ord('"')) is True
    assert cursor.closed is True
    assert cursor.step(ord(" ")) is False

    # Resetting re-arms the cursor cleanly
    cursor.reset()
    assert cursor.closed is False
    assert cursor.step(ord("q")) is True
