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

import codecs
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
import numpy as np

from mnemos.config.constants import SpecialByte
from mnemos.infer.adapters import FlatLMAdapter
from mnemos.infer.sampling import SamplingConfig, sample_next_byte
from mnemos.runtime import make_prng_key

if TYPE_CHECKING:
    from collections.abc import Iterator

    from mnemos.infer.adapters import IncrementalByteModel
    from mnemos.ops.quote_automaton import QuoteAutomaton, QuoteCursor

_RECENT_WINDOW = 64


@dataclass(frozen=True, slots=True)
class GenerationStats:
    """Throughput and memory statistics recorded for one generation call."""

    prompt_bytes: int
    generated_bytes: int
    prefill_ms: float
    decode_ms: float
    bytes_per_sec: float
    ms_per_byte: float
    cache_bytes: int


class GenerationSession:
    """Stateful streaming UTF-8 byte decoder with stop-sequence and QuoteAutomaton support."""

    def __init__(
        self,
        adapter: IncrementalByteModel,
        *,
        sampling: SamplingConfig | None = None,
        seed: int = 1337,
        stop_text: str | None = None,
        quote_automaton: QuoteAutomaton | None = None,
    ) -> None:
        self.adapter = adapter
        self.sampling = SamplingConfig() if sampling is None else sampling
        self.key = make_prng_key(seed)
        self.stop_bytes = stop_text.encode("utf-8") if stop_text else b""
        self.quote_automaton = quote_automaton
        self.state: Any = None
        self.last_logits: Any = None
        self.last_stats: GenerationStats | None = None

        self._recent_bytes = np.zeros((_RECENT_WINDOW,), dtype=np.int32)
        self._recent_valid = np.zeros((_RECENT_WINDOW,), dtype=np.bool_)
        self._recent_ptr = 0
        self._base_allowed_np = np.zeros((adapter.vocab_size,), dtype=np.bool_)
        self._base_allowed_np[:256] = True
        if int(SpecialByte.EOS) < adapter.vocab_size:
            self._base_allowed_np[int(SpecialByte.EOS)] = True
        self._base_allowed_mask = jnp.asarray(self._base_allowed_np, dtype=jnp.bool_)

    def _record_recent(self, token_id: int) -> None:
        self._recent_bytes[self._recent_ptr] = token_id
        self._recent_valid[self._recent_ptr] = True
        self._recent_ptr = (self._recent_ptr + 1) % _RECENT_WINDOW

    def reset_history(self) -> None:
        """Clear recurrent state and repetition-penalty history."""
        self.state = None
        self.last_logits = None
        self._recent_bytes.fill(0)
        self._recent_valid.fill(False)
        self._recent_ptr = 0

    def generate_stream(
        self,
        prompt: str | bytes,
        *,
        max_bytes: int = 256,
        reset: bool = True,
    ) -> Iterator[str]:
        """Yield decoded UTF-8 text chunks incrementally while respecting stop/quote constraints."""
        prompt_bytes = prompt.encode("utf-8") if isinstance(prompt, str) else prompt
        if reset:
            self.reset_history()

        t_pre0 = time.perf_counter()
        if self.state is None:
            logits, state = self.adapter.prefill(list(prompt_bytes), reset=True)
            for b in prompt_bytes:
                self._record_recent(b)
        else:
            logits = self.last_logits
            state = self.state
            for b in prompt_bytes:
                logits, state = self.adapter.step(b, state, reset=False)
                self._record_recent(b)
        logits.block_until_ready()
        prefill_ms = (time.perf_counter() - t_pre0) * 1000.0

        cursor: QuoteCursor | None = None
        if self.quote_automaton is not None:
            cand = self.quote_automaton.cursor().advance_bytes(prompt_bytes)
            cursor = cand if cand.is_alive else self.quote_automaton.cursor()

        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        stop_len = len(self.stop_bytes)
        hold_back = max(0, stop_len - 1)
        pending = bytearray()
        generated_count = 0

        t_dec0 = time.perf_counter()
        use_fused = cursor is None and isinstance(self.adapter, FlatLMAdapter)
        if use_fused:
            assert isinstance(self.adapter, FlatLMAdapter)
            dev_recent_bytes = jnp.asarray(self._recent_bytes, dtype=jnp.int32)
            dev_recent_valid = jnp.asarray(self._recent_valid, dtype=jnp.bool_)
            dev_recent_ptr = jnp.asarray(self._recent_ptr, dtype=jnp.int32)
            allowed = self._base_allowed_mask

            def _dispatch_step(
                lg: Any,
                st: Any,
                ky: Any,
                rb: Any,
                rv: Any,
                rp: Any,
            ) -> tuple[Any, Any, Any, Any, Any, Any, Any]:
                return self.adapter.sample_and_step(  # type: ignore[union-attr]
                    lg,
                    st,
                    ky,
                    rb,
                    rv,
                    rp,
                    allowed_mask=allowed,
                    temperature=self.sampling.temperature,
                    top_k=self.sampling.top_k,
                    top_p=self.sampling.top_p,
                    min_p=self.sampling.min_p,
                    repetition_penalty=self.sampling.repetition_penalty,
                )

            if max_bytes > 0:
                cur_res = _dispatch_step(
                    logits,
                    state,
                    self.key,
                    dev_recent_bytes,
                    dev_recent_valid,
                    dev_recent_ptr,
                )
                for step_idx in range(max_bytes):
                    nxt_res = (
                        _dispatch_step(*cur_res[1:]) if (step_idx + 1 < max_bytes) else None
                    )
                    next_tok = int(cur_res[0])
                    if next_tok == int(SpecialByte.EOS) or next_tok >= 256:
                        break

                    generated_count += 1
                    logits, state, self.key, dev_recent_bytes, dev_recent_valid, dev_recent_ptr = (
                        cur_res[1:]
                    )

                    pending.append(next_tok)
                    if (
                        stop_len > 0
                        and len(pending) >= stop_len
                        and pending.endswith(self.stop_bytes)
                    ):
                        del pending[-stop_len:]
                        if pending:
                            chunk = decoder.decode(bytes(pending), final=False)
                            if chunk:
                                yield chunk
                        pending.clear()
                        break

                    if len(pending) > hold_back:
                        emit_len = len(pending) - hold_back
                        emit_bytes = bytes(pending[:emit_len])
                        del pending[:emit_len]
                        chunk = decoder.decode(emit_bytes, final=False)
                        if chunk:
                            yield chunk

                    assert nxt_res is not None or step_idx + 1 >= max_bytes
                    if nxt_res is not None:
                        cur_res = nxt_res

            self._recent_bytes[:] = np.asarray(dev_recent_bytes, dtype=np.int32)
            self._recent_valid[:] = np.asarray(dev_recent_valid, dtype=np.bool_)
            self._recent_ptr = int(dev_recent_ptr)
        else:
            for _ in range(max_bytes):
                if cursor is not None:
                    if not cursor.is_alive or not cursor.allowed_bytes():
                        break
                    allowed = cursor.allowed_mask(self.adapter.vocab_size)
                else:
                    allowed = self._base_allowed_mask

                next_tok_arr, self.key = sample_next_byte(
                    logits,
                    self.key,
                    temperature=self.sampling.temperature,
                    top_k=self.sampling.top_k,
                    top_p=self.sampling.top_p,
                    min_p=self.sampling.min_p,
                    repetition_penalty=self.sampling.repetition_penalty,
                    allowed_mask=allowed,
                    recent_bytes=jnp.asarray(self._recent_bytes, dtype=jnp.int32),
                    recent_valid=jnp.asarray(self._recent_valid, dtype=jnp.bool_),
                )
                next_tok = int(next_tok_arr)
                if next_tok == int(SpecialByte.EOS):
                    break
                if next_tok >= 256:
                    break

                generated_count += 1
                self._record_recent(next_tok)
                if cursor is not None:
                    cursor = cursor.advance(next_tok)

                pending.append(next_tok)
                logits, state = self.adapter.step(next_tok, state, reset=False)

                if stop_len > 0 and len(pending) >= stop_len and pending.endswith(self.stop_bytes):
                    del pending[-stop_len:]
                    if pending:
                        chunk = decoder.decode(bytes(pending), final=False)
                        if chunk:
                            yield chunk
                    pending.clear()
                    break

                if len(pending) > hold_back:
                    emit_len = len(pending) - hold_back
                    emit_bytes = bytes(pending[:emit_len])
                    del pending[:emit_len]
                    chunk = decoder.decode(emit_bytes, final=False)
                    if chunk:
                        yield chunk

        if pending:
            chunk = decoder.decode(bytes(pending), final=False)
            if chunk:
                yield chunk
        tail = decoder.decode(b"", final=True)
        if tail:
            yield tail

        decode_s = max(time.perf_counter() - t_dec0, 1e-9)
        decode_ms = decode_s * 1000.0
        self.state = state
        self.last_logits = logits
        cache_bytes = self.adapter.state_memory_bytes(state)
        self.last_stats = GenerationStats(
            prompt_bytes=len(prompt_bytes),
            generated_bytes=generated_count,
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            bytes_per_sec=float(generated_count) / decode_s,
            ms_per_byte=decode_ms / max(1, generated_count),
            cache_bytes=cache_bytes,
        )

    def generate(
        self,
        prompt: str | bytes,
        *,
        max_bytes: int = 256,
        reset: bool = True,
    ) -> tuple[str, GenerationStats]:
        """Run complete generation synchronously returning ``(text, GenerationStats)``."""
        text = "".join(self.generate_stream(prompt, max_bytes=max_bytes, reset=reset))
        assert self.last_stats is not None
        return text, self.last_stats
