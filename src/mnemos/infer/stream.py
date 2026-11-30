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
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from mnemos.config import SpecialByte
from mnemos.infer.sampling import GenerationConfig, sample_next_byte

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from torch import Tensor

    from mnemos.infer.adapters import IncrementalByteModel


@dataclass(slots=True)
class GenerationSession:
    """Persistent incremental state carried across interactive REPL turns (O(1) RAM)."""

    state: Any = None
    last_logits: Tensor | None = None
    seen_bytes: set[int] = field(default_factory=set)


def _advance_prompt(
    model: IncrementalByteModel,
    prompt_ids: list[int],
    session: GenerationSession | None,
) -> tuple[Tensor, Any]:
    """Prefill a fresh session or advance an existing session byte-by-byte."""
    if session is None or session.state is None or session.last_logits is None:
        prompt_t = torch.tensor(prompt_ids, device=model.device, dtype=torch.long)
        return model.prefill(prompt_t)

    logits = session.last_logits
    state = session.state
    for byte_val in prompt_ids:
        b_t = torch.tensor([byte_val], device=model.device, dtype=torch.long)
        logits, state = model.step(b_t, state)
    return logits, state


class ByteGenerator:
    """Streaming tokenizer-free UTF-8 generator with exact stop matching and incremental state."""

    def __init__(self, model: IncrementalByteModel) -> None:
        self.model = model

    def _make_torch_generator(self, seed: int | None) -> torch.Generator | None:
        if seed is None:
            return None
        gen_dev = "cpu" if self.model.device.type == "tpu" else str(self.model.device)
        gen = torch.Generator(device=gen_dev)
        gen.manual_seed(seed)
        return gen

    def _iter_generated_bytes(
        self,
        prompt_bytes: bytes,
        cfg: GenerationConfig,
        *,
        stop_check: Callable[[], bool] | None = None,
        session: GenerationSession | None = None,
    ) -> Iterator[tuple[int, bytes | None]]:
        """Yield `(byte_val, matched_stop)` until `max_bytes`, `--stop`, `EOS`, or interrupt."""
        prompt_ids = list(prompt_bytes)
        if session is not None:
            session.seen_bytes.update(prompt_ids)
            seen = session.seen_bytes
        else:
            seen = set(prompt_ids)

        logits, state = _advance_prompt(self.model, prompt_ids, session)
        if session is not None:
            session.state = state
            session.last_logits = logits

        if cfg.max_bytes == 0:
            return

        rng = self._make_torch_generator(cfg.seed)
        max_stop_len = max((len(seq) for seq in cfg.stop_sequences), default=0)
        tail_buf = bytearray()

        generated = 0
        while cfg.max_bytes is None or generated < cfg.max_bytes:
            if stop_check is not None and stop_check():
                break

            next_id = sample_next_byte(
                logits,
                temperature=cfg.temperature,
                top_k=cfg.top_k,
                top_p=cfg.top_p,
                min_p=cfg.min_p,
                repetition_penalty=cfg.repetition_penalty,
                history_ids=seen if cfg.repetition_penalty != 1.0 else None,
                generator=rng,
            )

            if self.model.vocab_size > 256 and next_id == int(SpecialByte.EOS):
                break
            if not (0 <= next_id < 256):
                break

            generated += 1
            seen.add(next_id)
            matched_stop: bytes | None = None
            if max_stop_len > 0:
                tail_buf.append(next_id)
                if len(tail_buf) > max_stop_len:
                    del tail_buf[: len(tail_buf) - max_stop_len]
                matched_stop = next(
                    (seq for seq in cfg.stop_sequences if tail_buf.endswith(seq)),
                    None,
                )

            next_t = torch.tensor([next_id], device=self.model.device, dtype=torch.long)
            logits, state = self.model.step(next_t, state)
            if session is not None:
                session.state = state
                session.last_logits = logits

            yield next_id, matched_stop
            if matched_stop is not None:
                return

    def generate_stream(
        self,
        prompt_bytes: bytes,
        config: GenerationConfig | None = None,
        *,
        stop_check: Callable[[], bool] | None = None,
        session: GenerationSession | None = None,
    ) -> Iterator[str]:
        """Yield valid UTF-8 text chunks incrementally without splitting multi-byte sequences."""
        cfg = config or GenerationConfig()
        decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        holdback = max((len(seq) for seq in cfg.stop_sequences), default=1) - 1
        pending = bytearray()

        for byte_val, matched_stop in self._iter_generated_bytes(
            prompt_bytes,
            cfg,
            stop_check=stop_check,
            session=session,
        ):
            pending.append(byte_val)
            if matched_stop is not None:
                keep_len = len(pending) - len(matched_stop)
                flushed = decoder.decode(bytes(pending[:keep_len]), final=True)
                if flushed:
                    yield flushed
                return

            if len(pending) > holdback:
                emit_len = len(pending) - holdback
                chunk = decoder.decode(bytes(pending[:emit_len]), final=False)
                del pending[:emit_len]
                if chunk:
                    yield chunk

        tail = decoder.decode(bytes(pending), final=True)
        if tail:
            yield tail

    def generate_bytes(
        self,
        prompt_bytes: bytes,
        config: GenerationConfig | None = None,
        *,
        stop_check: Callable[[], bool] | None = None,
        session: GenerationSession | None = None,
    ) -> tuple[bytes, GenerationSession]:
        """Generate completion bytes and return `(completion_bytes, updated_session)`."""
        cfg = config or GenerationConfig()
        active_session = session if session is not None else GenerationSession()
        raw_new = bytearray()
        for byte_val, matched_stop in self._iter_generated_bytes(
            prompt_bytes,
            cfg,
            stop_check=stop_check,
            session=active_session,
        ):
            raw_new.append(byte_val)
            if matched_stop is not None:
                del raw_new[len(raw_new) - len(matched_stop) :]
                break
        return bytes(raw_new), active_session

    def generate_text(
        self,
        prompt: str,
        config: GenerationConfig | None = None,
        *,
        stop_check: Callable[[], bool] | None = None,
        session: GenerationSession | None = None,
    ) -> str:
        """Encode UTF-8 `prompt`, stream completion chunks, and return decoded text."""
        return "".join(
            self.generate_stream(
                prompt.encode(),
                config,
                stop_check=stop_check,
                session=session,
            )
        )
