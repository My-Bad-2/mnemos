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
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import torch
from safetensors import safe_open

from mnemos.config import Phase1ModelConfig, SpecialByte, TrainConfig
from mnemos.device import DeviceSpec, compile_step, configure_backend, probe_device
from mnemos.io.checkpoint import load_safetensors_to_device
from mnemos.models.ngram import ByteBigram, ByteMLP

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator

    from torch import Tensor


@dataclass(frozen=True, slots=True)
class GenerationConfig:
    """Validated sampling and stopping configuration for incremental byte generation."""

    max_bytes: int | None = None
    temperature: float = 0.8
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    stop_sequences: tuple[bytes, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.max_bytes is not None and self.max_bytes < 0:
            raise ValueError(f"max_bytes must be >= 0 when set, got {self.max_bytes}.")
        if not math.isfinite(self.temperature) or self.temperature < 0.0:
            raise ValueError(f"temperature must be finite and >= 0, got {self.temperature}.")
        if self.top_k < 0:
            raise ValueError(f"top_k must be >= 0, got {self.top_k}.")
        if not math.isfinite(self.top_p) or self.top_p <= 0.0 or self.top_p > 1.0:
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}.")
        if not math.isfinite(self.min_p) or self.min_p < 0.0 or self.min_p > 1.0:
            raise ValueError(f"min_p must be in [0.0, 1.0], got {self.min_p}.")
        if not math.isfinite(self.repetition_penalty) or self.repetition_penalty <= 0.0:
            raise ValueError(
                f"repetition_penalty must be finite and > 0, got {self.repetition_penalty}."
            )
        if any(len(seq) == 0 for seq in self.stop_sequences):
            raise ValueError("stop_sequences cannot contain empty byte strings.")
        if self.seed is not None and self.seed < 0:
            raise ValueError(f"seed must be non-negative, got {self.seed}.")


@runtime_checkable
class IncrementalByteModel(Protocol):
    """Protocol for tokenizer-free autoregressive models supporting cached single-byte stepping.

    Both Phase 1 baselines (`ByteMLPAdapter`, `ByteBigramAdapter`) and future 3-level
    (`byte`/`chunk`/`thought`) recurrent fast-weight + episodic-memory models satisfy this interface.
    """

    vocab_size: int
    device: torch.device

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Any]:
        """Consume a 1-D `(L,)` uint8/long tensor of prompt bytes and return `(logits_1d, state)`."""
        ...

    def step(self, next_byte: Tensor, state: Any) -> tuple[Tensor, Any]:
        """Advance cached `state` by one scalar byte tensor and return `(logits_1d, next_state)`."""
        ...


@dataclass(slots=True)
class GenerationSession:
    """Persistent incremental state carried across interactive REPL turns (O(1) RAM)."""

    state: Any = None
    last_logits: Tensor | None = None
    seen_bytes: set[int] = field(default_factory=set)


def resolve_dtype(dtype_name: str, spec: DeviceSpec) -> torch.dtype:
    """Resolve user CLI dtype (`auto|bf16|fp16|fp32`) safely against hardware support."""
    key = dtype_name.strip().lower()
    if key == "auto":
        return spec.amp_dtype
    if key in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if key in {"fp16", "float16"}:
        if spec.backend == "cpu":
            raise ValueError("float16 is not supported for CPU inference; use fp32 or bf16.")
        return torch.float16
    if key in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype '{dtype_name}'. Expected one of: auto, bf16, fp16, fp32.")


class ByteMLPAdapter:
    """O(1)-step sliding-window adapter around `ByteMLP` with optional `torch.compile`."""

    def __init__(
        self,
        model: ByteMLP,
        *,
        spec: DeviceSpec,
        dtype: torch.dtype,
        compile_model: bool = False,
        pad_byte: int = ord(" "),
    ) -> None:
        self.model = model.to(device=spec.device, dtype=dtype).eval()
        self.device = spec.device
        self.dtype = dtype
        self.context_len = model.config.context_len
        self.vocab_size = model.config.vocab_size
        self.pad_byte = pad_byte

        def _forward_window(window: Tensor) -> Tensor:
            return self.model(window)[0]

        self._forward_fn = compile_step(
            _forward_window,
            spec,
            enable=compile_model,
            fullgraph=True,
            dynamic=False,
        )

    def _window_from_prompt(self, prompt_bytes: Tensor) -> Tensor:
        ids = prompt_bytes.to(device=self.device, dtype=torch.long).reshape(-1)
        length = int(ids.numel())
        if length >= self.context_len:
            return ids[-self.context_len :].reshape(1, self.context_len)
        window = torch.full(
            (1, self.context_len),
            self.pad_byte,
            device=self.device,
            dtype=torch.long,
        )
        if length > 0:
            window[0, self.context_len - length :] = ids
        return window

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Tensor]:
        with torch.inference_mode():
            window = self._window_from_prompt(prompt_bytes)
            logits = self._forward_fn(window)
            return logits.detach(), window

    def step(self, next_byte: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        with torch.inference_mode():
            next_id = next_byte.to(device=self.device, dtype=torch.long).reshape(1, 1)
            next_window = torch.cat((state[:, 1:], next_id), dim=1)
            logits = self._forward_fn(next_window)
            return logits.detach(), next_window


class ByteBigramAdapter:
    """O(1)-step adapter around `ByteBigram` transition log-probabilities."""

    def __init__(self, bigram: ByteBigram, *, device: torch.device, pad_byte: int = ord(" ")) -> None:
        self.bigram = bigram
        self.device = device
        self.vocab_size = bigram.vocab_size
        self.pad_byte = pad_byte

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Tensor]:
        ids = prompt_bytes.to(device=self.device, dtype=torch.long).reshape(-1)
        if ids.numel() > 0:
            last = ids[-1:].reshape(1, 1)
        else:
            last = torch.tensor([[self.pad_byte]], device=self.device, dtype=torch.long)
        logits = self.bigram.forward_logits(last)[0]
        return logits, last

    def step(self, next_byte: Tensor, _state: Tensor) -> tuple[Tensor, Tensor]:
        last = next_byte.to(device=self.device, dtype=torch.long).reshape(1, 1)
        logits = self.bigram.forward_logits(last)[0]
        return logits, last


def _load_mlp_config(weights_file: Path, config_path: Path | None) -> Phase1ModelConfig:
    candidate = config_path
    if candidate is None:
        sibling = weights_file.with_name("config.json")
        if sibling.exists():
            candidate = sibling
    if candidate is None:
        return Phase1ModelConfig()
    if not candidate.exists():
        raise FileNotFoundError(f"Model config file not found: {candidate}")

    payload = json.loads(candidate.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "model" in payload:
        return TrainConfig.model_validate(payload).model
    return Phase1ModelConfig.model_validate(payload)


def load_generation_model(
    checkpoint: str | Path,
    *,
    config_path: str | Path | None = None,
    device: str | torch.device | None = None,
    dtype: str = "auto",
    compile_model: bool = False,
) -> tuple[IncrementalByteModel, DeviceSpec]:
    """Load a MNEMOS byte model checkpoint (`ByteMLP` dir/safetensors or `ByteBigram`)."""
    spec = probe_device(device)
    configure_backend(spec)
    target_dtype = resolve_dtype(dtype, spec)

    ckpt_path = Path(checkpoint)
    if ckpt_path.is_dir():
        weights_file = ckpt_path / "weights.safetensors"
        if not weights_file.exists():
            bigram_file = ckpt_path / "bigram.safetensors"
            if bigram_file.exists():
                weights_file = bigram_file
            else:
                raise FileNotFoundError(
                    f"No 'weights.safetensors' or 'bigram.safetensors' found in {ckpt_path}."
                )
    elif ckpt_path.is_file():
        weights_file = ckpt_path
    else:
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")

    with safe_open(str(weights_file), framework="pt", device="cpu") as fh:
        tensor_keys = set(fh.keys())

    if tensor_keys == {"counts"}:
        bigram = ByteBigram.load(weights_file)
        return ByteBigramAdapter(bigram, device=spec.device), spec

    model_cfg = _load_mlp_config(weights_file, Path(config_path) if config_path is not None else None)
    model = ByteMLP(model_cfg)
    state_dict = load_safetensors_to_device(weights_file, spec.device)
    model.load_state_dict(state_dict, strict=True)
    return ByteMLPAdapter(model, spec=spec, dtype=target_dtype, compile_model=compile_model), spec


def sample_next_byte(
    logits: Tensor,
    *,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 1.0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    history_ids: Iterable[int] | None = None,
    generator: torch.Generator | None = None,
) -> int:
    """Sample next byte/EOS ID from 1-D logits in fp32 with numerical & range guards."""
    if logits.ndim != 1 or logits.numel() == 0:
        raise ValueError(f"Expected 1-D non-empty logits, got shape {tuple(logits.shape)}.")

    work = logits.detach().to(torch.float32).clone()
    vocab = int(work.shape[0])

    # Allow raw bytes [0..255] plus EOS (257) when using extended MNEMOS vocab (260).
    if vocab > 256:
        for special_id in (int(SpecialByte.BOS), int(SpecialByte.PAD), int(SpecialByte.SILENT)):
            if special_id < vocab:
                work[special_id] = float("-inf")
        if vocab > int(SpecialByte.SILENT) + 1:
            work[int(SpecialByte.SILENT) + 1 :] = float("-inf")

    if repetition_penalty != 1.0 and history_ids:
        unique_ids = sorted({idx for idx in history_ids if 0 <= idx < vocab})
        if unique_ids:
            idx_t = torch.tensor(unique_ids, device=work.device, dtype=torch.long)
            scores = work.index_select(0, idx_t)
            adjusted = torch.where(
                scores < 0.0,
                scores * repetition_penalty,
                scores / repetition_penalty,
            )
            work.index_copy_(0, idx_t, adjusted)

    if temperature == 0.0:
        return int(torch.argmax(work).item())

    work = work / temperature

    if 0 < top_k < vocab:
        kth = torch.topk(work, top_k).values[-1]
        work = torch.where(work < kth, torch.full_like(work, float("-inf")), work)

    if min_p > 0.0:
        raw_probs = torch.softmax(work, dim=-1)
        max_prob = raw_probs.max()
        threshold = min_p * max_prob
        top1_idx = torch.argmax(work)
        keep_mask = raw_probs >= threshold
        keep_mask[top1_idx] = True
        work = torch.where(keep_mask, work, torch.full_like(work, float("-inf")))

    if top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(work, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        filtered_sorted = torch.where(
            remove, torch.full_like(sorted_logits, float("-inf")), sorted_logits
        )
        work = torch.full_like(work, float("-inf")).scatter(0, sorted_idx, filtered_sorted)

    probs = torch.softmax(work, dim=-1)
    if not torch.isfinite(probs).all() or float(probs.sum().item()) <= 0.0:
        return int(torch.argmax(work).item())

    sampled = torch.multinomial(probs, num_samples=1, generator=generator)
    return int(sampled.item())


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
                prompt.encode("utf-8"),
                config,
                stop_check=stop_check,
                session=session,
            )
        )
