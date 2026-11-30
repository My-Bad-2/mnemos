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

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mnemos.config import SpecialByte

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import Tensor

    from mnemos.device import DeviceSpec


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
