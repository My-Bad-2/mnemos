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

import hashlib
import math
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mnemos.config.constants import VOCAB_SIZE
from mnemos.config.engine import MonitorConfig

if TYPE_CHECKING:
    from typing import Self


class Phase2ModelConfig(BaseModel):
    """Architecture config for Phase 2 (`mnemos-p2-mixer-25m`): 8-layer pure fast-weight stack.

    With `scalar_gates=True` (Gated DeltaNet per-head scalar decay/erase + per-channel write):
    - Embeddings (byte + UTF-8 role + 4 hashed n-gram tables): 6,393,984 params
    - 8 * Fast-Weight Mixer + SwiGLU blocks + final RMSNorm/head: 16,701,504 params
    - Base Total = 23,095,488 params (+ 10 * d_model provenance/mode rows)
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    vocab_size: int = Field(default=VOCAB_SIZE, ge=VOCAB_SIZE)
    d_model: int = Field(default=384, ge=16)
    n_layers: int = Field(default=8, ge=1)
    n_heads: int = Field(default=6, ge=1)
    head_dim: int = Field(default=64, ge=8)
    conv_kernel: int = Field(default=4, ge=1)
    chunk_size: int = Field(default=64, ge=8)
    scalar_gates: bool = True
    ffn_hidden: int = Field(default=1024, ge=16)
    ngram_orders: tuple[int, ...] = (3, 4, 5, 6)
    ngram_buckets: int = Field(default=4096, ge=64)
    decay_bias_init: float = 4.0
    rms_norm_eps: float = Field(default=1e-6, gt=0.0)
    tie_embeddings: bool = False
    grad_checkpointing: bool | Literal["selective"] = False

    @field_validator("grad_checkpointing", mode="before")
    @classmethod
    def _coerce_grad_checkpointing(cls, value: object) -> bool | Literal["selective"]:
        if isinstance(value, str):
            norm = value.strip().lower()
            if norm in {"none", "off", "false"}:
                return False
            if norm in {"full", "on", "true"}:
                return True
            if norm == "selective":
                return "selective"
        return value  # type: ignore[return-value]

    @property
    def use_full_checkpointing(self) -> bool:
        return self.grad_checkpointing is True

    @property
    def use_selective_checkpointing(self) -> bool:
        return self.grad_checkpointing == "selective"

    @field_validator("ngram_orders")
    @classmethod
    def _validate_ngram_orders(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(n < 2 for n in value):
            raise ValueError(f"All ngram_orders must be >= 2, got {value}.")
        if tuple(sorted(set(value))) != value:
            raise ValueError(
                f"ngram_orders must be strictly increasing without duplicates, got {value}."
            )
        return value

    @model_validator(mode="after")
    def _validate_dimensions(self) -> Self:
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError(
                f"d_model ({self.d_model}) must equal n_heads * head_dim "
                f"({self.n_heads} * {self.head_dim})."
            )
        return self

    @property
    def expected_embed_params(self) -> int:
        """Byte table + 7 UTF-8 roles + hashed n-gram tables."""
        base = (self.vocab_size + 7) * self.d_model
        ngrams = len(self.ngram_orders) * self.ngram_buckets * self.d_model
        return base + ngrams

    @property
    def expected_block_params(self) -> int:
        """Exact parameter count of one Fast-Weight Mixer + SwiGLU pre-norm block."""
        d = self.d_model
        qkv_and_conv = d * (3 * d) + (3 * d) * self.conv_kernel
        gate_out = (2 * self.n_heads + d) if self.scalar_gates else (3 * d)
        gates = d * gate_out + gate_out + 2 * self.n_heads
        out_and_norm = d * d + d * d + d
        swiglu = d * (2 * self.ffn_hidden) + self.ffn_hidden * d
        block_norms = 2 * d
        return qkv_and_conv + gates + out_and_norm + swiglu + block_norms

    @property
    def expected_non_embed_params(self) -> int:
        """8 blocks + final RMSNorm + untied (or tied) output head."""
        head = self.d_model + (0 if self.tie_embeddings else self.d_model * self.vocab_size)
        return self.n_layers * self.expected_block_params + head

    @property
    def expected_total_params(self) -> int:
        return self.expected_embed_params + self.expected_non_embed_params

    def config_hash(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]


class Phase2TrainConfig(BaseModel):
    """Phase 2 sequence-training config: packed sequences, Muon + AdamW, unlimited by default."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    run_name: str = Field(default="mnemos-p2-mixer-25m", min_length=1)
    seed: int = Field(default=1337, ge=0)
    total_bytes: int | None = Field(default=None, gt=0)
    epochs: float | None = Field(default=None, gt=0.0)
    max_steps: int | None = Field(default=None, ge=0)
    seq_len: int = Field(default=1024, ge=16)
    batch_size: int = Field(default=64, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    muon_lr: float = Field(default=2e-2, gt=0.0)
    adamw_lr: float = Field(default=3e-3, gt=0.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_frac: float = Field(default=0.02, ge=0.0, lt=1.0)
    muon_momentum: float = Field(default=0.95, gt=0.0, lt=1.0)
    muon_ns_steps: int = Field(default=5, ge=1)
    beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    z_loss_weight: float = Field(default=1e-4, ge=0.0)
    log_every_steps: int = Field(default=20, ge=1)
    eval_every_steps: int = Field(default=250, ge=1)
    checkpoint_every_steps: int = Field(default=1000, ge=1)
    keep_last_checkpoints: int | None = Field(default=None, ge=0)
    prefetch_batches: int = Field(default=2, ge=0)
    compile_model: bool = True
    deterministic: bool = False
    model: Phase2ModelConfig = Field(default_factory=Phase2ModelConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)

    @model_validator(mode="after")
    def _validate_chunk_divisibility(self) -> Self:
        if self.seq_len % self.model.chunk_size != 0:
            raise ValueError(
                f"seq_len ({self.seq_len}) must be divisible by "
                f"model.chunk_size ({self.model.chunk_size})."
            )
        return self

    @property
    def bytes_per_microbatch(self) -> int:
        return self.batch_size * self.seq_len

    @property
    def bytes_per_step(self) -> int:
        return self.batch_size * self.seq_len * self.grad_accum_steps

    @property
    def total_steps(self) -> int | None:
        byte_steps = (
            math.ceil(self.total_bytes / self.bytes_per_step)
            if self.total_bytes is not None
            else None
        )

        if byte_steps is not None and self.max_steps is not None:
            return min(byte_steps, self.max_steps)
        return byte_steps if byte_steps is not None else self.max_steps

    @property
    def warmup_steps(self) -> int:
        steps = self.total_steps
        return int(steps * self.warmup_frac) if steps is not None else 0

    def config_hash(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    def to_json(self) -> str:
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, payload: str) -> Self:
        return cls.model_validate_json(payload)
