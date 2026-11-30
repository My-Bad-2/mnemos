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
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mnemos.config.constants import VOCAB_SIZE
from mnemos.config.engine import MonitorConfig

if TYPE_CHECKING:
    from typing import Self


class Phase1ModelConfig(BaseModel):
    """Architecture config for Phase 1 Model A (ByteBigram) and Model B (8-byte context ByteMLP).

    Default values match MNEMOS Plan §7.8 exactly: 1,197,824 parameters.
    """

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    vocab_size: int = Field(default=256, ge=256, le=VOCAB_SIZE)
    context_len: int = Field(default=8, ge=1)
    embed_dim: int = Field(default=64, ge=8)
    hidden_dims: tuple[int, ...] = Field(default=(1024, 512), min_length=1)
    use_bias: bool = True
    bigram_smoothing: float = Field(default=1.0, gt=0.0)

    @field_validator("hidden_dims")
    @classmethod
    def _validate_hidden_dims(cls, value: tuple[int, ...]) -> tuple[int, ...]:
        if any(dim <= 0 for dim in value):
            msg = f"All hidden_dims must be strictly positive, got {value}."
            raise ValueError(msg)
        return value

    @property
    def expected_mlp_params(self) -> int:
        """Analytically compute exact parameter count of ByteMLP for architecture verification."""
        total = self.vocab_size * self.embed_dim
        in_dim = self.context_len * self.embed_dim
        for out_dim in self.hidden_dims:
            total += in_dim * out_dim + (out_dim if self.use_bias else 0)
            in_dim = out_dim
        total += in_dim * self.vocab_size + (self.vocab_size if self.use_bias else 0)
        return total

    def config_hash(self) -> str:
        """Deterministic 16-hex-char SHA-256 fingerprint of canonical JSON representation."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]


class TrainConfig(BaseModel):
    """Phase 1 training budget, schedule, checkpointing, and live monitor configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    run_name: str = Field(default="mnemos-p1-ngram-1m", min_length=1)
    seed: int = Field(default=1337, ge=0)
    total_bytes: int | None = Field(default=None, gt=0)
    epochs: float | None = Field(default=None, gt=0.0)
    max_steps: int | None = Field(default=None, ge=0)
    batch_size: int = Field(default=256, ge=1)
    context_len: int = Field(default=8, ge=1)
    lr: float = Field(default=3e-3, gt=0.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_frac: float = Field(default=0.05, ge=0.0, lt=1.0)
    beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    z_loss_weight: float = Field(default=1e-4, ge=0.0)
    log_every_steps: int = Field(default=50, ge=1)
    eval_every_steps: int = Field(default=1000, ge=1)
    checkpoint_every_steps: int = Field(default=5000, ge=1)
    keep_last_checkpoints: int | None = Field(default=None, ge=0)
    compile_model: bool = False
    deterministic: bool = False
    window_chunk_len: int = Field(default=1, ge=1)
    model: Phase1ModelConfig = Field(default_factory=Phase1ModelConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)

    @model_validator(mode="after")
    def _check_context_alignment(self) -> Self:
        if self.context_len != self.model.context_len:
            raise ValueError(
                f"TrainConfig.context_len ({self.context_len}) must match "
                f"model.context_len ({self.model.context_len})."
            )
        return self

    @property
    def window_bytes(self) -> int:
        """Bytes per training window (context_len input bytes + 1 target byte)."""
        return self.context_len + 1

    @property
    def target_bytes_per_step(self) -> int:
        """Target byte predictions evaluated per optimizer step."""
        return self.batch_size

    @property
    def total_steps(self) -> int | None:
        """Configured step limit from `total_bytes` / `max_steps`, or `None` if unlimited."""
        byte_steps = (
            math.ceil(self.total_bytes / self.target_bytes_per_step)
            if self.total_bytes is not None
            else None
        )

        if byte_steps is not None and self.max_steps is not None:
            return min(byte_steps, self.max_steps)
        return byte_steps if byte_steps is not None else self.max_steps

    @property
    def warmup_steps(self) -> int:
        """Number of linear warmup steps derived from `warmup_frac` (0 when unbounded)."""
        steps = self.total_steps
        return int(steps * self.warmup_frac) if steps is not None else 0

    def config_hash(self) -> str:
        """Deterministic 16-hex-char SHA-256 fingerprint for checkpoint compatibility checks."""
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:16]

    def to_json(self) -> str:
        """Serialize to formatted JSON."""
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Deserialize from JSON string."""
        return cls.model_validate_json(payload)
