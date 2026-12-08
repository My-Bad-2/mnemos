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
import json
import math
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mnemos.config.engine import DTypeName, resolve_dtype
from mnemos.io.atomic import atomic_write_text

if TYPE_CHECKING:
    import jax.numpy as jnp


class MonitorConfig(BaseModel):
    """Live telemetry and Matplotlib dashboard settings."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    enabled: bool = True
    live_plot: bool = False
    refresh_hz: float = Field(default=2.0, gt=0.0, le=60.0)
    max_points: int = Field(default=2000, ge=10)
    dpi: int = Field(default=140, ge=50, le=600)
    export_png: bool = True
    png_filename: str = Field(default="training_curve.png", min_length=1)


class Phase1ModelConfig(BaseModel):
    """Configuration for Phase 1 baselines: ByteBigram (A) and ByteMLP (B)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    arch: Literal["p1_ngram_mlp"] = "p1_ngram_mlp"
    vocab_size: int = Field(default=256, ge=256, le=260)
    context_len: int = Field(default=8, ge=1)
    embed_dim: int = Field(default=64, ge=1)
    hidden_dims: tuple[int, ...] = (336, 336)
    activation: Literal["swiglu", "gelu"] = "swiglu"
    use_pos_embed: bool = True
    use_rms_norm: bool = True
    use_residual: bool = True
    rms_norm_eps: float = Field(default=1e-6, gt=0.0)
    use_bias: bool = True
    bigram_smoothing: float = Field(default=1.0, gt=0.0)

    @model_validator(mode="after")
    def _validate_dims(self) -> Phase1ModelConfig:
        if not self.hidden_dims:
            raise ValueError("hidden_dims must contain at least one layer width.")
        if any(dim < 1 for dim in self.hidden_dims):
            raise ValueError(f"All hidden_dims must be >= 1, got {self.hidden_dims}")
        return self

    @property
    def expected_mlp_params(self) -> int:
        """Exact analytical parameter count for ``ByteMLP``."""
        total = self.vocab_size * self.embed_dim
        if self.use_pos_embed:
            total += self.context_len * self.embed_dim
        in_dim = self.context_len * self.embed_dim
        bias_mul = 1 if self.use_bias else 0
        norm_mul = 1 if self.use_rms_norm else 0
        if self.activation == "swiglu":
            for h_dim in self.hidden_dims:
                total += norm_mul * in_dim
                total += in_dim * (2 * h_dim) + h_dim * in_dim
        else:
            for h_dim in self.hidden_dims:
                total += norm_mul * in_dim
                total += in_dim * h_dim + bias_mul * h_dim
                in_dim = h_dim
        total += norm_mul * in_dim
        total += in_dim * self.vocab_size + bias_mul * self.vocab_size
        return total


class Phase1TrainConfig(BaseModel):
    """Training configuration for Phase 1 (``mnemos-p1-ngram-1m``)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    phase: Literal["p1"] = "p1"
    arch: Literal["p1_ngram_mlp"] = "p1_ngram_mlp"
    run_name: str = Field(default="mnemos-p1-ngram-1m", min_length=1)
    seed: int = Field(default=1337, ge=0)
    total_bytes: int | None = Field(default=50_000_000, ge=1)
    epochs: float | None = Field(default=None, gt=0.0)
    max_steps: int | None = Field(default=None, ge=1)
    batch_size: int = Field(default=4096, ge=1)
    context_len: int = Field(default=8, ge=1)
    lr: float = Field(default=6e-3, gt=0.0)
    min_lr_ratio: float = Field(default=0.05, ge=0.0, le=1.0)
    warmup_frac: float = Field(default=0.05, ge=0.0, le=0.5)
    max_warmup_steps: int | None = Field(default=2000, ge=0)
    warmup_bytes: int | None = Field(default=None, ge=0)
    beta1: float = Field(default=0.9, gt=0.0, lt=1.0)
    beta2: float = Field(default=0.95, gt=0.0, lt=1.0)
    eps: float = Field(default=1e-8, gt=0.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    z_loss_weight: float = Field(default=1e-3, ge=0.0)
    compute_dtype: DTypeName = "bfloat16"
    scan_steps: int | None = Field(default=None, ge=1)
    log_every_steps: int = Field(default=25, ge=1)
    eval_every_steps: int = Field(default=250, ge=1)
    checkpoint_every_steps: int = Field(default=1000, ge=1)
    keep_last_checkpoints: int | None = Field(default=3, ge=1)
    prefetch_batches: int = Field(default=2, ge=0)
    val_max_bytes: int | None = Field(default=None, ge=1)
    model: Phase1ModelConfig = Field(default_factory=Phase1ModelConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)

    @model_validator(mode="after")
    def _validate_cross_fields(self) -> Phase1TrainConfig:
        if self.context_len != self.model.context_len:
            raise ValueError(
                f"context_len ({self.context_len}) must match "
                f"model.context_len ({self.model.context_len})"
            )
        if self.total_bytes is None and self.max_steps is None and self.epochs is None:
            raise ValueError("One of total_bytes, max_steps, or epochs must be specified.")
        return self

    @property
    def window_bytes(self) -> int:
        """Number of bytes per training window (``context_len + 1``)."""
        return self.context_len + 1

    def resolve_total_steps(self, num_windows: int | None = None) -> int:
        """Resolve total optimizer steps from ``max_steps``, ``epochs``, or ``total_bytes``."""
        if self.max_steps is not None:
            return self.max_steps
        if self.epochs is not None:
            if num_windows is None:
                raise ValueError(
                    "num_windows is required to resolve total_steps when epochs is set."
                )
            if num_windows < 1:
                raise ValueError(f"num_windows must be >= 1, got {num_windows}")
            return max(1, math.ceil((self.epochs * num_windows) / self.batch_size))
        assert self.total_bytes is not None
        return math.ceil(self.total_bytes / self.batch_size)

    def resolve_warmup_steps(self, total_steps: int) -> int:
        """Resolve linear warmup step count for a given ``total_steps`` budget."""
        if total_steps <= 1:
            return 0
        if self.warmup_bytes is not None:
            raw = math.ceil(self.warmup_bytes / self.batch_size) if self.warmup_bytes > 0 else 0
        else:
            raw = round(total_steps * self.warmup_frac)
        capped = min(raw, self.max_warmup_steps) if self.max_warmup_steps is not None else raw
        return min(total_steps - 1, capped)

    @property
    def total_steps(self) -> int:
        """Total optimizer steps derived from ``max_steps`` or ``total_bytes``."""
        return self.resolve_total_steps()

    @property
    def warmup_steps(self) -> int:
        """Linear learning-rate warmup step count (capped by ``max_warmup_steps``)."""
        return self.resolve_warmup_steps(self.total_steps)

    def compute_jnp_dtype(self) -> jnp.dtype:
        """Resolve configured compute dtype."""
        return resolve_dtype(self.compute_dtype)

    def config_hash(self) -> str:
        """Return deterministic 16-char SHA-256 hex digest of this config."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_json(self, path: Path | str) -> Path:
        """Atomically write JSON config."""
        return atomic_write_text(path, self.model_dump_json(indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path | str) -> Phase1TrainConfig:
        """Load and validate ``Phase1TrainConfig`` from JSON."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
