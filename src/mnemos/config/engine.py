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
from pathlib import Path
from typing import Literal

import jax.numpy as jnp
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mnemos.config.constants import VOCAB_SIZE

DTypeName = Literal["bfloat16", "float32", "float64"]
KernelBackend = Literal["auto", "pallas", "xla"]

_DTYPE_MAP: dict[DTypeName, jnp.dtype] = {
    "bfloat16": jnp.dtype(jnp.bfloat16),
    "float32": jnp.dtype(jnp.float32),
    "float64": jnp.dtype(jnp.float64),
}


def resolve_dtype(name: DTypeName) -> jnp.dtype:
    """Resolve a canonical dtype name to a JAX ``jnp.dtype``."""
    return _DTYPE_MAP[name]


class OptimConfig(BaseModel):
    """Optax Muon + AdamW optimizer hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    muon_lr: float = Field(default=2e-2, gt=0.0)
    adamw_lr: float = Field(default=3e-4, gt=0.0)
    muon_momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    muon_nesterov: bool = True
    muon_ns_coeffs: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)
    muon_ns_steps: int = Field(default=5, ge=1, le=20)
    muon_consistent_rms: float | None = Field(default=0.2, gt=0.0)
    muon_ns_dtype: DTypeName = "bfloat16"
    muon_weight_decay: float = Field(default=0.01, ge=0.0)
    adamw_betas: tuple[float, float] = (0.9, 0.95)
    adamw_eps: float = Field(default=1e-8, gt=0.0)
    adamw_weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    warmup_steps: int = Field(default=100, ge=0)
    total_steps: int = Field(default=10_000, ge=1)
    stable_frac: float = Field(default=0.7, ge=0.0, le=1.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)

    @field_validator("adamw_betas")
    @classmethod
    def _validate_betas(cls, betas: tuple[float, float]) -> tuple[float, float]:
        b1, b2 = betas
        if not (0.0 < b1 < 1.0 and 0.0 < b2 < 1.0):
            raise ValueError(f"adamw_betas must both be strictly in (0, 1), got {betas}")
        return betas


class EngineConfig(BaseModel):
    """Core MNEMOS v4 JAX engine configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    d_model: int = Field(default=384, gt=0)
    n_heads: int = Field(default=6, gt=0)
    head_dim: int = Field(default=64, gt=0)
    window_size: int = Field(default=512, gt=0)
    delta_chunk_size: int = Field(default=64, gt=0)
    rms_norm_eps: float = Field(default=1e-6, gt=0.0)
    z_loss_weight: float = Field(default=1e-4, ge=0.0)
    mtp_weight: float = Field(default=0.1, ge=0.0)
    vocab_size: int = Field(default=VOCAB_SIZE, ge=260)
    ngram_orders: tuple[int, ...] = (3, 4, 5, 6)
    ngram_buckets: int = Field(default=16_384, gt=0)
    compute_dtype: DTypeName = "bfloat16"
    state_dtype: DTypeName = "float32"
    kernel_backend: KernelBackend = "auto"
    seed: int = Field(default=1337, ge=0)
    optim: OptimConfig = Field(default_factory=OptimConfig)

    @model_validator(mode="after")
    def _validate_invariants(self) -> EngineConfig:
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim}) "
                f"must equal d_model ({self.d_model})"
            )
        if self.state_dtype not in ("float32", "float64"):
            raise ValueError(
                f"state_dtype must be float32 or float64 for accumulation stability, "
                f"got {self.state_dtype!r}"
            )
        prev = 1
        for order in self.ngram_orders:
            if order < 2 or order <= prev:
                raise ValueError(
                    f"ngram_orders must be strictly increasing integers >= 2, "
                    f"got {self.ngram_orders}"
                )
            prev = order
        return self

    def compute_jnp_dtype(self) -> jnp.dtype:
        """Return the resolved JAX compute dtype."""
        return resolve_dtype(self.compute_dtype)

    def state_jnp_dtype(self) -> jnp.dtype:
        """Return the resolved JAX recurrent-state accumulation dtype."""
        return resolve_dtype(self.state_dtype)

    def config_hash(self) -> str:
        """Return a deterministic 16-character SHA-256 hex digest of this config."""
        canonical = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_json(self, path: Path | str) -> Path:
        """Atomically serialize this config as formatted JSON."""
        from mnemos.io.atomic import atomic_write_text

        return atomic_write_text(path, self.model_dump_json(indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path | str) -> EngineConfig:
        """Load and validate an ``EngineConfig`` from a JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class CheckpointMeta(BaseModel):
    """Metadata persisted alongside every atomic checkpoint."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    format_version: int = Field(default=1, ge=1)
    step: int = Field(ge=0)
    config_hash: str = Field(min_length=16, max_length=16)
    tokens_seen: int = Field(default=0, ge=0)
    loss: float | None = None
    backend: str = "xla"
    created_utc: str = ""
    extra: dict[str, str | int | float | bool] = Field(default_factory=dict)

    def to_json(self, path: Path | str) -> Path:
        """Atomically serialize checkpoint metadata as JSON."""
        from mnemos.io.atomic import atomic_write_text

        return atomic_write_text(path, self.model_dump_json(indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path | str) -> CheckpointMeta:
        """Load and validate ``CheckpointMeta`` from a JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
