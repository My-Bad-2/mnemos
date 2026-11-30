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
import os
import tempfile
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mnemos import __version__
from mnemos.config.constants import VOCAB_SIZE, DataBucket, LicenseClass

if TYPE_CHECKING:
    from typing import Self


class OptimConfig(BaseModel):
    """Muon + AdamW optimizer hyperparameters."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)

    # AdamW (embeddings, heads, norms, gates, scalars)
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = Field(default=1e-8, gt=0.0)

    # Muon (2-D hidden weight matrices); native Muon(adjust_lr_fn="match_rms_adamw") uses 0.2 scaling
    muon_momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    muon_nesterov: bool = True
    muon_ns_steps: int = Field(default=5, ge=1)
    muon_ns_coeffs: tuple[float, float, float] = (3.445, -4.7750, 2.0315)
    muon_rms_scale: float = Field(default=0.2, gt=0.0)

    @model_validator(mode="after")
    def _validate_betas(self) -> Self:
        b1, b2 = self.adam_betas
        if not (0.0 <= b1 < 1.0 and 0.0 <= b2 < 1.0):
            msg = f"adam_betas must be in [0, 1), got {self.adam_betas}."
            raise ValueError(msg)
        return self


class EngineConfig(BaseModel):
    """Core engine geometry, numerics, and optimizer settings."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    vocab_size: int = Field(default=VOCAB_SIZE, ge=256, le=VOCAB_SIZE)
    d_model: int = Field(default=384, ge=16)
    n_heads: int = Field(default=6, ge=1)
    head_dim: int = Field(default=64, ge=8)
    delta_chunk_size: int = Field(default=64, ge=4)

    rms_norm_eps: float = Field(default=1e-6, gt=0.0)
    init_std: float = Field(default=0.02, gt=0.0)
    z_loss_weight: float = Field(default=1e-4, ge=0.0)
    optim: OptimConfig = Field(default_factory=OptimConfig)

    @model_validator(mode="after")
    def _validate_dimensions(self) -> Self:
        if self.d_model != self.n_heads * self.head_dim:
            msg = (
                f"d_model ({self.d_model}) must equal "
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim})."
            )
            raise ValueError(msg)

        if self.delta_chunk_size & (self.delta_chunk_size - 1) != 0:
            msg = f"delta_chunk_size must be a power of 2, got {self.delta_chunk_size}."
            raise ValueError(msg)

        return self

    def config_hash(self) -> str:
        """Return a deterministic 16-char SHA-256 digest of the canonical config JSON."""
        canonical = self.model_dump_json(indent=None)
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]

    def to_json_file(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", dir=str(target.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(self.model_dump_json(indent=2) + "\n")
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise

    @classmethod
    def from_json_file(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class CheckpointMeta(BaseModel):
    """Metadata embedded in every safetensors checkpoint header."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    schema_version: int = 1
    code_version: str = __version__
    config_hash: str
    data_manifest_hash: str = "none"
    step: int = Field(default=0, ge=0)
    config: EngineConfig


class ShardManifestEntry(BaseModel):
    """Immutable provenance record for a single deduplicated document inside a uint8 byte shard."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    doc_id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    license: LicenseClass
    url: str = Field(min_length=1)
    date: str = Field(description="ISO-8601 date (YYYY-MM-DD) of source publication or snapshot.")
    bucket: DataBucket
    split: Literal["train", "val", "test"]
    num_bytes: int = Field(gt=0)
    xxhash64: str = Field(pattern=r"^[0-9a-f]{16}$")
    shard_id: int = Field(ge=0)
    byte_offset: int = Field(ge=0)

    @field_validator("date")
    @classmethod
    def _validate_iso_date(cls, value: str) -> str:
        # Strict calendar validation (rejects e.g. 2026-02-30)
        date.fromisoformat(value)
        return value

    def to_jsonl(self) -> str:
        """Serialize to a compact single-line JSONL record."""
        return self.model_dump_json()

    @classmethod
    def from_jsonl(cls, line: str) -> Self:
        """Deserialize from a single JSONL manifest line."""
        return cls.model_validate_json(line)


class MonitorConfig(BaseModel):
    """Settings for the non-blocking custom Matplotlib live telemetry window & PNG summary."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    enabled: bool = False
    save_png: bool = True
    png_dpi: int = Field(default=160, gt=0)
    update_every_steps: int = Field(default=10, ge=1)
    min_refresh_sec: float = Field(default=0.25, gt=0.0)
    ema_alpha: float = Field(default=0.08, gt=0.0, le=1.0)
    max_points: int | None = Field(default=None, ge=1)
    window_title: str = Field(default="MNEMOS — Training Telemetry", min_length=1)
    figsize: tuple[float, float] = (12.5, 7.5)

    @field_validator("figsize")
    @classmethod
    def _validate_figsize(cls, value: tuple[float, float]) -> tuple[float, float]:
        width, height = value
        if width <= 0.0 or height <= 0.0:
            msg = f"figsize dimensions must be positive, got {value}."
            raise ValueError(msg)
        return value
