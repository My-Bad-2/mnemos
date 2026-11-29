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
import os
import tempfile
from datetime import date
from enum import IntEnum, StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from mnemos import __version__

if TYPE_CHECKING:
    from typing import Self


class SpecialByte(IntEnum):
    """Control symbols appended after the 256 raw UTF-8 byte values (vocab = 260)."""

    BOS = 256
    EOS = 257
    PAD = 258
    SILENT = 259


class UTF8Role(IntEnum):
    """7 exact UTF-8 byte roles."""

    ASCII = 0
    CONTINUATION = 1
    LEAD_2 = 2
    LEAD_3 = 3
    LEAD_4 = 4
    INVALID = 5
    CONTROL = 6


class SourceTag(IntEnum):
    """8 runtime-enforced per-byte provenance tags."""

    DOCUMENT = 0
    USER = 1
    TOOL = 2
    OWN_OUTPUT = 3
    TEACHER = 4
    IMAGINED = 5
    VERIFIED = 6
    UNKNOWN = 7


class ModeFlag(IntEnum):
    """Runtime factual vs. creative mode flag"""

    FACTUAL = 0
    CREATIVE = 1


VOCAB_SIZE: int = 260
NUM_UTF8_ROLES: int = len(UTF8Role)
NUM_SOURCE_TAGS: int = len(SourceTag)
NUM_MODES: int = len(ModeFlag)


def source_loss_weights(mode: ModeFlag | int) -> tuple[float, ...]:
    """Return per-SourceTag loss weights (1.0 trusted, 0.0 own_output/unknown, mode-gated imagined)."""
    resolved = ModeFlag(mode)
    imagined_w = 1.0 if resolved is ModeFlag.CREATIVE else 0.0
    weights = {
        SourceTag.DOCUMENT: 1.0,
        SourceTag.USER: 1.0,
        SourceTag.TOOL: 1.0,
        SourceTag.OWN_OUTPUT: 0.0,
        SourceTag.TEACHER: 1.0,
        SourceTag.IMAGINED: imagined_w,
        SourceTag.VERIFIED: 1.0,
        SourceTag.UNKNOWN: 0.0,
    }
    return tuple(weights[tag] for tag in SourceTag)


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
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_json_file(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{target.name}.tmp.", dir=str(target.parent)
        )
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


class DataBucket(StrEnum):
    """Latin-script corpus buckets for MNEMOS training and held-out evaluation."""

    ENGLISH = "english"
    CODE = "code"
    MATH = "math"
    FRENCH = "french"
    GERMAN = "german"


class LicenseClass(StrEnum):
    """Permitted open-licensed / public-domain classes (NC/ND/proprietary structurally excluded)."""

    PUBLIC_DOMAIN = "public_domain"
    PERMISSIVE = "permissive"
    CC_BY = "cc_by"
    CC_BY_SA = "cc_by_sa"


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
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()[:16]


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
            msg = (
                f"TrainConfig.context_len ({self.context_len}) must match "
                f"model.context_len ({self.model.context_len})."
            )
            raise ValueError(msg)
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
        return hashlib.sha256(self.model_dump_json().encode("utf-8")).hexdigest()[:16]

    def to_json(self) -> str:
        """Serialize to formatted JSON."""
        return self.model_dump_json(indent=2)

    @classmethod
    def from_json(cls, payload: str) -> Self:
        """Deserialize from JSON string."""
        return cls.model_validate_json(payload)
