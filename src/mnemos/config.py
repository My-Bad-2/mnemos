"""
Copyright [2026] [Yash Verms]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
"""

from __future__ import annotations

import hashlib
from enum import IntEnum
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from mnemos import __version__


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


def source_loss_weights(mode: ModeFlag) -> tuple[float, ...]:
    """Return per-SourceTag loss weights (1.0 trusted, 0.0 own_output/unknown, mode-gated imagined)."""
    imagined_w = 1.0 if mode is ModeFlag.CREATIVE else 0.0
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

    model_config = ConfigDict(frozen=True, extra="forbid")

    lr: float = Field(default=1e-3, gt=0.0)
    weight_decay: float = Field(default=0.1, ge=0.0)
    grad_clip_norm: float = Field(default=1.0, ge=0.0)

    # AdamW (embeddings, heads, norms, gates, scalars)
    adam_betas: tuple[float, float] = (0.9, 0.95)
    adam_eps: float = Field(default=1e-8, ge=0.0)

    # Muon (2-D hidden weight matrices)
    muon_momentum: float = Field(default=0.95, ge=0.0, lt=1.0)
    muon_nesterov: bool = True
    muon_ns_steps: int = Field(default=5, ge=1, le=20)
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

    model_config = ConfigDict(frozen=True, extra="forbid")

    vocab_size: int = Field(default=VOCAB_SIZE, ge=256)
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
        target.write_text(self.model_dump_json(indent=2) + "\n", encoding="utf-8")

    @classmethod
    def from_json_file(cls, path: str | Path) -> Self:
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class CheckpointMeta(BaseModel):
    """Metadata embedded in every safetensors checkpoint header."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: int = 1
    code_version: str = __version__
    config_hash: str
    data_manifest_hash: str = "none"
    step: int = Field(default=0, ge=0)
    config: EngineConfig
