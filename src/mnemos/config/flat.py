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

from mnemos.config.constants import NUM_MODES, NUM_SOURCE_TAGS, NUM_UTF8_ROLES, VOCAB_SIZE
from mnemos.config.engine import DTypeName, KernelBackend, OptimConfig, resolve_dtype
from mnemos.config.phase1 import MonitorConfig

if TYPE_CHECKING:
    import jax.numpy as jnp


class FlatModelConfig(BaseModel):
    """Architecture configuration for MNEMOS v4 Phase 2/3 ``MnemosFlatLM`` (~22.7M)."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    arch: Literal["flat_lm"] = "flat_lm"
    vocab_size: int = Field(default=VOCAB_SIZE, ge=260)
    d_model: int = Field(default=384, ge=8)
    n_layers: int = Field(default=8, ge=1)
    n_heads: int = Field(default=6, ge=1)
    head_dim: int = Field(default=64, ge=1)
    ffn_hidden: int = Field(default=1024, ge=1)
    conv_kernel: int = Field(default=4, ge=1)
    chunk_size: int = Field(default=64, ge=1)
    window_size: int = Field(default=512, ge=1)
    block_pattern: str = Field(default="FFFAFFFA", min_length=1)
    titans_momentum: bool = True
    use_nope: bool = True
    rope_base: float = Field(default=10_000.0, gt=0.0)
    rms_norm_eps: float = Field(default=1e-6, gt=0.0)
    max_state_norm: float | None = Field(default=1e4, gt=0.0)
    ngram_orders: tuple[int, ...] = (3, 4, 5, 6)
    ngram_buckets: int = Field(default=4096, ge=1)
    mtp_heads: int = Field(default=2, ge=0, le=8)
    grad_checkpointing: bool | Literal["selective"] = False

    @model_validator(mode="after")
    def _validate_invariants(self) -> FlatModelConfig:
        if self.n_heads * self.head_dim != self.d_model:
            raise ValueError(
                f"n_heads * head_dim ({self.n_heads} * {self.head_dim}) "
                f"must equal d_model ({self.d_model})"
            )
        if len(self.block_pattern) != self.n_layers:
            raise ValueError(
                f"len(block_pattern) ({len(self.block_pattern)}) must equal "
                f"n_layers ({self.n_layers})"
            )
        invalid = sorted(set(self.block_pattern) - {"F", "A"})
        if invalid:
            raise ValueError(
                f"block_pattern may only contain 'F' and 'A', found {invalid!r}"
            )
        prev = 1
        for order in self.ngram_orders:
            if order < 2 or order <= prev:
                raise ValueError(
                    f"ngram_orders must be strictly increasing integers >= 2, got {self.ngram_orders}"
                )
            prev = order
        return self

    @property
    def expected_embed_params(self) -> int:
        """Exact embedding parameter count (byte + UTF-8 role + tags + mode + n-grams)."""
        return (
            self.vocab_size * self.d_model
            + NUM_UTF8_ROLES * self.d_model
            + NUM_SOURCE_TAGS * self.d_model
            + NUM_MODES * self.d_model
            + len(self.ngram_orders) * self.ngram_buckets * self.d_model
        )

    @property
    def expected_fast_block_params(self) -> int:
        """Exact parameter count for one ``FastWeightBlock``."""
        c_dim = 3 * self.d_model
        norms = 2 * self.d_model
        qkv = self.d_model * c_dim
        conv = c_dim * self.conv_kernel + c_dim
        scalar_gates = self.d_model * (3 * self.n_heads) + (3 * self.n_heads)
        w_proj = self.d_model * self.d_model + self.d_model
        out_gate = self.d_model * self.d_model
        head_norm = self.n_heads * self.head_dim
        out_proj = self.d_model * self.d_model
        swiglu = 3 * self.d_model * self.ffn_hidden
        return (
            norms + qkv + conv + scalar_gates + w_proj + out_gate + head_norm + out_proj + swiglu
        )

    @property
    def expected_attn_block_params(self) -> int:
        """Exact parameter count for one ``WindowAttentionBlock``."""
        norms = 2 * self.d_model
        qkv = self.d_model * (3 * self.d_model)
        out_proj = self.d_model * self.d_model
        swiglu = 3 * self.d_model * self.ffn_hidden
        return norms + qkv + out_proj + swiglu

    @property
    def expected_block_params(self) -> int:
        """Exact total parameter count across all ``block_pattern`` layers."""
        n_fast = self.block_pattern.count("F")
        n_attn = self.block_pattern.count("A")
        return n_fast * self.expected_fast_block_params + n_attn * self.expected_attn_block_params

    @property
    def expected_head_params(self) -> int:
        """Exact parameter count for final norm, untied LM head, and MTP heads."""
        return self.d_model + (1 + self.mtp_heads) * self.d_model * self.vocab_size

    @property
    def expected_non_embed_params(self) -> int:
        """Exact parameter count excluding input embedding tables."""
        return self.expected_block_params + self.expected_head_params

    @property
    def expected_total_params(self) -> int:
        """Exact analytical parameter count for ``MnemosFlatLM``."""
        return self.expected_embed_params + self.expected_non_embed_params

    def flops_per_byte(self, seq_len: int = 1024) -> float:
        """Analytical forward+backward approximate FLOPs/byte (2*fwd + 4*fwd -> 6*MATMUL + attn/state)."""
        # Linear layers contribute ~6 FLOPs per MAC in fwd+bwd training.
        n_fast = self.block_pattern.count("F")
        n_attn = self.block_pattern.count("A")
        fast_linear_macs = (
            self.d_model * (3 * self.d_model)
            + self.d_model * (3 * self.n_heads)
            + 3 * self.d_model * self.d_model
            + 3 * self.d_model * self.ffn_hidden
        )
        attn_linear_macs = (
            self.d_model * (3 * self.d_model)
            + self.d_model * self.d_model
            + 3 * self.d_model * self.ffn_hidden
        )
        head_macs = (1 + self.mtp_heads) * self.d_model * self.vocab_size
        linear_flops = 6.0 * (
            n_fast * fast_linear_macs + n_attn * attn_linear_macs + head_macs
        )
        # Approximate state-recurrence / chunkwise FLOPs + sliding-window attention FLOPs per token.
        state_flops = 6.0 * n_fast * self.n_heads * (self.head_dim * self.chunk_size + self.head_dim * self.head_dim)
        eff_window = min(seq_len, self.window_size)
        attn_flops = 6.0 * n_attn * (2.0 * eff_window * self.d_model)
        return linear_flops + state_flops + attn_flops


class FlatTrainConfig(BaseModel):
    """Training configuration for Phase 2/3 ``mnemos-v4-flat-23m``."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    phase: Literal["p2", "p3"] = "p3"
    arch: Literal["flat_lm"] = "flat_lm"
    run_name: str = Field(default="mnemos-v4-flat-23m", min_length=1)
    seed: int = Field(default=1337, ge=0)
    seq_len: int = Field(default=1024, ge=8)
    batch_size: int = Field(default=64, ge=1)
    grad_accum_steps: int = Field(default=1, ge=1)
    scan_steps_per_log: int | None = Field(default=None, ge=1)
    total_bytes: int | None = Field(default=2_000_000_000, ge=1)
    epochs: float | None = Field(default=None, gt=0.0)
    max_steps: int | None = Field(default=None, ge=1)
    muon_lr: float = Field(default=2e-2, gt=0.0)
    adamw_lr: float = Field(default=3e-3, gt=0.0)
    min_lr_ratio: float = Field(default=0.1, ge=0.0, le=1.0)
    warmup_frac: float = Field(default=0.02, ge=0.0, le=0.5)
    max_warmup_steps: int | None = Field(default=2000, ge=0)
    stable_frac: float = Field(default=0.7, ge=0.0, le=1.0)
    muon_weight_decay: float = Field(default=0.01, ge=0.0)
    adamw_weight_decay: float = Field(default=0.01, ge=0.0)
    grad_clip: float = Field(default=1.0, gt=0.0)
    z_loss_weight: float = Field(default=1e-4, ge=0.0)
    mtp_loss_weight: float = Field(default=0.1, ge=0.0)
    compute_dtype: DTypeName = "bfloat16"
    kernel_backend: KernelBackend = "auto"
    log_every_steps: int = Field(default=50, ge=1)
    eval_every_steps: int = Field(default=500, ge=1)
    checkpoint_every_steps: int = Field(default=2000, ge=1)
    keep_last_checkpoints: int | None = Field(default=3, ge=1)
    prefetch_batches: int = Field(default=2, ge=0)
    val_max_bytes: int | None = Field(default=None, ge=1)
    spike_threshold_ratio: float = Field(default=1.10, gt=1.0)
    spike_recovery_steps: int = Field(default=200, ge=1)
    model: FlatModelConfig = Field(default_factory=FlatModelConfig)
    monitor: MonitorConfig = Field(default_factory=MonitorConfig)

    @model_validator(mode="after")
    def _validate_budgets(self) -> FlatTrainConfig:
        if self.total_bytes is None and self.max_steps is None and self.epochs is None:
            raise ValueError("One of total_bytes, max_steps, or epochs must be specified.")
        return self

    @property
    def bytes_per_step(self) -> int:
        """Number of byte tokens processed per optimizer update step."""
        return self.batch_size * self.grad_accum_steps * self.seq_len

    def resolve_total_steps(self, num_bytes: int | None = None) -> int:
        """Resolve total optimizer steps from ``max_steps``, ``epochs``, or ``total_bytes``."""
        if self.max_steps is not None:
            return self.max_steps
        if self.epochs is not None:
            if num_bytes is None or num_bytes < 1:
                raise ValueError(
                    "num_bytes >= 1 is required to resolve total_steps when epochs is set."
                )
            return max(1, math.ceil((self.epochs * num_bytes) / self.bytes_per_step))
        assert self.total_bytes is not None
        return max(1, math.ceil(self.total_bytes / self.bytes_per_step))

    def resolve_warmup_steps(self, total_steps: int) -> int:
        """Resolve linear warmup step count capped by ``max_warmup_steps`` and ``total_steps - 1``."""
        if total_steps <= 1:
            return 0
        raw = round(total_steps * self.warmup_frac)
        capped = min(raw, self.max_warmup_steps) if self.max_warmup_steps is not None else raw
        return min(total_steps - 1, capped)

    def to_optim_config(self, total_steps: int) -> OptimConfig:
        """Build a Phase 0 ``OptimConfig`` matching this ``FlatTrainConfig``."""
        return OptimConfig(
            muon_lr=self.muon_lr,
            adamw_lr=self.adamw_lr,
            muon_weight_decay=self.muon_weight_decay,
            adamw_weight_decay=self.adamw_weight_decay,
            grad_clip_norm=self.grad_clip,
            warmup_steps=self.resolve_warmup_steps(total_steps),
            total_steps=total_steps,
            stable_frac=self.stable_frac,
            min_lr_ratio=self.min_lr_ratio,
        )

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
        from mnemos.io.atomic import atomic_write_text

        return atomic_write_text(path, self.model_dump_json(indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path | str) -> FlatTrainConfig:
        """Load and validate ``FlatTrainConfig`` from JSON."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))
