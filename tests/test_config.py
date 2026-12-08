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
from typing import TYPE_CHECKING

import jax.numpy as jnp
import pytest
from pydantic import ValidationError

from mnemos.config import (
    VOCAB_SIZE,
    CheckpointMeta,
    EngineConfig,
    ModeFlag,
    OptimConfig,
    Phase1ModelConfig,
    Phase1TrainConfig,
    SourceTag,
    SpecialByte,
    UTF8Role,
    resolve_dtype,
    source_loss_weights,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.eng
def test_constants_and_source_loss_weights() -> None:
    assert VOCAB_SIZE == 260
    assert SpecialByte.BOS == 256
    assert SpecialByte.EOS == 257
    assert SpecialByte.PAD == 258
    assert SpecialByte.SILENT == 259
    assert len(UTF8Role) == 7
    assert len(SourceTag) == 8

    factual = source_loss_weights(ModeFlag.FACTUAL)
    assert factual[SourceTag.DOCUMENT] == 1.0
    assert factual[SourceTag.USER] == 1.0
    assert factual[SourceTag.TOOL] == 1.0
    assert factual[SourceTag.VERIFIED] == 1.0
    assert factual[SourceTag.TEACHER] == 1.0
    assert factual[SourceTag.OWN_OUTPUT] == 0.0
    assert factual[SourceTag.UNKNOWN] == 0.0
    assert factual[SourceTag.IMAGINED] == 0.0

    creative = source_loss_weights(ModeFlag.CREATIVE)
    assert creative[SourceTag.OWN_OUTPUT] == 0.0
    assert creative[SourceTag.UNKNOWN] == 0.0
    assert creative[SourceTag.IMAGINED] == 1.0


@pytest.mark.eng
def test_engine_config_validation_and_hash(tmp_path: Path) -> None:
    cfg = EngineConfig()
    assert cfg.compute_jnp_dtype() == jnp.dtype(jnp.bfloat16)
    assert cfg.state_jnp_dtype() == jnp.dtype(jnp.float32)
    assert resolve_dtype("float64") == jnp.dtype(jnp.float64)
    assert len(cfg.config_hash()) == 16
    assert cfg.config_hash() == EngineConfig().config_hash()

    out_path = tmp_path / "engine.json"
    cfg.to_json(out_path)
    reloaded = EngineConfig.from_json(out_path)
    assert reloaded == cfg
    assert reloaded.config_hash() == cfg.config_hash()


@pytest.mark.eng
def test_config_rejects_invalid_values_and_extras() -> None:
    with pytest.raises(ValidationError):
        EngineConfig(d_model=384, n_heads=5, head_dim=64)

    with pytest.raises(ValidationError):
        EngineConfig(state_dtype="bfloat16")

    with pytest.raises(ValidationError):
        EngineConfig(ngram_orders=(4, 3))

    with pytest.raises(ValidationError):
        OptimConfig(muon_lr=math.nan)

    with pytest.raises(ValidationError):
        OptimConfig(adamw_betas=(1.0, 0.95))

    with pytest.raises(ValidationError):
        EngineConfig.model_validate({"unknown_field": 123})


@pytest.mark.eng
def test_checkpoint_meta_atomic_roundtrip(tmp_path: Path) -> None:
    cfg = EngineConfig()
    meta = CheckpointMeta(
        step=42,
        config_hash=cfg.config_hash(),
        tokens_seen=4200,
        loss=1.25,
        backend="xla",
        created_utc="2026-12-07T00:00:00+00:00",
        extra={"phase": "p0"},
    )
    meta_path = tmp_path / "meta.json"
    meta.to_json(meta_path)
    loaded = CheckpointMeta.from_json(meta_path)
    assert loaded == meta


@pytest.mark.bpb
def test_phase1_model_and_warmup_schedule_config() -> None:
    default_model = Phase1ModelConfig()
    assert default_model.activation == "swiglu"
    assert default_model.expected_mlp_params == 1_181_952

    legacy_gelu = Phase1ModelConfig(
        hidden_dims=(1024, 512),
        activation="gelu",
        use_pos_embed=False,
        use_rms_norm=False,
        use_residual=False,
    )
    assert legacy_gelu.expected_mlp_params == 1_197_824

    capped_train = Phase1TrainConfig(
        total_bytes=526_968_792,
        batch_size=256,
        warmup_frac=0.05,
        max_warmup_steps=2000,
    )
    assert capped_train.warmup_steps == 2000

    byte_warmup = Phase1TrainConfig(
        total_bytes=50_000_000,
        batch_size=4096,
        warmup_bytes=2_000_000,
        max_warmup_steps=5000,
    )
    assert byte_warmup.warmup_steps == math.ceil(2_000_000 / 4096)

    epoch_cfg = Phase1TrainConfig(total_bytes=None, epochs=2.0, batch_size=128)
    assert epoch_cfg.resolve_total_steps(num_windows=1000) == math.ceil(2000 / 128)
    assert epoch_cfg.resolve_warmup_steps(epoch_cfg.resolve_total_steps(num_windows=1000)) == 1
    with pytest.raises(ValueError, match="num_windows"):
        _ = epoch_cfg.total_steps

    frac_epoch_cfg = Phase1TrainConfig(total_bytes=None, epochs=0.5, batch_size=100)
    assert frac_epoch_cfg.resolve_total_steps(num_windows=500) == 3

    with pytest.raises(ValidationError):
        Phase1TrainConfig(total_bytes=None, max_steps=None, epochs=None)
