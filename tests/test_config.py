from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from pydantic import ValidationError

from mnemos.config import (
    NUM_MODES,
    NUM_SOURCE_TAGS,
    NUM_UTF8_ROLES,
    VOCAB_SIZE,
    CheckpointMeta,
    EngineConfig,
    ModeFlag,
    OptimConfig,
    SourceTag,
    SpecialByte,
    UTF8Role,
    source_loss_weights,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.eng
def test_enum_constants_match_plan_spec() -> None:
    assert VOCAB_SIZE == 260
    assert SpecialByte.BOS == 256
    assert SpecialByte.SILENT == 259
    assert NUM_UTF8_ROLES == 7
    assert UTF8Role.CONTROL == 6
    assert NUM_SOURCE_TAGS == 8
    assert NUM_MODES == 2


@pytest.mark.halu
def test_source_loss_weights_zero_own_output_and_gate_imagined() -> None:
    factual = source_loss_weights(ModeFlag.FACTUAL)
    creative = source_loss_weights(ModeFlag.CREATIVE)

    assert len(factual) == NUM_SOURCE_TAGS
    assert factual[SourceTag.DOCUMENT] == 1.0
    assert factual[SourceTag.USER] == 1.0
    assert factual[SourceTag.TOOL] == 1.0
    assert factual[SourceTag.VERIFIED] == 1.0
    assert factual[SourceTag.TEACHER] == 1.0
    assert factual[SourceTag.OWN_OUTPUT] == 0.0
    assert factual[SourceTag.UNKNOWN] == 0.0
    assert factual[SourceTag.IMAGINED] == 0.0

    assert creative[SourceTag.OWN_OUTPUT] == 0.0
    assert creative[SourceTag.IMAGINED] == 1.0


@pytest.mark.eng
def test_engine_config_validation_guards() -> None:
    # Mismatched d_model != n_heads * head_dim
    with pytest.raises(ValidationError, match="must equal"):
        EngineConfig(d_model=256, n_heads=6, head_dim=64)

    # Non-power-of-two delta chunk size
    with pytest.raises(ValidationError, match="power of 2"):
        EngineConfig(delta_chunk_size=48)

    # Extra unknown field forbidden
    with pytest.raises(ValidationError):
        EngineConfig.model_validate({"d_model": 384, "unexpected_key": 123})

    # Invalid AdamW beta
    with pytest.raises(ValidationError, match="adam_betas"):
        OptimConfig(adam_betas=(0.9, 1.0))


@pytest.mark.eng
def test_engine_config_immutability_and_hash_determinism() -> None:
    cfg_a = EngineConfig()
    cfg_b = EngineConfig()
    cfg_c = EngineConfig(d_model=128, n_heads=2, head_dim=64)

    assert cfg_a.config_hash() == cfg_b.config_hash()
    assert cfg_a.config_hash() != cfg_c.config_hash()
    assert len(cfg_a.config_hash()) == 16

    with pytest.raises(ValidationError):
        cfg_a.d_model = 512  # type: ignore[misc]


@pytest.mark.eng
def test_engine_config_json_roundtrip(tmp_path: Path) -> None:
    cfg = EngineConfig(d_model=256, n_heads=4, head_dim=64, delta_chunk_size=32)
    out = tmp_path / "configs" / "phase0.json"
    cfg.to_json_file(out)

    loaded = EngineConfig.from_json_file(out)
    assert loaded == cfg
    assert loaded.config_hash() == cfg.config_hash()


@pytest.mark.eng
def test_checkpoint_meta_serialization() -> None:
    cfg = EngineConfig()
    meta = CheckpointMeta(config_hash=cfg.config_hash(), step=100, config=cfg)
    raw = meta.model_dump_json()
    restored = CheckpointMeta.model_validate_json(raw)
    assert restored == meta
