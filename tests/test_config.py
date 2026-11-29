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
    DataBucket,
    EngineConfig,
    LicenseClass,
    ModeFlag,
    MonitorConfig,
    OptimConfig,
    Phase1ModelConfig,
    ShardManifestEntry,
    SourceTag,
    SpecialByte,
    TrainConfig,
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


@pytest.mark.bpb
def test_phase1_model_config_exact_plan_param_count() -> None:
    cfg = Phase1ModelConfig()
    # Plan §7.8: 256*64 + (512*1024+1024) + (1024*512+512) + (512*256+256) = 1,197,824
    assert cfg.expected_mlp_params == 1_197_824
    assert len(cfg.config_hash()) == 16
    assert cfg.config_hash() == Phase1ModelConfig().config_hash()

    with pytest.raises(ValidationError):
        Phase1ModelConfig(hidden_dims=())
    with pytest.raises(ValidationError):
        Phase1ModelConfig(hidden_dims=(512, 0))
    with pytest.raises(ValidationError):
        Phase1ModelConfig(vocab_size=128)
    with pytest.raises(ValidationError):
        Phase1ModelConfig(bigram_smoothing=0.0)


@pytest.mark.bpb
def test_shard_manifest_entry_validation_and_jsonl_roundtrip() -> None:
    entry = ShardManifestEntry(
        doc_id="cc-0001",
        source="common_corpus",
        license=LicenseClass.PUBLIC_DOMAIN,
        url="https://example.org/doc/0001",
        date="2026-11-27",
        bucket=DataBucket.ENGLISH,
        split="train",
        num_bytes=4096,
        xxhash64="0123456789abcdef",
        shard_id=0,
        byte_offset=0,
    )
    restored = ShardManifestEntry.from_jsonl(entry.to_jsonl())
    assert restored == entry

    # Non-open licenses (NC/ND/proprietary) must be rejected at schema level
    with pytest.raises(ValidationError):
        ShardManifestEntry(
            doc_id="bad-lic",
            source="unknown",
            license="cc_by_nc",  # type: ignore[arg-type]
            url="https://example.org/bad",
            date="2026-11-27",
            bucket=DataBucket.ENGLISH,
            split="train",
            num_bytes=128,
            xxhash64="0123456789abcdef",
            shard_id=0,
            byte_offset=0,
        )

    # Reject bad xxhash64 format and impossible calendar dates
    with pytest.raises(ValidationError):
        ShardManifestEntry(
            doc_id="bad-hash",
            source="common_corpus",
            license=LicenseClass.PERMISSIVE,
            url="https://example.org/bad",
            date="2026-11-27",
            bucket=DataBucket.CODE,
            split="val",
            num_bytes=128,
            xxhash64="NOT_A_VALID_HASH",
            shard_id=0,
            byte_offset=0,
        )
    with pytest.raises(ValidationError):
        ShardManifestEntry(
            doc_id="bad-date",
            source="common_corpus",
            license=LicenseClass.CC_BY,
            url="https://example.org/bad",
            date="2026-02-30",
            bucket=DataBucket.MATH,
            split="test",
            num_bytes=128,
            xxhash64="0123456789abcdef",
            shard_id=0,
            byte_offset=0,
        )


@pytest.mark.viz
def test_monitor_config_validation_and_defaults() -> None:
    cfg = MonitorConfig()
    assert cfg.enabled is False
    assert cfg.save_png is True
    assert cfg.min_refresh_sec == 0.25
    assert cfg.max_points is None

    bounded = MonitorConfig(max_points=50, png_dpi=800)
    assert bounded.max_points == 50
    assert bounded.png_dpi == 800

    with pytest.raises(ValidationError):
        MonitorConfig(ema_alpha=0.0)
    with pytest.raises(ValidationError):
        MonitorConfig(max_points=0)
    with pytest.raises(ValidationError):
        MonitorConfig(figsize=(-10.0, 6.0))


@pytest.mark.bpb
def test_train_config_consistency_hash_and_json_roundtrip() -> None:
    cfg = TrainConfig()
    assert cfg.window_bytes == 9
    assert cfg.target_bytes_per_step == 256
    assert cfg.total_bytes is None
    assert cfg.epochs is None
    assert cfg.max_steps is None
    assert cfg.keep_last_checkpoints is None
    assert cfg.total_steps is None
    assert cfg.warmup_steps == 0

    bounded = TrainConfig(total_bytes=50_000_000)
    assert bounded.total_steps == 195_313
    assert bounded.warmup_steps == int(195_313 * 0.05)

    restored = TrainConfig.from_json(cfg.to_json())
    assert restored == cfg
    assert restored.config_hash() == cfg.config_hash()

    # Mismatched context_len between TrainConfig and Phase1ModelConfig must fail fast
    with pytest.raises(ValidationError, match="context_len"):
        TrainConfig(context_len=16, model=Phase1ModelConfig(context_len=8))
