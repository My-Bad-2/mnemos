from __future__ import annotations

import json
from pathlib import Path

import pytest

from mnemos.cli.eval_p2 import main as eval_p2_cli_main
from mnemos.config import (
    DataBucket,
    LicenseClass,
    MonitorConfig,
    Phase2ModelConfig,
    Phase2TrainConfig,
)
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.models.mixer_lm import MnemosMixerLM
from mnemos.train.loop_p2 import train_phase2


def _build_phase2_memory_shards(tmp_path: Path) -> Path:
    """Structured multi-document Latin-script shards with long-range intra-document repetition.

    Late sequence positions (64..127) benefit from in-context fast-weight recall over prefix (0..31).
    """
    shard_dir = tmp_path / "p2_gate_shards"
    template = (
        "MNEMOS delta-rule fast weights store key-value bindings across raw UTF-8 byte streams. "
        "Exact provenance and zero-tokenizer compression unify English prose, code, and math. "
    )
    builder = ByteShardBuilder(
        shard_dir,
        max_shard_bytes=32_768,
        min_doc_bytes=32,
        val_frac=0.0,
        test_frac=0.0,
    )
    for i in range(6):
        builder.add_document(
            RawDocument(
                doc_id=f"p2g-tr-{i}",
                text=f"[Article {i}] {template * 12}\n",
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://p2g-tr-{i}",
                date="2026-11-30",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    for split in ("val", "test"):
        builder.add_document(
            RawDocument(
                doc_id=f"p2g-{split}-0",
                text=f"[Article {split}] {template * 8}\n",
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://p2g-{split}-0",
                date="2026-11-30",
                bucket=DataBucket.ENGLISH,
                split=split,
            )
        )
    builder.finalize()
    return shard_dir


@pytest.mark.bpb
def test_canonical_phase2_json_config_matches_25m_plan_spec() -> None:
    cfg_path = Path("configs/phase2.json")
    assert cfg_path.exists()
    cfg = Phase2TrainConfig.from_json(cfg_path.read_text(encoding="utf-8"))

    assert cfg.run_name == "mnemos-p2-mixer-25m"
    assert cfg.total_bytes is None
    assert cfg.max_steps is None
    assert cfg.seq_len == 1024
    assert cfg.batch_size == 64
    assert cfg.bytes_per_step == 65_536
    assert cfg.model.expected_non_embed_params == 16_701_504

    model = MnemosMixerLM(cfg.model)
    assert model.non_embed_parameters == 16_701_504
    assert 30e6 <= model.flops_per_byte() <= 42e6


@pytest.mark.bpb
def test_phase2_end_to_end_gate_and_eval_p2_cli(tmp_path: Path) -> None:
    shard_dir = _build_phase2_memory_shards(tmp_path)
    out_dir = tmp_path / "p2_gate_run"

    m_cfg = Phase2ModelConfig(
        d_model=48,
        n_layers=2,
        n_heads=3,
        head_dim=16,
        ffn_hidden=96,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
    )
    cfg = Phase2TrainConfig(
        run_name="p2-gate-smoke",
        seed=1337,
        total_bytes=None,
        max_steps=45,
        seq_len=128,
        batch_size=8,
        muon_lr=2e-2,
        adamw_lr=5e-3,
        log_every_steps=15,
        eval_every_steps=100,
        checkpoint_every_steps=100,
        prefetch_batches=2,
        compile_model=False,
        model=m_cfg,
        monitor=MonitorConfig(enabled=False, save_png=True, png_dpi=100),
    )

    res = train_phase2(
        shard_dir,
        out_dir,
        config=cfg,
        device="cuda",
        phase1_english_bpb=1.8028,
    )
    assert res.unrecovered_spikes == 0
    assert res.gate_report.english_bpb < 1.60
    assert res.gate_report.beats_phase1_passed is True
    assert res.gate_report.cache_bytes_per_stream > 0

    # Verify standalone mnemos-eval-p2 CLI against the frozen test split
    eval_out = tmp_path / "test_eval.json"
    rc = eval_p2_cli_main(
        [
            "--shard-dir",
            str(shard_dir),
            "--split",
            "test",
            "--checkpoint",
            str(res.final_checkpoint),
            "--phase1-bpb",
            "1.8028",
            "--seq-len",
            "128",
            "--batch-size",
            "8",
            "--device",
            "cuda",
            "--out",
            str(eval_out),
        ]
    )
    assert rc in {0, 1}
    assert eval_out.exists()
    payload = json.loads(eval_out.read_text(encoding="utf-8"))
    assert payload["english_bpb"] < 1.60
    assert payload["beats_phase1_passed"] is True
