from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import load_file as load_safetensors_torch

from mnemos.cli.train import main as train_cli_main
from mnemos.config import DataBucket, LicenseClass, MonitorConfig, Phase1ModelConfig, TrainConfig
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.train.loop import cosine_warmup_lr, train_phase1
from mnemos.viz.logger import JsonlMetricTailer

if TYPE_CHECKING:
    from pathlib import Path


def _build_phase1_fixture_shards(tmp_path: Path) -> Path:
    """Create structured Latin-script train + val shards for fast Phase 1 gate verification."""
    shard_dir = tmp_path / "shards"
    prose = (
        "MNEMOS processes raw UTF-8 byte streams without subword tokenizers. "
        "Delta-rule fast weights and episodic memory unify prose, code, and mathematics. "
        "Exact provenance tracking guarantees verbatim quotes from verified sources. "
    )
    builder = ByteShardBuilder(
        shard_dir,
        max_shard_bytes=8192,
        min_doc_bytes=16,
        val_frac=0.0,
        test_frac=0.0,
    )
    for i in range(6):
        builder.add_document(
            RawDocument(
                doc_id=f"p1-tr-{i}",
                text=f"[Chapter {i}] {prose * 30}\n",
                source="local_fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://p1-tr-{i}",
                date="2026-11-29",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    builder.add_document(
        RawDocument(
            doc_id="p1-val-0",
            text=f"[Validation] {prose * 5}\n",
            source="local_fixture",
            license=LicenseClass.PUBLIC_DOMAIN,
            url="local://p1-val-0",
            date="2026-11-29",
            bucket=DataBucket.ENGLISH,
            split="val",
        )
    )
    builder.finalize()
    return shard_dir


@pytest.mark.bpb
def test_cosine_warmup_lr_schedule_boundaries() -> None:
    assert cosine_warmup_lr(
        1, total_steps=100, warmup_steps=10, base_lr=1e-3, min_lr_ratio=0.1
    ) == pytest.approx(1e-4)
    assert cosine_warmup_lr(
        10, total_steps=100, warmup_steps=10, base_lr=1e-3, min_lr_ratio=0.1
    ) == pytest.approx(1e-3)
    assert cosine_warmup_lr(
        100, total_steps=100, warmup_steps=10, base_lr=1e-3, min_lr_ratio=0.1
    ) == pytest.approx(1e-4)


@pytest.mark.bpb
def test_phase1_end_to_end_gate_and_artifacts(tmp_path: Path) -> None:
    """Phase 1 Gates #2 & #3: Bigram >= 15% below unigram, MLP >= 10% below bigram + telemetry PNG."""
    shard_dir = _build_phase1_fixture_shards(tmp_path)
    out_dir = tmp_path / "run_p1"
    cfg = TrainConfig(
        run_name="p1-gate-smoke",
        seed=1337,
        total_bytes=128 * 140,
        batch_size=128,
        lr=5e-3,
        warmup_frac=0.1,
        log_every_steps=10,
        eval_every_steps=70,
        checkpoint_every_steps=70,
        model=Phase1ModelConfig(embed_dim=32, hidden_dims=(128, 64)),
        monitor=MonitorConfig(enabled=False, save_png=True, png_dpi=100),
    )

    result = train_phase1(shard_dir, out_dir, config=cfg, device="cuda")
    assert result.gate_report.bigram_gate_passed is True
    assert result.gate_report.mlp_gate_passed is True
    assert result.gate_report.passed is True
    assert result.bigram_path.exists()
    assert (result.final_checkpoint / "weights.safetensors").exists()
    assert result.metrics_path.exists()
    assert result.curve_png is not None
    assert result.curve_png.exists()

    report_json = json.loads((out_dir / "gate_report.json").read_text(encoding="utf-8"))
    assert report_json["passed"] is True


@pytest.mark.bpb
def test_phase1_exact_cuda_resume_identical_next_step_loss_and_weights(tmp_path: Path) -> None:
    """Phase 1 Gate #4: Exact resume produces bit-identical next-step loss and final weights on CUDA."""
    shard_dir = _build_phase1_fixture_shards(tmp_path)
    cfg = TrainConfig(
        run_name="p1-resume-test",
        seed=42,
        total_bytes=64 * 20,
        batch_size=64,
        lr=3e-3,
        warmup_frac=0.1,
        log_every_steps=1,
        eval_every_steps=100,
        checkpoint_every_steps=10,
        model=Phase1ModelConfig(embed_dim=16, hidden_dims=(32, 16)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )

    # Run A: uninterrupted 20 steps (saves step_0000010 along the way)
    run_a_dir = tmp_path / "run_a"
    res_a = train_phase1(shard_dir, run_a_dir, config=cfg, device="cuda")
    recs_a = [r for r in JsonlMetricTailer(res_a.metrics_path).poll() if r.event == "train"]
    step11_a = next(r for r in recs_a if r.step == 11)

    # Run B: resume from Run A's step_0000010 checkpoint and run steps 11..20
    run_b_dir = tmp_path / "run_b"
    ckpt_10 = run_a_dir / "checkpoints" / "step_0000010"
    res_b = train_phase1(shard_dir, run_b_dir, config=cfg, device="cuda", resume_from=ckpt_10)
    recs_b = [r for r in JsonlMetricTailer(res_b.metrics_path).poll() if r.event == "train"]
    step11_b = next(r for r in recs_b if r.step == 11)

    assert step11_b.train_bpb == step11_a.train_bpb
    assert step11_b.ce_loss == step11_a.ce_loss
    assert res_b.last_train_bpb == res_a.last_train_bpb

    weights_a = load_safetensors_torch(str(res_a.final_checkpoint / "weights.safetensors"))
    weights_b = load_safetensors_torch(str(res_b.final_checkpoint / "weights.safetensors"))
    for key in weights_a:
        assert torch.equal(weights_a[key], weights_b[key]), f"Weight mismatch on {key}"


@pytest.mark.bpb
def test_mnemos_train_cli_smoke(tmp_path: Path) -> None:
    shard_dir = _build_phase1_fixture_shards(tmp_path)
    out_dir = tmp_path / "cli_run"
    rc = train_cli_main(
        [
            "--shard-dir",
            str(shard_dir),
            "--output-dir",
            str(out_dir),
            "--total-bytes",
            str(128 * 140),
            "--batch-size",
            "128",
            "--lr",
            "5e-3",
            "--log-every",
            "20",
            "--eval-every",
            "70",
            "--ckpt-every",
            "140",
            "--device",
            "cuda",
        ]
    )
    assert rc == 0
    assert (out_dir / "training_curve.png").exists()
