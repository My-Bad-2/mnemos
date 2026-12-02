from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest
import torch
from safetensors.torch import load_file as load_safetensors_torch

from mnemos.cli.train_p2 import main as train_p2_cli_main
from mnemos.config import (
    DataBucket,
    LicenseClass,
    MonitorConfig,
    Phase2ModelConfig,
    Phase2TrainConfig,
)
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.train.loop_p2 import train_phase2
from mnemos.viz.logger import JsonlMetricTailer

if TYPE_CHECKING:
    from pathlib import Path


def _build_p2_smoke_shards(tmp_path: Path) -> Path:
    shard_dir = tmp_path / "p2_shards"
    prose = (
        "MNEMOS processes raw UTF-8 byte streams without subword tokenizers. "
        "Fast-weight delta-rule mixers remember long-range structure across sequences. "
    )
    builder = ByteShardBuilder(
        shard_dir,
        max_shard_bytes=16_384,
        min_doc_bytes=32,
        val_frac=0.0,
        test_frac=0.0,
    )
    for i in range(8):
        builder.add_document(
            RawDocument(
                doc_id=f"p2-tr-{i}",
                text=f"[Train {i}] {prose * 12}\n",
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url=f"local://p2-tr-{i}",
                date="2026-11-30",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
    builder.add_document(
        RawDocument(
            doc_id="p2-val-0",
            text=f"[Val 0] {prose * 6}\n",
            source="fixture",
            license=LicenseClass.PUBLIC_DOMAIN,
            url="local://p2-val-0",
            date="2026-11-30",
            bucket=DataBucket.ENGLISH,
            split="val",
        )
    )
    builder.finalize()
    return shard_dir


@pytest.mark.bpb
def test_phase2_exact_cuda_resume_with_muon_and_adamw(tmp_path: Path) -> None:
    shard_dir = _build_p2_smoke_shards(tmp_path)
    m_cfg = Phase2ModelConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        head_dim=16,
        ffn_hidden=64,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3,),
        ngram_buckets=64,
    )
    cfg = Phase2TrainConfig(
        run_name="p2-resume-smoke",
        seed=42,
        total_bytes=None,
        max_steps=8,
        seq_len=64,
        batch_size=4,
        grad_accum_steps=1,
        muon_lr=1e-2,
        adamw_lr=3e-3,
        log_every_steps=1,
        eval_every_steps=100,
        checkpoint_every_steps=4,
        prefetch_batches=0,
        compile_model=False,
        deterministic=True,
        model=m_cfg,
        monitor=MonitorConfig(enabled=False, save_png=False),
    )

    run_a = tmp_path / "run_a"
    res_a = train_phase2(shard_dir, run_a, config=cfg, device="cuda")
    recs_a = [r for r in JsonlMetricTailer(res_a.metrics_path).poll() if r.event == "train"]
    step5_a = next(r for r in recs_a if r.step == 5)

    run_b = tmp_path / "run_b"
    ckpt_4 = run_a / "checkpoints" / "step_0000004"
    res_b = train_phase2(shard_dir, run_b, config=cfg, device="cuda", resume_from=ckpt_4)
    recs_b = [r for r in JsonlMetricTailer(res_b.metrics_path).poll() if r.event == "train"]
    step5_b = next(r for r in recs_b if r.step == 5)

    assert step5_b.train_bpb == step5_a.train_bpb
    assert step5_b.ce_loss == step5_a.ce_loss
    assert res_b.last_train_bpb == res_a.last_train_bpb

    w_a = load_safetensors_torch(str(res_a.final_checkpoint / "weights.safetensors"))
    w_b = load_safetensors_torch(str(res_b.final_checkpoint / "weights.safetensors"))
    for key in w_a:
        assert torch.equal(w_a[key], w_b[key]), f"Weight mismatch on {key}"


@pytest.mark.bpb
def test_phase2_train_saves_gate_report_and_training_curve(tmp_path: Path) -> None:
    shard_dir = _build_p2_smoke_shards(tmp_path)
    out_dir = tmp_path / "p2_smoke"
    m_cfg = Phase2ModelConfig(
        d_model=32,
        n_layers=2,
        n_heads=2,
        head_dim=16,
        ffn_hidden=64,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3,),
        ngram_buckets=64,
    )
    cfg = Phase2TrainConfig(
        run_name="p2-smoke",
        seed=1337,
        total_bytes=None,
        max_steps=12,
        seq_len=64,
        batch_size=4,
        grad_accum_steps=2,
        log_every_steps=2,
        eval_every_steps=6,
        checkpoint_every_steps=6,
        prefetch_batches=2,
        compile_model=False,
        model=m_cfg,
        monitor=MonitorConfig(enabled=False, save_png=True, png_dpi=100),
    )

    res = train_phase2(shard_dir, out_dir, config=cfg, device="cuda")
    assert res.steps_completed == 12
    assert res.unrecovered_spikes == 0
    assert res.curve_png is not None
    assert res.curve_png.exists()
    assert (out_dir / "gate_report.json").exists()
    report = json.loads((out_dir / "gate_report.json").read_text(encoding="utf-8"))
    assert "flops_per_byte" in report
    assert "cache_bytes_per_stream" in report
    train_recs = [r for r in JsonlMetricTailer(res.metrics_path).poll() if r.event == "train"]
    assert train_recs
    assert all(r.z_loss is not None and 0.0 < r.z_loss < 0.1 for r in train_recs)


@pytest.mark.bpb
def test_mnemos_train_p2_cli_smoke_builds_25m_and_runs_1_step(tmp_path: Path) -> None:
    shard_dir = _build_p2_smoke_shards(tmp_path)
    out_dir = tmp_path / "cli_p2"
    # Note: gate returns 1 on an untrained 1-step 25M model (BPB > 1.60), so verify artifacts
    rc = train_p2_cli_main(
        [
            "--shard-dir",
            str(shard_dir),
            "--output-dir",
            str(out_dir),
            "--seq-len",
            "64",
            "--batch-size",
            "2",
            "--max-steps",
            "1",
            "--no-compile",
            "--device",
            "cuda",
        ]
    )
    assert rc in {0, 1}
    assert (out_dir / "checkpoints" / "final" / "weights.safetensors").exists()
    assert (out_dir / "gate_report.json").exists()

    out_dir_zero = tmp_path / "cli_p2_zero_z"
    rc_zero = train_p2_cli_main(
        [
            "--shard-dir",
            str(shard_dir),
            "--output-dir",
            str(out_dir_zero),
            "--seq-len",
            "64",
            "--batch-size",
            "2",
            "--max-steps",
            "1",
            "--z-loss-weight",
            "0.0",
            "--no-compile",
            "--device",
            "cuda",
        ]
    )
    assert rc_zero in {0, 1}
    zero_recs = [r for r in JsonlMetricTailer(out_dir_zero / "metrics.jsonl").poll() if r.event == "train"]
    assert zero_recs
    assert zero_recs[-1].z_loss == 0.0
