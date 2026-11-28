from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from mnemos.cli.monitor import main as monitor_cli_main
from mnemos.config import MonitorConfig
from mnemos.train.logger import MetricRecord, MetricsLogger
from mnemos.train.monitor import LiveTrainingMonitor, format_bytes, format_duration

if TYPE_CHECKING:
    from pathlib import Path

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


@pytest.mark.viz
def test_monitor_formatting_helpers() -> None:
    assert format_duration(65) == "01:05"
    assert format_duration(3661) == "01:01:01"
    assert format_bytes(512) == "512 B"
    assert format_bytes(12_500) == "12.5 kB"
    assert format_bytes(50_000_000) == "50.00 MB"
    assert format_bytes(2_500_000_000) == "2.50 GB"


@pytest.mark.viz
def test_live_monitor_headless_ingests_decimates_and_saves_valid_png(tmp_path: Path) -> None:
    out_png = tmp_path / "training_curve.png"
    cfg = MonitorConfig(enabled=False, save_png=True, max_points=100, png_dpi=100)

    with LiveTrainingMonitor(
        cfg,
        run_name="test-run",
        total_bytes=50_000_000,
        total_steps=300,
        output_png=out_png,
    ) as monitor:
        assert monitor.is_interactive is False
        monitor.record(
            MetricRecord(
                event="baseline",
                step=0,
                bytes_seen=0,
                wall_time_s=0.0,
                unigram_bpb=4.55,
                bigram_bpb=3.42,
                target_bpb=3.08,
                split="val",
            )
        )
        for step in range(1, 251):
            monitor.record(
                MetricRecord(
                    event="train",
                    step=step,
                    bytes_seen=step * 256,
                    wall_time_s=step * 0.01,
                    train_bpb=4.5 - 1.5 * (step / 250.0),
                    ce_loss=(4.5 - 1.5 * (step / 250.0)) * 0.693147,
                    z_loss=0.02,
                    lr=3e-3 * (1.0 - step / 300.0),
                    grad_norm=0.75,
                    bytes_per_sec=120_000.0,
                    step_ms=2.1,
                )
            )
            if step % 50 == 0:
                monitor.record(
                    MetricRecord(
                        event="eval",
                        step=step,
                        bytes_seen=step * 256,
                        wall_time_s=step * 0.01,
                        val_bpb=4.4 - 1.4 * (step / 250.0),
                        ce_loss=2.5,
                        split="val",
                    )
                )

        # Stride-2 decimation must keep buffer bounded <= max_points
        assert monitor.train_points <= cfg.max_points
        assert monitor.eval_points == 5

    assert out_png.exists()
    raw = out_png.read_bytes()
    assert raw.startswith(_PNG_MAGIC)
    assert len(raw) > 5_000


@pytest.mark.viz
def test_mnemos_monitor_cli_once_renders_png_from_jsonl(tmp_path: Path) -> None:
    log_path = tmp_path / "metrics.jsonl"
    png_path = tmp_path / "summary.png"

    with MetricsLogger(log_path) as logger:
        logger.log_baselines(unigram_bpb=4.6, bigram_bpb=3.5, target_bpb=3.15)
        for step in range(1, 25):
            logger.log_train(
                step=step,
                bytes_seen=step * 256,
                train_bpb=4.2 - 0.04 * step,
                ce_loss=2.8 - 0.02 * step,
                z_loss=0.01,
                lr=3e-3,
                grad_norm=0.6,
                bytes_per_sec=95_000.0,
                step_ms=2.7,
            )
        logger.log_eval(step=24, bytes_seen=24 * 256, val_bpb=3.12, ce_loss=2.16)

    rc = monitor_cli_main(
        [
            "--log",
            str(log_path),
            "--once",
            "--no-gui",
            "--save-png",
            str(png_path),
            "--total-bytes",
            "50000000",
        ]
    )
    assert rc == 0
    assert png_path.exists()
    assert png_path.read_bytes().startswith(_PNG_MAGIC)
