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

import json
from typing import TYPE_CHECKING

import pytest

from mnemos.cli import monitor as monitor_cli
from mnemos.viz.dashboard import LiveTrainingMonitor
from mnemos.viz.logger import JsonlMetricTailer, MetricsLogger

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.viz
def test_metrics_logger_partial_tailer_and_headless_png(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    tailer = JsonlMetricTailer(metrics_path)
    assert tailer.poll() == []

    with MetricsLogger(metrics_path) as logger:
        logger.log(
            {
                "step": 1,
                "train_bpb": 5.5,
                "train_ce": 3.8,
                "train_z": 0.01,
                "grad_norm": 1.2,
                "lr": 3e-4,
                "bytes_per_sec": 100_000.0,
                "step_ms": 2.5,
            }
        )

    # Simulate an incomplete trailing line written concurrently by a producer.
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write('{"step":2,"train_bpb":4.1')

    batch1 = tailer.poll()
    assert len(batch1) == 1
    assert batch1[0]["step"] == 1

    # Complete the partial line.
    with metrics_path.open("a", encoding="utf-8") as handle:
        handle.write(',"val_bpb":4.2}\n')

    batch2 = tailer.poll()
    assert len(batch2) == 1
    assert batch2[0]["step"] == 2
    assert batch2[0]["val_bpb"] == 4.2

    # Verify decimation and headless PNG export.
    png_path = tmp_path / "curve.png"
    mon = LiveTrainingMonitor(
        title="Test Monitor",
        unigram_bpb=4.8,
        bigram_bpb=3.2,
        total_steps=100,
        max_points=10,
        dpi=100,
        headless=True,
    )
    try:
        many = [
            {
                "step": i,
                "tokens_seen": i * 4096,
                "train_bpb": 4.0 - 0.05 * i,
                "train_ce": 2.8 - 0.03 * i,
                "train_z": 0.001 + 0.01 * i,
                "val_bpb": 3.5 - 0.04 * i if i % 10 == 0 else None,
                "grad_norm": 0.5,
                "lr": 1e-3,
                "bytes_per_sec": 2_000_000.0 if i > 12 else 200_000.0,
                "step_ms": 200.0 if i == 1 else 1.2,
            }
            for i in range(1, 25)
        ]
        # Strip None val_bpb keys to mimic real logger records.
        clean = [{k: v for k, v in r.items() if v is not None} for r in many]
        mon.update(clean)
        assert len(mon._steps) <= 10
        assert mon._ax_z.get_ylabel() == "Z-Loss"
        assert mon._ax_loss.get_ylabel() == "CE (nats)"
        assert mon._ax_perf.get_ylabel() == "Throughput (MB/s)"
        assert mon._ax_lat.get_ylabel() == "Latency (ms/step)"
        status_str = mon._status_text.get_text()
        assert "step 24/100" in status_str
        assert "bpb" in status_str
        assert "ETA" in status_str
        mon.export_png(png_path)
    finally:
        mon.close()

    png_bytes = png_path.read_bytes()
    assert png_bytes[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png_bytes) > 5_000

    # Smoke-test mnemos-monitor --once CLI.
    cli_png = tmp_path / "cli_curve.png"
    rc = monitor_cli.main(
        [
            "--metrics",
            str(metrics_path),
            "--png",
            str(cli_png),
            "--unigram-bpb",
            "4.8",
            "--bigram-bpb",
            "3.2",
            "--once",
        ]
    )
    assert rc == 0
    assert cli_png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert json.loads(metrics_path.read_text(encoding="utf-8").splitlines()[0])["step"] == 1
