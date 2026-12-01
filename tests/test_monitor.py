from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING

import matplotlib
import pytest

from mnemos.cli.monitor import main as monitor_cli_main
from mnemos.config import MonitorConfig
from mnemos.viz.dashboard import LiveTrainingMonitor, format_bytes, format_duration
from mnemos.viz.logger import MetricRecord, MetricsLogger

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
        assert cfg.max_points is not None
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


@pytest.mark.viz
def test_live_monitor_interactive_callbacks_do_not_lock_axes_and_scale_mbps(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matplotlib.use("Agg")
    monkeypatch.setattr("matplotlib.figure.Figure.show", lambda _self: None)
    mon = LiveTrainingMonitor.__new__(LiveTrainingMonitor)
    LiveTrainingMonitor.__init__(mon, MonitorConfig(enabled=False, save_png=False))
    mon._interactive = True
    mon._active = True
    mon._init_figure()

    try:
        assert mon._axes is not None
        assert mon._twin_axes is not None
        assert len(mon._user_zoomed_axes) == 0

        records = [
            MetricRecord(
                event="baseline",
                step=0,
                bytes_seen=0,
                wall_time_s=0.0,
                unigram_bpb=4.6,
                bigram_bpb=3.5,
                target_bpb=3.15,
            ),
            *[
                MetricRecord(
                    event="train",
                    step=step,
                    bytes_seen=step * 4096,
                    wall_time_s=step * 0.004,
                    train_bpb=4.0 - 0.1 * step,
                    ce_loss=2.7,
                    z_loss=0.02,
                    lr=3e-3,
                    grad_norm=0.8,
                    bytes_per_sec=1_250_000.0,
                    step_ms=3.2,
                )
                for step in (1, 50, 100, 150)
            ],
            MetricRecord(
                event="train",
                step=160,
                bytes_seen=160 * 4096,
                wall_time_s=0.64,
                train_bpb=float("nan"),
                ce_loss=float("inf"),
                z_loss=0.02,
                lr=3e-3,
                grad_norm=float("nan"),
                bytes_per_sec=1_250_000.0,
                step_ms=3.2,
            ),
            MetricRecord(
                event="eval",
                step=150,
                bytes_seen=150 * 4096,
                wall_time_s=0.6,
                val_bpb=2.9,
                ce_loss=2.01,
            ),
        ]
        assert mon.record_many(records) == len(records)
        mon._sync_artists()

        assert len(mon._user_zoomed_axes) == 0
        for ax in (*mon._axes, *mon._twin_axes):
            assert ax.get_xlim()[1] >= 150.0
            assert ax.get_ylim() != (-0.055, 0.055)

        # Panel 4 switches automatically to MB/s when throughput exceeds 1,000 kB/s
        assert mon._throughput_unit_mb is True
        assert "MB/s" in mon._axes[3].get_ylabel()
        assert mon._axes[3].get_ylim()[0] < 1.25 < mon._axes[3].get_ylim()[1]

        # Hover readout + crosshair updates cleanly and deduplicates repeated same-step moves
        mon._last_hover_time = 0.0
        mon._on_mouse_move(SimpleNamespace(inaxes=mon._axes[0], xdata=100.0))
        assert mon._hover_text is not None
        assert "step 100" in mon._hover_text.get_text()
        assert mon._crosshairs[mon._axes[0]].get_visible() is True

        mon._on_mouse_move(SimpleNamespace(inaxes=None, xdata=None))
        assert mon._hover_text.get_text() == ""
        assert mon._crosshairs[mon._axes[0]].get_visible() is False
    finally:
        mon._on_window_close(None)
        assert mon._fig is None
        assert mon._crosshairs == {}


@pytest.mark.viz
def test_monitor_cli_never_imports_torch(tmp_path: Path) -> None:
    log_path = tmp_path / "metrics.jsonl"
    png_path = tmp_path / "curve.png"
    with MetricsLogger(log_path) as logger:
        logger.log_train(
            step=1,
            bytes_seen=256,
            train_bpb=3.5,
            ce_loss=2.4,
            z_loss=0.01,
            lr=1e-3,
            grad_norm=0.4,
            bytes_per_sec=120_000.0,
            step_ms=2.1,
        )

    code = (
        "import sys; "
        "from mnemos.cli.monitor import main; "
        f"rc = main(['--log', {str(log_path)!r}, '--once', '--no-gui', '--save-png', {str(png_path)!r}]); "
        "assert rc == 0; "
        "assert 'torch' not in sys.modules, f'unexpected torch import: {sys.modules.get(\"torch\")}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert png_path.read_bytes().startswith(_PNG_MAGIC)


@pytest.mark.viz
def test_monitor_qt_sigterm_exits_cleanly_without_traceback(tmp_path: Path) -> None:
    import signal
    import time

    from mnemos.viz.dashboard import has_gui_display

    log_path = tmp_path / "metrics.jsonl"
    with MetricsLogger(log_path) as logger:
        logger.log_train(
            step=1,
            bytes_seen=256,
            train_bpb=3.5,
            ce_loss=2.4,
            z_loss=0.01,
            lr=1e-3,
            grad_norm=0.4,
            bytes_per_sec=120_000.0,
            step_ms=2.1,
        )

    if not has_gui_display() and not (
        __import__("os").environ.get("DISPLAY") or __import__("os").environ.get("WAYLAND_DISPLAY")
    ):
        pytest.skip("No interactive display server available for live Qt SIGTERM test")

    # Strip PYTEST_CURRENT_TEST in child so has_gui_display() activates QtAgg.
    env = dict(__import__("os").environ)
    env.pop("PYTEST_CURRENT_TEST", None)
    env.pop("MPLBACKEND", None)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mnemos.cli.monitor",
            "--log",
            str(log_path),
            "--poll-interval",
            "0.25",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        time.sleep(0.8)
        proc.send_signal(signal.SIGTERM)
        stdout, stderr = proc.communicate(timeout=5.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=2.0)

    assert proc.returncode == 0, f"stdout={stdout}\nstderr={stderr}"
    assert "SignalInterrupt" not in stderr
    assert "_may_clear_sock" not in stderr
    assert "Traceback" not in stderr


@pytest.mark.viz
def test_monitor_warmup_step1_does_not_poison_steady_eta_ema(tmp_path: Path) -> None:
    mon = LiveTrainingMonitor(
        MonitorConfig(enabled=False, save_png=True),
        total_bytes=5_850_000_000,
        output_png=tmp_path / "eta.png",
    )
    mon.record(
        MetricRecord(
            event="train",
            step=1,
            bytes_seen=65_536,
            wall_time_s=2.7,
            train_bpb=8.1,
            ce_loss=5.6,
            z_loss=30.0,
            lr=1e-6,
            grad_norm=4.0,
            bytes_per_sec=24_000.0,
            step_ms=2730.0,
        )
    )
    mon.record(
        MetricRecord(
            event="train",
            step=20,
            bytes_seen=1_310_720,
            wall_time_s=26.6,
            train_bpb=7.2,
            ce_loss=5.0,
            z_loss=31.0,
            lr=3e-5,
            grad_norm=5.7,
            bytes_per_sec=52_500.0,
            step_ms=1248.0,
        )
    )
    assert mon._ema_bps == pytest.approx(52.5, abs=0.1)
    assert mon._ema_ms == pytest.approx(1248.0, abs=0.5)
    assert "52.5 kB/s" in mon._build_header_text()
    mon.close(save_png=False)
