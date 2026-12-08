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

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

from mnemos.io.atomic import atomic_write_via_temp_path

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from types import TracebackType


def _ensure_writable_mplconfigdir() -> None:
    current = os.environ.get("MPLCONFIGDIR")
    if current and os.access(current, os.W_OK):
        return
    default_cfg = Path.home() / ".config" / "matplotlib"
    if default_cfg.exists() and os.access(default_cfg, os.W_OK):
        return
    tmp_dir = tempfile.mkdtemp(prefix="mnemos_mpl_")
    os.environ["MPLCONFIGDIR"] = tmp_dir


_ensure_writable_mplconfigdir()

import matplotlib  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402


def _format_bytes(num_bytes: float) -> str:
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.2f} MB"
    if num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.1f} kB"
    return f"{int(num_bytes)} B"


def _format_rate(bytes_per_sec: float) -> str:
    if bytes_per_sec >= 1_000_000.0:
        return f"{bytes_per_sec / 1e6:.2f} MB/s"
    return f"{bytes_per_sec / 1024.0:.1f} kB/s"


def _format_duration(seconds: float) -> str:
    secs = max(0, round(seconds))
    hours, rem = divmod(secs, 3600)
    mins, sec = divmod(rem, 60)
    if hours > 0:
        return f"{hours:d}:{mins:02d}:{sec:02d}"
    return f"{mins:02d}:{sec:02d}"


class LiveTrainingMonitor:
    """Dark-themed 2x2 Matplotlib dashboard using pre-allocated ``Line2D`` artists."""

    def __init__(
        self,
        *,
        title: str = "MNEMOS Training Monitor",
        unigram_bpb: float | None = None,
        bigram_bpb: float | None = None,
        total_steps: int | None = None,
        max_points: int = 2000,
        dpi: int = 140,
        headless: bool = True,
    ) -> None:
        self.max_points = max(10, max_points)
        self.dpi = dpi
        self.headless = headless
        self._total_steps = total_steps

        self._steps: list[float] = []
        self._train_bpb: list[float] = []
        self._val_steps: list[float] = []
        self._val_bpb: list[float] = []
        self._train_ce: list[float] = []
        self._z_loss: list[float] = []
        self._grad_norm: list[float] = []
        self._lr: list[float] = []
        self._bytes_per_sec: list[float] = []
        self._step_ms: list[float] = []
        self._last_tokens_seen: int | None = None
        self._last_epoch: float | None = None
        self._total_epochs: float | None = None
        self._last_train_bpb: float | None = None
        self._last_val_bpb: float | None = None
        self._last_rate_bps: float | None = None
        self._last_step_ms: float | None = None
        self._tp_unit: str = "kB/s"

        if headless:
            self._fig = Figure(figsize=(12, 8), dpi=dpi, facecolor="#0d1117")
            self._canvas = FigureCanvasAgg(self._fig)
            self._plt: Any = None
        else:
            import matplotlib.pyplot as plt

            plt.ion()
            self._plt = plt
            self._fig = plt.figure(figsize=(12, 8), dpi=dpi, facecolor="#0d1117")
            self._canvas = self._fig.canvas

        self._fig.suptitle(title, color="#e6edf3", fontsize=13, fontweight="bold")
        self._status_text = self._fig.text(
            0.5,
            0.935,
            "Waiting for metrics...",
            ha="center",
            va="center",
            color="#8b949e",
            fontsize=9,
            family="monospace",
        )
        axes = self._fig.subplots(2, 2)
        self._ax_bpb = axes[0, 0]
        self._ax_loss = axes[0, 1]
        self._ax_opt = axes[1, 0]
        self._ax_perf = axes[1, 1]

        for ax in (self._ax_bpb, self._ax_loss, self._ax_opt, self._ax_perf):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#c9d1d9", labelsize=8)
            ax.grid(True, color="#30363d", linestyle="--", linewidth=0.6, alpha=0.7)
            for spine in ax.spines.values():
                spine.set_color("#30363d")

        # 1. BPB panel
        (self._line_train_bpb,) = self._ax_bpb.plot([], [], color="#58a6ff", lw=1.6, label="Train BPB")
        (self._line_val_bpb,) = self._ax_bpb.plot(
            [], [], color="#f78166", lw=1.8, marker="o", markersize=4, label="Val BPB"
        )
        if unigram_bpb is not None:
            self._ax_bpb.axhline(
                unigram_bpb, color="#8b949e", ls=":", lw=1.2, label=f"Unigram ({unigram_bpb:.3f})"
            )
        if bigram_bpb is not None:
            self._ax_bpb.axhline(
                bigram_bpb, color="#d2a8ff", ls="--", lw=1.2, label=f"Bigram ({bigram_bpb:.3f})"
            )
            gate_bpb = bigram_bpb * 0.9
            self._ax_bpb.axhline(
                gate_bpb, color="#3fb950", ls="-.", lw=1.2, label=f"Gate -10% ({gate_bpb:.3f})"
            )
        self._ax_bpb.set_title("Bits Per Byte (BPB)", color="#e6edf3", fontsize=10)
        self._ax_bpb.set_xlabel("Step", color="#8b949e", fontsize=8)
        self._ax_bpb.set_ylabel("BPB", color="#8b949e", fontsize=8)
        self._ax_bpb.legend(loc="upper right", fontsize=7, facecolor="#0d1117", labelcolor="#e6edf3")

        # 2. CE & Z-Loss panel (dedicated right twin axis for Z-Loss)
        self._ax_z = self._ax_loss.twinx()
        self._ax_z.tick_params(colors="#ffa657", labelsize=8)
        self._ax_z.spines["right"].set_color("#30363d")
        self._ax_z.spines["top"].set_color("#30363d")
        (self._line_ce,) = self._ax_loss.plot([], [], color="#79c0ff", lw=1.6, label="Train CE")
        (self._line_z,) = self._ax_z.plot([], [], color="#ffa657", lw=1.4, label="Z-Loss")
        self._ax_loss.set_title("CE & Z-Loss", color="#e6edf3", fontsize=10)
        self._ax_loss.set_xlabel("Step", color="#8b949e", fontsize=8)
        self._ax_loss.set_ylabel("CE (nats)", color="#79c0ff", fontsize=8)
        self._ax_z.set_ylabel("Z-Loss", color="#ffa657", fontsize=8)
        loss_handles = [self._line_ce, self._line_z]
        self._ax_loss.legend(
            loss_handles,
            [str(h.get_label()) for h in loss_handles],
            loc="upper right",
            fontsize=7,
            facecolor="#0d1117",
            labelcolor="#e6edf3",
        )

        # 3. Grad Norm & LR panel
        self._ax_lr = self._ax_opt.twinx()
        self._ax_lr.tick_params(colors="#d2a8ff", labelsize=8)
        self._ax_lr.spines["right"].set_color("#30363d")
        self._ax_lr.spines["top"].set_color("#30363d")
        (self._line_gn,) = self._ax_opt.plot([], [], color="#ff7b72", lw=1.5, label="Grad Norm")
        (self._line_lr,) = self._ax_lr.plot([], [], color="#d2a8ff", lw=1.4, ls="--", label="LR")
        self._ax_opt.set_title("Grad Norm & LR", color="#e6edf3", fontsize=10)
        self._ax_opt.set_xlabel("Step", color="#8b949e", fontsize=8)
        self._ax_opt.set_ylabel("Grad Norm", color="#ff7b72", fontsize=8)
        self._ax_lr.set_ylabel("Learning Rate", color="#d2a8ff", fontsize=8)
        opt_handles = [self._line_gn, self._line_lr]
        self._ax_opt.legend(
            opt_handles,
            [str(h.get_label()) for h in opt_handles],
            loc="upper right",
            fontsize=7,
            facecolor="#0d1117",
            labelcolor="#e6edf3",
        )

        # 4. Throughput & Latency panel
        self._ax_lat = self._ax_perf.twinx()
        self._ax_lat.tick_params(colors="#ffa657", labelsize=8)
        self._ax_lat.spines["right"].set_color("#30363d")
        self._ax_lat.spines["top"].set_color("#30363d")
        (self._line_tp,) = self._ax_perf.plot([], [], color="#3fb950", lw=1.5, label="kB/s")
        (self._line_lat,) = self._ax_lat.plot([], [], color="#ffa657", lw=1.3, ls=":", label="ms/step")
        self._ax_perf.set_title("Throughput & Step Latency", color="#e6edf3", fontsize=10)
        self._ax_perf.set_xlabel("Step", color="#8b949e", fontsize=8)
        self._ax_perf.set_ylabel("Throughput (kB/s)", color="#3fb950", fontsize=8)
        self._ax_lat.set_ylabel("Latency (ms/step)", color="#ffa657", fontsize=8)
        perf_handles = [self._line_tp, self._line_lat]
        self._ax_perf.legend(
            perf_handles,
            [str(h.get_label()) for h in perf_handles],
            loc="upper right",
            fontsize=7,
            facecolor="#0d1117",
            labelcolor="#e6edf3",
        )

        self._fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.91))

    def _decimate_if_needed(self) -> None:
        if len(self._steps) <= self.max_points:
            return
        self._steps = self._steps[::2]
        self._train_bpb = self._train_bpb[::2]
        self._train_ce = self._train_ce[::2]
        self._z_loss = self._z_loss[::2]
        self._grad_norm = self._grad_norm[::2]
        self._lr = self._lr[::2]
        self._bytes_per_sec = self._bytes_per_sec[::2]
        self._step_ms = self._step_ms[::2]

    def _format_status(self) -> str:
        if not self._steps:
            return "Waiting for metrics..."
        cur_step = int(self._steps[-1])
        step_str = (
            f"step {cur_step:,}/{self._total_steps:,}"
            if self._total_steps is not None
            else f"step {cur_step:,}"
        )
        bytes_str = (
            f"bytes {_format_bytes(float(self._last_tokens_seen))}"
            if self._last_tokens_seen is not None
            else "bytes --"
        )
        if self._last_epoch is not None and self._total_epochs is not None:
            ep_part = f" | ep {self._last_epoch:.2f}/{self._total_epochs:g}"
        elif self._last_epoch is not None:
            ep_part = f" | ep {self._last_epoch:.2f}"
        else:
            ep_part = ""
        train_str = (
            f"train {self._last_train_bpb:.3f} bpb"
            if self._last_train_bpb is not None
            else "train --"
        )
        val_str = (
            f"val {self._last_val_bpb:.3f} bpb"
            if self._last_val_bpb is not None
            else "val --"
        )
        rate_str = (
            _format_rate(self._last_rate_bps) if self._last_rate_bps is not None else "--"
        )
        if self._total_steps is not None and self._last_step_ms is not None:
            rem_steps = max(0, self._total_steps - cur_step)
            eta_str = (
                "ETA done"
                if rem_steps == 0
                else f"ETA {_format_duration(rem_steps * (self._last_step_ms / 1000.0))}"
            )
        else:
            eta_str = "ETA --"
        return (
            f"{step_str} | {bytes_str}{ep_part} | {train_str} | "
            f"{val_str} | {rate_str} | {eta_str}"
        )

    def update(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Ingest new metric records and refresh ``Line2D`` artist data."""
        if not records:
            return
        for rec in records:
            if "total_steps" in rec and rec["total_steps"] is not None:
                self._total_steps = int(rec["total_steps"])
            if "step" not in rec:
                continue
            step = float(rec["step"])
            if "tokens_seen" in rec and rec["tokens_seen"] is not None:
                self._last_tokens_seen = int(rec["tokens_seen"])
            if "epoch" in rec and rec["epoch"] is not None:
                self._last_epoch = float(rec["epoch"])
            if "total_epochs" in rec and rec["total_epochs"] is not None:
                self._total_epochs = float(rec["total_epochs"])
            if "train_bpb" in rec:
                train_bpb = float(rec["train_bpb"])
                rate_bps = float(rec.get("bytes_per_sec", 0.0))
                step_ms = float(rec.get("step_ms", 0.0))
                self._steps.append(step)
                self._train_bpb.append(train_bpb)
                self._train_ce.append(float(rec.get("train_ce", 0.0)))
                self._z_loss.append(float(rec.get("train_z", 0.0)))
                self._grad_norm.append(float(rec.get("grad_norm", 0.0)))
                self._lr.append(float(rec.get("lr", 0.0)))
                self._bytes_per_sec.append(rate_bps)
                self._step_ms.append(step_ms)
                self._last_train_bpb = train_bpb
                self._last_rate_bps = rate_bps
                self._last_step_ms = step_ms
                self._decimate_if_needed()
            if "val_bpb" in rec:
                val_bpb = float(rec["val_bpb"])
                self._val_steps.append(step)
                self._val_bpb.append(val_bpb)
                self._last_val_bpb = val_bpb

        max_bps = max(self._bytes_per_sec, default=0.0)
        if max_bps >= 1_000_000.0:
            tp_unit = "MB/s"
            tp_scaled = [v / 1e6 for v in self._bytes_per_sec]
        else:
            tp_unit = "kB/s"
            tp_scaled = [v / 1024.0 for v in self._bytes_per_sec]

        if tp_unit != self._tp_unit:
            self._tp_unit = tp_unit
            self._line_tp.set_label(tp_unit)
            self._ax_perf.set_ylabel(f"Throughput ({tp_unit})", color="#3fb950", fontsize=8)
            perf_handles = [self._line_tp, self._line_lat]
            self._ax_perf.legend(
                perf_handles,
                [str(h.get_label()) for h in perf_handles],
                loc="upper right",
                fontsize=7,
                facecolor="#0d1117",
                labelcolor="#e6edf3",
            )

        self._line_train_bpb.set_data(self._steps, self._train_bpb)
        self._line_val_bpb.set_data(self._val_steps, self._val_bpb)
        self._line_ce.set_data(self._steps, self._train_ce)
        self._line_z.set_data(self._steps, self._z_loss)
        self._line_gn.set_data(self._steps, self._grad_norm)
        self._line_lr.set_data(self._steps, self._lr)
        self._line_tp.set_data(self._steps, tp_scaled)
        self._line_lat.set_data(self._steps, self._step_ms)

        for ax in (
            self._ax_bpb,
            self._ax_loss,
            self._ax_z,
            self._ax_opt,
            self._ax_lr,
            self._ax_perf,
            self._ax_lat,
        ):
            ax.relim()
            ax.autoscale_view()

        # Prevent step-0 JIT compilation spike from compressing steady-state latency.
        if len(self._step_ms) >= 3:
            steady_max = max(self._step_ms[1:])
            self._ax_lat.set_ylim(0.0, max(steady_max * 1.25, 0.5))

        self._status_text.set_text(self._format_status())

        if not self.headless and self._plt is not None:
            self._canvas.draw_idle()
            self._plt.pause(0.001)

    def export_png(self, path: Path | str) -> Path:
        """Render and atomically save the dashboard figure as a PNG file."""
        return atomic_write_via_temp_path(
            path,
            lambda tmp: self._fig.savefig(
                str(tmp),
                format="png",
                dpi=self.dpi,
                facecolor=self._fig.get_facecolor(),
            ),
        )

    def close(self) -> None:
        """Close figure resources."""
        if self._plt is not None:
            self._plt.close(self._fig)


class DetachedMonitorProcess:
    """Spawn ``mnemos-monitor`` in a detached child process so GUI never stalls training."""

    def __init__(
        self,
        metrics_path: Path | str,
        *,
        png_path: Path | str | None = None,
        unigram_bpb: float | None = None,
        bigram_bpb: float | None = None,
        total_steps: int | None = None,
        refresh_hz: float = 2.0,
    ) -> None:
        cmd: list[str] = [
            sys.executable,
            "-m",
            "mnemos.cli.monitor",
            "--metrics",
            str(metrics_path),
            "--refresh-hz",
            str(refresh_hz),
        ]
        if png_path is not None:
            cmd.extend(["--png", str(png_path)])
        if unigram_bpb is not None:
            cmd.extend(["--unigram-bpb", str(unigram_bpb)])
        if bigram_bpb is not None:
            cmd.extend(["--bigram-bpb", str(bigram_bpb)])
        if total_steps is not None:
            cmd.extend(["--total-steps", str(total_steps)])
        self._proc = subprocess.Popen(cmd)

    def stop(self) -> None:
        """Terminate the detached monitor child process cleanly."""
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait(timeout=2.0)

    def __enter__(self) -> DetachedMonitorProcess:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.stop()


__all__ = ["DetachedMonitorProcess", "LiveTrainingMonitor", "matplotlib"]
