from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig

if TYPE_CHECKING:
    from types import TracebackType
    from typing import Any

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    from mnemos.train.logger import MetricRecord

# Dark telemetry palette (high-contrast GitHub/Obsidian dark)
_BG_FIG = "#0d1117"
_BG_AX = "#161b22"
_GRID = "#21262d"
_SPINE = "#30363d"
_FG_MAIN = "#e6edf3"
_FG_MUTED = "#8b949e"

_C_CYAN = "#58a6ff"
_C_MINT = "#3fb950"
_C_AMBER = "#f0883e"
_C_ROSE = "#f778ba"
_C_VIOLET = "#bc8cff"
_C_GOLD = "#e3b341"
_C_RED = "#f85149"


def has_gui_display() -> bool:
    """Return True iff an interactive GUI display is available and not running under headless CI/pytest."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return False
    backend = os.environ.get("MPLBACKEND", "").lower()
    if backend == "agg":
        return False
    if sys.platform in {"darwin", "win32"}:
        return True
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def format_duration(seconds: float) -> str:
    """Format seconds into compact `HH:MM:SS` or `MM:SS`."""
    secs = max(0, round(seconds))
    mins, rem_s = divmod(secs, 60)
    hours, rem_m = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{rem_m:02d}:{rem_s:02d}"
    return f"{rem_m:02d}:{rem_s:02d}"


def format_bytes(num_bytes: float) -> str:
    """Format byte counts into human-readable units (B / kB / MB / GB)."""
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.2f} MB"
    if num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.1f} kB"
    return f"{num_bytes:.0f} B"


def _ema_update(prev: float | None, value: float, alpha: float) -> float:
    return value if prev is None else (alpha * value + (1.0 - alpha) * prev)


class LiveTrainingMonitor:
    """Non-blocking custom 2x2 Matplotlib telemetry dashboard + headless PNG exporter.

    Features:
      - Pre-allocated Line2D artists updated via `set_data()` (zero `cla()` / axis rebuild).
      - Throttled redraws (`update_every_steps` + `min_refresh_sec`) so GPU/TPU loops never stall.
      - Stride-2 decimation caps memory and polyline complexity at `config.max_points`.
      - Closing the GUI window detaches cleanly without interrupting training.
      - Headless environments automatically use offscreen `FigureCanvasAgg` for final PNG export.
    """

    def __init__(
        self,
        config: MonitorConfig | None = None,
        *,
        run_name: str = "mnemos-p1-ngram-1m",
        total_bytes: int | None = None,
        total_steps: int | None = None,
        output_png: Path | str | None = None,
    ) -> None:
        self.config = config or MonitorConfig()
        self.run_name = run_name
        self.total_bytes = total_bytes
        self.total_steps = total_steps
        self.output_png = Path(output_png) if output_png is not None else None

        self._interactive = bool(self.config.enabled and has_gui_display())
        self._active = bool(self._interactive or self.config.save_png)
        self._window_closed = False
        self._last_draw_time = 0.0
        self._dirty = False

        # Training series buffers (bounded by stride-2 decimation)
        self._t_steps: list[float] = []
        self._t_bpb_raw: list[float] = []
        self._t_bpb_ema: list[float] = []
        self._t_ce_raw: list[float] = []
        self._t_ce_ema: list[float] = []
        self._t_zloss: list[float] = []
        self._t_lr: list[float] = []
        self._t_gnorm_raw: list[float] = []
        self._t_gnorm_ema: list[float] = []
        self._t_bps_ema: list[float] = []
        self._t_ms_ema: list[float] = []

        # Eval series buffers (sparse, never decimated)
        self._e_steps: list[float] = []
        self._e_val_bpb: list[float] = []

        # EMA states & latest header metrics
        self._ema_bpb: float | None = None
        self._ema_ce: float | None = None
        self._ema_gnorm: float | None = None
        self._ema_bps: float | None = None
        self._ema_ms: float | None = None
        self._last_step = 0
        self._last_bytes = 0
        self._last_val_bpb: float | None = None
        self._unigram_bpb: float | None = None
        self._bigram_bpb: float | None = None
        self._target_bpb: float | None = None

        # Matplotlib handles (lazily initialized only when active)
        self._plt: Any = None
        self._fig: Figure | None = None
        self._header_text: Text | None = None
        self._axes: tuple[Axes, Axes, Axes, Axes] | None = None
        self._twin_axes: tuple[Axes, Axes, Axes] | None = None
        self._lines: dict[str, Line2D] = {}
        self._ref_lines: dict[str, Line2D] = {}

        if self._active:
            self._init_figure()

    @property
    def is_interactive(self) -> bool:
        return self._interactive and not self._window_closed

    @property
    def train_points(self) -> int:
        return len(self._t_steps)

    @property
    def eval_points(self) -> int:
        return len(self._e_steps)

    def _init_figure(self) -> None:
        if self._interactive:
            import matplotlib.pyplot as plt

            plt.ion()
            self._plt = plt
            fig = plt.figure(figsize=self.config.figsize, facecolor=_BG_FIG)
            manager = getattr(fig.canvas, "manager", None)
            if manager is not None and hasattr(manager, "set_window_title"):
                manager.set_window_title(self.config.window_title)
            fig.canvas.mpl_connect("close_event", self._on_window_close)
        else:
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            fig = Figure(figsize=self.config.figsize, facecolor=_BG_FIG)
            FigureCanvasAgg(fig)

        gs = fig.add_gridspec(
            2, 2, left=0.065, right=0.935, top=0.87, bottom=0.08, wspace=0.28, hspace=0.32
        )
        ax_bpb = fig.add_subplot(gs[0, 0])
        ax_loss = fig.add_subplot(gs[0, 1])
        ax_opt = fig.add_subplot(gs[1, 0])
        ax_perf = fig.add_subplot(gs[1, 1])

        for ax in (ax_bpb, ax_loss, ax_opt, ax_perf):
            self._style_axis(ax)

        ax_zloss = ax_loss.twinx()
        ax_lr = ax_opt.twinx()
        ax_ms = ax_perf.twinx()
        for twin in (ax_zloss, ax_lr, ax_ms):
            self._style_twin_axis(twin)

        # Panel 1: Bits-Per-Byte (BPB)
        ax_bpb.set_title(
            "Bits-Per-Byte (BPB)", color=_FG_MAIN, fontsize=10.5, fontweight="bold", pad=8
        )
        ax_bpb.set_ylabel("BPB (lower is better)", color=_FG_MUTED, fontsize=9)
        ax_bpb.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
        (self._lines["bpb_raw"],) = ax_bpb.plot(
            [], [], color=_C_CYAN, alpha=0.25, lw=1.0, label="Train raw"
        )
        (self._lines["bpb_ema"],) = ax_bpb.plot([], [], color=_C_MINT, lw=2.0, label="Train EMA")
        (self._lines["val_bpb"],) = ax_bpb.plot(
            [], [], color=_C_AMBER, lw=1.8, marker="o", markersize=4.5, label="Val BPB"
        )
        self._ref_lines["unigram"] = ax_bpb.axhline(
            0.0, color=_FG_MUTED, ls=":", lw=1.1, visible=False, label="Unigram"
        )
        self._ref_lines["bigram"] = ax_bpb.axhline(
            0.0, color=_C_GOLD, ls="--", lw=1.2, visible=False, label="Bigram"
        )
        self._ref_lines["target"] = ax_bpb.axhline(
            0.0, color=_C_RED, ls="-.", lw=1.2, visible=False, label="Gate (-10%)"
        )
        ax_bpb.legend(
            loc="upper right", fontsize=7.5, facecolor=_BG_AX, edgecolor=_SPINE, labelcolor=_FG_MAIN
        )

        # Panel 2: Cross-Entropy & Z-Loss
        ax_loss.set_title(
            "Loss Breakdown (CE & Z-Loss)", color=_FG_MAIN, fontsize=10.5, fontweight="bold", pad=8
        )
        ax_loss.set_ylabel("CE Loss (nats)", color=_C_CYAN, fontsize=9)
        ax_loss.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
        ax_zloss.set_ylabel("Z-Loss", color=_C_ROSE, fontsize=9)
        (self._lines["ce_raw"],) = ax_loss.plot(
            [], [], color=_C_CYAN, alpha=0.25, lw=1.0, label="CE raw"
        )
        (self._lines["ce_ema"],) = ax_loss.plot([], [], color=_C_CYAN, lw=2.0, label="CE EMA")
        (self._lines["z_loss"],) = ax_zloss.plot(
            [], [], color=_C_ROSE, lw=1.4, alpha=0.85, label="Z-Loss"
        )
        ax_loss.legend(
            loc="upper right", fontsize=7.5, facecolor=_BG_AX, edgecolor=_SPINE, labelcolor=_FG_MAIN
        )

        # Panel 3: Grad Norm & Learning Rate
        ax_opt.set_title(
            "Optimization Health (Grad Norm & LR)",
            color=_FG_MAIN,
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
        ax_opt.set_ylabel("Global Grad Norm", color=_C_VIOLET, fontsize=9)
        ax_opt.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
        ax_lr.set_ylabel("Learning Rate", color=_C_GOLD, fontsize=9)
        (self._lines["gnorm_raw"],) = ax_opt.plot(
            [], [], color=_C_VIOLET, alpha=0.25, lw=1.0, label="Grad raw"
        )
        (self._lines["gnorm_ema"],) = ax_opt.plot([], [], color=_C_VIOLET, lw=1.9, label="Grad EMA")
        (self._lines["lr"],) = ax_lr.plot([], [], color=_C_GOLD, lw=1.6, ls="--", label="LR")
        ax_opt.legend(
            loc="upper right", fontsize=7.5, facecolor=_BG_AX, edgecolor=_SPINE, labelcolor=_FG_MAIN
        )

        # Panel 4: Throughput & Step Latency
        ax_perf.set_title(
            "Throughput & Step Time", color=_FG_MAIN, fontsize=10.5, fontweight="bold", pad=8
        )
        ax_perf.set_ylabel("Throughput (kB/s)", color=_C_MINT, fontsize=9)
        ax_perf.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
        ax_ms.set_ylabel("Step Time (ms)", color=_C_CYAN, fontsize=9)
        (self._lines["bps_ema"],) = ax_perf.plot([], [], color=_C_MINT, lw=1.9, label="kB/s EMA")
        (self._lines["ms_ema"],) = ax_ms.plot(
            [], [], color=_C_CYAN, lw=1.5, ls="--", label="ms/step EMA"
        )
        ax_perf.legend(
            loc="upper left", fontsize=7.5, facecolor=_BG_AX, edgecolor=_SPINE, labelcolor=_FG_MAIN
        )

        self._header_text = fig.text(
            0.5,
            0.95,
            f"MNEMOS · {self.run_name}  |  waiting for telemetry...",
            ha="center",
            va="center",
            color=_FG_MAIN,
            fontsize=11.0,
            fontweight="bold",
            family="monospace",
        )

        self._fig = fig
        self._axes = (ax_bpb, ax_loss, ax_opt, ax_perf)
        self._twin_axes = (ax_zloss, ax_lr, ax_ms)

        if self._interactive:
            fig.show()
            fig.canvas.flush_events()

    @staticmethod
    def _style_axis(ax: Axes) -> None:
        ax.set_facecolor(_BG_AX)
        ax.grid(True, color=_GRID, linestyle="-", linewidth=0.7)
        ax.tick_params(colors=_FG_MUTED, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(_SPINE)

    @staticmethod
    def _style_twin_axis(ax: Axes) -> None:
        ax.set_facecolor("none")
        ax.grid(False)
        ax.tick_params(colors=_FG_MUTED, labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color(_SPINE)

    def _on_window_close(self, _event: Any) -> None:
        self._window_closed = True

    def _decimate_if_needed(self) -> None:
        """Stride-2 decimation keeps memory and Matplotlib redraws O(1) on arbitrarily long runs."""
        if len(self._t_steps) <= self.config.max_points:
            return
        buffers = (
            self._t_steps,
            self._t_bpb_raw,
            self._t_bpb_ema,
            self._t_ce_raw,
            self._t_ce_ema,
            self._t_zloss,
            self._t_lr,
            self._t_gnorm_raw,
            self._t_gnorm_ema,
            self._t_bps_ema,
            self._t_ms_ema,
        )
        for buf in buffers:
            last = buf[-1]
            del buf[1::2]
            if buf[-1] != last:
                buf[-1] = last

    def record(self, metric: MetricRecord) -> None:
        """Ingest a `MetricRecord` in O(1) time and trigger a throttled non-blocking redraw."""
        if not self._active:
            return

        alpha = self.config.ema_alpha
        self._last_step = max(self._last_step, metric.step)
        self._last_bytes = max(self._last_bytes, metric.bytes_seen)

        if metric.event == "baseline":
            if metric.unigram_bpb is not None:
                self._unigram_bpb = metric.unigram_bpb
            if metric.bigram_bpb is not None:
                self._bigram_bpb = metric.bigram_bpb
            if metric.target_bpb is not None:
                self._target_bpb = metric.target_bpb
            self._dirty = True
            self._maybe_refresh(force=True)
            return

        if metric.event == "eval" and metric.val_bpb is not None:
            self._e_steps.append(float(metric.step))
            self._e_val_bpb.append(metric.val_bpb)
            self._last_val_bpb = metric.val_bpb
            self._dirty = True
            self._maybe_refresh(force=True)
            return

        if metric.event == "train" and metric.train_bpb is not None:
            ce = metric.ce_loss if metric.ce_loss is not None else metric.train_bpb * 0.69314718056
            zloss = metric.z_loss if metric.z_loss is not None else 0.0
            lr = metric.lr if metric.lr is not None else 0.0
            gnorm = metric.grad_norm if metric.grad_norm is not None else 0.0
            bps_kb = (metric.bytes_per_sec / 1e3) if metric.bytes_per_sec is not None else 0.0
            step_ms = metric.step_ms if metric.step_ms is not None else 0.0

            self._ema_bpb = _ema_update(self._ema_bpb, metric.train_bpb, alpha)
            self._ema_ce = _ema_update(self._ema_ce, ce, alpha)
            self._ema_gnorm = _ema_update(self._ema_gnorm, gnorm, alpha)
            self._ema_bps = _ema_update(self._ema_bps, bps_kb, alpha)
            self._ema_ms = _ema_update(self._ema_ms, step_ms, alpha)

            self._t_steps.append(float(metric.step))
            self._t_bpb_raw.append(metric.train_bpb)
            self._t_bpb_ema.append(self._ema_bpb)
            self._t_ce_raw.append(ce)
            self._t_ce_ema.append(self._ema_ce)
            self._t_zloss.append(zloss)
            self._t_lr.append(lr)
            self._t_gnorm_raw.append(gnorm)
            self._t_gnorm_ema.append(self._ema_gnorm)
            self._t_bps_ema.append(self._ema_bps)
            self._t_ms_ema.append(self._ema_ms)
            self._decimate_if_needed()

            self._dirty = True
            if metric.step % self.config.update_every_steps == 0:
                self._maybe_refresh(force=False)

    def _sync_artists(self) -> None:
        if self._fig is None or self._axes is None or self._twin_axes is None:
            return

        if self._t_steps:
            xs = self._t_steps
            self._lines["bpb_raw"].set_data(xs, self._t_bpb_raw)
            self._lines["bpb_ema"].set_data(xs, self._t_bpb_ema)
            self._lines["ce_raw"].set_data(xs, self._t_ce_raw)
            self._lines["ce_ema"].set_data(xs, self._t_ce_ema)
            self._lines["z_loss"].set_data(xs, self._t_zloss)
            self._lines["gnorm_raw"].set_data(xs, self._t_gnorm_raw)
            self._lines["gnorm_ema"].set_data(xs, self._t_gnorm_ema)
            self._lines["lr"].set_data(xs, self._t_lr)
            self._lines["bps_ema"].set_data(xs, self._t_bps_ema)
            self._lines["ms_ema"].set_data(xs, self._t_ms_ema)

        if self._e_steps:
            self._lines["val_bpb"].set_data(self._e_steps, self._e_val_bpb)

        for key, val in (
            ("unigram", self._unigram_bpb),
            ("bigram", self._bigram_bpb),
            ("target", self._target_bpb),
        ):
            line = self._ref_lines[key]
            if val is not None:
                line.set_ydata([val, val])
                line.set_visible(True)

        for ax in (*self._axes, *self._twin_axes):
            ax.relim(visible_only=True)
            ax.autoscale_view()

        if self._header_text is not None:
            self._header_text.set_text(self._build_header_text())

        self._dirty = False

    def _build_header_text(self) -> str:
        parts = [f"MNEMOS · {self.run_name}"]
        if self.total_steps:
            pct = min(100.0, 100.0 * self._last_step / self.total_steps)
            parts.append(f"step {self._last_step:,}/{self.total_steps:,} ({pct:.1f}%)")
        else:
            parts.append(f"step {self._last_step:,}")

        if self.total_bytes:
            parts.append(f"{format_bytes(self._last_bytes)}/{format_bytes(self.total_bytes)}")
        else:
            parts.append(format_bytes(self._last_bytes))

        if self._ema_bpb is not None:
            parts.append(f"train {self._ema_bpb:.3f} BPB")
        if self._last_val_bpb is not None:
            parts.append(f"val {self._last_val_bpb:.3f} BPB")
        if self._ema_bps is not None and self._ema_bps > 0.0:
            parts.append(f"{self._ema_bps:.1f} kB/s")
            if self.total_bytes and self._last_bytes < self.total_bytes:
                eta_s = (self.total_bytes - self._last_bytes) / (self._ema_bps * 1e3)
                parts.append(f"ETA {format_duration(eta_s)}")

        return "  |  ".join(parts)

    def _maybe_refresh(self, *, force: bool) -> None:
        if not self.is_interactive or self._fig is None:
            return
        now = time.perf_counter()
        if not force and (now - self._last_draw_time) < self.config.min_refresh_sec:
            return
        self._sync_artists()
        self._fig.canvas.draw_idle()
        self._fig.canvas.flush_events()
        self._last_draw_time = now

    def pump_events(self) -> None:
        """Pump GUI event loop (used by standalone `mnemos-monitor` to keep zoom/pan responsive)."""
        if self.is_interactive and self._fig is not None:
            if self._dirty:
                self._maybe_refresh(force=False)
            else:
                self._fig.canvas.flush_events()

    def save_snapshot(self, path: Path | str | None = None) -> Path | None:
        """Atomically export the current 2x2 telemetry dashboard to a high-DPI PNG."""
        target = Path(path) if path is not None else self.output_png
        if not self._active or self._fig is None or target is None:
            return None

        self._sync_artists()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp")
        self._fig.savefig(
            tmp_path,
            format="png",
            dpi=self.config.png_dpi,
            facecolor=_BG_FIG,
        )
        os.replace(tmp_path, target)
        return target

    def close(self) -> None:
        """Save final PNG (if configured) and release Matplotlib figure resources."""
        if self._active and self.config.save_png and self.output_png is not None:
            self.save_snapshot(self.output_png)
        if self._fig is not None and self._plt is not None:
            self._plt.close(self._fig)
        self._fig = None
        self._active = False

    def __enter__(self) -> LiveTrainingMonitor:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
