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

import contextlib
import math
import multiprocessing
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig
from mnemos.runtime import terminate_process

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from types import TracebackType
    from typing import Any, Literal

    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    from matplotlib.text import Text

    from mnemos.viz.logger import MetricRecord

# Restrained instrument-grade graphite palette (no neon glare, high-contrast legibility)
_BG_FIG = "#111317"
_BG_AX = "#16191f"
_GRID = "#232830"
_SPINE = "#2f3640"
_FG_MAIN = "#e5e9f0"
_FG_MUTED = "#8b94a2"
_FG_DIM = "#636c7a"

_C_RAW = "#5c8ab8"
_C_PRIMARY = "#3fb980"
_C_CE = "#4ea1f3"
_C_VAL = "#e69f00"
_C_ROSE = "#cf778b"
_C_VIOLET = "#9f8fe6"
_C_GOLD = "#d4a64a"
_C_GATE = "#d45b5b"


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
    """Format seconds into compact `HH:MM:SS` or `MM:SS`, guarding non-finite spikes."""
    if not math.isfinite(seconds):
        return "--:--"
    secs = max(0, round(seconds))
    mins, rem_s = divmod(secs, 60)
    hours, rem_m = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{rem_m:02d}:{rem_s:02d}"
    return f"{rem_m:02d}:{rem_s:02d}"


def format_bytes(num_bytes: float) -> str:
    """Format byte counts into human-readable units (B / kB / MB / GB)."""
    if not math.isfinite(num_bytes) or num_bytes < 0.0:
        return "-- B"
    if num_bytes >= 1e9:
        return f"{num_bytes / 1e9:.2f} GB"
    if num_bytes >= 1e6:
        return f"{num_bytes / 1e6:.2f} MB"
    if num_bytes >= 1e3:
        return f"{num_bytes / 1e3:.1f} kB"
    return f"{num_bytes:.0f} B"


def _format_step_tick(value: float, _pos: Any = None) -> str:
    if not math.isfinite(value):
        return ""
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.1f}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.1f}k" if value % 1_000 else f"{int(value // 1_000)}k"
    if abs(value - round(value)) < 1e-6:
        return str(round(value))
    return f"{value:.1f}"


def _format_sci_tick(value: float, _pos: Any = None) -> str:
    if not math.isfinite(value) or value == 0.0:
        return "0"
    return f"{value:.1e}"


def _format_zloss_tick(value: float, _pos: Any = None) -> str:
    if not math.isfinite(value):
        return ""
    if value == 0.0:
        return "0"
    if abs(value) < 1e-2:
        return f"{value:.2e}"
    return f"{value:.3g}"


def _ema_update(prev: float | None, value: float, alpha: float) -> float | None:
    if not math.isfinite(value):
        return prev
    return value if prev is None else (alpha * value + (1.0 - alpha) * prev)


def _finite_or_nan(value: float) -> float:
    return value if math.isfinite(value) else float("nan")


def _finite_bounds(series_list: list[list[float]], *, positive_only: bool = False) -> tuple[float, float] | None:
    lo = float("inf")
    hi = float("-inf")
    for series in series_list:
        for val in series:
            if not math.isfinite(val):
                continue
            if positive_only and val <= 0.0:
                continue
            if val < lo:
                lo = val
            if val > hi:
                hi = val
    if not math.isfinite(lo) or not math.isfinite(hi):
        return None
    return lo, hi


def _decimate_minmax_indices(
    n: int,
    max_points: int,
    primary: list[float],
    secondary: list[float],
) -> list[int]:
    """Select <= `max_points` indices preserving first, last, and per-bucket extrema."""
    if n <= max_points:
        return list(range(n))
    if max_points <= 2:
        return [0, n - 1] if max_points == 2 else [n - 1]

    interior = n - 2
    # Each bucket contributes at most 2 extrema (min primary, max secondary)
    num_buckets = max(1, (max_points - 2) // 2)
    selected: list[int] = [0]
    last_idx = 0

    for b in range(num_buckets):
        start = 1 + (b * interior) // num_buckets
        end = 1 + ((b + 1) * interior) // num_buckets
        if start >= end:
            continue

        min_i = start
        max_i = start
        min_v = float("inf")
        max_v = float("-inf")
        for idx in range(start, end):
            pv = primary[idx]
            sv = secondary[idx]
            if math.isfinite(pv) and pv < min_v:
                min_v = pv
                min_i = idx
            if math.isfinite(sv) and sv > max_v:
                max_v = sv
                max_i = idx

        pair = (min_i, max_i) if min_i <= max_i else (max_i, min_i)
        for idx in pair:
            if idx != last_idx:
                selected.append(idx)
                last_idx = idx

    if last_idx != n - 1:
        selected.append(n - 1)
    return selected[:max_points]


class LiveTrainingMonitor:
    """Non-blocking custom 2x2 Matplotlib telemetry dashboard + headless PNG exporter.

    Features:
      - Pre-allocated Line2D artists updated via `set_data()` (zero `cla()` / axis rebuild).
      - Throttled redraws (`update_every_steps` + `min_refresh_sec`) so GPU loops never stall.
      - Extrema-preserving min-max decimation caps memory and polyline complexity at `config.max_points`.
      - Non-finite (`NaN`/`Inf`) spikes never poison EMAs or break axis scaling.
      - Interactive pause/resume live-tail, raw/EMA toggle, log/linear Y-scale, hover readout,
        and non-clobbering manual zoom/pan.
      - Closing the GUI window immediately frees figure resources without interrupting training.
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
        self._paused = False
        self._show_raw = True
        self._log_scale = False
        self._last_draw_time = 0.0
        self._dirty = False
        self._non_finite_count = 0
        self._programmatic_lim = False
        self._user_zoomed_axes: set[Axes] = set()

        # Training series buffers (bounded by extrema-preserving decimation)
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

        # Eval series buffers (bounded)
        self._e_steps: list[float] = []
        self._e_val_bpb: list[float] = []

        # EMA states & latest header metrics
        self._ema_bpb: float | None = None
        self._ema_ce: float | None = None
        self._ema_gnorm: float | None = None
        self._ema_bps: float | None = None
        self._ema_ms: float | None = None
        self._rate_samples: int = 0
        self._first_rate_step: int | None = None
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
        self._footer_text: Text | None = None
        self._hover_text: Text | None = None
        self._axes: tuple[Axes, Axes, Axes, Axes] | None = None
        self._twin_axes: tuple[Axes, Axes, Axes] | None = None
        self._lines: dict[str, Line2D] = {}
        self._ref_lines: dict[str, Line2D] = {}
        self._crosshairs: dict[Axes, Line2D] = {}
        self._timers: list[Any] = []
        self._throughput_unit_mb: bool = False
        self._last_hover_key: tuple[Axes, int] | None = None
        self._last_hover_time: float = 0.0

        if self._active:
            self._init_figure()

    @property
    def is_interactive(self) -> bool:
        return self._interactive and not self._window_closed

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def show_raw(self) -> bool:
        return self._show_raw

    @property
    def log_scale(self) -> bool:
        return self._log_scale

    @property
    def non_finite_count(self) -> int:
        return self._non_finite_count

    @property
    def train_points(self) -> int:
        return len(self._t_steps)

    @property
    def eval_points(self) -> int:
        return len(self._e_steps)

    def pause(self) -> None:
        """Pause live viewport updates while continuing to buffer incoming metrics."""
        if not self._paused:
            self._paused = True
            self._update_status_text()

    def resume(self) -> None:
        """Resume live viewport updates and refresh immediately with buffered data."""
        if self._paused:
            self._paused = False
            self._dirty = True
            self._maybe_refresh(force=True)

    def toggle_pause(self) -> bool:
        if self._paused:
            self.resume()
        else:
            self.pause()
        return self._paused

    def set_show_raw(self, visible: bool) -> None:
        self._show_raw = bool(visible)
        for key in ("bpb_raw", "ce_raw", "gnorm_raw"):
            if key in self._lines:
                self._lines[key].set_visible(self._show_raw)
        self._dirty = True
        self._maybe_refresh(force=True)

    def set_log_scale(self, enabled: bool) -> None:
        self._log_scale = bool(enabled)
        if self._axes is not None:
            self._sync_artists()
            ax_bpb, ax_loss, ax_opt, _ = self._axes
            self._programmatic_lim = True
            try:
                for ax in (ax_bpb, ax_loss, ax_opt):
                    if self._log_scale:
                        bounds = self._axis_data_bounds(ax, positive_only=True)
                        ax.set_yscale("log" if bounds is not None else "linear")
                    else:
                        ax.set_yscale("linear")
            finally:
                self._programmatic_lim = False
            self._apply_safe_limits()
            self._maybe_refresh(force=True)

    def reset_zoom(self) -> None:
        self._user_zoomed_axes.clear()
        self._dirty = True
        self._maybe_refresh(force=True)

    def _init_figure(self) -> None:
        from matplotlib.ticker import FuncFormatter

        self._programmatic_lim = True
        try:
            if self._interactive:
                import matplotlib.pyplot as plt

                plt.ion()
                self._plt = plt
                fig = plt.figure(figsize=self.config.figsize, facecolor=_BG_FIG)
                manager = getattr(fig.canvas, "manager", None)
                if manager is not None and hasattr(manager, "set_window_title"):
                    manager.set_window_title(self.config.window_title)
                fig.canvas.mpl_connect("close_event", self._on_window_close)
                fig.canvas.mpl_connect("key_press_event", self._on_key_press)
                fig.canvas.mpl_connect("motion_notify_event", self._on_mouse_move)
            else:
                from matplotlib.backends.backend_agg import FigureCanvasAgg
                from matplotlib.figure import Figure

                fig = Figure(figsize=self.config.figsize, facecolor=_BG_FIG)
                FigureCanvasAgg(fig)

            gs = fig.add_gridspec(
                2, 2, left=0.065, right=0.935, top=0.87, bottom=0.10, wspace=0.34, hspace=0.35
            )
            ax_bpb = fig.add_subplot(gs[0, 0])
            ax_loss = fig.add_subplot(gs[0, 1])
            ax_opt = fig.add_subplot(gs[1, 0])
            ax_perf = fig.add_subplot(gs[1, 1])

            step_formatter = FuncFormatter(_format_step_tick)
            sci_formatter = FuncFormatter(_format_sci_tick)

            for ax in (ax_bpb, ax_loss, ax_opt, ax_perf):
                self._style_axis(ax, hide_right=(ax is ax_bpb))
                ax.xaxis.set_major_formatter(step_formatter)
                ax.set_autoscale_on(False)

            ax_zloss = ax_loss.twinx()
            ax_lr = ax_opt.twinx()
            ax_ms = ax_perf.twinx()
            for twin in (ax_zloss, ax_lr, ax_ms):
                self._style_twin_axis(twin)
                twin.set_autoscale_on(False)
            ax_zloss.yaxis.set_major_formatter(FuncFormatter(_format_zloss_tick))
            ax_lr.yaxis.set_major_formatter(sci_formatter)

            # Panel 1: Bits per Byte
            ax_bpb.set_title("Bits per Byte", color=_FG_MAIN, fontsize=10.5, fontweight="bold", pad=8)
            ax_bpb.set_ylabel("BPB", color=_FG_MUTED, fontsize=9)
            ax_bpb.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
            (self._lines["bpb_raw"],) = ax_bpb.plot(
                [], [], color=_C_RAW, alpha=0.28, lw=1.0, label="Train raw"
            )
            (self._lines["bpb_ema"],) = ax_bpb.plot(
                [], [], color=_C_PRIMARY, lw=1.9, label="Train EMA"
            )
            (self._lines["val_bpb"],) = ax_bpb.plot(
                [], [], color=_C_VAL, lw=1.7, marker="o", markersize=4.0, label="Val BPB"
            )
            self._ref_lines["unigram"] = ax_bpb.axhline(
                0.0, color=_FG_MUTED, ls=":", lw=1.0, visible=False, label="Unigram"
            )
            self._ref_lines["bigram"] = ax_bpb.axhline(
                0.0, color=_C_GOLD, ls="--", lw=1.1, visible=False, label="Bigram"
            )
            self._ref_lines["target"] = ax_bpb.axhline(
                0.0, color=_C_GATE, ls="-.", lw=1.1, visible=False, label="Target (-10%)"
            )
            self._place_legend(ax_bpb)

            # Panel 2: Cross-Entropy & Z-Loss
            ax_loss.set_title(
                "Cross-Entropy & Z-Loss", color=_FG_MAIN, fontsize=10.5, fontweight="bold", pad=8
            )
            ax_loss.set_ylabel("CE (nats)", color=_C_CE, fontsize=9)
            ax_loss.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
            ax_zloss.set_ylabel("Weighted Z-Loss", color=_C_ROSE, fontsize=9)
            (self._lines["ce_raw"],) = ax_loss.plot(
                [], [], color=_C_RAW, alpha=0.28, lw=1.0, label="CE raw"
            )
            (self._lines["ce_ema"],) = ax_loss.plot([], [], color=_C_CE, lw=1.9, label="CE EMA")
            (self._lines["z_loss"],) = ax_zloss.plot(
                [], [], color=_C_ROSE, lw=1.4, alpha=0.9, label="Weighted Z-Loss"
            )
            self._place_legend(ax_loss, twin=ax_zloss)

            # Panel 3: Gradient Norm & Learning Rate
            ax_opt.set_title(
                "Gradient Norm & Learning Rate",
                color=_FG_MAIN,
                fontsize=10.5,
                fontweight="bold",
                pad=8,
            )
            ax_opt.set_ylabel("Grad Norm", color=_C_VIOLET, fontsize=9)
            ax_opt.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
            ax_lr.set_ylabel("LR", color=_C_GOLD, fontsize=9)
            (self._lines["gnorm_raw"],) = ax_opt.plot(
                [], [], color=_C_VIOLET, alpha=0.24, lw=1.0, label="Grad raw"
            )
            (self._lines["gnorm_ema"],) = ax_opt.plot(
                [], [], color=_C_VIOLET, lw=1.9, label="Grad EMA"
            )
            (self._lines["lr"],) = ax_lr.plot([], [], color=_C_GOLD, lw=1.5, ls="--", label="LR")
            self._place_legend(ax_opt, twin=ax_lr)

            # Panel 4: Throughput & Step Latency
            ax_perf.set_title(
                "Throughput & Step Latency", color=_FG_MAIN, fontsize=10.5, fontweight="bold", pad=8
            )
            ax_perf.set_ylabel("Throughput (kB/s)", color=_C_PRIMARY, fontsize=9)
            ax_perf.set_xlabel("Step", color=_FG_MUTED, fontsize=9)
            ax_ms.set_ylabel("Latency (ms/step)", color=_C_CE, fontsize=9)
            (self._lines["bps_ema"],) = ax_perf.plot(
                [], [], color=_C_PRIMARY, lw=1.9, label="Rate EMA"
            )
            (self._lines["ms_ema"],) = ax_ms.plot(
                [], [], color=_C_CE, lw=1.5, ls="--", label="ms/step EMA"
            )
            self._place_legend(ax_perf, twin=ax_ms, loc="upper left")

            for ax in (ax_bpb, ax_loss, ax_opt, ax_perf):
                self._crosshairs[ax] = ax.axvline(
                    0.0, color=_FG_DIM, lw=0.8, ls=":", visible=False, zorder=9
                )

            self._header_text = fig.text(
                0.065,
                0.945,
                f"MNEMOS · {self.run_name}  |  awaiting telemetry",
                ha="left",
                va="center",
                color=_FG_MAIN,
                fontsize=10.0,
                fontweight="bold",
                family="monospace",
            )

            if self._interactive:
                self._hover_text = fig.text(
                    0.935,
                    0.945,
                    "",
                    ha="right",
                    va="center",
                    color=_FG_MUTED,
                    fontsize=8.5,
                    family="monospace",
                )
                self._footer_text = fig.text(
                    0.065,
                    0.025,
                    "Space: pause/resume   E: toggle raw   L: log scale   R: reset zoom",
                    ha="left",
                    va="center",
                    color=_FG_DIM,
                    fontsize=8.0,
                    family="monospace",
                )

            self._fig = fig
            self._axes = (ax_bpb, ax_loss, ax_opt, ax_perf)
            self._twin_axes = (ax_zloss, ax_lr, ax_ms)

            if self._interactive:
                fig.show()
                fig.canvas.flush_events()
        finally:
            self._user_zoomed_axes.clear()
            self._programmatic_lim = False

        # Connect zoom listeners only after initial figure layout & show settle so
        # startup autoscale/axhline callbacks never lock viewports at (-0.055, 0.055).
        if self._interactive:
            for ax in (ax_bpb, ax_loss, ax_opt, ax_perf):
                ax.callbacks.connect("xlim_changed", self._on_axis_lim_changed)
                ax.callbacks.connect("ylim_changed", self._on_axis_lim_changed)
            for twin in (ax_zloss, ax_lr, ax_ms):
                twin.callbacks.connect("ylim_changed", self._on_axis_lim_changed)

    @staticmethod
    def _style_axis(ax: Axes, *, hide_right: bool = False) -> None:
        ax.set_facecolor(_BG_AX)
        ax.grid(True, color=_GRID, linestyle="-", linewidth=0.6)
        ax.tick_params(colors=_FG_MUTED, labelsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(not hide_right)
        for name in ("left", "bottom", "right"):
            if ax.spines[name].get_visible():
                ax.spines[name].set_color(_SPINE)

    @staticmethod
    def _style_twin_axis(ax: Axes) -> None:
        ax.set_facecolor("none")
        ax.grid(False)
        ax.tick_params(colors=_FG_MUTED, labelsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.spines["right"].set_color(_SPINE)

    @staticmethod
    def _place_legend(
        ax: Axes,
        *,
        twin: Axes | None = None,
        loc: Literal["upper right", "upper left", "lower left", "lower right", "best"] = "upper right",
    ) -> None:
        handles, labels = ax.get_legend_handles_labels()
        if twin is not None:
            th, tl = twin.get_legend_handles_labels()
            handles.extend(th)
            labels.extend(tl)
        leg = ax.legend(
            handles,
            labels,
            loc=loc,
            fontsize=7.5,
            framealpha=0.88,
            facecolor=_BG_AX,
            edgecolor=_SPINE,
            labelcolor=_FG_MAIN,
        )
        leg.set_zorder(10)

        for leg_line in leg.get_lines():
            leg_line.set_visible(True)

    def _on_axis_lim_changed(self, ax: Axes) -> None:
        if self._programmatic_lim or (not self._t_steps and not self._e_steps):
            return
        self._user_zoomed_axes.add(ax)

    def _on_key_press(self, event: Any) -> None:
        key = (getattr(event, "key", None) or "").lower()
        if key == " ":
            self.toggle_pause()
        elif key == "e":
            self.set_show_raw(not self._show_raw)
        elif key == "l":
            self.set_log_scale(not self._log_scale)
        elif key in {"r", "h", "home"}:
            self.reset_zoom()

    def _primary_axis_for(self, ax: Axes) -> Axes | None:
        if self._axes is None:
            return None
        if ax in self._axes:
            return ax
        if self._twin_axes is not None and ax in self._twin_axes:
            idx = self._twin_axes.index(ax)
            return self._axes[idx + 1]
        return None

    def _hide_crosshairs(self) -> bool:
        changed = False
        for line in self._crosshairs.values():
            if line.get_visible():
                line.set_visible(False)
                changed = True
        return changed

    def _on_mouse_move(self, event: Any) -> None:
        if self._hover_text is None or self._fig is None:
            return
        inaxes = getattr(event, "inaxes", None)
        xdata = getattr(event, "xdata", None)
        primary_ax = self._primary_axis_for(inaxes) if inaxes is not None else None
        if primary_ax is None or xdata is None or not self._t_steps:
            changed = self._hide_crosshairs()
            if self._hover_text.get_text():
                self._hover_text.set_text("")
                changed = True
            self._last_hover_key = None
            if changed:
                self._fig.canvas.draw_idle()
            return

        # Binary search nearest step; skip redraws when cursor stays on the same sample
        import bisect

        pos = bisect.bisect_left(self._t_steps, float(xdata))
        if pos >= len(self._t_steps):
            idx = len(self._t_steps) - 1
        elif pos > 0 and abs(self._t_steps[pos - 1] - xdata) <= abs(self._t_steps[pos] - xdata):
            idx = pos - 1
        else:
            idx = pos

        hover_key = (primary_ax, idx)
        if hover_key == self._last_hover_key:
            return
        now = time.perf_counter()
        if (now - self._last_hover_time) < (1.0 / 30.0):
            return
        self._last_hover_key = hover_key
        self._last_hover_time = now

        step_x = self._t_steps[idx]
        for ax, line in self._crosshairs.items():
            if ax is primary_ax:
                line.set_xdata([step_x, step_x])
                line.set_visible(True)
            elif line.get_visible():
                line.set_visible(False)

        step_v = int(step_x)
        bpb_v = self._t_bpb_raw[idx]
        gn_v = self._t_gnorm_raw[idx]
        lr_v = self._t_lr[idx]
        bps_v = self._t_bps_ema[idx]
        bpb_s = f"{bpb_v:.3f}" if math.isfinite(bpb_v) else "NaN"
        gn_s = f"{gn_v:.2f}" if math.isfinite(gn_v) else "NaN"
        lr_s = f"{lr_v:.1e}" if math.isfinite(lr_v) else "NaN"
        rate_s = (
            f"{bps_v / 1e3:.2f}MB/s"
            if math.isfinite(bps_v) and bps_v >= 1000.0
            else (f"{bps_v:.0f}kB/s" if math.isfinite(bps_v) else "--")
        )
        self._hover_text.set_text(
            f"step {step_v:,}  bpb={bpb_s}  grad={gn_s}  lr={lr_s}  {rate_s}"
        )
        self._fig.canvas.draw_idle()

    def _on_window_close(self, _event: Any) -> None:
        self._window_closed = True
        self._release_figure_resources(close_plt=False)

    def _decimate_if_needed(self) -> None:
        """Extrema-preserving min-max decimation when `config.max_points` is set (`None` = unlimited)."""
        max_pts = self.config.max_points
        if max_pts is None:
            return

        n = len(self._t_steps)
        if n > max_pts:
            keep = _decimate_minmax_indices(n, max_pts, self._t_bpb_raw, self._t_gnorm_raw)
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
                buf[:] = [buf[i] for i in keep]

        if len(self._e_steps) > max_pts:
            keep_e = _decimate_minmax_indices(
                len(self._e_steps), max_pts, self._e_val_bpb, self._e_val_bpb
            )
            self._e_steps[:] = [self._e_steps[i] for i in keep_e]
            self._e_val_bpb[:] = [self._e_val_bpb[i] for i in keep_e]

    def _ingest_one(self, metric: MetricRecord) -> tuple[bool, bool]:
        """Append a single record to buffers without triggering rendering.

        Returns `(changed, is_priority_event)` where priority events are baseline/eval updates.
        """
        alpha = self.config.ema_alpha
        self._last_step = max(self._last_step, metric.step)
        self._last_bytes = max(self._last_bytes, metric.bytes_seen)

        if metric.event == "baseline":
            if metric.unigram_bpb is not None and math.isfinite(metric.unigram_bpb):
                self._unigram_bpb = metric.unigram_bpb
            if metric.bigram_bpb is not None and math.isfinite(metric.bigram_bpb):
                self._bigram_bpb = metric.bigram_bpb
            if metric.target_bpb is not None and math.isfinite(metric.target_bpb):
                self._target_bpb = metric.target_bpb
            return True, True

        if metric.event == "eval" and metric.val_bpb is not None:
            if math.isfinite(metric.val_bpb):
                self._e_steps.append(float(metric.step))
                self._e_val_bpb.append(metric.val_bpb)
                self._last_val_bpb = metric.val_bpb
            else:
                self._non_finite_count += 1
            return True, True

        if metric.event == "train" and metric.train_bpb is not None:
            raw_bpb = metric.train_bpb
            ce = metric.ce_loss if metric.ce_loss is not None else raw_bpb * 0.69314718056
            zloss = metric.z_loss if metric.z_loss is not None else 0.0
            lr = metric.lr if metric.lr is not None else 0.0
            gnorm = metric.grad_norm if metric.grad_norm is not None else 0.0
            bps_kb = (metric.bytes_per_sec / 1e3) if metric.bytes_per_sec is not None else 0.0
            step_ms = metric.step_ms if metric.step_ms is not None else 0.0

            if not all(math.isfinite(v) for v in (raw_bpb, ce, zloss, lr, gnorm, bps_kb, step_ms)):
                self._non_finite_count += 1

            self._ema_bpb = _ema_update(self._ema_bpb, raw_bpb, alpha)
            self._ema_ce = _ema_update(self._ema_ce, ce, alpha)
            self._ema_gnorm = _ema_update(self._ema_gnorm, gnorm, alpha)

            # Drop step-1 compile warmup from throughput/latency EMAs once steady steps arrive.
            rate_alpha = max(alpha, 0.25)
            is_steady_reseed = (
                self._rate_samples == 1
                and self._first_rate_step == 1
                and metric.step > 1
                and math.isfinite(bps_kb)
                and bps_kb > 0.0
                and math.isfinite(step_ms)
            )
            if is_steady_reseed:
                self._ema_bps = bps_kb
                self._ema_ms = step_ms
            else:
                self._ema_bps = _ema_update(self._ema_bps, bps_kb, rate_alpha)
                self._ema_ms = _ema_update(self._ema_ms, step_ms, rate_alpha)
            if self._first_rate_step is None:
                self._first_rate_step = metric.step
            if math.isfinite(bps_kb) and bps_kb > 0.0:
                self._rate_samples += 1

            self._t_steps.append(float(metric.step))
            self._t_bpb_raw.append(_finite_or_nan(raw_bpb))
            self._t_bpb_ema.append(float("nan") if self._ema_bpb is None else self._ema_bpb)
            self._t_ce_raw.append(_finite_or_nan(ce))
            self._t_ce_ema.append(float("nan") if self._ema_ce is None else self._ema_ce)
            self._t_zloss.append(_finite_or_nan(zloss))
            self._t_lr.append(_finite_or_nan(lr))
            self._t_gnorm_raw.append(_finite_or_nan(gnorm))
            self._t_gnorm_ema.append(float("nan") if self._ema_gnorm is None else self._ema_gnorm)
            self._t_bps_ema.append(float("nan") if self._ema_bps is None else self._ema_bps)
            self._t_ms_ema.append(float("nan") if self._ema_ms is None else self._ema_ms)
            return True, False

        return False, False

    def record(self, metric: MetricRecord) -> None:
        """Ingest a `MetricRecord` in O(1) amortized time and trigger a throttled redraw."""
        if not self._active:
            return
        changed, priority = self._ingest_one(metric)
        if not changed:
            return
        self._decimate_if_needed()
        self._dirty = True
        if priority:
            self._maybe_refresh(force=not self._paused)
        elif not self._paused and metric.step % self.config.update_every_steps == 0:
            self._maybe_refresh(force=False)

    def record_many(self, metrics: Iterable[MetricRecord]) -> int:
        """Ingest a batch of `MetricRecord`s and perform at most one decimation/redraw."""
        if not self._active:
            return 0
        ingested = 0
        any_priority = False
        for metric in metrics:
            changed, priority = self._ingest_one(metric)
            if changed:
                ingested += 1
                any_priority = any_priority or priority
        if ingested == 0:
            return 0
        self._decimate_if_needed()
        self._dirty = True
        self._maybe_refresh(force=any_priority and not self._paused)
        return ingested

    def _axis_data_bounds(self, ax: Axes, *, positive_only: bool = False) -> tuple[float, float] | None:
        if self._axes is None or self._twin_axes is None:
            return None
        ax_bpb, ax_loss, ax_opt, ax_perf = self._axes
        ax_zloss, ax_lr, ax_ms = self._twin_axes

        if ax is ax_bpb:
            series: list[list[float]] = [self._t_bpb_ema, self._e_val_bpb]
            if self._show_raw:
                series.append(self._t_bpb_raw)
            refs = [v for v in (self._unigram_bpb, self._bigram_bpb, self._target_bpb) if v is not None]
            if refs:
                series.append(refs)
            return _finite_bounds(series, positive_only=positive_only)
        if ax is ax_loss:
            series = [self._t_ce_ema]
            if self._show_raw:
                series.append(self._t_ce_raw)
            return _finite_bounds(series, positive_only=positive_only)
        if ax is ax_zloss:
            return _finite_bounds([self._t_zloss], positive_only=positive_only)
        if ax is ax_opt:
            series = [self._t_gnorm_ema]
            if self._show_raw:
                series.append(self._t_gnorm_raw)
            return _finite_bounds(series, positive_only=positive_only)
        if ax is ax_lr:
            return _finite_bounds([self._t_lr], positive_only=positive_only)
        if ax is ax_perf:
            bounds = _finite_bounds([self._t_bps_ema], positive_only=positive_only)
            if bounds is not None and self._throughput_unit_mb:
                return bounds[0] / 1000.0, bounds[1] / 1000.0
            return bounds
        if ax is ax_ms:
            return _finite_bounds([self._t_ms_ema], positive_only=positive_only)
        return None

    def _apply_safe_limits(self) -> None:
        if self._axes is None or self._twin_axes is None:
            return

        x_vals = [self._t_steps, self._e_steps]
        x_bounds = _finite_bounds(x_vals)
        self._programmatic_lim = True
        try:
            if x_bounds is not None:
                x_lo, x_hi = x_bounds
                if x_hi <= x_lo:
                    pad = max(1.0, abs(x_lo) * 0.05)
                    x_lo, x_hi = x_lo - pad, x_hi + pad
                else:
                    pad = (x_hi - x_lo) * 0.02
                    x_lo, x_hi = max(0.0, x_lo - pad) if x_lo >= 0.0 else x_lo - pad, x_hi + pad
                for ax in self._axes:
                    if ax not in self._user_zoomed_axes:
                        ax.set_xlim(x_lo, x_hi)

            for ax in (*self._axes, *self._twin_axes):
                if ax in self._user_zoomed_axes:
                    continue
                is_log = ax.get_yscale() == "log"
                y_bounds = self._axis_data_bounds(ax, positive_only=is_log)
                if y_bounds is None:
                    continue
                y_lo, y_hi = y_bounds
                if is_log:
                    if y_hi <= y_lo:
                        ax.set_ylim(y_lo * 0.8, y_hi * 1.25)
                    else:
                        ax.set_ylim(y_lo * 0.9, y_hi * 1.1)
                else:
                    if y_hi <= y_lo:
                        pad = max(1e-4, abs(y_lo) * 0.1)
                        ax.set_ylim(y_lo - pad, y_hi + pad)
                    else:
                        pad = (y_hi - y_lo) * 0.06
                        ax.set_ylim(y_lo - pad, y_hi + pad)
        finally:
            self._programmatic_lim = False

    def _update_status_text(self) -> None:
        if self._header_text is not None:
            self._header_text.set_text(self._build_header_text())
            if self.is_interactive and self._fig is not None:
                self._fig.canvas.draw_idle()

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

            bps_bounds = _finite_bounds([self._t_bps_ema])
            use_mb = bps_bounds is not None and bps_bounds[1] >= 1000.0
            if use_mb != self._throughput_unit_mb:
                self._throughput_unit_mb = use_mb
                self._axes[3].set_ylabel(
                    "Throughput (MB/s)" if use_mb else "Throughput (kB/s)",
                    color=_C_PRIMARY,
                    fontsize=9,
                )
            bps_plot = [v / 1000.0 for v in self._t_bps_ema] if use_mb else self._t_bps_ema
            self._lines["bps_ema"].set_data(xs, bps_plot)
            self._lines["ms_ema"].set_data(xs, self._t_ms_ema)

        if self._e_steps:
            self._lines["val_bpb"].set_data(self._e_steps, self._e_val_bpb)

        for key, val in (
            ("unigram", self._unigram_bpb),
            ("bigram", self._bigram_bpb),
            ("target", self._target_bpb),
        ):
            line = self._ref_lines[key]
            if val is not None and math.isfinite(val):
                line.set_ydata([val, val])
                line.set_visible(True)

        self._apply_safe_limits()

        if self._header_text is not None:
            self._header_text.set_text(self._build_header_text())

        self._dirty = False

    def _build_header_text(self) -> str:
        status = "PAUSED" if self._paused else ("LIVE" if self.is_interactive else "RUN")
        parts = [f"MNEMOS · {self.run_name} [{status}]"]
        if self.total_steps:
            pct = min(100.0, 100.0 * self._last_step / self.total_steps)
            parts.append(f"step {self._last_step:,}/{self.total_steps:,} ({pct:5.1f}%)")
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
            rate_str = (
                f"{self._ema_bps / 1e3:.2f} MB/s"
                if self._ema_bps >= 1000.0
                else f"{self._ema_bps:.1f} kB/s"
            )
            parts.append(rate_str)
            if self.total_bytes and self._last_bytes < self.total_bytes:
                eta_s = (self.total_bytes - self._last_bytes) / (self._ema_bps * 1e3)
                parts.append(f"ETA {format_duration(eta_s)}")
        if self._non_finite_count > 0:
            parts.append(f"!{self._non_finite_count} non-finite")

        return "  |  ".join(parts)

    def _maybe_refresh(self, *, force: bool) -> None:
        if not self.is_interactive or self._fig is None:
            return
        if self._paused:
            self._fig.canvas.flush_events()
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
            if self._dirty and not self._paused:
                self._maybe_refresh(force=False)
            else:
                self._fig.canvas.flush_events()

    def run_event_loop(
        self,
        *,
        poll_callback: Callable[[], None],
        poll_interval_s: float,
        should_stop: Callable[[], bool],
    ) -> None:
        """Drive GUI rendering with native backend timers instead of a busy `sleep` loop."""
        if not self.is_interactive or self._fig is None or self._plt is None:
            return

        canvas = self._fig.canvas
        interval_ms = max(50, round(float(poll_interval_s) * 1000.0))

        def _stop_and_close() -> None:
            for timer in list(self._timers):
                with contextlib.suppress(Exception):
                    timer.stop()
            fig = self._fig
            plt_mod = self._plt
            if fig is not None and plt_mod is not None:
                with contextlib.suppress(Exception):
                    plt_mod.close(fig)
            for mod_name in ("PyQt6.QtWidgets", "PyQt5.QtWidgets", "PySide6.QtWidgets"):
                qt_mod = sys.modules.get(mod_name)
                if qt_mod is not None:
                    app_cls = getattr(qt_mod, "QApplication", None)
                    if app_cls is not None:
                        with contextlib.suppress(Exception):
                            app = app_cls.instance()
                            if app is not None:
                                app.quit()

        if should_stop():
            _stop_and_close()
            return

        def _on_poll_timer() -> None:
            if should_stop() or not self.is_interactive:
                _stop_and_close()
                return
            poll_callback()

        poll_timer = canvas.new_timer(interval=interval_ms)
        poll_timer.add_callback(_on_poll_timer)
        self._timers.append(poll_timer)
        poll_timer.start()

        if interval_ms > 100:
            def _on_stop_timer() -> None:
                if should_stop() or not self.is_interactive:
                    _stop_and_close()

            stop_timer = canvas.new_timer(interval=100)
            stop_timer.add_callback(_on_stop_timer)
            self._timers.append(stop_timer)
            stop_timer.start()

        self._plt.show(block=True)

    def save_snapshot(self, path: Path | str | None = None) -> Path | None:
        """Atomically export the current 2x2 telemetry dashboard to a high-DPI PNG."""
        target = Path(path) if path is not None else self.output_png
        if not self._active or self._fig is None or target is None:
            return None

        self._sync_artists()
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.with_name(f"{target.name}.tmp")
        try:
            self._fig.savefig(
                tmp_path,
                format="png",
                dpi=self.config.png_dpi,
                facecolor=_BG_FIG,
            )
            os.replace(tmp_path, target)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise
        return target

    def _release_figure_resources(self, *, close_plt: bool = True) -> None:
        for timer in self._timers:
            with contextlib.suppress(Exception):
                timer.stop()
        self._timers.clear()

        fig = self._fig
        plt_mod = self._plt
        self._fig = None
        self._axes = None
        self._twin_axes = None
        self._lines.clear()
        self._ref_lines.clear()
        self._crosshairs.clear()
        self._header_text = None
        self._footer_text = None
        self._hover_text = None
        self._last_hover_key = None
        self._user_zoomed_axes.clear()
        self._plt = None

        if fig is not None:
            with contextlib.suppress(Exception):
                fig.clear()
            if close_plt and plt_mod is not None:
                with contextlib.suppress(Exception):
                    plt_mod.close(fig)

    def close(self, *, save_png: bool = True) -> None:
        """Save final PNG (if configured) and immediately release Matplotlib figure resources."""
        try:
            if (
                save_png
                and self._active
                and self.config.save_png
                and self.output_png is not None
                and self._fig is not None
            ):
                self.save_snapshot(self.output_png)
        except Exception:
            pass
        finally:
            self._release_figure_resources(close_plt=True)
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


def _monitor_child_entry(
    log_path: str,
    run_name: str,
    total_bytes: int | None,
    total_steps: int | None,
    poll_interval: float,
    max_points: int | None = None,
) -> None:
    from mnemos.cli.monitor import main as monitor_cli_main

    argv: list[str] = [
        "--log",
        log_path,
        "--run-name",
        run_name,
        "--poll-interval",
        str(max(0.05, poll_interval)),
    ]
    if total_bytes is not None:
        argv.extend(["--total-bytes", str(total_bytes)])
    if total_steps is not None:
        argv.extend(["--total-steps", str(total_steps)])
    if max_points is not None:
        argv.extend(["--max-points", str(max_points)])
    monitor_cli_main(argv)


class DetachedMonitorProcess:
    """Spawned child-process GUI tailing `metrics.jsonl` so rendering never blocks training."""

    def __init__(
        self,
        log_path: Path | str,
        *,
        run_name: str,
        total_bytes: int | None = None,
        total_steps: int | None = None,
        poll_interval: float = 0.25,
        max_points: int | None = None,
    ) -> None:
        ctx = multiprocessing.get_context("spawn")
        self._proc = ctx.Process(
            target=_monitor_child_entry,
            args=(str(log_path), run_name, total_bytes, total_steps, poll_interval, max_points),
            daemon=True,
            name="mnemos-live-monitor",
        )
        self._proc.start()

    def is_alive(self) -> bool:
        try:
            return bool(self._proc.is_alive())
        except ValueError:
            return False

    def close(self, *, timeout: float = 2.0) -> None:
        terminate_process(self._proc, timeout=timeout)
