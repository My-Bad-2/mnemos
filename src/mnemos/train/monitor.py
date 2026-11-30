"""Compatibility re-export shim; implementation lives in `mnemos.viz.dashboard`."""

from __future__ import annotations

from mnemos.viz.dashboard import (
    DetachedMonitorProcess,
    LiveTrainingMonitor,
    format_bytes,
    format_duration,
    has_gui_display,
)

__all__ = [
    "DetachedMonitorProcess",
    "LiveTrainingMonitor",
    "format_bytes",
    "format_duration",
    "has_gui_display",
]
