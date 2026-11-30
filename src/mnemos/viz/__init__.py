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

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.viz.dashboard import (
        DetachedMonitorProcess,
        LiveTrainingMonitor,
        format_bytes,
        format_duration,
        has_gui_display,
    )
    from mnemos.viz.logger import JsonlMetricTailer, MetricEvent, MetricRecord, MetricsLogger

_EXPORTS: dict[str, tuple[str, str]] = {
    "DetachedMonitorProcess": ("mnemos.viz.dashboard", "DetachedMonitorProcess"),
    "LiveTrainingMonitor": ("mnemos.viz.dashboard", "LiveTrainingMonitor"),
    "format_bytes": ("mnemos.viz.dashboard", "format_bytes"),
    "format_duration": ("mnemos.viz.dashboard", "format_duration"),
    "has_gui_display": ("mnemos.viz.dashboard", "has_gui_display"),
    "JsonlMetricTailer": ("mnemos.viz.logger", "JsonlMetricTailer"),
    "MetricEvent": ("mnemos.viz.logger", "MetricEvent"),
    "MetricRecord": ("mnemos.viz.logger", "MetricRecord"),
    "MetricsLogger": ("mnemos.viz.logger", "MetricsLogger"),
}

__all__ = [
    "DetachedMonitorProcess",
    "JsonlMetricTailer",
    "LiveTrainingMonitor",
    "MetricEvent",
    "MetricRecord",
    "MetricsLogger",
    "format_bytes",
    "format_duration",
    "has_gui_display",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)
