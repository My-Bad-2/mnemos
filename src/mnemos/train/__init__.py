from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.train.eval import (
        EvalResult,
        Phase1GateReport,
        evaluate_bigram_bpb,
        evaluate_mlp_bpb,
        evaluate_phase1_gate,
        evaluate_unigram_bpb,
    )
    from mnemos.train.logger import JsonlMetricTailer, MetricRecord, MetricsLogger
    from mnemos.train.loop import Phase1TrainResult, cosine_warmup_lr, train_phase1
    from mnemos.train.monitor import LiveTrainingMonitor

_EXPORTS: dict[str, tuple[str, str]] = {
    "EvalResult": ("mnemos.train.eval", "EvalResult"),
    "Phase1GateReport": ("mnemos.train.eval", "Phase1GateReport"),
    "evaluate_bigram_bpb": ("mnemos.train.eval", "evaluate_bigram_bpb"),
    "evaluate_mlp_bpb": ("mnemos.train.eval", "evaluate_mlp_bpb"),
    "evaluate_phase1_gate": ("mnemos.train.eval", "evaluate_phase1_gate"),
    "evaluate_unigram_bpb": ("mnemos.train.eval", "evaluate_unigram_bpb"),
    "JsonlMetricTailer": ("mnemos.train.logger", "JsonlMetricTailer"),
    "MetricRecord": ("mnemos.train.logger", "MetricRecord"),
    "MetricsLogger": ("mnemos.train.logger", "MetricsLogger"),
    "Phase1TrainResult": ("mnemos.train.loop", "Phase1TrainResult"),
    "cosine_warmup_lr": ("mnemos.train.loop", "cosine_warmup_lr"),
    "train_phase1": ("mnemos.train.loop", "train_phase1"),
    "LiveTrainingMonitor": ("mnemos.train.monitor", "LiveTrainingMonitor"),
}

__all__ = [
    "EvalResult",
    "JsonlMetricTailer",
    "LiveTrainingMonitor",
    "MetricRecord",
    "MetricsLogger",
    "Phase1GateReport",
    "Phase1TrainResult",
    "cosine_warmup_lr",
    "evaluate_bigram_bpb",
    "evaluate_mlp_bpb",
    "evaluate_phase1_gate",
    "evaluate_unigram_bpb",
    "train_phase1",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    value = getattr(importlib.import_module(mod_name), attr_name)
    globals()[name] = value
    return value
