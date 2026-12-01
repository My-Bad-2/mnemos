from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from mnemos.train.amp import AmpGradScaler
    from mnemos.train.eval import (
        EvalResult,
        Phase1GateReport,
        evaluate_bigram_bpb,
        evaluate_mlp_bpb,
        evaluate_phase1_gate,
        evaluate_unigram_bpb,
    )
    from mnemos.train.loop import Phase1TrainResult, cosine_warmup_lr, train_phase1
    from mnemos.train.loop_p2 import Phase2TrainResult, train_phase2
    from mnemos.train.probes import (
        MemoryUtilizationReport,
        ParityProbeReport,
        Phase2GateReport,
        SampleQualityReport,
        evaluate_memory_utilization,
        evaluate_mixer_bpb,
        evaluate_phase2_gate,
        evaluate_running_parity,
        evaluate_sample_word_validity,
        generate_parity_batch,
        score_word_validity,
    )
    from mnemos.viz.dashboard import LiveTrainingMonitor
    from mnemos.viz.logger import JsonlMetricTailer, MetricRecord, MetricsLogger

_EXPORTS: dict[str, tuple[str, str]] = {
    "AmpGradScaler": ("mnemos.train.amp", "AmpGradScaler"),
    "EvalResult": ("mnemos.train.eval", "EvalResult"),
    "Phase1GateReport": ("mnemos.train.eval", "Phase1GateReport"),
    "evaluate_bigram_bpb": ("mnemos.train.eval", "evaluate_bigram_bpb"),
    "evaluate_mlp_bpb": ("mnemos.train.eval", "evaluate_mlp_bpb"),
    "evaluate_phase1_gate": ("mnemos.train.eval", "evaluate_phase1_gate"),
    "evaluate_unigram_bpb": ("mnemos.train.eval", "evaluate_unigram_bpb"),
    "JsonlMetricTailer": ("mnemos.viz.logger", "JsonlMetricTailer"),
    "MetricRecord": ("mnemos.viz.logger", "MetricRecord"),
    "MetricsLogger": ("mnemos.viz.logger", "MetricsLogger"),
    "Phase1TrainResult": ("mnemos.train.loop", "Phase1TrainResult"),
    "cosine_warmup_lr": ("mnemos.train.loop", "cosine_warmup_lr"),
    "train_phase1": ("mnemos.train.loop", "train_phase1"),
    "Phase2TrainResult": ("mnemos.train.loop_p2", "Phase2TrainResult"),
    "train_phase2": ("mnemos.train.loop_p2", "train_phase2"),
    "LiveTrainingMonitor": ("mnemos.viz.dashboard", "LiveTrainingMonitor"),
    "MemoryUtilizationReport": ("mnemos.train.probes", "MemoryUtilizationReport"),
    "ParityProbeReport": ("mnemos.train.probes", "ParityProbeReport"),
    "Phase2GateReport": ("mnemos.train.probes", "Phase2GateReport"),
    "SampleQualityReport": ("mnemos.train.probes", "SampleQualityReport"),
    "evaluate_memory_utilization": ("mnemos.train.probes", "evaluate_memory_utilization"),
    "evaluate_mixer_bpb": ("mnemos.train.probes", "evaluate_mixer_bpb"),
    "evaluate_phase2_gate": ("mnemos.train.probes", "evaluate_phase2_gate"),
    "evaluate_running_parity": ("mnemos.train.probes", "evaluate_running_parity"),
    "evaluate_sample_word_validity": ("mnemos.train.probes", "evaluate_sample_word_validity"),
    "generate_parity_batch": ("mnemos.train.probes", "generate_parity_batch"),
    "score_word_validity": ("mnemos.train.probes", "score_word_validity"),
}

__all__ = [
    "AmpGradScaler",
    "EvalResult",
    "JsonlMetricTailer",
    "LiveTrainingMonitor",
    "MemoryUtilizationReport",
    "MetricRecord",
    "MetricsLogger",
    "ParityProbeReport",
    "Phase1GateReport",
    "Phase1TrainResult",
    "Phase2GateReport",
    "Phase2TrainResult",
    "SampleQualityReport",
    "cosine_warmup_lr",
    "evaluate_bigram_bpb",
    "evaluate_memory_utilization",
    "evaluate_mixer_bpb",
    "evaluate_mlp_bpb",
    "evaluate_phase1_gate",
    "evaluate_phase2_gate",
    "evaluate_running_parity",
    "evaluate_sample_word_validity",
    "evaluate_unigram_bpb",
    "generate_parity_batch",
    "score_word_validity",
    "train_phase1",
    "train_phase2",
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
