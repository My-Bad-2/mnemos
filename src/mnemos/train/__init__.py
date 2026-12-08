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

from mnemos.train.benchmark import FlatBenchmarkReport, run_flat_benchmark
from mnemos.train.eval import (
    Phase1GateReport,
    build_phase1_gate_report,
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_unigram_bpb,
)
from mnemos.train.loop import (
    FlatTrainResult,
    Phase1TrainResult,
    build_phase1_optimizer,
    build_phase1_wd_mask,
    make_flat_scan_step,
    make_flat_train_step,
    make_phase1_train_step,
    phase1_lr_schedule,
    run_flat_training,
    run_phase1_training,
)
from mnemos.train.probes import (
    FlatGateReport,
    evaluate_char_suite,
    evaluate_flat_bpb,
    evaluate_running_parity,
    evaluate_sample_quality,
    run_flat_probes,
)

__all__ = [
    "FlatBenchmarkReport",
    "FlatGateReport",
    "FlatTrainResult",
    "Phase1GateReport",
    "Phase1TrainResult",
    "build_phase1_gate_report",
    "build_phase1_optimizer",
    "build_phase1_wd_mask",
    "evaluate_bigram_bpb",
    "evaluate_char_suite",
    "evaluate_flat_bpb",
    "evaluate_mlp_bpb",
    "evaluate_running_parity",
    "evaluate_sample_quality",
    "evaluate_unigram_bpb",
    "make_flat_scan_step",
    "make_flat_train_step",
    "make_phase1_train_step",
    "phase1_lr_schedule",
    "run_flat_benchmark",
    "run_flat_probes",
    "run_flat_training",
    "run_phase1_training",
]
