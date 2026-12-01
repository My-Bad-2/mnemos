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

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import Phase2ModelConfig, Phase2TrainConfig
from mnemos.data.loader import ShardCorpus
from mnemos.device import configure_backend, get_device, probe_device
from mnemos.io.checkpoint import load_safetensors_to_device
from mnemos.models.mixer_lm import MnemosMixerLM
from mnemos.runtime import ResourceScope, SignalInterrupt
from mnemos.train.probes import evaluate_phase2_gate

if TYPE_CHECKING:
    from collections.abc import Sequence


def _resolve_model_config(weights_path: Path, config_path: Path | None) -> Phase2ModelConfig:
    candidate = config_path if config_path is not None else weights_path.with_name("config.json")
    if not candidate.exists():
        return Phase2ModelConfig()
    payload = json.loads(candidate.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "model" in payload:
        return Phase2TrainConfig.model_validate(payload).model
    return Phase2ModelConfig.model_validate(payload)


def _atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2) + "\n")
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-eval-p2",
        description="Evaluate all Phase 2 gates (BPB, Memory-Use, STATE Parity, Samples, EFF).",
    )
    parser.add_argument("--shard-dir", type=Path, required=True, help="English shard directory.")
    parser.add_argument("--code-shard-dir", type=Path, default=None, help="Optional Code shard directory.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to checkpoint directory or weights.safetensors.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional Phase 2 config JSON.")
    parser.add_argument("--phase1-bpb", type=float, default=None, help="Phase 1 baseline BPB.")
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-bytes", type=int, default=None, help="Optional eval byte cap (default: unlimited).")
    parser.add_argument(
        "--max-sequences",
        type=int,
        default=None,
        help="Optional sequence cap for memory-utilization probe (default: unlimited).",
    )
    parser.add_argument("--device", default="auto", help="CUDA device: auto, cuda, cuda:N.")
    parser.add_argument(
        "--autocast",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable CUDA autocast during evaluation (default: enabled).",
    )
    parser.add_argument("--parity-probe", action="store_true", help="Run 1x/4x STATE parity probe.")
    parser.add_argument("--sample-probe", action="store_true", help="Run 200-byte word validity probe.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dev = get_device(None if args.device == "auto" else args.device)
    spec = probe_device(dev)
    configure_backend(spec)
    use_amp = (
        (spec.supports_bf16 or spec.supports_fp16)
        if args.autocast is None
        else bool(args.autocast)
    )

    ckpt = args.checkpoint
    weights_file = ckpt / "weights.safetensors" if ckpt.is_dir() else ckpt
    if not weights_file.exists():
        msg = f"Weights file not found: {weights_file}"
        raise FileNotFoundError(msg)

    try:
        with ResourceScope(device=dev, install_signals=True) as scope:
            model: MnemosMixerLM | None = MnemosMixerLM(
                _resolve_model_config(weights_file, args.config)
            ).to(dev)
            model.load_state_dict(load_safetensors_to_device(weights_file, dev), strict=True)
            model.eval()

            en_corpus = ShardCorpus(args.shard_dir, split=args.split)
            scope.register(en_corpus.close)
            if args.code_shard_dir is not None:
                code_corpus = ShardCorpus(args.code_shard_dir, split=args.split)
                scope.register(code_corpus.close)
            else:
                code_corpus = None

            scope.raise_if_stopped()
            report = evaluate_phase2_gate(
                model,
                en_corpus,
                code_corpus=code_corpus,
                phase1_english_bpb=args.phase1_bpb,
                seq_len=args.seq_len,
                batch_size=args.batch_size,
                max_bytes=args.max_bytes,
                max_sequences=args.max_sequences,
                device=dev,
                use_autocast=use_amp,
                run_parity_probe=args.parity_probe,
                run_sample_probe=args.sample_probe,
            )
            scope.raise_if_stopped()
            if args.out is not None:
                _atomic_write_json(args.out, report.to_dict())
            model = None
    except SignalInterrupt as exc:
        print(f"[mnemos-eval-p2] interrupted ({exc}); hardware resources released.", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("[mnemos-eval-p2] interrupted; hardware resources released.", file=sys.stderr)
        return 130

    code_str = f" | code={report.code_bpb:.4f}" if report.code_bpb is not None else ""
    p1_str = (
        f" | vs_p1=-{report.reduction_over_p1_pct:.1f}%"
        if report.reduction_over_p1_pct is not None
        else ""
    )
    print(
        f"[mnemos-eval-p2:{args.split}] english={report.english_bpb:.4f} BPB{code_str}{p1_str} | "
        f"mem_gain={report.memory_report.reduction_pct:.1f}% | "
        f"eff={report.flops_per_byte / 1e6:.1f} MFLOP/B @ {report.eval_bytes_per_sec / 1e3:.1f} kB/s | "
        f"gate={'PASS' if report.passed else 'FAIL'}"
    )
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
