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
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig, Phase2TrainConfig
from mnemos.device import get_device, probe_device
from mnemos.runtime import SignalInterrupt
from mnemos.train.loop_p2 import train_phase2

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-train-p2",
        description="Train Phase 2 MnemosMixerLM (23.1M fast-weight stack) with Muon + AdamW.",
    )
    parser.add_argument("--shard-dir", type=Path, required=True, help="Directory with .bin/.idx shards.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Run output directory.")
    parser.add_argument("--config", type=Path, default=None, help="Optional Phase2TrainConfig JSON file.")
    parser.add_argument("--run-name", default=None)
    parser.add_argument(
        "--total-bytes",
        type=int,
        default=None,
        help="Optional target training bytes (default: unlimited until --epochs/--max-steps or Ctrl+C/SIGTERM).",
    )
    parser.add_argument(
        "--epochs",
        type=float,
        default=None,
        help="Optional training duration in epochs over the train split (default: unlimited).",
    )
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--muon-lr", type=float, default=None)
    parser.add_argument("--adamw-lr", type=float, default=None)
    parser.add_argument(
        "--z-loss-weight",
        type=float,
        default=None,
        help="Weighted z-loss coefficient (default: 1e-4; 0.0 disables).",
    )
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--deterministic", action="store_true", help="Force deterministic kernels.")
    parser.add_argument("--log-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--ckpt-every", type=int, default=None)
    parser.add_argument(
        "--keep-last-checkpoints",
        type=int,
        default=None,
        help="Optional rolling checkpoint retention cap (default: keep all checkpoints).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional optimizer step cap (default: unlimited).",
    )
    parser.add_argument("--val-split", choices=["val", "test"], default="val")
    parser.add_argument(
        "--val-max-bytes",
        type=int,
        default=None,
        help="Optional byte cap for mid-run validation evaluations (default: unlimited).",
    )
    parser.add_argument("--code-shard-dir", type=Path, default=None)
    parser.add_argument("--phase1-bpb", type=float, default=None)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default="auto", help="CUDA device: auto, cuda, cuda:N.")
    parser.add_argument(
        "--compile",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable torch.compile (default: enabled).",
    )
    parser.add_argument(
        "--grad-checkpoint",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable full block activation checkpointing (default: disabled).",
    )
    parser.add_argument(
        "--grad-checkpoint-mode",
        choices=["none", "selective", "full"],
        default=None,
        help="Activation checkpointing granularity: none, selective (FFN only), or full (entire blocks).",
    )
    parser.add_argument("--live-plot", action="store_true", help="Open detached live Matplotlib GUI.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional live-plot point cap for decimation (default: unlimited).",
    )
    parser.add_argument("--no-png", action="store_true", help="Disable final training_curve.png export.")
    parser.add_argument("--parity-probe", action="store_true", help="Run STATE parity gate at end.")
    parser.add_argument("--sample-probe", action="store_true", help="Run 200-byte word validity gate.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    base_cfg = (
        Phase2TrainConfig.from_json(args.config.read_text(encoding="utf-8"))
        if args.config is not None
        else Phase2TrainConfig()
    )

    field_map = {
        "run_name": args.run_name,
        "seed": args.seed,
        "total_bytes": args.total_bytes,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "grad_accum_steps": args.grad_accum,
        "muon_lr": args.muon_lr,
        "adamw_lr": args.adamw_lr,
        "z_loss_weight": args.z_loss_weight,
        "log_every_steps": args.log_every,
        "eval_every_steps": args.eval_every,
        "checkpoint_every_steps": args.ckpt_every,
        "keep_last_checkpoints": args.keep_last_checkpoints,
        "compile_model": args.compile,
    }
    updates: dict[str, object] = {key: val for key, val in field_map.items() if val is not None}
    if args.deterministic:
        updates["deterministic"] = True
    if args.grad_checkpoint_mode is not None:
        ckpt_val: bool | str = (
            False
            if args.grad_checkpoint_mode == "none"
            else (True if args.grad_checkpoint_mode == "full" else "selective")
        )
        updates["model"] = base_cfg.model.model_copy(update={"grad_checkpointing": ckpt_val})
    elif args.grad_checkpoint is not None:
        updates["model"] = base_cfg.model.model_copy(
            update={"grad_checkpointing": bool(args.grad_checkpoint)}
        )

    if args.live_plot or args.no_png or args.max_points is not None:
        mon_updates: dict[str, object] = {
            "enabled": bool(args.live_plot or base_cfg.monitor.enabled),
            "save_png": False if args.no_png else base_cfg.monitor.save_png,
        }
        if args.max_points is not None:
            mon_updates["max_points"] = args.max_points
        updates["monitor"] = base_cfg.monitor.model_copy(update=mon_updates)
    elif args.config is None:
        updates["monitor"] = MonitorConfig(
            enabled=False,
            save_png=True,
            max_points=None,
        )

    cfg = base_cfg.model_copy(update=updates)
    # Re-validate cross-field constraints (e.g., seq_len % chunk_size) after CLI overrides
    cfg = Phase2TrainConfig.model_validate(cfg.model_dump())

    resolved_dev = get_device(None if args.device == "auto" else args.device)
    spec = probe_device(resolved_dev)
    if int(os.environ.get("RANK", "0").strip() or "0") == 0:
        print(
            f"[mnemos-train-p2] device={resolved_dev} | dtype={spec.amp_dtype} | "
            f"compile={cfg.compile_model} | grad_ckpt={cfg.model.grad_checkpointing} | "
            f"batch_size={cfg.batch_size} | grad_accum={cfg.grad_accum_steps} | "
            f"z_loss_weight={cfg.z_loss_weight:g}",
            flush=True,
        )

    try:
        result = train_phase2(
            args.shard_dir,
            args.output_dir,
            config=cfg,
            device=resolved_dev,
            resume_from=args.resume,
            val_split=args.val_split,
            code_shard_dir=args.code_shard_dir,
            phase1_english_bpb=args.phase1_bpb,
            max_steps=args.max_steps,
            val_max_bytes=args.val_max_bytes,
            run_parity_probe=args.parity_probe,
            run_sample_probe=args.sample_probe,
        )
    except SignalInterrupt as exc:
        print(f"[mnemos-train-p2] interrupted ({exc}); hardware resources released.", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("[mnemos-train-p2] interrupted; hardware resources released.", file=sys.stderr)
        return 130

    rep = result.gate_report
    print(
        f"[mnemos-train-p2] steps={result.steps_completed:,} | bytes={result.bytes_seen:,} | "
        f"english={rep.english_bpb:.4f} BPB | mem_gain={rep.memory_report.reduction_pct:.1f}% | "
        f"spikes={result.spike_count} (unrecovered={result.unrecovered_spikes}) | "
        f"gate={'PASS' if rep.passed else 'FAIL'}"
    )
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
