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
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig, Phase1ModelConfig, TrainConfig
from mnemos.device import get_device
from mnemos.runtime import SignalInterrupt
from mnemos.train.loop import train_phase1

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-train",
        description="Train Phase 1 models (ByteBigram + 1.2M ByteMLP) with optional live Matplotlib window.",
    )
    parser.add_argument("--shard-dir", type=Path, required=True, help="Directory containing .bin/.idx shards.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Run output directory.")
    parser.add_argument("--config", type=Path, default=None, help="Optional TrainConfig JSON file.")
    parser.add_argument("--run-name", default="mnemos-p1-ngram-1m")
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
    parser.add_argument(
        "--context-len",
        type=int,
        default=None,
        help="Byte context length for ByteMLP (default: 8).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size (default: 4096).",
    )
    parser.add_argument(
        "--window-chunk-len",
        type=int,
        default=None,
        help="Contiguous bytes per sampled span unfolded into windows (default: 64 when divisible).",
    )
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument(
        "--z-loss-weight",
        type=float,
        default=None,
        help="Weighted z-loss coefficient (default: 1e-4; 0.0 disables).",
    )
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Force deterministic CUDA algorithms (slower).",
    )
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=5000)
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
        help="Optional byte cap for mid-run val evals (default: unlimited).",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint directory to resume from.")
    parser.add_argument("--device", default="auto", help="CUDA device: auto, cuda, cuda:N.")
    parser.add_argument(
        "--compile",
        action="store_true",
        help="Enable torch.compile(fullgraph=True) (plus CUDA Graph capture on CUDA).",
    )
    parser.add_argument("--live-plot", action="store_true", help="Open custom live Matplotlib telemetry window.")
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional live-plot point cap for decimation (default: unlimited).",
    )
    parser.add_argument("--no-png", action="store_true", help="Disable final training_curve.png export.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    resolved_dev = get_device(None if args.device == "auto" else args.device)

    if args.config is not None:
        cfg = TrainConfig.from_json(args.config.read_text(encoding="utf-8"))
        updates: dict[str, object] = {}
        if args.total_bytes is not None:
            updates["total_bytes"] = args.total_bytes
        if args.epochs is not None:
            updates["epochs"] = args.epochs
        if args.max_steps is not None:
            updates["max_steps"] = args.max_steps
        if args.context_len is not None:
            updates["context_len"] = args.context_len
            updates["model"] = cfg.model.model_copy(update={"context_len": args.context_len})
        if args.batch_size is not None:
            updates["batch_size"] = args.batch_size
        if args.window_chunk_len is not None:
            updates["window_chunk_len"] = args.window_chunk_len
        if args.keep_last_checkpoints is not None:
            updates["keep_last_checkpoints"] = args.keep_last_checkpoints
        if args.z_loss_weight is not None:
            updates["z_loss_weight"] = args.z_loss_weight
        if args.deterministic:
            updates["deterministic"] = True
        if args.compile:
            updates["compile_model"] = True
        if args.live_plot or args.no_png or args.max_points is not None:
            mon_updates: dict[str, object] = {
                "enabled": args.live_plot or cfg.monitor.enabled,
                "save_png": False if args.no_png else cfg.monitor.save_png,
            }
            if args.max_points is not None:
                mon_updates["max_points"] = args.max_points
            updates["monitor"] = cfg.monitor.model_copy(update=mon_updates)
        if updates:
            cfg = cfg.model_copy(update=updates)
            cfg = TrainConfig.model_validate(cfg.model_dump())
    else:
        context_len = args.context_len if args.context_len is not None else 8
        batch_size = args.batch_size if args.batch_size is not None else 4096
        window_chunk_len = (
            args.window_chunk_len
            if args.window_chunk_len is not None
            else (64 if (batch_size >= 256 and batch_size % 64 == 0) else 1)
        )
        cfg = TrainConfig(
            run_name=args.run_name,
            seed=args.seed,
            total_bytes=args.total_bytes,
            epochs=args.epochs,
            max_steps=args.max_steps,
            context_len=context_len,
            batch_size=batch_size,
            window_chunk_len=window_chunk_len,
            lr=args.lr,
            z_loss_weight=args.z_loss_weight if args.z_loss_weight is not None else 1e-4,
            log_every_steps=args.log_every,
            eval_every_steps=args.eval_every,
            checkpoint_every_steps=args.ckpt_every,
            keep_last_checkpoints=args.keep_last_checkpoints,
            compile_model=args.compile,
            deterministic=args.deterministic,
            model=Phase1ModelConfig(context_len=context_len),
            monitor=MonitorConfig(
                enabled=args.live_plot,
                save_png=not args.no_png,
                max_points=args.max_points,
            ),
        )

    print(
        f"[mnemos-train] device={resolved_dev} | batch_size={cfg.batch_size} | "
        f"chunk_len={cfg.window_chunk_len} | z_loss_weight={cfg.z_loss_weight:g} | "
        f"compile={cfg.compile_model} | deterministic={cfg.deterministic}",
        flush=True,
    )

    try:
        result = train_phase1(
            args.shard_dir,
            args.output_dir,
            config=cfg,
            device=resolved_dev,
            resume_from=args.resume,
            val_split=args.val_split,
            max_steps=args.max_steps,
            val_max_bytes=args.val_max_bytes,
        )
    except SignalInterrupt as exc:
        print(f"[mnemos-train] interrupted ({exc}); hardware resources released.", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("[mnemos-train] interrupted; hardware resources released.", file=sys.stderr)
        return 130

    rep = result.gate_report
    print(
        f"[mnemos-train] steps={result.steps_completed:,} | bytes={result.bytes_seen:,} | "
        f"unigram={rep.unigram_bpb:.4f} | bigram={rep.bigram_bpb:.4f} (-{rep.bigram_reduction_pct:.1f}%) | "
        f"mlp={rep.mlp_bpb:.4f} (-{rep.mlp_reduction_pct:.1f}% vs bigram) | "
        f"gate={'PASS' if rep.passed else 'FAIL'}"
    )
    return 0 if rep.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
