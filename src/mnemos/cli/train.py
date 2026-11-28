from __future__ import annotations

import argparse
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig, TrainConfig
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
    parser.add_argument("--run-name", default="mnemos-p1-ngram-1m")
    parser.add_argument("--total-bytes", type=int, default=50_000_000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--ckpt-every", type=int, default=5000)
    parser.add_argument("--max-steps", type=int, default=None, help="Optional step cap for smoke runs.")
    parser.add_argument("--val-split", choices=["val", "test"], default="val")
    parser.add_argument("--val-max-bytes", type=int, default=None, help="Optional cap for mid-run val evals.")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint directory to resume from.")
    parser.add_argument("--device", default="auto", help="Device: auto, cpu, cuda, tpu.")
    parser.add_argument("--compile", action="store_true", help="Enable torch.compile(fullgraph=True).")
    parser.add_argument("--live-plot", action="store_true", help="Open custom live Matplotlib telemetry window.")
    parser.add_argument("--no-png", action="store_true", help="Disable final training_curve.png export.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = TrainConfig(
        run_name=args.run_name,
        seed=args.seed,
        total_bytes=args.total_bytes,
        batch_size=args.batch_size,
        lr=args.lr,
        log_every_steps=args.log_every,
        eval_every_steps=args.eval_every,
        checkpoint_every_steps=args.ckpt_every,
        compile_model=args.compile,
        monitor=MonitorConfig(
            enabled=args.live_plot,
            save_png=not args.no_png,
        ),
    )

    result = train_phase1(
        args.shard_dir,
        args.output_dir,
        config=cfg,
        device=None if args.device == "auto" else args.device,
        resume_from=args.resume,
        val_split=args.val_split,
        max_steps=args.max_steps,
        val_max_bytes=args.val_max_bytes,
    )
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
