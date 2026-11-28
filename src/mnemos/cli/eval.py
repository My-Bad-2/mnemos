from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING

from safetensors.torch import load_file as load_safetensors_torch

from mnemos.config import Phase1ModelConfig
from mnemos.data.loader import ShardCorpus
from mnemos.device import get_device
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.train.eval import (
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_phase1_gate,
    evaluate_unigram_bpb,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-eval",
        description="Evaluate Unigram, ByteBigram, and ByteMLP held-out bits-per-byte (BPB).",
    )
    parser.add_argument("--shard-dir", type=Path, required=True, help="Directory containing .bin/.idx shards.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--bigram", type=Path, default=None, help="Path to bigram.safetensors.")
    parser.add_argument("--mlp-weights", type=Path, default=None, help="Path to ByteMLP weights.safetensors.")
    parser.add_argument("--mlp-config", type=Path, default=None, help="Optional Phase1ModelConfig JSON.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-bytes", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dev = get_device(None if args.device == "auto" else args.device)
    corpus = ShardCorpus(args.shard_dir, split=args.split)

    bigram = ByteBigram.load(args.bigram) if args.bigram is not None else None
    mlp: ByteMLP | None = None
    if args.mlp_weights is not None:
        model_cfg = (
            Phase1ModelConfig.model_validate_json(args.mlp_config.read_text(encoding="utf-8"))
            if args.mlp_config is not None
            else Phase1ModelConfig()
        )
        mlp = ByteMLP(model_cfg).to(dev)
        mlp.load_state_dict(load_safetensors_torch(str(args.mlp_weights), device=str(dev)))

    payload: dict[str, object]
    if bigram is not None and mlp is not None:
        report = evaluate_phase1_gate(
            bigram,
            mlp,
            corpus,
            batch_size=args.batch_size,
            device=dev,
            max_bytes=args.max_bytes,
        )
        payload = report.to_dict()
        print(
            f"[mnemos-eval:{args.split}] unigram={report.unigram_bpb:.4f} BPB | "
            f"bigram={report.bigram_bpb:.4f} BPB (-{report.bigram_reduction_pct:.1f}%) | "
            f"mlp={report.mlp_bpb:.4f} BPB (-{report.mlp_reduction_pct:.1f}% vs bigram) | "
            f"gate={'PASS' if report.passed else 'FAIL'}"
        )
    else:
        uni = evaluate_unigram_bpb(corpus)
        payload = {"split": args.split, "unigram_bpb": uni.bpb, "num_bytes": uni.num_bytes}
        print(f"[mnemos-eval:{args.split}] unigram={uni.bpb:.4f} BPB ({uni.num_bytes:,} bytes)")
        if bigram is not None:
            big = evaluate_bigram_bpb(bigram, corpus)
            payload["bigram_bpb"] = big.bpb
            print(f"[mnemos-eval:{args.split}] bigram={big.bpb:.4f} BPB ({big.num_bytes:,} bytes)")
        if mlp is not None:
            m = evaluate_mlp_bpb(
                mlp, corpus, batch_size=args.batch_size, device=dev, max_bytes=args.max_bytes
            )
            payload["mlp_bpb"] = m.bpb
            print(f"[mnemos-eval:{args.split}] mlp={m.bpb:.4f} BPB ({m.num_bytes:,} bytes)")

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
