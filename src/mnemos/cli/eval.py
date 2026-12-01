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

from mnemos.config import Phase1ModelConfig, TrainConfig
from mnemos.data.loader import ShardCorpus
from mnemos.device import get_device
from mnemos.io.checkpoint import load_safetensors_to_device
from mnemos.models.bigram import ByteBigram
from mnemos.models.mlp import ByteMLP
from mnemos.runtime import ResourceScope, SignalInterrupt
from mnemos.train.eval import (
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_phase1_gate,
    evaluate_unigram_bpb,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _resolve_model_config(weights_path: Path, config_path: Path | None) -> Phase1ModelConfig:
    if config_path is not None:
        raw_text = config_path.read_text(encoding="utf-8")
        data = json.loads(raw_text)
        if isinstance(data, dict) and "model" in data:
            return TrainConfig.model_validate(data).model
        return Phase1ModelConfig.model_validate(data)

    sibling_cfg = weights_path.with_name("config.json")
    if sibling_cfg.exists():
        data = json.loads(sibling_cfg.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "model" in data:
            return TrainConfig.model_validate(data).model
        return Phase1ModelConfig.model_validate(data)

    return Phase1ModelConfig()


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
        prog="mnemos-eval",
        description="Evaluate Unigram, ByteBigram, and ByteMLP held-out bits-per-byte (BPB).",
    )
    parser.add_argument("--shard-dir", type=Path, required=True, help="Directory containing .bin/.idx shards.")
    parser.add_argument("--split", choices=["train", "val", "test"], default="val")
    parser.add_argument("--bigram", type=Path, default=None, help="Path to bigram.safetensors.")
    parser.add_argument("--mlp-weights", type=Path, default=None, help="Path to ByteMLP weights.safetensors.")
    parser.add_argument("--mlp-config", type=Path, default=None, help="Optional Phase1ModelConfig or TrainConfig JSON.")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--max-bytes", type=int, default=None)
    parser.add_argument("--device", default="auto", help="CUDA device: auto, cuda, cuda:N.")
    parser.add_argument("--autocast", action="store_true", help="Enable backend autocast during MLP eval.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dev = get_device(None if args.device == "auto" else args.device)

    try:
        with ResourceScope(device=dev, install_signals=True) as scope:
            corpus = ShardCorpus(args.shard_dir, split=args.split)
            scope.register(corpus.close)

            bigram = ByteBigram.load(args.bigram) if args.bigram is not None else None
            mlp: ByteMLP | None = None
            if args.mlp_weights is not None:
                model_cfg = _resolve_model_config(args.mlp_weights, args.mlp_config)
                mlp_inst = ByteMLP(model_cfg).to(dev)
                mlp_inst.load_state_dict(load_safetensors_to_device(args.mlp_weights, dev))
                mlp = mlp_inst

            payload: dict[str, object]
            if bigram is not None and mlp is not None:
                report = evaluate_phase1_gate(
                    bigram,
                    mlp,
                    corpus,
                    batch_size=args.batch_size,
                    device=dev,
                    max_bytes=args.max_bytes,
                    use_autocast=args.autocast,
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
                scope.raise_if_stopped()
                if bigram is not None:
                    big = evaluate_bigram_bpb(bigram, corpus)
                    payload["bigram_bpb"] = big.bpb
                    print(f"[mnemos-eval:{args.split}] bigram={big.bpb:.4f} BPB ({big.num_bytes:,} bytes)")
                    scope.raise_if_stopped()
                if mlp is not None:
                    m = evaluate_mlp_bpb(
                        mlp,
                        corpus,
                        batch_size=args.batch_size,
                        device=dev,
                        max_bytes=args.max_bytes,
                        use_autocast=args.autocast,
                    )
                    payload["mlp_bpb"] = m.bpb
                    print(f"[mnemos-eval:{args.split}] mlp={m.bpb:.4f} BPB ({m.num_bytes:,} bytes)")

            scope.raise_if_stopped()
            if args.out is not None:
                _atomic_write_json(args.out, payload)

            mlp = None
    except SignalInterrupt as exc:
        print(f"[mnemos-eval] interrupted ({exc})", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("[mnemos-eval] interrupted", file=sys.stderr)
        return 130

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
