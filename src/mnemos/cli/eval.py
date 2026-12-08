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
import sys
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx

from mnemos.cli.train import SmokeByteLM, make_synthetic_smoke_batch
from mnemos.config.constants import ModeFlag
from mnemos.config.engine import EngineConfig
from mnemos.config.flat import FlatTrainConfig
from mnemos.config.phase1 import Phase1TrainConfig
from mnemos.data.loader import ShardCorpus
from mnemos.io.atomic import atomic_write_text
from mnemos.io.checkpoint import load_checkpoint
from mnemos.models.flat_lm import MnemosFlatLM
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.ops.losses import byte_cross_entropy_with_z_loss
from mnemos.optim.muon import build_optimizer
from mnemos.runtime import ResourceScope, make_prng_key
from mnemos.train.eval import (
    build_phase1_gate_report,
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_unigram_bpb,
)
from mnemos.train.loop import build_phase1_optimizer
from mnemos.train.probes import evaluate_flat_bpb, run_flat_probes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnemos.data.sharding import SplitName

EvalPhaseFn = Callable[[argparse.Namespace], dict[str, Any]]
_EVAL_PHASES: dict[str, EvalPhaseFn] = {}


def register_eval_phase(name: str, fn: EvalPhaseFn) -> None:
    """Register an evaluation phase handler on the unified ``mnemos-eval`` CLI."""
    _EVAL_PHASES[name] = fn


def _run_p0_smoke_eval(args: argparse.Namespace) -> dict[str, Any]:
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required for p0-smoke evaluation.")
    cfg = EngineConfig() if args.config is None else EngineConfig.from_json(args.config)
    tmpl_model = SmokeByteLM(cfg, key=make_prng_key(cfg.seed))
    tx = build_optimizer(tmpl_model, cfg.optim)
    tmpl_opt = tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))

    with ResourceScope():
        loaded = load_checkpoint(
            args.checkpoint,
            model_template=tmpl_model,
            opt_state_template=tmpl_opt,
            expected_config_hash=cfg.config_hash(),
        )
        inputs, targets, tags = make_synthetic_smoke_batch(cfg)
        logits = loaded.model(inputs, source_tags=tags, mode=ModeFlag.FACTUAL)
        loss_out = byte_cross_entropy_with_z_loss(
            logits,
            targets,
            source_tags=tags,
            mode=ModeFlag.FACTUAL,
            z_loss_weight=cfg.z_loss_weight,
        )
        return {
            "phase": "p0-smoke",
            "step": loaded.meta.step,
            "config_hash": loaded.meta.config_hash,
            "total_loss": float(loss_out.total_loss),
            "ce_loss": float(loss_out.ce_loss),
            "z_loss": float(loss_out.z_loss),
            "bits_per_byte": float(loss_out.bits_per_byte),
            "valid_tokens": float(loss_out.valid_tokens),
        }


def _run_p1_eval(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_dir is None:
        raise ValueError("--shard-dir is required for Phase 1 evaluation.")
    cfg = Phase1TrainConfig() if args.config is None else Phase1TrainConfig.from_json(args.config)
    split: SplitName = args.split
    max_bytes: int | None = args.max_bytes if args.max_bytes is not None else cfg.val_max_bytes

    with ResourceScope(), ShardCorpus(args.shard_dir, split) as corpus:
        unigram_bpb = evaluate_unigram_bpb(
            corpus,
            vocab_size=cfg.model.vocab_size,
            max_bytes=max_bytes,
        )
        metrics: dict[str, Any] = {
            "phase": "p1",
            "split": split,
            "config_hash": cfg.config_hash(),
            "unigram_bpb": unigram_bpb,
        }

        bigram_bpb: float | None = None
        if args.bigram is not None:
            bigram = ByteBigram.load(args.bigram)
            bigram_bpb = evaluate_bigram_bpb(bigram, corpus, max_bytes=max_bytes)
            metrics["bigram_bpb"] = bigram_bpb

        mlp_bpb: float | None = None
        if args.checkpoint is not None:
            tmpl_model = ByteMLP(
                cfg.model,
                key=make_prng_key(cfg.seed),
                dtype=cfg.compute_jnp_dtype(),
            )
            tx = build_phase1_optimizer(tmpl_model, cfg, total_steps=1)
            tmpl_opt = tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))
            loaded = load_checkpoint(
                args.checkpoint,
                model_template=tmpl_model,
                opt_state_template=tmpl_opt,
                expected_config_hash=cfg.config_hash(),
            )
            mlp_eval = evaluate_mlp_bpb(
                loaded.model,
                corpus,
                batch_size=cfg.batch_size,
                context_len=cfg.context_len,
                z_loss_weight=cfg.z_loss_weight,
                max_bytes=max_bytes,
                prefetch_batches=0,
            )
            mlp_bpb = mlp_eval["bpb"]
            metrics["step"] = loaded.meta.step
            metrics["mlp"] = mlp_eval

        if bigram_bpb is not None and mlp_bpb is not None:
            metrics["gate_report"] = build_phase1_gate_report(
                unigram_bpb, bigram_bpb, mlp_bpb
            ).model_dump(mode="json")

        return metrics


def _run_flat_eval(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_dir is None:
        raise ValueError("--shard-dir is required for Phase 2/3 evaluation.")
    if args.checkpoint is None:
        raise ValueError("--checkpoint is required for Phase 2/3 evaluation.")
    cfg = FlatTrainConfig() if args.config is None else FlatTrainConfig.from_json(args.config)
    split: SplitName = args.split
    max_bytes: int | None = args.max_bytes if args.max_bytes is not None else cfg.val_max_bytes

    tmpl_model = MnemosFlatLM(
        cfg.model,
        key=make_prng_key(cfg.seed),
        dtype=cfg.compute_jnp_dtype(),
        kernel_backend=cfg.kernel_backend,
    )
    tx = build_optimizer(tmpl_model, cfg.to_optim_config(1))
    tmpl_opt = tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))

    with ResourceScope(), ShardCorpus(args.shard_dir, split) as corpus:
        loaded = load_checkpoint(
            args.checkpoint,
            model_template=tmpl_model,
            opt_state_template=tmpl_opt,
            expected_config_hash=cfg.config_hash(),
        )
        eval_bs = max(1, min(cfg.batch_size, 16))
        if args.probes:
            report = run_flat_probes(
                loaded.model,
                corpus,
                batch_size=eval_bs,
                seq_len=cfg.seq_len,
                z_loss_weight=cfg.z_loss_weight,
                mtp_weight=cfg.mtp_loss_weight,
                seed=cfg.seed,
                val_max_bytes=max_bytes,
                quick=bool(args.quick_probes),
            )
            return {
                "phase": cfg.phase,
                "arch": cfg.arch,
                "split": split,
                "step": loaded.meta.step,
                "config_hash": cfg.config_hash(),
                "gate_report": report.model_dump(mode="json"),
            }
        metrics = evaluate_flat_bpb(
            loaded.model,
            corpus,
            batch_size=eval_bs,
            seq_len=cfg.seq_len,
            z_loss_weight=cfg.z_loss_weight,
            mtp_weight=cfg.mtp_loss_weight,
            max_bytes=max_bytes,
        )
        return {
            "phase": cfg.phase,
            "arch": cfg.arch,
            "split": split,
            "step": loaded.meta.step,
            "config_hash": cfg.config_hash(),
            "metrics": metrics,
        }


register_eval_phase("p0-smoke", _run_p0_smoke_eval)
register_eval_phase("p1", _run_p1_eval)
register_eval_phase("p2", _run_flat_eval)
register_eval_phase("p3", _run_flat_eval)


def _infer_phase(args: argparse.Namespace) -> str:
    if args.phase is not None:
        return str(args.phase)
    if args.config is not None:
        raw = json.loads(Path(args.config).read_text(encoding="utf-8"))
        phase = raw.get("phase")
        arch = raw.get("arch")
        if phase in ("p2", "p3") or arch == "flat_lm":
            return str(phase) if phase in ("p2", "p3") else "p3"
        if phase == "p1" or arch == "p1_ngram_mlp":
            return "p1"
    if args.shard_dir is not None or args.bigram is not None:
        return "p1"
    return "p0-smoke"


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ``mnemos-eval`` CLI entry point across all phases."""
    parser = argparse.ArgumentParser(description="MNEMOS v4 unified evaluation CLI")
    parser.add_argument("--config", type=Path, default=None, help="Path to config JSON")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Checkpoint directory")
    parser.add_argument("--bigram", type=Path, default=None, help="Optional ByteBigram safetensors")
    parser.add_argument("--shard-dir", type=Path, default=None, help="Shard root directory (Phase 1+)")
    parser.add_argument(
        "--split",
        type=str,
        default="val",
        choices=("train", "val", "test"),
        help="Corpus split to evaluate",
    )
    parser.add_argument("--max-bytes", type=int, default=None, help="Optional eval byte cap")
    parser.add_argument("--probes", action="store_true", help="Run full Phase 2/3 probe suite")
    parser.add_argument("--quick-probes", action="store_true", help="Use fast smoke probe lengths")
    parser.add_argument(
        "--phase",
        type=str,
        default=None,
        choices=sorted(_EVAL_PHASES.keys()),
        help="Evaluation phase (auto-detected if omitted)",
    )
    parser.add_argument(
        "--out",
        "--output-json",
        dest="output_json",
        type=Path,
        default=None,
        help="Optional output path for atomic evaluation JSON report",
    )
    args = parser.parse_args(argv)

    phase = _infer_phase(args)
    metrics = _EVAL_PHASES[phase](args)
    payload = json.dumps(metrics, indent=2, sort_keys=True)
    if args.output_json is not None:
        atomic_write_text(args.output_json, payload + "\n")
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
