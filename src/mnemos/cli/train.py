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
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp

from mnemos.config.constants import ModeFlag, SourceTag, SpecialByte
from mnemos.config.engine import CheckpointMeta, EngineConfig
from mnemos.config.flat import FlatTrainConfig
from mnemos.config.phase1 import Phase1TrainConfig
from mnemos.device import detect_device
from mnemos.io.atomic import atomic_write_text
from mnemos.io.checkpoint import load_checkpoint, save_checkpoint
from mnemos.kernels.dispatch import resolve_backend
from mnemos.kernels.norms import rms_norm
from mnemos.nn.layers import ByteEmbedding, Linear, SwiGLU
from mnemos.ops.losses import byte_cross_entropy_with_z_loss
from mnemos.optim.muon import build_optimizer
from mnemos.runtime import ResourceScope, make_prng_key, split_key
from mnemos.train.benchmark import run_flat_benchmark
from mnemos.train.loop import run_flat_training, run_phase1_training

if TYPE_CHECKING:
    from collections.abc import Sequence

TrainPhaseFn = Callable[[argparse.Namespace], dict[str, Any]]
_TRAIN_PHASES: dict[str, TrainPhaseFn] = {}


def register_train_phase(name: str, fn: TrainPhaseFn) -> None:
    """Register a training phase handler on the unified ``mnemos-train`` CLI."""
    _TRAIN_PHASES[name] = fn


class SmokeByteLM(eqx.Module):
    """Minimal Phase 0 byte language model used by the unified ``p0-smoke`` loop."""

    embed: ByteEmbedding
    mlp: SwiGLU
    norm: jax.Array
    lm_head: Linear
    eps: float = eqx.field(static=True)

    def __init__(self, cfg: EngineConfig, *, key: jax.Array) -> None:
        k_emb, k_mlp, k_head = split_key(key, 3)
        dtype = cfg.compute_jnp_dtype()
        self.embed = ByteEmbedding(
            cfg.d_model,
            key=k_emb,
            vocab_size=cfg.vocab_size,
            ngram_orders=cfg.ngram_orders,
            ngram_buckets=cfg.ngram_buckets,
            dtype=dtype,
        )
        self.mlp = SwiGLU(cfg.d_model, cfg.d_model * 2, key=k_mlp, residual_depth=1, dtype=dtype)
        self.norm = jnp.ones((cfg.d_model,), dtype=dtype)
        self.lm_head = Linear(
            cfg.d_model,
            cfg.vocab_size,
            key=k_head,
            use_bias=False,
            use_muon=False,
            dtype=dtype,
        )
        self.eps = cfg.rms_norm_eps

    def __call__(
        self,
        byte_ids: jax.Array,
        *,
        source_tags: jax.Array | None = None,
        mode: ModeFlag | int = ModeFlag.FACTUAL,
    ) -> jax.Array:
        h = self.embed(byte_ids, source_tags=source_tags, mode=mode)
        h = h + self.mlp(rms_norm(h, self.norm, eps=self.eps))
        return self.lm_head(rms_norm(h, self.norm, eps=self.eps))


def make_synthetic_smoke_batch(
    cfg: EngineConfig,
    batch_size: int = 2,
    seq_len: int = 32,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build a deterministic synthetic byte batch with BOS resets and SourceTags."""
    pattern = jnp.arange(seq_len + 1, dtype=jnp.int32) % 64 + 32
    pattern = pattern.at[0].set(int(SpecialByte.BOS))
    seq = jnp.broadcast_to(pattern[None, :], (batch_size, seq_len + 1))
    inputs = seq[:, :-1]
    targets = seq[:, 1:]
    tags = jnp.full((batch_size, seq_len), int(SourceTag.DOCUMENT), dtype=jnp.int32)
    return inputs, targets, tags


def _run_p0_smoke_train(args: argparse.Namespace) -> dict[str, Any]:
    cfg = EngineConfig() if args.config is None else EngineConfig.from_json(args.config)
    seed = cfg.seed if args.seed is None else int(args.seed)
    output_dir: Path = args.output_dir or Path("runs/p0_smoke")
    resume_dir: Path | None = args.resume
    steps: int = args.steps

    spec = detect_device()
    backend = resolve_backend(cfg.kernel_backend, spec)
    k_model, k_state = split_key(make_prng_key(seed), 2)

    model = SmokeByteLM(cfg, key=k_model)
    tx = build_optimizer(model, cfg.optim)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))
    start_step = 0
    tokens_seen = 0
    prng_key = k_state

    if resume_dir is not None:
        loaded = load_checkpoint(
            resume_dir,
            model_template=model,
            opt_state_template=opt_state,
            expected_config_hash=cfg.config_hash(),
        )
        model = loaded.model
        opt_state = loaded.opt_state
        prng_key = loaded.prng_key
        start_step = loaded.meta.step
        tokens_seen = loaded.meta.tokens_seen

    inputs, targets, tags = make_synthetic_smoke_batch(cfg)

    @eqx.filter_jit(donate="all-except-first")
    def _train_step(
        batch: tuple[jax.Array, jax.Array, jax.Array],
        mod: SmokeByteLM,
        state: Any,
    ) -> tuple[SmokeByteLM, Any, jax.Array, jax.Array]:
        x_in, y_tgt, src_tags = batch

        def _loss_fn(m: SmokeByteLM) -> tuple[jax.Array, jax.Array]:
            logits = m(x_in, source_tags=src_tags, mode=ModeFlag.FACTUAL)
            loss_out = byte_cross_entropy_with_z_loss(
                logits,
                y_tgt,
                source_tags=src_tags,
                mode=ModeFlag.FACTUAL,
                z_loss_weight=cfg.z_loss_weight,
            )
            return loss_out.total_loss, loss_out.bits_per_byte

        (loss_val, bpb_val), grads = eqx.filter_value_and_grad(_loss_fn, has_aux=True)(mod)
        updates, next_state = tx.update(
            grads,
            state,
            eqx.filter(mod, eqx.is_inexact_array),
        )
        return eqx.apply_updates(mod, updates), next_state, loss_val, bpb_val

    output_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(output_dir / "config.json")

    first_loss: float | None = None
    last_loss: float | None = None
    last_bpb = 0.0
    final_step = start_step
    ckpt_dir = output_dir / f"ckpt_{final_step:06d}"
    batch_tuple = (inputs, targets, tags)

    with ResourceScope() as scope:
        loss_arr: jax.Array | None = None
        bpb_arr: jax.Array | None = None
        for offset in range(steps):
            if scope.interrupted:
                break
            model, opt_state, loss_arr, bpb_arr = _train_step(batch_tuple, model, opt_state)
            if offset == 0:
                first_loss = float(loss_arr)
            final_step = start_step + offset + 1
            tokens_seen += int(inputs.size)

        if loss_arr is not None and bpb_arr is not None:
            last_loss = float(loss_arr)
            last_bpb = float(bpb_arr)

        ckpt_dir = output_dir / f"ckpt_{final_step:06d}"
        meta = CheckpointMeta(
            step=final_step,
            config_hash=cfg.config_hash(),
            tokens_seen=tokens_seen,
            loss=last_loss,
            backend=backend,
            created_utc=datetime.now(UTC).isoformat(),
            extra={"phase": "p0-smoke"},
        )
        save_checkpoint(
            ckpt_dir,
            model=model,
            opt_state=opt_state,
            prng_key=prng_key,
            meta=meta,
            loader_state={"step": final_step},
        )

    summary = {
        "phase": "p0-smoke",
        "backend": backend,
        "config_hash": cfg.config_hash(),
        "start_step": start_step,
        "final_step": final_step,
        "tokens_seen": tokens_seen,
        "loss_first": first_loss,
        "loss_last": last_loss,
        "bits_per_byte": last_bpb,
        "checkpoint": str(ckpt_dir),
    }
    atomic_write_text(output_dir / "train_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def _run_p1_train(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_dir is None:
        raise ValueError("--shard-dir is required when running Phase 1 training.")
    cfg = Phase1TrainConfig() if args.config is None else Phase1TrainConfig.from_json(args.config)
    updates: dict[str, Any] = {}
    budget_flags = sum(
        flag is not None for flag in (args.epochs, args.total_bytes, args.max_steps)
    )
    if budget_flags > 1:
        raise ValueError("Specify at most one of --epochs, --total-bytes, or --max-steps.")
    if args.seed is not None:
        updates["seed"] = int(args.seed)
    if args.epochs is not None:
        updates["epochs"] = float(args.epochs)
        updates["total_bytes"] = None
        updates["max_steps"] = None
    if args.total_bytes is not None:
        updates["total_bytes"] = int(args.total_bytes)
        updates["epochs"] = None
        updates["max_steps"] = None
    if args.max_steps is not None:
        updates["max_steps"] = int(args.max_steps)
        updates["epochs"] = None
    if args.batch_size is not None:
        updates["batch_size"] = int(args.batch_size)
    if args.lr is not None:
        updates["lr"] = float(args.lr)
    if args.eval_every is not None:
        updates["eval_every_steps"] = int(args.eval_every)
    if args.val_max_bytes is not None:
        updates["val_max_bytes"] = int(args.val_max_bytes)
    if updates:
        cfg = cfg.model_copy(update=updates)

    output_dir: Path = args.output_dir or Path("runs") / cfg.run_name
    result = run_phase1_training(
        cfg,
        args.shard_dir,
        output_dir,
        resume_dir=args.resume,
        live_plot=True if args.live_plot else None,
    )
    return {
        "phase": "p1",
        "run_name": cfg.run_name,
        "config_hash": cfg.config_hash(),
        "final_step": result.final_step,
        "tokens_seen": result.tokens_seen,
        "unigram_bpb": result.unigram_bpb,
        "bigram_bpb": result.bigram_bpb,
        "val_bpb": result.val_bpb,
        "gate_report": result.gate_report.model_dump(mode="json"),
        "final_checkpoint": str(result.final_checkpoint),
        "bigram_path": str(result.bigram_path),
        "metrics_path": str(result.metrics_path),
        "curve_png_path": str(result.curve_png_path) if result.curve_png_path else None,
    }


def _run_flat_train(args: argparse.Namespace) -> dict[str, Any]:
    if args.shard_dir is None:
        raise ValueError("--shard-dir is required when running Phase 2/3 training.")
    cfg = FlatTrainConfig() if args.config is None else FlatTrainConfig.from_json(args.config)
    budget_flags = sum(
        flag is not None for flag in (args.epochs, args.total_bytes, args.max_steps)
    )
    if budget_flags > 1:
        raise ValueError("Specify at most one of --epochs, --total-bytes, or --max-steps.")
    updates: dict[str, Any] = {}
    if args.phase is not None and args.phase in ("p2", "p3"):
        updates["phase"] = args.phase
    if args.seed is not None:
        updates["seed"] = int(args.seed)
    if args.epochs is not None:
        updates["epochs"] = float(args.epochs)
        updates["total_bytes"] = None
        updates["max_steps"] = None
    if args.total_bytes is not None:
        updates["total_bytes"] = int(args.total_bytes)
        updates["epochs"] = None
        updates["max_steps"] = None
    if args.max_steps is not None:
        updates["max_steps"] = int(args.max_steps)
        updates["epochs"] = None
    if args.batch_size is not None:
        updates["batch_size"] = int(args.batch_size)
    if args.seq_len is not None:
        updates["seq_len"] = int(args.seq_len)
    if args.grad_accum_steps is not None:
        updates["grad_accum_steps"] = int(args.grad_accum_steps)
    if args.scan_steps is not None:
        updates["scan_steps_per_log"] = int(args.scan_steps)
    if args.muon_lr is not None:
        updates["muon_lr"] = float(args.muon_lr)
    if args.adamw_lr is not None:
        updates["adamw_lr"] = float(args.adamw_lr)
    if args.kernel_backend is not None:
        updates["kernel_backend"] = args.kernel_backend
    if args.eval_every is not None:
        updates["eval_every_steps"] = int(args.eval_every)
    if args.val_max_bytes is not None:
        updates["val_max_bytes"] = int(args.val_max_bytes)
    if updates:
        cfg = cfg.model_copy(update=updates)

    output_dir: Path = args.output_dir or Path("runs") / cfg.run_name
    if args.benchmark_steps is not None:
        report = run_flat_benchmark(
            cfg,
            args.shard_dir,
            benchmark_steps=int(args.benchmark_steps),
        )
        payload = report.model_dump(mode="json")
        if args.output_dir is not None:
            output_dir.mkdir(parents=True, exist_ok=True)
            atomic_write_text(
                output_dir / "benchmark_report.json",
                json.dumps(payload, indent=2, sort_keys=True) + "\n",
            )
        return payload

    result = run_flat_training(
        cfg,
        args.shard_dir,
        output_dir,
        resume_dir=args.resume,
        live_plot=True if args.live_plot else None,
        quick_probes=bool(args.quick_probes),
    )
    return {
        "phase": cfg.phase,
        "arch": cfg.arch,
        "run_name": cfg.run_name,
        "config_hash": cfg.config_hash(),
        "final_step": result.final_step,
        "total_steps": result.total_steps,
        "tokens_seen": result.tokens_seen,
        "val_bpb": result.val_bpb,
        "spike_events": result.spike_events,
        "unrecovered_spikes": result.unrecovered_spikes,
        "gate_report": result.gate_report.model_dump(mode="json"),
        "final_checkpoint": str(result.final_checkpoint),
        "metrics_path": str(result.metrics_path),
        "curve_png_path": str(result.curve_png_path) if result.curve_png_path else None,
    }


register_train_phase("p0-smoke", _run_p0_smoke_train)
register_train_phase("p1", _run_p1_train)
register_train_phase("p2", _run_flat_train)
register_train_phase("p3", _run_flat_train)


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
    if args.shard_dir is not None:
        return "p1"
    return "p0-smoke"


def main(argv: Sequence[str] | None = None) -> int:
    """Unified ``mnemos-train`` CLI entry point across all phases."""
    parser = argparse.ArgumentParser(description="MNEMOS v4 unified training CLI")
    parser.add_argument("--config", type=Path, default=None, help="Path to config JSON")
    parser.add_argument(
        "--phase",
        type=str,
        default=None,
        choices=sorted(_TRAIN_PHASES.keys()),
        help="Training phase (auto-detected from --config or --shard-dir if omitted)",
    )
    parser.add_argument("--shard-dir", type=Path, default=None, help="Shard root directory (Phase 1+)")
    parser.add_argument("--output-dir", type=Path, default=None, help="Run output directory")
    parser.add_argument("--resume", type=Path, default=None, help="Checkpoint directory to resume from")
    parser.add_argument("--steps", type=int, default=10, help="Steps for p0-smoke phase")
    parser.add_argument("--total-bytes", type=int, default=None, help="Override Phase 1 total_bytes")
    parser.add_argument(
        "--epochs",
        type=float,
        default=None,
        help="Train on the whole dataset for N epochs (overrides total_bytes/max_steps)",
    )
    parser.add_argument("--max-steps", type=int, default=None, help="Override Phase 1 max_steps")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch_size")
    parser.add_argument("--seq-len", type=int, default=None, help="Override Phase 2/3 seq_len")
    parser.add_argument(
        "--grad-accum-steps",
        type=int,
        default=None,
        help="Override Phase 2/3 grad_accum_steps",
    )
    parser.add_argument("--scan-steps", type=int, default=None, help="Override fused lax.scan steps")
    parser.add_argument("--lr", type=float, default=None, help="Override Phase 1 learning rate")
    parser.add_argument("--muon-lr", type=float, default=None, help="Override Phase 2/3 Muon LR")
    parser.add_argument("--adamw-lr", type=float, default=None, help="Override Phase 2/3 AdamW LR")
    parser.add_argument(
        "--kernel-backend",
        type=str,
        default=None,
        choices=("auto", "pallas", "xla"),
        help="Override Phase 2/3 kernel backend",
    )
    parser.add_argument("--eval-every", type=int, default=None, help="Override eval_every_steps")
    parser.add_argument("--val-max-bytes", type=int, default=None, help="Cap validation bytes")
    parser.add_argument("--quick-probes", action="store_true", help="Run fast smoke probe suite")
    parser.add_argument(
        "--benchmark-steps",
        type=int,
        default=None,
        help="Run Step-1 systems/throughput/inference benchmark for N steps (Phase 2/3)",
    )
    parser.add_argument("--live-plot", action="store_true", help="Launch detached live monitor window")
    parser.add_argument("--seed", type=int, default=None, help="Override config seed")
    args = parser.parse_args(argv)

    phase = _infer_phase(args)
    summary = _TRAIN_PHASES[phase](args)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
