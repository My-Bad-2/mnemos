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

import json
import math
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from mnemos.config.engine import CheckpointMeta
from mnemos.data.loader import ByteWindowLoader, PackedSequenceLoader, ShardCorpus
from mnemos.device import detect_device
from mnemos.io.atomic import atomic_write_text
from mnemos.io.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from mnemos.models.flat_lm import MnemosFlatLM
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.nn.layers import Linear
from mnemos.optim.muon import build_optimizer, wsd_lr_schedule
from mnemos.runtime import ResourceScope, make_prng_key, split_key
from mnemos.train.eval import (
    Phase1GateReport,
    build_phase1_gate_report,
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_unigram_bpb,
)
from mnemos.train.probes import FlatGateReport, evaluate_flat_bpb, run_flat_probes
from mnemos.viz.dashboard import DetachedMonitorProcess, LiveTrainingMonitor
from mnemos.viz.logger import JsonlMetricTailer, MetricsLogger

if TYPE_CHECKING:
    from jax.typing import ArrayLike

    from mnemos.config.flat import FlatTrainConfig
    from mnemos.config.phase1 import Phase1TrainConfig


@dataclass(frozen=True, slots=True)
class Phase1TrainResult:
    """Summary returned by ``run_phase1_training``."""

    final_step: int
    tokens_seen: int
    unigram_bpb: float
    bigram_bpb: float
    val_bpb: float
    gate_report: Phase1GateReport
    final_checkpoint: Path
    bigram_path: Path
    metrics_path: Path
    curve_png_path: Path | None


def _wd_node(node: Any) -> Any:
    if isinstance(node, Linear):
        w_decay = bool(eqx.is_inexact_array(node.weight) and node.weight.ndim >= 2)
        if node.bias is not None and eqx.is_inexact_array(node.bias):
            return eqx.tree_at(lambda m: (m.weight, m.bias), node, (w_decay, False))
        return eqx.tree_at(lambda m: m.weight, node, w_decay)
    if eqx.is_inexact_array(node):
        return False
    return node


def build_phase1_wd_mask(model: ByteMLP) -> Any:
    """Apply weight decay ONLY to 2-D ``Linear.weight`` hidden/head matrices, never embeddings/biases."""
    params = eqx.filter(model, eqx.is_inexact_array)
    return jax.tree.map(_wd_node, params, is_leaf=lambda x: isinstance(x, Linear))


def phase1_lr_schedule(
    cfg: Phase1TrainConfig,
    *,
    total_steps: int | None = None,
) -> optax.Schedule:
    """Linear warmup + cosine decay schedule matching ``Phase1TrainConfig``."""
    total = cfg.total_steps if total_steps is None else total_steps
    warmup = cfg.resolve_warmup_steps(total)
    decay_steps = max(1, total - warmup)
    peak_lr = cfg.lr
    min_ratio = cfg.min_lr_ratio

    def _schedule(step: ArrayLike) -> jax.Array:
        s = jnp.asarray(step, dtype=jnp.float32)
        if warmup > 0:
            w_mult = jnp.minimum(
                jnp.asarray(1.0, dtype=jnp.float32),
                (s + jnp.asarray(1.0, dtype=jnp.float32))
                / jnp.asarray(float(warmup), dtype=jnp.float32),
            )
            in_warmup = s < jnp.asarray(float(warmup), dtype=jnp.float32)
        else:
            w_mult = jnp.asarray(1.0, dtype=jnp.float32)
            in_warmup = jnp.asarray(False, dtype=jnp.bool_)

        progress = jnp.clip(
            (s - jnp.asarray(float(warmup), dtype=jnp.float32))
            / jnp.asarray(float(decay_steps), dtype=jnp.float32),
            0.0,
            1.0,
        )
        cosine = 0.5 * (1.0 + jnp.cos(jnp.asarray(math.pi, dtype=jnp.float32) * progress))
        decay_mult = jnp.asarray(min_ratio, dtype=jnp.float32) + (
            jnp.asarray(1.0 - min_ratio, dtype=jnp.float32) * cosine
        )
        mult = jnp.where(in_warmup, w_mult, decay_mult)
        return jnp.asarray(peak_lr, dtype=jnp.float32) * mult

    return _schedule


def build_phase1_optimizer(
    model: ByteMLP,
    cfg: Phase1TrainConfig,
    *,
    total_steps: int | None = None,
) -> optax.GradientTransformation:
    """Build chained global-norm clip + decoupled AdamW for Phase 1."""
    wd_mask = build_phase1_wd_mask(model)
    sched = phase1_lr_schedule(cfg, total_steps=total_steps)
    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip),
        optax.adamw(
            learning_rate=sched,
            b1=cfg.beta1,
            b2=cfg.beta2,
            eps=cfg.eps,
            weight_decay=cfg.weight_decay,
            mask=lambda _params: wd_mask,
        ),
    )


def resolve_scan_steps(cfg: Phase1TrainConfig) -> int:
    """Resolve the micro-step chunk size ``K`` for fused ``jax.lax.scan`` execution."""
    if cfg.scan_steps is not None:
        return cfg.scan_steps
    cadence = math.gcd(cfg.log_every_steps, cfg.eval_every_steps, cfg.checkpoint_every_steps)
    if cadence <= 1:
        return 1
    for candidate in range(min(cadence, 50), 0, -1):
        if cadence % candidate == 0:
            return candidate
    return 1


def make_phase1_train_step(
    tx: optax.GradientTransformation,
    z_loss_weight: float,
) -> Any:
    """Compile a donated-buffer Phase 1 training step accepting ``uint8`` batches."""

    @eqx.filter_jit(donate="all-except-first")
    def _train_step(
        batch_u8: jax.Array,
        mod: ByteMLP,
        state: optax.OptState,
    ) -> tuple[
        ByteMLP,
        optax.OptState,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        ctx = batch_u8[:, :-1].astype(jnp.int32)
        tgt = batch_u8[:, -1].astype(jnp.int32)

        def _loss_fn(m: ByteMLP) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
            total_loss, ce_loss, z_loss, bpb = m.compute_loss(
                ctx,
                tgt,
                z_loss_weight=z_loss_weight,
            )
            return total_loss, (ce_loss, z_loss, bpb)

        (total_loss, (ce_loss, z_loss, bpb)), grads = eqx.filter_value_and_grad(
            _loss_fn, has_aux=True
        )(mod)
        grad_norm = optax.tree.norm(grads)
        updates, next_state = tx.update(
            grads,
            state,
            eqx.filter(mod, eqx.is_inexact_array),
        )
        return (
            eqx.apply_updates(mod, updates),
            next_state,
            total_loss,
            ce_loss,
            z_loss,
            bpb,
            grad_norm,
        )

    return _train_step


def make_phase1_scan_step(
    tx: optax.GradientTransformation,
    z_loss_weight: float,
) -> Any:
    """Compile a donated-buffer ``jax.lax.scan`` training step over ``(K, B, W)`` chunks."""

    @eqx.filter_jit(donate="all-except-first")
    def _scan_step(
        batches_u8: jax.Array,
        mod: ByteMLP,
        state: optax.OptState,
    ) -> tuple[
        ByteMLP,
        optax.OptState,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        params, static = eqx.partition(mod, eqx.is_inexact_array)

        def _body(
            carry: tuple[Any, optax.OptState],
            batch_u8: jax.Array,
        ) -> tuple[
            tuple[Any, optax.OptState],
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            cur_params, cur_state = carry
            ctx = batch_u8[:, :-1].astype(jnp.int32)
            tgt = batch_u8[:, -1].astype(jnp.int32)

            def _loss_fn(p: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
                m = eqx.combine(p, static)
                total_loss, ce_loss, z_loss, bpb = m.compute_loss(
                    ctx,
                    tgt,
                    z_loss_weight=z_loss_weight,
                )
                return total_loss, (ce_loss, z_loss, bpb)

            (total_loss, (ce_loss, z_loss, bpb)), grads = jax.value_and_grad(
                _loss_fn, has_aux=True
            )(cur_params)
            grad_norm = optax.tree.norm(grads)
            updates, next_state = tx.update(grads, cur_state, cur_params)
            next_params = eqx.apply_updates(cur_params, updates)
            return (next_params, next_state), (total_loss, ce_loss, z_loss, bpb, grad_norm)

        (final_params, final_state), (tot_seq, ce_seq, z_seq, bpb_seq, gn_seq) = jax.lax.scan(
            _body,
            (params, state),
            batches_u8,
        )
        return (
            eqx.combine(final_params, static),
            final_state,
            jnp.mean(tot_seq),
            jnp.mean(ce_seq),
            jnp.mean(z_seq),
            jnp.mean(bpb_seq),
            jnp.mean(gn_seq),
        )

    return _scan_step


def run_phase1_training(
    cfg: Phase1TrainConfig,
    shard_dir: Path | str,
    output_dir: Path | str,
    *,
    resume_dir: Path | str | None = None,
    live_plot: bool | None = None,
) -> Phase1TrainResult:
    """Run full Phase 1 training (ByteBigram baseline + ByteMLP training + gate eval + viz)."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out_dir / "config.json")

    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    bigram_path = out_dir / "bigram.safetensors"
    curve_png_path = out_dir / cfg.monitor.png_filename if cfg.monitor.export_png else None

    spec = detect_device()
    k_model, k_run = split_key(make_prng_key(cfg.seed), 2)

    with (
        ShardCorpus(shard_dir, "train") as train_corpus,
        ShardCorpus(shard_dir, "val") as val_corpus,
    ):
        if bigram_path.is_file() and resume_dir is not None:
            bigram = ByteBigram.load(bigram_path)
        else:
            bigram = ByteBigram.fit_corpus(
                train_corpus,
                vocab_size=cfg.model.vocab_size,
                smoothing=cfg.model.bigram_smoothing,
            )
            bigram.save(bigram_path)

        unigram_bpb = evaluate_unigram_bpb(
            val_corpus,
            vocab_size=cfg.model.vocab_size,
            max_bytes=cfg.val_max_bytes,
        )
        bigram_bpb = evaluate_bigram_bpb(
            bigram,
            val_corpus,
            max_bytes=cfg.val_max_bytes,
        )

        train_loader = ByteWindowLoader(
            train_corpus,
            batch_size=cfg.batch_size,
            context_len=cfg.context_len,
            seed=cfg.seed,
            shuffle=True,
            epoch_shuffle=cfg.epochs is not None,
            prefetch_batches=cfg.prefetch_batches,
        )
        total_steps = cfg.resolve_total_steps(train_loader.num_windows)
        lr_fn = phase1_lr_schedule(cfg, total_steps=total_steps)

        model = ByteMLP(cfg.model, key=k_model, dtype=cfg.compute_jnp_dtype())
        tx = build_phase1_optimizer(model, cfg, total_steps=total_steps)
        opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

        start_step = 0
        tokens_seen = 0
        prng_key = k_run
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
            if isinstance(loaded.loader_state, dict) and "loader" in loaded.loader_state:
                train_loader.load_state_dict(loaded.loader_state["loader"])

        remaining_steps = max(0, total_steps - start_step)
        num_train_windows = train_loader.num_windows
        eval_bs = max(cfg.batch_size, 4096) if val_corpus.total_bytes >= 4096 else cfg.batch_size
        scan_k = resolve_scan_steps(cfg)
        train_step_fn = make_phase1_train_step(tx, cfg.z_loss_weight)
        scan_step_fn = make_phase1_scan_step(tx, cfg.z_loss_weight) if scan_k > 1 else None

        use_live_gui = cfg.monitor.live_plot if live_plot is None else live_plot
        monitor_proc: DetachedMonitorProcess | None = None
        if cfg.monitor.enabled and use_live_gui:
            monitor_proc = DetachedMonitorProcess(
                metrics_path,
                png_path=curve_png_path,
                unigram_bpb=unigram_bpb,
                bigram_bpb=bigram_bpb,
                total_steps=total_steps,
                refresh_hz=cfg.monitor.refresh_hz,
            )

        last_val_bpb = float("nan")
        final_step = start_step
        last_ckpt_dir = ckpt_root / f"step_{start_step:07d}"

        try:
            with ResourceScope() as scope, MetricsLogger(metrics_path) as logger:
                interval_t0 = time.perf_counter()
                interval_steps = 0
                interval_bytes = 0

                def _record_if_needed(
                    total_loss: jax.Array,
                    ce_loss: jax.Array,
                    z_loss: jax.Array,
                    bpb: jax.Array,
                    grad_norm: jax.Array,
                ) -> None:
                    nonlocal interval_t0, interval_steps, interval_bytes
                    nonlocal last_val_bpb, last_ckpt_dir

                    is_last = final_step >= total_steps or scope.interrupted
                    should_log = (final_step % cfg.log_every_steps == 0) or is_last
                    should_eval = (final_step % cfg.eval_every_steps == 0) or is_last
                    should_ckpt = (final_step % cfg.checkpoint_every_steps == 0) or is_last

                    if not (should_log or should_eval or should_ckpt):
                        return

                    now = time.perf_counter()
                    elapsed = max(now - interval_t0, 1e-9)
                    step_ms = (elapsed * 1000.0) / max(1, interval_steps)
                    bytes_per_sec = float(interval_bytes) / elapsed

                    rec: dict[str, Any] = {
                        "step": final_step,
                        "total_steps": total_steps,
                        "tokens_seen": tokens_seen,
                        "epoch": float(tokens_seen) / float(num_train_windows),
                        "train_loss": float(total_loss),
                        "train_ce": float(ce_loss),
                        "train_z": float(z_loss),
                        "train_bpb": float(bpb),
                        "grad_norm": float(grad_norm),
                        "lr": float(np.asarray(lr_fn(final_step - 1))),
                        "step_ms": step_ms,
                        "bytes_per_sec": bytes_per_sec,
                    }
                    if cfg.epochs is not None:
                        rec["total_epochs"] = cfg.epochs

                    if should_eval:
                        maint_t0 = time.perf_counter()
                        eval_metrics = evaluate_mlp_bpb(
                            model,
                            val_corpus,
                            batch_size=eval_bs,
                            context_len=cfg.context_len,
                            z_loss_weight=cfg.z_loss_weight,
                            max_bytes=cfg.val_max_bytes,
                            prefetch_batches=0,
                        )
                        last_val_bpb = eval_metrics["bpb"]
                        rec["val_bpb"] = eval_metrics["bpb"]
                        rec["val_ce"] = eval_metrics["ce_loss"]
                        rec["val_z"] = eval_metrics["z_loss"]
                        interval_t0 += time.perf_counter() - maint_t0

                    if should_ckpt:
                        maint_t0 = time.perf_counter()
                        last_ckpt_dir = ckpt_root / f"step_{final_step:07d}"
                        meta = CheckpointMeta(
                            step=final_step,
                            config_hash=cfg.config_hash(),
                            tokens_seen=tokens_seen,
                            loss=rec["train_loss"],
                            backend=spec.backend,
                            created_utc=datetime.now(UTC).isoformat(),
                            extra={
                                "phase": "p1",
                                "val_bpb": last_val_bpb if not math.isnan(last_val_bpb) else -1.0,
                            },
                        )
                        save_checkpoint(
                            last_ckpt_dir,
                            model=model,
                            opt_state=opt_state,
                            prng_key=prng_key,
                            meta=meta,
                            loader_state={"loader": train_loader.state_dict()},
                        )
                        if cfg.keep_last_checkpoints is not None:
                            prune_checkpoints(ckpt_root, cfg.keep_last_checkpoints)
                        interval_t0 += time.perf_counter() - maint_t0

                    logger.log(rec)
                    interval_t0 = time.perf_counter()
                    interval_steps = 0
                    interval_bytes = 0

                if scan_step_fn is not None and scan_k > 1 and remaining_steps >= scan_k:
                    align_steps = (scan_k - (final_step % scan_k)) % scan_k
                    if align_steps > 0:
                        head_steps = min(align_steps, remaining_steps)
                        for batch_u8, valid_count in train_loader.iter_batches(
                            num_steps=head_steps
                        ):
                            if scope.interrupted:
                                break
                            model, opt_state, total_loss, ce_loss, z_loss, bpb, grad_norm = (
                                train_step_fn(batch_u8, model, opt_state)
                            )
                            final_step += 1
                            tokens_seen += valid_count
                            interval_steps += 1
                            interval_bytes += valid_count
                            _record_if_needed(total_loss, ce_loss, z_loss, bpb, grad_norm)

                    if not scope.interrupted and final_step < total_steps:
                        full_chunks = (total_steps - final_step) // scan_k
                        for chunk_u8, valid_count in train_loader.iter_chunks(
                            scan_k, num_chunks=full_chunks
                        ):
                            if scope.interrupted:
                                break
                            model, opt_state, total_loss, ce_loss, z_loss, bpb, grad_norm = (
                                scan_step_fn(chunk_u8, model, opt_state)
                            )
                            final_step += scan_k
                            tokens_seen += valid_count
                            interval_steps += scan_k
                            interval_bytes += valid_count
                            _record_if_needed(total_loss, ce_loss, z_loss, bpb, grad_norm)

                    if not scope.interrupted and final_step < total_steps:
                        tail_steps = total_steps - final_step
                        for batch_u8, valid_count in train_loader.iter_batches(
                            num_steps=tail_steps
                        ):
                            if scope.interrupted:
                                break
                            model, opt_state, total_loss, ce_loss, z_loss, bpb, grad_norm = (
                                train_step_fn(batch_u8, model, opt_state)
                            )
                            final_step += 1
                            tokens_seen += valid_count
                            interval_steps += 1
                            interval_bytes += valid_count
                            _record_if_needed(total_loss, ce_loss, z_loss, bpb, grad_norm)
                else:
                    for batch_u8, valid_count in train_loader.iter_batches(
                        num_steps=remaining_steps
                    ):
                        if scope.interrupted:
                            break
                        model, opt_state, total_loss, ce_loss, z_loss, bpb, grad_norm = (
                            train_step_fn(batch_u8, model, opt_state)
                        )
                        final_step += 1
                        tokens_seen += valid_count
                        interval_steps += 1
                        interval_bytes += valid_count
                        _record_if_needed(total_loss, ce_loss, z_loss, bpb, grad_norm)

                if remaining_steps == 0:
                    eval_metrics = evaluate_mlp_bpb(
                        model,
                        val_corpus,
                        batch_size=eval_bs,
                        context_len=cfg.context_len,
                        z_loss_weight=cfg.z_loss_weight,
                        max_bytes=cfg.val_max_bytes,
                        prefetch_batches=0,
                    )
                    last_val_bpb = eval_metrics["bpb"]
        finally:
            if monitor_proc is not None:
                monitor_proc.stop()

    if math.isnan(last_val_bpb):
        with ShardCorpus(shard_dir, "val") as val_corpus:
            fallback_bs = (
                max(cfg.batch_size, 4096) if val_corpus.total_bytes >= 4096 else cfg.batch_size
            )
            last_val_bpb = evaluate_mlp_bpb(
                model,
                val_corpus,
                batch_size=fallback_bs,
                context_len=cfg.context_len,
                z_loss_weight=cfg.z_loss_weight,
                max_bytes=cfg.val_max_bytes,
                prefetch_batches=0,
            )["bpb"]

    gate_report = build_phase1_gate_report(unigram_bpb, bigram_bpb, last_val_bpb)
    atomic_write_text(out_dir / "gate_report.json", gate_report.model_dump_json(indent=2) + "\n")

    if cfg.monitor.enabled and curve_png_path is not None and metrics_path.is_file():
        tailer = JsonlMetricTailer(metrics_path)
        records = tailer.poll()
        mon = LiveTrainingMonitor(
            title=cfg.run_name,
            unigram_bpb=unigram_bpb,
            bigram_bpb=bigram_bpb,
            total_steps=total_steps,
            max_points=cfg.monitor.max_points,
            dpi=cfg.monitor.dpi,
            headless=True,
        )
        try:
            mon.update(records)
            mon.export_png(curve_png_path)
        finally:
            mon.close()

    summary = {
        "run_name": cfg.run_name,
        "config_hash": cfg.config_hash(),
        "final_step": final_step,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "epochs_completed": float(tokens_seen) / float(num_train_windows),
        "gate_report": gate_report.model_dump(mode="json"),
        "final_checkpoint": str(last_ckpt_dir),
        "bigram_path": str(bigram_path),
        "metrics_path": str(metrics_path),
        "curve_png_path": str(curve_png_path) if curve_png_path is not None else None,
    }
    atomic_write_text(out_dir / "train_summary.json", json.dumps(summary, indent=2) + "\n")

    return Phase1TrainResult(
        final_step=final_step,
        tokens_seen=tokens_seen,
        unigram_bpb=unigram_bpb,
        bigram_bpb=bigram_bpb,
        val_bpb=last_val_bpb,
        gate_report=gate_report,
        final_checkpoint=last_ckpt_dir,
        bigram_path=bigram_path,
        metrics_path=metrics_path,
        curve_png_path=curve_png_path,
    )


@dataclass(frozen=True, slots=True)
class FlatTrainResult:
    """Summary returned by ``run_flat_training`` (Phase 2/3)."""

    final_step: int
    total_steps: int
    tokens_seen: int
    val_bpb: float
    gate_report: FlatGateReport
    final_checkpoint: Path
    metrics_path: Path
    curve_png_path: Path | None
    spike_events: int
    unrecovered_spikes: int


def resolve_flat_scan_steps(cfg: FlatTrainConfig) -> int:
    """Resolve micro-step chunk size ``K`` for fused ``lax.scan`` in ``run_flat_training``."""
    if cfg.scan_steps_per_log is not None:
        return cfg.scan_steps_per_log
    if cfg.grad_accum_steps > 1:
        return 1
    cadence = math.gcd(cfg.log_every_steps, cfg.eval_every_steps, cfg.checkpoint_every_steps)
    if cadence <= 1:
        return 1
    for cand in range(min(cadence, 16), 0, -1):
        if cadence % cand == 0:
            return cand
    return 1


def make_flat_train_step(
    tx: optax.GradientTransformation,
    z_loss_weight: float,
    mtp_loss_weight: float,
    *,
    grad_accum_steps: int = 1,
) -> Any:
    """Compile a donated-buffer Phase 2/3 training step supporting ``grad_accum_steps``."""

    @eqx.filter_jit(donate="all-except-first")
    def _train_step(
        batch: tuple[jax.Array, jax.Array, jax.Array],
        mod: MnemosFlatLM,
        state: optax.OptState,
    ) -> tuple[
        MnemosFlatLM,
        optax.OptState,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        in_u16, tgt_u16, rst_b = batch
        params, static = eqx.partition(mod, eqx.is_inexact_array)

        def _micro_loss_and_grad(
            p: Any,
            x_u16: jax.Array,
            y_u16: jax.Array,
            r_b: jax.Array,
        ) -> tuple[tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]], Any]:
            x_i32 = x_u16.astype(jnp.int32)
            y_i32 = y_u16.astype(jnp.int32)

            def _loss_fn(pp: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
                out = eqx.combine(pp, static).compute_loss(
                    x_i32,
                    y_i32,
                    reset_mask=r_b,
                    z_loss_weight=z_loss_weight,
                    mtp_weight=mtp_loss_weight,
                )
                return out.total_loss, (out.ce_loss, out.z_loss, out.mtp_loss, out.bits_per_byte)

            return jax.value_and_grad(_loss_fn, has_aux=True)(p)

        if grad_accum_steps == 1:
            (tot_loss, (ce_loss, z_loss, mtp_loss, bpb)), grads = _micro_loss_and_grad(
                params, in_u16, tgt_u16, rst_b
            )
        else:
            zero_grads = jax.tree.map(jnp.zeros_like, params)
            inv_accum = jnp.asarray(1.0 / float(grad_accum_steps), dtype=jnp.float32)

            def _accum_body(
                idx: int,
                carry: tuple[Any, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[Any, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                acc_g, acc_tot, acc_ce, acc_z, acc_mtp, acc_bpb = carry
                (t_l, (c_l, z_l, m_l, b_l)), mg = _micro_loss_and_grad(
                    params, in_u16[idx], tgt_u16[idx], rst_b[idx]
                )
                acc_g = jax.tree.map(lambda a, g: a + g, acc_g, mg)
                return (acc_g, acc_tot + t_l, acc_ce + c_l, acc_z + z_l, acc_mtp + m_l, acc_bpb + b_l)

            init_z = jnp.asarray(0.0, dtype=jnp.float32)
            raw_grads, tot_s, ce_s, z_s, mtp_s, bpb_s = jax.lax.fori_loop(
                0,
                grad_accum_steps,
                _accum_body,
                (zero_grads, init_z, init_z, init_z, init_z, init_z),
            )
            grads = jax.tree.map(lambda g: (g * inv_accum).astype(g.dtype), raw_grads)
            tot_loss = tot_s * inv_accum
            ce_loss = ce_s * inv_accum
            z_loss = z_s * inv_accum
            mtp_loss = mtp_s * inv_accum
            bpb = bpb_s * inv_accum

        grad_norm = optax.tree.norm(grads)
        updates, next_state = tx.update(grads, state, params)
        next_params = eqx.apply_updates(params, updates)
        return (
            eqx.combine(next_params, static),
            next_state,
            tot_loss,
            ce_loss,
            z_loss,
            mtp_loss,
            bpb,
            grad_norm,
        )

    return _train_step


def make_flat_scan_step(
    tx: optax.GradientTransformation,
    z_loss_weight: float,
    mtp_loss_weight: float,
) -> Any:
    """Compile a donated-buffer ``jax.lax.scan`` step over ``(K, B, T)`` super-batches."""

    @eqx.filter_jit(donate="all-except-first")
    def _scan_step(
        chunk: tuple[jax.Array, jax.Array, jax.Array],
        mod: MnemosFlatLM,
        state: optax.OptState,
    ) -> tuple[
        MnemosFlatLM,
        optax.OptState,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        in_chunk, tgt_chunk, rst_chunk = chunk
        params, static = eqx.partition(mod, eqx.is_inexact_array)

        def _body(
            carry: tuple[Any, optax.OptState],
            step_inputs: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[
            tuple[Any, optax.OptState],
            tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ]:
            cur_p, cur_s = carry
            in_u16, tgt_u16, rst_b = step_inputs
            x_i32 = in_u16.astype(jnp.int32)
            y_i32 = tgt_u16.astype(jnp.int32)

            def _loss_fn(p: Any) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
                out = eqx.combine(p, static).compute_loss(
                    x_i32,
                    y_i32,
                    reset_mask=rst_b,
                    z_loss_weight=z_loss_weight,
                    mtp_weight=mtp_loss_weight,
                )
                return out.total_loss, (out.ce_loss, out.z_loss, out.mtp_loss, out.bits_per_byte)

            (tot_l, (ce_l, z_l, mtp_l, bpb_l)), grads = jax.value_and_grad(
                _loss_fn, has_aux=True
            )(cur_p)
            gn = optax.tree.norm(grads)
            updates, nxt_s = tx.update(grads, cur_s, cur_p)
            nxt_p = eqx.apply_updates(cur_p, updates)
            return (nxt_p, nxt_s), (tot_l, ce_l, z_l, mtp_l, bpb_l, gn)

        (fin_p, fin_s), (tots, ces, zs, mtps, bpbs, gns) = jax.lax.scan(
            _body,
            (params, state),
            (in_chunk, tgt_chunk, rst_chunk),
        )
        return (
            eqx.combine(fin_p, static),
            fin_s,
            jnp.mean(tots),
            jnp.mean(ces),
            jnp.mean(zs),
            jnp.mean(mtps),
            jnp.mean(bpbs),
            jnp.mean(gns),
        )

    return _scan_step


def run_flat_training(
    cfg: FlatTrainConfig,
    shard_dir: Path | str,
    output_dir: Path | str,
    *,
    resume_dir: Path | str | None = None,
    live_plot: bool | None = None,
    quick_probes: bool = False,
) -> FlatTrainResult:
    """Run unified Phase 2/3 ``MnemosFlatLM`` training with Muon+AdamW, scan, probes, and monitor."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg.to_json(out_dir / "config.json")

    ckpt_root = out_dir / "checkpoints"
    ckpt_root.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "metrics.jsonl"
    curve_png_path = out_dir / cfg.monitor.png_filename if cfg.monitor.export_png else None

    spec = detect_device()
    k_model, k_run = split_key(make_prng_key(cfg.seed), 2)

    with (
        ShardCorpus(shard_dir, "train") as train_corpus,
        ShardCorpus(shard_dir, "val") as val_corpus,
    ):
        total_steps = cfg.resolve_total_steps(train_corpus.total_bytes)
        optim_cfg = cfg.to_optim_config(total_steps)
        lr_fn = wsd_lr_schedule(
            cfg.muon_lr,
            optim_cfg.warmup_steps,
            total_steps,
            stable_frac=cfg.stable_frac,
            min_lr_ratio=cfg.min_lr_ratio,
        )

        model = MnemosFlatLM(
            cfg.model,
            key=k_model,
            dtype=cfg.compute_jnp_dtype(),
            kernel_backend=cfg.kernel_backend,
        )
        tx = build_optimizer(model, optim_cfg)
        opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))
        train_loader = PackedSequenceLoader(
            train_corpus,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            seed=cfg.seed,
            prefetch_batches=cfg.prefetch_batches,
        )

        start_step = 0
        tokens_seen = 0
        prng_key = k_run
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
            if isinstance(loaded.loader_state, dict) and "loader" in loaded.loader_state:
                train_loader.load_state_dict(loaded.loader_state["loader"])

        remaining_steps = max(0, total_steps - start_step)
        scan_k = resolve_flat_scan_steps(cfg)
        train_step_fn = make_flat_train_step(
            tx,
            cfg.z_loss_weight,
            cfg.mtp_loss_weight,
            grad_accum_steps=cfg.grad_accum_steps,
        )
        scan_step_fn = (
            make_flat_scan_step(tx, cfg.z_loss_weight, cfg.mtp_loss_weight)
            if (scan_k > 1 and cfg.grad_accum_steps == 1)
            else None
        )

        eval_bs = max(1, min(cfg.batch_size, 16))
        use_live_gui = cfg.monitor.live_plot if live_plot is None else live_plot
        monitor_proc: DetachedMonitorProcess | None = None
        if cfg.monitor.enabled and use_live_gui:
            monitor_proc = DetachedMonitorProcess(
                metrics_path,
                png_path=curve_png_path,
                total_steps=total_steps,
                refresh_hz=cfg.monitor.refresh_hz,
            )

        last_val_bpb = float("nan")
        final_step = start_step
        last_ckpt_dir = ckpt_root / f"step_{start_step:07d}"
        ema_loss: float | None = None
        spike_events = 0
        unrecovered_spikes = 0
        active_spike_ref: float | None = None
        active_spike_start = 0

        try:
            with ResourceScope() as scope, MetricsLogger(metrics_path) as logger:
                interval_t0 = time.perf_counter()
                interval_steps = 0
                interval_bytes = 0

                def _record_step_metrics(
                    tot_l: jax.Array,
                    ce_l: jax.Array,
                    z_l: jax.Array,
                    mtp_l: jax.Array,
                    bpb_l: jax.Array,
                    gn_l: jax.Array,
                ) -> None:
                    nonlocal interval_t0, interval_steps, interval_bytes
                    nonlocal last_val_bpb, last_ckpt_dir
                    nonlocal ema_loss, spike_events, unrecovered_spikes
                    nonlocal active_spike_ref, active_spike_start

                    is_last = final_step >= total_steps or scope.interrupted
                    should_log = (final_step % cfg.log_every_steps == 0) or is_last
                    should_eval = (final_step % cfg.eval_every_steps == 0) or is_last
                    should_ckpt = (final_step % cfg.checkpoint_every_steps == 0) or is_last
                    if not (should_log or should_eval or should_ckpt):
                        return

                    loss_val = float(tot_l)
                    if not math.isfinite(loss_val):
                        raise FloatingPointError(f"Non-finite training loss at step {final_step}: {loss_val}")

                    if ema_loss is None:
                        ema_loss = loss_val
                    else:
                        if (
                            final_step > optim_cfg.warmup_steps
                            and active_spike_ref is None
                            and loss_val > ema_loss * cfg.spike_threshold_ratio
                        ):
                            spike_events += 1
                            active_spike_ref = ema_loss * cfg.spike_threshold_ratio
                            active_spike_start = final_step
                        elif active_spike_ref is not None:
                            if loss_val <= active_spike_ref:
                                active_spike_ref = None
                            elif (final_step - active_spike_start) >= cfg.spike_recovery_steps:
                                unrecovered_spikes += 1
                                active_spike_ref = None
                        ema_loss = 0.95 * ema_loss + 0.05 * loss_val

                    now = time.perf_counter()
                    elapsed = max(now - interval_t0, 1e-9)
                    step_ms = (elapsed * 1000.0) / max(1, interval_steps)
                    bytes_per_sec = float(interval_bytes) / elapsed

                    rec: dict[str, Any] = {
                        "step": final_step,
                        "total_steps": total_steps,
                        "tokens_seen": tokens_seen,
                        "train_loss": loss_val,
                        "train_ce": float(ce_l),
                        "train_z": float(z_l),
                        "train_mtp": float(mtp_l),
                        "train_bpb": float(bpb_l),
                        "grad_norm": float(gn_l),
                        "lr": float(np.asarray(lr_fn(max(0, final_step - 1)))),
                        "step_ms": step_ms,
                        "bytes_per_sec": bytes_per_sec,
                        "spike_events": spike_events,
                    }

                    if should_eval:
                        maint_t0 = time.perf_counter()
                        eval_metrics = evaluate_flat_bpb(
                            model,
                            val_corpus,
                            batch_size=eval_bs,
                            seq_len=cfg.seq_len,
                            z_loss_weight=cfg.z_loss_weight,
                            mtp_weight=cfg.mtp_loss_weight,
                            max_bytes=cfg.val_max_bytes,
                        )
                        last_val_bpb = eval_metrics["bpb"]
                        rec["val_bpb"] = eval_metrics["bpb"]
                        rec["val_ce"] = eval_metrics["ce_loss"]
                        rec["val_z"] = eval_metrics["z_loss"]
                        rec["memory_utilization_pct"] = eval_metrics["memory_utilization_pct"]
                        interval_t0 += time.perf_counter() - maint_t0

                    if should_ckpt:
                        maint_t0 = time.perf_counter()
                        last_ckpt_dir = ckpt_root / f"step_{final_step:07d}"
                        meta = CheckpointMeta(
                            step=final_step,
                            config_hash=cfg.config_hash(),
                            tokens_seen=tokens_seen,
                            loss=loss_val,
                            backend=spec.backend,
                            created_utc=datetime.now(UTC).isoformat(),
                            extra={
                                "phase": cfg.phase,
                                "val_bpb": last_val_bpb if not math.isnan(last_val_bpb) else -1.0,
                            },
                        )
                        save_checkpoint(
                            last_ckpt_dir,
                            model=model,
                            opt_state=opt_state,
                            prng_key=prng_key,
                            meta=meta,
                            loader_state={"loader": train_loader.state_dict()},
                        )
                        if cfg.keep_last_checkpoints is not None:
                            prune_checkpoints(ckpt_root, cfg.keep_last_checkpoints)
                        interval_t0 += time.perf_counter() - maint_t0

                    logger.log(rec)
                    interval_t0 = time.perf_counter()
                    interval_steps = 0
                    interval_bytes = 0

                if cfg.grad_accum_steps > 1:
                    for _ in range(remaining_steps):
                        if scope.interrupted:
                            break
                        in_ch, tgt_ch, rst_ch = next(
                            train_loader.iter_chunks(cfg.grad_accum_steps, num_chunks=1)
                        )
                        model, opt_state, tl, cl, zl, ml, bl, gn = train_step_fn(
                            (in_ch, tgt_ch, rst_ch), model, opt_state
                        )
                        final_step += 1
                        tokens_seen += cfg.bytes_per_step
                        interval_steps += 1
                        interval_bytes += cfg.bytes_per_step
                        _record_step_metrics(tl, cl, zl, ml, bl, gn)
                elif scan_step_fn is not None and scan_k > 1 and remaining_steps >= scan_k:
                    align_steps = (scan_k - (final_step % scan_k)) % scan_k
                    if align_steps > 0:
                        head_steps = min(align_steps, remaining_steps)
                        for b_in, b_tgt, b_rst in train_loader.iter_batches(num_steps=head_steps):
                            if scope.interrupted:
                                break
                            model, opt_state, tl, cl, zl, ml, bl, gn = train_step_fn(
                                (b_in, b_tgt, b_rst), model, opt_state
                            )
                            final_step += 1
                            tokens_seen += cfg.bytes_per_step
                            interval_steps += 1
                            interval_bytes += cfg.bytes_per_step
                            _record_step_metrics(tl, cl, zl, ml, bl, gn)

                    if not scope.interrupted and final_step < total_steps:
                        full_chunks = (total_steps - final_step) // scan_k
                        for c_in, c_tgt, c_rst in train_loader.iter_chunks(
                            scan_k, num_chunks=full_chunks
                        ):
                            if scope.interrupted:
                                break
                            model, opt_state, tl, cl, zl, ml, bl, gn = scan_step_fn(
                                (c_in, c_tgt, c_rst), model, opt_state
                            )
                            final_step += scan_k
                            tokens_seen += scan_k * cfg.bytes_per_step
                            interval_steps += scan_k
                            interval_bytes += scan_k * cfg.bytes_per_step
                            _record_step_metrics(tl, cl, zl, ml, bl, gn)

                    if not scope.interrupted and final_step < total_steps:
                        tail_steps = total_steps - final_step
                        for b_in, b_tgt, b_rst in train_loader.iter_batches(num_steps=tail_steps):
                            if scope.interrupted:
                                break
                            model, opt_state, tl, cl, zl, ml, bl, gn = train_step_fn(
                                (b_in, b_tgt, b_rst), model, opt_state
                            )
                            final_step += 1
                            tokens_seen += cfg.bytes_per_step
                            interval_steps += 1
                            interval_bytes += cfg.bytes_per_step
                            _record_step_metrics(tl, cl, zl, ml, bl, gn)
                else:
                    for b_in, b_tgt, b_rst in train_loader.iter_batches(num_steps=remaining_steps):
                        if scope.interrupted:
                            break
                        model, opt_state, tl, cl, zl, ml, bl, gn = train_step_fn(
                            (b_in, b_tgt, b_rst), model, opt_state
                        )
                        final_step += 1
                        tokens_seen += cfg.bytes_per_step
                        interval_steps += 1
                        interval_bytes += cfg.bytes_per_step
                        _record_step_metrics(tl, cl, zl, ml, bl, gn)
        finally:
            if monitor_proc is not None:
                monitor_proc.stop()

        gate_report = run_flat_probes(
            model,
            val_corpus,
            batch_size=eval_bs,
            seq_len=cfg.seq_len,
            z_loss_weight=cfg.z_loss_weight,
            mtp_weight=cfg.mtp_loss_weight,
            seed=cfg.seed,
            val_max_bytes=cfg.val_max_bytes,
            quick=quick_probes,
        )
        last_val_bpb = gate_report.val_bpb

    atomic_write_text(out_dir / "gate_report.json", gate_report.model_dump_json(indent=2) + "\n")

    if cfg.monitor.enabled and curve_png_path is not None and metrics_path.is_file():
        tailer = JsonlMetricTailer(metrics_path)
        records = tailer.poll()
        mon = LiveTrainingMonitor(
            title=cfg.run_name,
            total_steps=total_steps,
            max_points=cfg.monitor.max_points,
            dpi=cfg.monitor.dpi,
            headless=True,
        )
        try:
            mon.update(records)
            mon.export_png(curve_png_path)
        finally:
            mon.close()

    summary = {
        "phase": cfg.phase,
        "arch": cfg.arch,
        "run_name": cfg.run_name,
        "config_hash": cfg.config_hash(),
        "final_step": final_step,
        "total_steps": total_steps,
        "tokens_seen": tokens_seen,
        "spike_events": spike_events,
        "unrecovered_spikes": unrecovered_spikes,
        "gate_report": gate_report.model_dump(mode="json"),
        "final_checkpoint": str(last_ckpt_dir),
        "metrics_path": str(metrics_path),
        "curve_png_path": str(curve_png_path) if curve_png_path is not None else None,
    }
    atomic_write_text(out_dir / "train_summary.json", json.dumps(summary, indent=2) + "\n")

    return FlatTrainResult(
        final_step=final_step,
        total_steps=total_steps,
        tokens_seen=tokens_seen,
        val_bpb=last_val_bpb,
        gate_report=gate_report,
        final_checkpoint=last_ckpt_dir,
        metrics_path=metrics_path,
        curve_png_path=curve_png_path,
        spike_events=spike_events,
        unrecovered_spikes=unrecovered_spikes,
    )
