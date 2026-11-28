from __future__ import annotations

import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import (
    load_file as load_safetensors_torch,
    save_file as save_safetensors_torch,
)

from mnemos.config import TrainConfig
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.device import autocast_ctx, configure_backend, get_device, probe_device, seed_everything
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.train.eval import (
    MLP_MIN_REDUCTION_OVER_BIGRAM,
    Phase1GateReport,
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_phase1_gate,
    evaluate_unigram_bpb,
)
from mnemos.train.logger import MetricRecord, MetricsLogger
from mnemos.train.monitor import LiveTrainingMonitor

if TYPE_CHECKING:
    from typing import Any

    from mnemos.data.sharding import SplitName


@dataclass(frozen=True, slots=True)
class Phase1TrainResult:
    """Artifacts and final verification report produced by `train_phase1`."""

    gate_report: Phase1GateReport
    final_checkpoint: Path
    bigram_path: Path
    metrics_path: Path
    curve_png: Path | None
    steps_completed: int
    bytes_seen: int
    last_train_bpb: float


def cosine_warmup_lr(
    step: int,
    *,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Stateless linear-warmup + cosine-decay LR schedule (1-indexed `step`)."""
    if total_steps <= 0:
        return base_lr
    clamped = max(1, min(step, total_steps))
    if warmup_steps > 0 and clamped <= warmup_steps:
        return base_lr * (clamped / warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (clamped - warmup_steps) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def build_phase1_optimizer(
    model: ByteMLP,
    config: TrainConfig,
    device: torch.device,
) -> torch.optim.AdamW:
    """Build AdamW with decoupled weight decay (2-D hidden/head weights only; fused on CUDA)."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2 and not name.startswith("embed."):
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        param_groups,
        lr=config.lr,
        betas=(config.beta1, config.beta2),
        fused=(device.type == "cuda"),
    )


def save_phase1_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: ByteMLP,
    optimizer: torch.optim.Optimizer,
    loader: ByteWindowLoader,
    config: TrainConfig,
    step: int,
    bytes_seen: int,
    wall_time_s: float,
) -> Path:
    """Atomically save Phase 1 weights (`safetensors`), optimizer/loader/RNG state, and config."""
    out_dir = Path(ckpt_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Weights in safetensors (zero-pickle)
    weights_tmp = out_dir / "weights.safetensors.tmp"
    weights_final = out_dir / "weights.safetensors"
    state_tensors = {k: v.detach().contiguous() for k, v in model.state_dict().items()}
    save_safetensors_torch(
        state_tensors,
        str(weights_tmp),
        metadata={"step": str(step), "config_hash": config.config_hash()},
    )
    os.replace(weights_tmp, weights_final)

    # 2. Optimizer, loader cursor/PCG64 state, and PyTorch RNG state
    rng_payload: dict[str, Any] = {
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    train_state = {
        "step": step,
        "bytes_seen": bytes_seen,
        "wall_time_s": wall_time_s,
        "config_hash": config.config_hash(),
        "optimizer": optimizer.state_dict(),
        "loader": loader.state_dict(),
        "rng": rng_payload,
    }
    state_tmp = out_dir / "train_state.pt.tmp"
    state_final = out_dir / "train_state.pt"
    torch.save(train_state, state_tmp)
    os.replace(state_tmp, state_final)

    # 3. Canonical config JSON
    cfg_tmp = out_dir / "config.json.tmp"
    cfg_tmp.write_text(config.to_json() + "\n", encoding="utf-8")
    os.replace(cfg_tmp, out_dir / "config.json")
    return out_dir


def load_phase1_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: ByteMLP,
    optimizer: torch.optim.Optimizer,
    loader: ByteWindowLoader,
    config: TrainConfig,
    device: torch.device,
) -> tuple[int, int, float]:
    """Restore exact model, optimizer, loader, and RNG state. Returns `(step, bytes_seen, wall_time_s)`."""
    in_dir = Path(ckpt_dir)
    weights_path = in_dir / "weights.safetensors"
    state_path = in_dir / "train_state.pt"

    state = torch.load(state_path, map_location=device, weights_only=False)
    saved_hash = state.get("config_hash")
    if saved_hash != config.config_hash():
        msg = f"Checkpoint config_hash {saved_hash!r} != current {config.config_hash()!r}."
        raise ValueError(msg)

    model.load_state_dict(load_safetensors_torch(str(weights_path), device=str(device)))
    optimizer.load_state_dict(state["optimizer"])
    loader.load_state_dict(state["loader"])

    rng = state["rng"]
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if torch.cuda.is_available() and rng.get("torch_cuda"):
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])

    return int(state["step"]), int(state["bytes_seen"]), float(state.get("wall_time_s", 0.0))


def _prune_step_checkpoints(ckpt_root: Path, keep_last: int) -> None:
    step_dirs = sorted(p for p in ckpt_root.glob("step_*") if p.is_dir())
    for old_dir in step_dirs[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


def train_phase1(
    shard_dir: Path | str,
    output_dir: Path | str,
    *,
    config: TrainConfig | None = None,
    device: torch.device | str | None = None,
    resume_from: Path | str | None = None,
    val_split: SplitName = "val",
    max_steps: int | None = None,
    val_max_bytes: int | None = None,
) -> Phase1TrainResult:
    """Run the end-to-end Phase 1 (`mnemos-p1-ngram-1m`) pipeline: Bigram + ByteMLP + Gate."""
    cfg = config or TrainConfig()
    out_dir = Path(output_dir)
    ckpt_root = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    dev = get_device(device)
    spec = probe_device(dev)
    configure_backend(spec)
    seed_everything(cfg.seed)
    use_amp = dev.type in {"cuda", "tpu"}

    train_corpus = ShardCorpus(shard_dir, split="train")
    val_corpus = ShardCorpus(shard_dir, split=val_split)

    # 1. Model A: ByteBigram (fit once or reuse on resume)
    bigram_path = out_dir / "bigram.safetensors"
    if bigram_path.exists():
        bigram = ByteBigram.load(bigram_path)
    else:
        bigram = ByteBigram(
            vocab_size=cfg.model.vocab_size,
            smoothing=cfg.model.bigram_smoothing,
        ).fit_corpus(train_corpus)
        bigram.save(bigram_path)

    uni_res = evaluate_unigram_bpb(val_corpus)
    big_res = evaluate_bigram_bpb(bigram, val_corpus)
    target_bpb = big_res.bpb * (1.0 - MLP_MIN_REDUCTION_OVER_BIGRAM)

    # 2. Model B: ByteMLP + AdamW + resumable memmap loader
    raw_model = ByteMLP(cfg.model).to(dev)
    optimizer = build_phase1_optimizer(raw_model, cfg, dev)
    loader = ByteWindowLoader(
        train_corpus,
        batch_size=cfg.batch_size,
        context_len=cfg.context_len,
        shuffle=True,
        seed=cfg.seed,
        device=dev,
    )

    start_step = 0
    bytes_seen = 0
    wall_offset_s = 0.0
    if resume_from is not None:
        start_step, bytes_seen, wall_offset_s = load_phase1_checkpoint(
            resume_from,
            model=raw_model,
            optimizer=optimizer,
            loader=loader,
            config=cfg,
            device=dev,
        )

    exec_model: torch.nn.Module = (
        torch.compile(raw_model, fullgraph=True, dynamic=False) if cfg.compile_model else raw_model
    )

    total_steps = cfg.total_steps
    warmup_steps = cfg.warmup_steps
    end_step = min(total_steps, max_steps) if max_steps is not None else total_steps

    metrics_path = out_dir / "metrics.jsonl"
    curve_png = out_dir / "training_curve.png" if cfg.monitor.save_png else None
    best_val_bpb = float("inf")
    last_train_bpb = float("nan")

    with (
        MetricsLogger(metrics_path, wall_time_offset_s=wall_offset_s) as logger,
        LiveTrainingMonitor(
            cfg.monitor,
            run_name=cfg.run_name,
            total_bytes=cfg.total_bytes,
            total_steps=total_steps,
            output_png=curve_png,
        ) as monitor,
    ):
        baseline_rec = logger.log_baselines(
            unigram_bpb=uni_res.bpb,
            bigram_bpb=big_res.bpb,
            target_bpb=target_bpb,
            split=val_split,
            step=start_step,
            bytes_seen=bytes_seen,
        )
        monitor.record(baseline_rec)

        raw_model.train()
        for step in range(start_step + 1, end_step + 1):
            t_step = time.perf_counter()
            lr = cosine_warmup_lr(
                step,
                total_steps=total_steps,
                warmup_steps=warmup_steps,
                base_lr=cfg.lr,
                min_lr_ratio=cfg.min_lr_ratio,
            )
            for group in optimizer.param_groups:
                group["lr"] = lr

            batch = loader.next_batch()
            assert batch is not None

            optimizer.zero_grad(set_to_none=True)
            amp_ctx = autocast_ctx(spec) if use_amp else nullcontext()
            with amp_ctx:
                loss_out = exec_model.compute_loss(  # type: ignore[operator]
                    batch.context,
                    batch.target,
                    z_loss_weight=cfg.z_loss_weight,
                )
            loss_out.total_loss.backward()
            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), cfg.grad_clip).item()
            )
            optimizer.step()

            bytes_seen += batch.num_bytes
            step_elapsed = max(time.perf_counter() - t_step, 1e-9)
            last_train_bpb = float(loss_out.bpb.item())

            if step == start_step + 1 or step % cfg.log_every_steps == 0 or step == end_step:
                rec = logger.log_train(
                    step=step,
                    bytes_seen=bytes_seen,
                    train_bpb=last_train_bpb,
                    ce_loss=float(loss_out.ce_loss.item()),
                    z_loss=float(loss_out.z_loss.item()),
                    lr=lr,
                    grad_norm=grad_norm,
                    bytes_per_sec=batch.num_bytes / step_elapsed,
                    step_ms=step_elapsed * 1e3,
                )
                monitor.record(rec)

            if step % cfg.eval_every_steps == 0 and step < end_step:
                val_res = evaluate_mlp_bpb(
                    raw_model,
                    val_corpus,
                    batch_size=max(cfg.batch_size, 1024),
                    device=dev,
                    max_bytes=val_max_bytes,
                    use_autocast=use_amp,
                )
                eval_rec = logger.log_eval(
                    step=step,
                    bytes_seen=bytes_seen,
                    val_bpb=val_res.bpb,
                    ce_loss=val_res.ce_nats,
                    split=val_split,
                    bytes_per_sec=val_res.bytes_per_sec,
                )
                monitor.record(eval_rec)
                if val_res.bpb < best_val_bpb:
                    best_val_bpb = val_res.bpb
                    save_phase1_checkpoint(
                        ckpt_root / "best",
                        model=raw_model,
                        optimizer=optimizer,
                        loader=loader,
                        config=cfg,
                        step=step,
                        bytes_seen=bytes_seen,
                        wall_time_s=logger.elapsed_s,
                    )

            if step % cfg.checkpoint_every_steps == 0 and step < end_step:
                save_phase1_checkpoint(
                    ckpt_root / f"step_{step:07d}",
                    model=raw_model,
                    optimizer=optimizer,
                    loader=loader,
                    config=cfg,
                    step=step,
                    bytes_seen=bytes_seen,
                    wall_time_s=logger.elapsed_s,
                )
                _prune_step_checkpoints(ckpt_root, cfg.keep_last_checkpoints)

        # 3. Final checkpoint & canonical full-split Phase 1 gate report
        final_ckpt = save_phase1_checkpoint(
            ckpt_root / "final",
            model=raw_model,
            optimizer=optimizer,
            loader=loader,
            config=cfg,
            step=end_step,
            bytes_seen=bytes_seen,
            wall_time_s=logger.elapsed_s,
        )
        gate_report = evaluate_phase1_gate(
            bigram,
            raw_model,
            val_corpus,
            batch_size=max(cfg.batch_size, 1024),
            device=dev,
            use_autocast=use_amp,
        )
        final_eval_rec = logger.log_eval(
            step=end_step,
            bytes_seen=bytes_seen,
            val_bpb=gate_report.mlp_bpb,
            ce_loss=gate_report.mlp_bpb * math.log(2.0),
            split=val_split,
        )
        monitor.record(final_eval_rec)
        logger.log_record(
            MetricRecord(
                event="gate",
                step=end_step,
                bytes_seen=bytes_seen,
                wall_time_s=logger.elapsed_s,
                val_bpb=gate_report.mlp_bpb,
                unigram_bpb=gate_report.unigram_bpb,
                bigram_bpb=gate_report.bigram_bpb,
                target_bpb=target_bpb,
                split=val_split,
                extra={"passed": gate_report.passed},
            )
        )

    report_tmp = out_dir / "gate_report.json.tmp"
    report_tmp.write_text(json.dumps(gate_report.to_dict(), indent=2) + "\n", encoding="utf-8")
    os.replace(report_tmp, out_dir / "gate_report.json")

    return Phase1TrainResult(
        gate_report=gate_report,
        final_checkpoint=final_ckpt,
        bigram_path=bigram_path,
        metrics_path=metrics_path,
        curve_png=curve_png,
        steps_completed=end_step,
        bytes_seen=bytes_seen,
        last_train_bpb=last_train_bpb,
    )
