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
import os
import shutil
import tempfile
import time
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors.torch import save_file as save_safetensors_torch

from mnemos.config import TrainConfig
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.device import (
    autocast_ctx,
    capture_rng_state,
    compile_step,
    configure_backend,
    get_device,
    probe_device,
    restore_rng_state,
    seed_everything,
)
from mnemos.io.checkpoint import (
    _prepare_safetensors_dict,
    atomic_swap_dir,
    deserialize_rng_state,
    load_safetensors_to_device,
    serialize_rng_state,
)
from mnemos.models.bigram import ByteBigram
from mnemos.models.mlp import ByteMLP
from mnemos.runtime import ResourceScope, init_distributed
from mnemos.train.amp import AmpGradScaler
from mnemos.train.eval import (
    MLP_MIN_REDUCTION_OVER_BIGRAM,
    Phase1GateReport,
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_phase1_gate,
    evaluate_unigram_bpb,
)
from mnemos.viz.dashboard import DetachedMonitorProcess, LiveTrainingMonitor, has_gui_display
from mnemos.viz.logger import MetricRecord, MetricsLogger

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


class _Phase1LossWrapper(torch.nn.Module):
    """Forwards through DDP so gradient hooks execute on `ByteMLP.compute_loss`."""

    def __init__(self, inner: ByteMLP, z_loss_weight: float) -> None:
        super().__init__()
        self.inner = inner
        self.z_loss_weight = z_loss_weight

    def forward(
        self, context: torch.Tensor, target: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.inner.compute_loss(context, target, z_loss_weight=self.z_loss_weight)
        return out.total_loss, out.ce_loss, out.z_loss, out.bpb


def cosine_warmup_lr(
    step: int,
    *,
    total_steps: int | None,
    warmup_steps: int,
    base_lr: float,
    min_lr_ratio: float = 0.1,
) -> float:
    """Stateless linear-warmup + cosine-decay LR schedule (constant `base_lr` when `total_steps` is None)."""
    if total_steps is None:
        if warmup_steps > 0 and step <= warmup_steps:
            return base_lr * (max(1, step) / warmup_steps)
        return base_lr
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
    *,
    lr_tensor: torch.Tensor | None = None,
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
    is_cuda = device.type == "cuda"
    lr_arg: float | torch.Tensor = lr_tensor if (is_cuda and lr_tensor is not None) else config.lr
    return torch.optim.AdamW(
        param_groups,
        lr=lr_arg,
        betas=(config.beta1, config.beta2),
        fused=is_cuda,
        capturable=is_cuda,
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
    scaler: AmpGradScaler | None = None,
) -> Path:
    """Atomically save Phase 1 weights (`safetensors`), optimizer, loader, RNG, and config."""
    out_dir = Path(ckpt_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp.", dir=out_dir.parent))
    try:
        state_tensors = _prepare_safetensors_dict(model.state_dict())
        save_safetensors_torch(
            state_tensors,
            str(tmp_dir / "weights.safetensors"),
            metadata={"step": str(step), "config_hash": config.config_hash()},
        )
        del state_tensors

        # 2. Optimizer tensors (weights_only-safe) + pickle-free JSON metadata/loader/RNG
        torch.save(optimizer.state_dict(), tmp_dir / "optim.pt")
        state_payload: dict[str, Any] = {
            "schema_version": 2,
            "step": step,
            "bytes_seen": bytes_seen,
            "wall_time_s": wall_time_s,
            "config_hash": config.config_hash(),
            "loader": loader.state_dict(),
            "rng": serialize_rng_state(capture_rng_state()),
        }
        if scaler is not None and scaler.enabled:
            state_payload["grad_scaler"] = scaler.state_dict()
        (tmp_dir / "state.json").write_text(
            json.dumps(state_payload, allow_nan=False) + "\n", encoding="utf-8"
        )

        # 3. Canonical config JSON
        (tmp_dir / "config.json").write_text(config.to_json() + "\n", encoding="utf-8")

        atomic_swap_dir(tmp_dir, out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return out_dir


def load_phase1_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: ByteMLP,
    optimizer: torch.optim.Optimizer,
    loader: ByteWindowLoader,
    config: TrainConfig,
    device: torch.device,
    scaler: AmpGradScaler | None = None,
) -> tuple[int, int, float]:
    """Restore exact model, optimizer, loader, and RNG state. Returns `(step, bytes_seen, wall_time_s)`."""
    in_dir = Path(ckpt_dir)
    weights_path = in_dir / "weights.safetensors"
    state_json_path = in_dir / "state.json"
    optim_path = in_dir / "optim.pt"
    legacy_path = in_dir / "train_state.pt"

    map_loc = str(device)

    if state_json_path.exists():
        state = json.loads(state_json_path.read_text(encoding="utf-8"))
        saved_hash = state.get("config_hash")
        if saved_hash != config.config_hash():
            msg = f"Checkpoint config_hash {saved_hash!r} != current {config.config_hash()!r}."
            raise ValueError(msg)

        model.load_state_dict(load_safetensors_to_device(weights_path, device))
        try:
            opt_state = torch.load(optim_path, map_location=map_loc, weights_only=True)
        except RuntimeError:
            opt_state = torch.load(optim_path, map_location=map_loc, weights_only=False)
        optimizer.load_state_dict(opt_state)
        if scaler is not None:
            scaler.load_state_dict(state.get("grad_scaler"))
        loader.load_state_dict(state["loader"])
        restore_rng_state(deserialize_rng_state(state["rng"]))
        return int(state["step"]), int(state["bytes_seen"]), float(state.get("wall_time_s", 0.0))

    # Read-only fallback for legacy v1 `train_state.pt` checkpoints
    state = torch.load(legacy_path, map_location=map_loc, weights_only=False)
    saved_hash = state.get("config_hash")
    if saved_hash != config.config_hash():
        msg = f"Checkpoint config_hash {saved_hash!r} != current {config.config_hash()!r}."
        raise ValueError(msg)

    model.load_state_dict(load_safetensors_to_device(weights_path, device))
    optimizer.load_state_dict(state["optimizer"])
    loader.load_state_dict(state["loader"])

    rng = state["rng"]
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if torch.cuda.is_available() and rng.get("torch_cuda"):
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])

    return int(state["step"]), int(state["bytes_seen"]), float(state.get("wall_time_s", 0.0))


def _step_dir_sort_key(path: Path) -> tuple[int, str]:
    suffix = path.name.removeprefix("step_")
    return (int(suffix) if suffix.isdigit() else 0, path.name)


def _prune_step_checkpoints(ckpt_root: Path, keep_last: int | None) -> None:
    if keep_last is None or keep_last < 0:
        return
    step_dirs = sorted((p for p in ckpt_root.glob("step_*") if p.is_dir()), key=_step_dir_sort_key)
    to_remove = step_dirs[:-keep_last] if keep_last > 0 else step_dirs
    for old_dir in to_remove:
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
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be non-negative when specified, got {max_steps}.")
    cfg = config or TrainConfig()
    out_dir = Path(output_dir)
    ckpt_root = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    dev = get_device(device)
    spec = probe_device(dev)
    configure_backend(spec)
    use_amp = spec.amp_dtype != torch.float32
    scaler = AmpGradScaler(enabled=spec.needs_grad_scaler)

    refs: dict[str, Any] = {}
    with ResourceScope(device=dev, install_signals=True, destroy_dist_on_exit=True) as scope:
        dist_ctx = init_distributed(dev)
        scope.register(dist_ctx.close)
        seed_everything(cfg.seed + dist_ctx.rank, deterministic=cfg.deterministic)

        train_corpus = ShardCorpus(shard_dir, split="train")
        scope.register(train_corpus.close)
        val_corpus = ShardCorpus(shard_dir, split=val_split)
        scope.register(val_corpus.close)

        # 1. Model A: ByteBigram (fit once or reuse on resume)
        bigram_path = out_dir / "bigram.safetensors"
        if bigram_path.exists():
            bigram = ByteBigram.load(bigram_path)
        else:
            bigram = ByteBigram(
                vocab_size=cfg.model.vocab_size,
                smoothing=cfg.model.bigram_smoothing,
            ).fit_corpus(train_corpus)
            if dist_ctx.is_main:
                bigram.save(bigram_path)

        uni_res = evaluate_unigram_bpb(val_corpus)
        big_res = evaluate_bigram_bpb(bigram, val_corpus)
        target_bpb = big_res.bpb * (1.0 - MLP_MIN_REDUCTION_OVER_BIGRAM)

        # 2. Model B: ByteMLP + AdamW + resumable memmap loader
        raw_model = ByteMLP(cfg.model).to(dev)
        train_model: torch.nn.Module = (
            dist_ctx.wrap_ddp(_Phase1LossWrapper(raw_model, cfg.z_loss_weight))
            if dist_ctx.enabled
            else raw_model
        )
        lr_t: torch.Tensor | None = (
            torch.tensor(cfg.lr, device=dev, dtype=torch.float32) if dev.type == "cuda" else None
        )
        optimizer = build_phase1_optimizer(raw_model, cfg, dev, lr_tensor=lr_t)
        loader = ByteWindowLoader(
            train_corpus,
            batch_size=cfg.batch_size,
            context_len=cfg.context_len,
            shuffle=True,
            seed=cfg.seed,
            device=dev,
            window_chunk_len=cfg.window_chunk_len,
            prefetch_batches=(2 if dev.type == "cuda" else 0),
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
        )
        scope.register(loader.close)
        refs["model"] = raw_model
        refs["train_model"] = train_model
        refs["optimizer"] = optimizer
        refs["loader"] = loader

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
                scaler=scaler,
            )
            if lr_t is not None:
                for group in optimizer.param_groups:
                    group["lr"] = lr_t

        effective_total_bytes: int | None = (
            cfg.total_bytes
            if cfg.total_bytes is not None
            else (
                max(1, round(train_corpus.total_bytes * cfg.epochs))
                if cfg.epochs is not None
                else None
            )
        )
        byte_steps = (
            math.ceil(effective_total_bytes / (cfg.target_bytes_per_step * dist_ctx.world_size))
            if effective_total_bytes is not None
            else None
        )
        cap_steps = max_steps if max_steps is not None else cfg.max_steps
        if byte_steps is not None and cap_steps is not None:
            end_step: int | None = min(byte_steps, cap_steps)
        else:
            end_step = byte_steps if byte_steps is not None else cap_steps

        total_steps = end_step
        warmup_steps = int(total_steps * cfg.warmup_frac) if total_steps is not None else 0

        use_cuda_graph = (
            cfg.compile_model
            and not cfg.deterministic
            and not scaler.enabled
            and not dist_ctx.enabled
            and (end_step is None or end_step > start_step)
        )

        def _forward_and_loss(
            context: torch.Tensor, target: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if dist_ctx.enabled:
                return train_model(context, target)
            out = raw_model.compute_loss(context, target, z_loss_weight=cfg.z_loss_weight)
            return out.total_loss, out.ce_loss, out.z_loss, out.bpb

        def _forward_and_loss_u8(
            raw_u8: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            if cfg.window_chunk_len > 1:
                windows = (
                    raw_u8.unfold(1, cfg.context_len + 1, 1)
                    .reshape(cfg.batch_size, cfg.context_len + 1)
                    .to(torch.long)
                )
            else:
                windows = raw_u8.to(torch.long)
            out = raw_model.compute_loss(
                windows[:, : cfg.context_len],
                windows[:, cfg.context_len],
                z_loss_weight=cfg.z_loss_weight,
            )
            return out.total_loss, out.ce_loss, out.z_loss, out.bpb

        loss_step_u8_fn = (
            compile_step(
                _forward_and_loss_u8,
                spec,
                enable=cfg.compile_model,
                fullgraph=True,
                dynamic=False,
            )
            if use_cuda_graph
            else None
        )
        loss_step_fn = (
            None
            if use_cuda_graph
            else compile_step(
                _forward_and_loss,
                spec,
                enable=cfg.compile_model,
                fullgraph=True,
                dynamic=False,
            )
        )
        refs["loss_step_fn"] = loss_step_u8_fn if use_cuda_graph else loss_step_fn

        metrics_path = out_dir / "metrics.jsonl"
        curve_png = out_dir / "training_curve.png" if cfg.monitor.save_png else None
        best_val_bpb = float("inf")
        last_train_bpb = float("nan")

        interactive_gui = bool(cfg.monitor.enabled and has_gui_display())
        local_monitor_cfg = (
            cfg.monitor.model_copy(update={"enabled": False}) if interactive_gui else cfg.monitor
        )

        logger = MetricsLogger(metrics_path, wall_time_offset_s=wall_offset_s)
        scope.register(logger.close)
        monitor = LiveTrainingMonitor(
            local_monitor_cfg,
            run_name=cfg.run_name,
            total_bytes=effective_total_bytes,
            total_steps=total_steps,
            output_png=curve_png,
        )
        scope.register(monitor.close)

        if interactive_gui and dist_ctx.is_main:
            detached_gui = DetachedMonitorProcess(
                metrics_path,
                run_name=cfg.run_name,
                total_bytes=effective_total_bytes,
                total_steps=total_steps,
                poll_interval=cfg.monitor.min_refresh_sec,
                max_points=cfg.monitor.max_points,
            )
            scope.register(detached_gui.close)

        cuda_graph: torch.cuda.CUDAGraph | None = None
        static_raw_u8: torch.Tensor | None = None
        graph_ce: torch.Tensor | None = None
        graph_zl: torch.Tensor | None = None
        graph_bpb: torch.Tensor | None = None
        graph_gn: torch.Tensor | None = None

        try:
            if dist_ctx.is_main:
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
            params = list(raw_model.parameters())

            if use_cuda_graph:
                assert loss_step_u8_fn is not None
                static_raw_u8 = torch.zeros(loader.raw_batch_shape, device=dev, dtype=torch.uint8)
                saved_params = [p.detach().clone() for p in params]
                saved_opt_tensors = {
                    pid: {k: v.clone() for k, v in st.items() if isinstance(v, torch.Tensor)}
                    for pid, st in optimizer.state.items()
                }

                # Warm up compiled forward and optimizer state on a side stream so
                # AccumulateGrad and CUDAGraph share identical stream affinity.
                capture_stream = torch.cuda.Stream(device=dev)
                capture_stream.wait_stream(torch.cuda.current_stream(dev))
                with torch.cuda.stream(capture_stream):
                    for _ in range(3):
                        optimizer.zero_grad(set_to_none=False)
                        amp_ctx = autocast_ctx(spec) if use_amp else nullcontext()
                        with amp_ctx:
                            tot, _ce, _zl, _bpb = loss_step_u8_fn(static_raw_u8)
                        tot.backward()
                        torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                        optimizer.step()
                torch.cuda.current_stream(dev).wait_stream(capture_stream)
                torch.cuda.synchronize(dev)

                with torch.no_grad():
                    for p, saved_p in zip(params, saved_params, strict=True):
                        p.copy_(saved_p)
                    for pid, st in optimizer.state.items():
                        prev = saved_opt_tensors.get(pid)
                        for k, v in st.items():
                            if isinstance(v, torch.Tensor):
                                if prev is not None and k in prev:
                                    v.copy_(prev[k])
                                else:
                                    v.zero_()
                del saved_params, saved_opt_tensors

                cuda_graph = torch.cuda.CUDAGraph()
                optimizer.zero_grad(set_to_none=False)
                with torch.cuda.graph(cuda_graph, stream=capture_stream):
                    amp_ctx = autocast_ctx(spec) if use_amp else nullcontext()
                    with amp_ctx:
                        tot, graph_ce, graph_zl, graph_bpb = loss_step_u8_fn(static_raw_u8)
                    tot.backward()
                    graph_gn = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=False)
                torch.cuda.current_stream(dev).wait_stream(capture_stream)
                torch.cuda.synchronize(dev)
                refs["cuda_graph"] = cuda_graph
                refs["static_raw_u8"] = static_raw_u8

            interval_t0 = time.perf_counter()
            interval_bytes = 0
            interval_steps = 0

            step = start_step
            while end_step is None or step < end_step:
                step += 1
                scope.raise_if_stopped()

                lr = cosine_warmup_lr(
                    step,
                    total_steps=total_steps,
                    warmup_steps=warmup_steps,
                    base_lr=cfg.lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                )
                if lr_t is not None:
                    lr_t.fill_(lr)
                else:
                    for group in optimizer.param_groups:
                        group["lr"] = lr

                if cuda_graph is not None and static_raw_u8 is not None:
                    acquired = loader.acquire_raw_u8()
                    assert acquired is not None
                    raw_u8_host, batch_bytes, slot_idx = acquired
                    try:
                        static_raw_u8.copy_(raw_u8_host, non_blocking=True)
                    finally:
                        loader.release_raw_slot(slot_idx, record_cuda_event=True)
                    cuda_graph.replay()
                    assert graph_ce is not None
                    assert graph_zl is not None
                    assert graph_bpb is not None
                    assert graph_gn is not None
                    ce_loss, z_loss, bpb_t, grad_norm_t = graph_ce, graph_zl, graph_bpb, graph_gn
                else:
                    assert loss_step_fn is not None
                    batch = loader.next_batch()
                    assert batch is not None
                    batch_bytes = batch.num_bytes * dist_ctx.world_size
                    optimizer.zero_grad(set_to_none=True)
                    amp_ctx = autocast_ctx(spec) if use_amp else nullcontext()
                    with amp_ctx:
                        total_loss, ce_loss, z_loss, bpb_t = loss_step_fn(batch.context, batch.target)
                    scaler.scale_loss(total_loss).backward()
                    grad_norm_t = scaler.unscale_and_clip_phase1(optimizer, params, cfg.grad_clip)
                    scaler.step_phase1(optimizer)

                bytes_seen += batch_bytes
                interval_bytes += batch_bytes
                interval_steps += 1

                is_last_step = end_step is not None and step == end_step
                if (step == start_step + 1 or step % cfg.log_every_steps == 0 or is_last_step) and dist_ctx.is_main:
                    now = time.perf_counter()
                    elapsed = max(now - interval_t0, 1e-9)
                    last_train_bpb = float(bpb_t.item())
                    rec = logger.log_train(
                        step=step,
                        bytes_seen=bytes_seen,
                        train_bpb=last_train_bpb,
                        ce_loss=float(ce_loss.item()),
                        z_loss=float(z_loss.item()),
                        lr=lr,
                        grad_norm=float(grad_norm_t.item()),
                        bytes_per_sec=interval_bytes / elapsed,
                        step_ms=(elapsed / max(1, interval_steps)) * 1e3,
                    )
                    monitor.record(rec)
                    interval_t0 = now
                    interval_bytes = 0
                    interval_steps = 0

                ran_maintenance = False
                pause_t0 = time.perf_counter()

                if step % cfg.eval_every_steps == 0 and (end_step is None or step < end_step):
                    ran_maintenance = True
                    if dist_ctx.is_main:
                        val_res = evaluate_mlp_bpb(
                            raw_model,
                            val_corpus,
                            batch_size=max(cfg.batch_size, 1024),
                            device=dev,
                            max_bytes=val_max_bytes,
                            use_autocast=use_amp,
                        )
                        raw_model.train()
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
                                scaler=scaler,
                            )
                    dist_ctx.barrier()

                if step % cfg.checkpoint_every_steps == 0 and (end_step is None or step < end_step):
                    ran_maintenance = True
                    if dist_ctx.is_main:
                        save_phase1_checkpoint(
                            ckpt_root / f"step_{step:07d}",
                            model=raw_model,
                            optimizer=optimizer,
                            loader=loader,
                            config=cfg,
                            step=step,
                            bytes_seen=bytes_seen,
                            wall_time_s=logger.elapsed_s,
                            scaler=scaler,
                        )
                        _prune_step_checkpoints(ckpt_root, cfg.keep_last_checkpoints)
                    dist_ctx.barrier()

                if ran_maintenance:
                    interval_t0 += time.perf_counter() - pause_t0

            scope.raise_if_stopped()
            completed_step = step
            final_ckpt = ckpt_root / "final"
            if dist_ctx.is_main:
                final_ckpt = save_phase1_checkpoint(
                    ckpt_root / "final",
                    model=raw_model,
                    optimizer=optimizer,
                    loader=loader,
                    config=cfg,
                    step=completed_step,
                    bytes_seen=bytes_seen,
                    wall_time_s=logger.elapsed_s,
                    scaler=scaler,
                )
            gate_report = evaluate_phase1_gate(
                bigram,
                raw_model,
                val_corpus,
                batch_size=max(cfg.batch_size, 1024),
                device=dev,
                use_autocast=use_amp,
            )
            if dist_ctx.is_main:
                final_eval_rec = logger.log_eval(
                    step=completed_step,
                    bytes_seen=bytes_seen,
                    val_bpb=gate_report.mlp_bpb,
                    ce_loss=gate_report.mlp_bpb * math.log(2.0),
                    split=val_split,
                )
                monitor.record(final_eval_rec)
                logger.log_record(
                    MetricRecord(
                        event="gate",
                        step=completed_step,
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
            dist_ctx.barrier()
        finally:
            refs.clear()
            if cuda_graph is not None:
                with suppress(Exception):
                    cuda_graph.reset()
            del cuda_graph, static_raw_u8, graph_ce, graph_zl, graph_bpb, graph_gn
            del train_model, raw_model, optimizer, loader, loss_step_u8_fn, loss_step_fn

    if dist_ctx.is_main:
        report_tmp = out_dir / "gate_report.json.tmp"
        try:
            report_tmp.write_text(json.dumps(gate_report.to_dict(), indent=2) + "\n", encoding="utf-8")
            os.replace(report_tmp, out_dir / "gate_report.json")
        except BaseException:
            report_tmp.unlink(missing_ok=True)
            raise

    return Phase1TrainResult(
        gate_report=gate_report,
        final_checkpoint=final_ckpt,
        bigram_path=bigram_path,
        metrics_path=metrics_path,
        curve_png=curve_png,
        steps_completed=completed_step,
        bytes_seen=bytes_seen,
        last_train_bpb=last_train_bpb,
    )
