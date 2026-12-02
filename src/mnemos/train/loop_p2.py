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
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from safetensors.torch import save_file as save_safetensors_torch

from mnemos.config import OptimConfig, Phase2TrainConfig
from mnemos.data.loader import ShardCorpus
from mnemos.data.sequence_loader import PackedSequenceLoader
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
    _decode_json_value,
    _encode_json_value,
    _move_state_tensors,
    _prepare_safetensors_dict,
    atomic_swap_dir,
    deserialize_rng_state,
    load_safetensors_to_device,
    serialize_rng_state,
)
from mnemos.models.mixer_lm import MnemosMixerLM
from mnemos.optim.muon import MnemosOptim
from mnemos.runtime import ResourceScope, init_distributed
from mnemos.train.amp import AmpGradScaler
from mnemos.train.loop import _step_dir_sort_key, cosine_warmup_lr
from mnemos.train.probes import Phase2GateReport, evaluate_mixer_bpb, evaluate_phase2_gate
from mnemos.viz.dashboard import DetachedMonitorProcess, LiveTrainingMonitor, has_gui_display
from mnemos.viz.logger import MetricRecord, MetricsLogger

if TYPE_CHECKING:
    from typing import Any

    from mnemos.data.sharding import SplitName


class _Phase2LossWrapper(torch.nn.Module):
    """Forwards through DDP so gradient hooks execute on `compute_loss`."""

    def __init__(self, inner: MnemosMixerLM, z_loss_weight: float) -> None:
        super().__init__()
        self.inner = inner
        self.z_loss_weight = z_loss_weight

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: torch.Tensor,
        reset_mask: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        chunk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.inner.compute_loss(
            input_ids,
            targets,
            reset_mask=reset_mask,
            z_loss_weight=self.z_loss_weight,
            scan_mode="chunkwise",
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
        )
        return out.total_loss, out.ce_loss, out.z_loss, out.bpb


@dataclass(frozen=True, slots=True)
class Phase2TrainResult:
    """Artifacts, stability summary, and gate verification report produced by `train_phase2`."""

    gate_report: Phase2GateReport
    final_checkpoint: Path
    metrics_path: Path
    curve_png: Path | None
    steps_completed: int
    bytes_seen: int
    tokens_seen: int
    last_train_bpb: float
    spike_count: int
    unrecovered_spikes: int


class _SpikeWatchdog:
    """Tracks >10% BPB spikes above EMA and verifies recovery within `recovery_window` steps."""

    __slots__ = (
        "_alpha",
        "_ema",
        "_recovery_window",
        "_spike_baseline",
        "_spike_deadline",
        "spike_count",
        "unrecovered_spikes",
    )

    def __init__(self, *, ema_alpha: float = 0.05, recovery_window: int = 200) -> None:
        self._alpha = ema_alpha
        self._recovery_window = recovery_window
        self._ema: float | None = None
        self._spike_baseline: float | None = None
        self._spike_deadline: int | None = None
        self.spike_count = 0
        self.unrecovered_spikes = 0

    def update(self, step: int, train_bpb: float) -> None:
        if not math.isfinite(train_bpb):
            msg = f"Non-finite training BPB encountered at step {step}: {train_bpb}"
            raise FloatingPointError(msg)

        if self._ema is None:
            self._ema = train_bpb
            return

        if self._spike_deadline is not None and self._spike_baseline is not None:
            if train_bpb <= self._spike_baseline * 1.05:
                self._spike_deadline = None
                self._spike_baseline = None
            elif step > self._spike_deadline:
                self.unrecovered_spikes += 1
                self._spike_deadline = None
                self._spike_baseline = None
        elif step > 50 and train_bpb > self._ema * 1.10:
            self.spike_count += 1
            self._spike_baseline = self._ema
            self._spike_deadline = step + self._recovery_window

        self._ema = self._alpha * train_bpb + (1.0 - self._alpha) * self._ema


def build_phase2_optimizer(model: MnemosMixerLM, cfg: Phase2TrainConfig) -> MnemosOptim:
    """Build unified `MnemosOptim` (native Muon on 2-D hidden weights + fused AdamW on rest)."""
    opt_cfg = OptimConfig(
        lr=cfg.adamw_lr,
        weight_decay=cfg.weight_decay,
        adam_betas=(cfg.beta1, cfg.beta2),
        muon_momentum=cfg.muon_momentum,
        muon_ns_steps=cfg.muon_ns_steps,
        grad_clip_norm=cfg.grad_clip,
    )
    return MnemosOptim(model, opt_cfg)


def _set_dual_lr(optim: MnemosOptim, *, muon_lr: float, adamw_lr: float) -> None:
    if optim.muon is not None:
        for group in optim.muon.param_groups:
            group["lr"] = muon_lr
    if optim.adamw is not None:
        for group in optim.adamw.param_groups:
            group["lr"] = adamw_lr


def save_phase2_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: MnemosMixerLM,
    optimizer: MnemosOptim,
    loader: PackedSequenceLoader,
    config: Phase2TrainConfig,
    step: int,
    bytes_seen: int,
    tokens_seen: int,
    wall_time_s: float,
    scaler: AmpGradScaler | None = None,
) -> Path:
    """Atomically persist Phase 2 weights (`safetensors`), Muon/AdamW/loader/RNG state, and config."""
    out_dir = Path(ckpt_dir)
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_dir.name}.tmp.", dir=str(out_dir.parent)))
    try:
        tensors = _prepare_safetensors_dict(model.state_dict())
        save_safetensors_torch(
            tensors,
            str(tmp_dir / "weights.safetensors"),
            metadata={"step": str(step), "config_hash": config.config_hash()},
        )

        (tmp_dir / "config.json").write_text(config.to_json() + "\n", encoding="utf-8")

        torch.save(
            _move_state_tensors(optimizer.state_dict(), torch.device("cpu")),
            tmp_dir / "optim.pt",
        )

        state_payload: dict[str, Any] = {
            "schema_version": 1,
            "step": step,
            "bytes_seen": bytes_seen,
            "tokens_seen": tokens_seen,
            "wall_time_s": wall_time_s,
            "config_hash": config.config_hash(),
            "loader": _encode_json_value(loader.state_dict()),
            "rng": serialize_rng_state(capture_rng_state()),
        }
        if scaler is not None and scaler.enabled:
            state_payload["grad_scaler"] = scaler.state_dict()
        (tmp_dir / "state.json").write_text(
            json.dumps(state_payload, indent=2) + "\n",
            encoding="utf-8",
        )
        atomic_swap_dir(tmp_dir, out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return out_dir


def load_phase2_checkpoint(
    ckpt_dir: Path | str,
    *,
    model: MnemosMixerLM,
    optimizer: MnemosOptim,
    loader: PackedSequenceLoader,
    config: Phase2TrainConfig,
    device: torch.device,
    scaler: AmpGradScaler | None = None,
) -> tuple[int, int, int, float]:
    """Restore exact Phase 2 state. Returns `(step, bytes_seen, tokens_seen, wall_time_s)`."""
    in_dir = Path(ckpt_dir)
    state_json = in_dir / "state.json"

    if state_json.exists():
        meta = json.loads(state_json.read_text(encoding="utf-8"))
        saved_hash = meta.get("config_hash")
        if saved_hash != config.config_hash():
            msg = f"Checkpoint config_hash {saved_hash!r} != current {config.config_hash()!r}."
            raise ValueError(msg)

        weights = load_safetensors_to_device(in_dir / "weights.safetensors", device)
        model.load_state_dict(weights)

        optim_state = torch.load(in_dir / "optim.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(_move_state_tensors(optim_state, device))
        if scaler is not None:
            scaler.load_state_dict(meta.get("grad_scaler"))
        loader.load_state_dict(_decode_json_value(meta["loader"]))
        restore_rng_state(deserialize_rng_state(meta["rng"]))

        return (
            int(meta["step"]),
            int(meta["bytes_seen"]),
            int(meta["tokens_seen"]),
            float(meta.get("wall_time_s", 0.0)),
        )

    # Legacy checkpoint fallback (`train_state.pt`)
    state = torch.load(in_dir / "train_state.pt", map_location="cpu", weights_only=False)
    saved_hash = state.get("config_hash")
    if saved_hash != config.config_hash():
        msg = f"Checkpoint config_hash {saved_hash!r} != current {config.config_hash()!r}."
        raise ValueError(msg)

    model.load_state_dict(load_safetensors_to_device(in_dir / "weights.safetensors", device))
    optimizer.load_state_dict(_move_state_tensors(state["optimizer"], device))
    loader.load_state_dict(state["loader"])

    rng = state["rng"]
    torch.set_rng_state(rng["torch_cpu"].cpu())
    if torch.cuda.is_available() and rng.get("torch_cuda"):
        torch.cuda.set_rng_state_all([s.cpu() for s in rng["torch_cuda"]])

    return (
        int(state["step"]),
        int(state["bytes_seen"]),
        int(state["tokens_seen"]),
        float(state.get("wall_time_s", 0.0)),
    )


def _prune_step_checkpoints(ckpt_root: Path, keep_last: int | None) -> None:
    if keep_last is None or keep_last < 0:
        return
    step_dirs = sorted(
        (p for p in ckpt_root.glob("step_*") if p.is_dir()),
        key=_step_dir_sort_key,
    )
    if keep_last == 0:
        for old_dir in step_dirs:
            shutil.rmtree(old_dir, ignore_errors=True)
        return
    for old_dir in step_dirs[:-keep_last]:
        shutil.rmtree(old_dir, ignore_errors=True)


def train_phase2(
    shard_dir: Path | str,
    output_dir: Path | str,
    *,
    config: Phase2TrainConfig | None = None,
    device: torch.device | str | None = None,
    resume_from: Path | str | None = None,
    val_split: SplitName = "val",
    code_shard_dir: Path | str | None = None,
    phase1_english_bpb: float | None = None,
    max_steps: int | None = None,
    val_max_bytes: int | None = None,
    run_parity_probe: bool = False,
    run_sample_probe: bool = False,
) -> Phase2TrainResult:
    """Train `MnemosMixerLM` (Phase 2) with Muon + AdamW, portable AMP (`bf16`/`fp16+GradScaler`), DDP, and live telemetry."""
    cfg = config or Phase2TrainConfig()
    out_dir = Path(output_dir)
    ckpt_root = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_root.mkdir(parents=True, exist_ok=True)

    dev = get_device(device)
    spec = probe_device(dev)
    configure_backend(spec)
    use_amp = spec.amp_dtype != torch.float32
    scaler = AmpGradScaler(enabled=spec.needs_grad_scaler)

    with ResourceScope(device=dev, install_signals=True, destroy_dist_on_exit=True) as scope:
        dist_ctx = init_distributed(dev)
        scope.register(dist_ctx.close)
        seed_everything(cfg.seed + dist_ctx.rank, deterministic=cfg.deterministic)

        train_corpus = ShardCorpus(shard_dir, split="train")
        scope.register(train_corpus.close)
        val_corpus = ShardCorpus(shard_dir, split=val_split)
        scope.register(val_corpus.close)
        code_corpus: ShardCorpus | None = None
        if code_shard_dir is not None:
            code_corpus = ShardCorpus(code_shard_dir, split=val_split)
            scope.register(code_corpus.close)

        raw_model = MnemosMixerLM(cfg.model).to(dev)
        use_compile = bool(cfg.compile_model)
        optimizer = build_phase2_optimizer(raw_model, cfg)
        train_module: torch.nn.Module | None = (
            dist_ctx.wrap_ddp(_Phase2LossWrapper(raw_model, cfg.z_loss_weight))
            if dist_ctx.enabled
            else None
        )
        loader = PackedSequenceLoader(
            train_corpus,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            shuffle=True,
            seed=cfg.seed,
            prefetch_batches=cfg.prefetch_batches,
            device=dev,
            rank=dist_ctx.rank,
            world_size=dist_ctx.world_size,
            chunk_size=cfg.model.chunk_size,
        )
        scope.register(loader.close)

        try:
            start_step = 0
            bytes_seen = 0
            tokens_seen = 0
            wall_offset_s = 0.0
            if resume_from is not None:
                start_step, bytes_seen, tokens_seen, wall_offset_s = load_phase2_checkpoint(
                    resume_from,
                    model=raw_model,
                    optimizer=optimizer,
                    loader=loader,
                    config=cfg,
                    device=dev,
                    scaler=scaler,
                )

            def _forward_and_loss(
                input_ids: torch.Tensor,
                targets: torch.Tensor,
                reset_mask: torch.Tensor,
                cu_seqlens: torch.Tensor | None,
                chunk_indices: torch.Tensor | None,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
                if train_module is not None:
                    return train_module(
                        input_ids, targets, reset_mask, cu_seqlens, chunk_indices
                    )
                out = raw_model.compute_loss(
                    input_ids,
                    targets,
                    reset_mask=reset_mask,
                    z_loss_weight=cfg.z_loss_weight,
                    scan_mode="chunkwise",
                    cu_seqlens=cu_seqlens,
                    chunk_indices=chunk_indices,
                )
                return out.total_loss, out.ce_loss, out.z_loss, out.bpb

            loss_step_fn = compile_step(
                _forward_and_loss,
                spec,
                enable=use_compile,
                fullgraph=True,
                dynamic=False,
            )

            def _eval_forward_raw(
                input_ids: torch.Tensor,
                reset_mask: torch.Tensor,
                cu_seqlens: torch.Tensor | None,
                chunk_indices: torch.Tensor | None,
            ) -> torch.Tensor:
                return cast(
                    "torch.Tensor",
                    raw_model(
                        input_ids,
                        reset_mask=reset_mask,
                        cu_seqlens=cu_seqlens,
                        chunk_indices=chunk_indices,
                        scan_mode="chunkwise",
                        return_cache=False,
                    ),
                )

            compiled_eval_core = compile_step(
                _eval_forward_raw,
                spec,
                enable=use_compile,
                fullgraph=True,
                dynamic=False,
            )

            def _eval_forward_fn(
                input_ids: torch.Tensor,
                reset_mask: torch.Tensor,
                cu_seqlens: torch.Tensor | None,
                chunk_indices: torch.Tensor | None,
            ) -> torch.Tensor:
                if use_compile:
                    if cu_seqlens is not None and cu_seqlens.shape[0] > 1:
                        torch._dynamo.mark_dynamic(cu_seqlens, 0)
                    if chunk_indices is not None and chunk_indices.shape[0] > 1:
                        torch._dynamo.mark_dynamic(chunk_indices, 0)
                return compiled_eval_core(input_ids, reset_mask, cu_seqlens, chunk_indices)

            eval_forward_fn = _eval_forward_fn if use_compile else None

            eff_total_bytes: int | None = cfg.total_bytes
            if cfg.epochs is not None:
                epoch_bytes = max(1, math.ceil(cfg.epochs * train_corpus.total_bytes))
                eff_total_bytes = (
                    min(eff_total_bytes, epoch_bytes)
                    if eff_total_bytes is not None
                    else epoch_bytes
                )

            step_caps: list[int] = []
            if eff_total_bytes is not None:
                step_caps.append(math.ceil(eff_total_bytes / (cfg.bytes_per_step * dist_ctx.world_size)))
            if cfg.max_steps is not None:
                step_caps.append(cfg.max_steps)
            if max_steps is not None:
                step_caps.append(max_steps)

            end_step: int | None = min(step_caps) if step_caps else None
            warmup_steps = int(end_step * cfg.warmup_frac) if end_step is not None else 0

            metrics_path = out_dir / "metrics.jsonl"
            curve_png = out_dir / "training_curve.png" if cfg.monitor.save_png else None
            interactive_gui = bool(dist_ctx.is_main and cfg.monitor.enabled and has_gui_display())
            local_monitor_cfg = (
                cfg.monitor.model_copy(update={"enabled": False})
                if interactive_gui
                else (cfg.monitor if dist_ctx.is_main else cfg.monitor.model_copy(update={"enabled": False, "save_png": False}))
            )

            logger = MetricsLogger(metrics_path, wall_time_offset_s=wall_offset_s) if dist_ctx.is_main else None
            if logger is not None:
                scope.register(logger.close)
            monitor = (
                LiveTrainingMonitor(
                    local_monitor_cfg,
                    run_name=cfg.run_name,
                    total_bytes=eff_total_bytes,
                    total_steps=end_step,
                    output_png=curve_png,
                )
                if dist_ctx.is_main
                else None
            )
            if monitor is not None:
                scope.register(monitor.close)

            if interactive_gui:
                detached_gui = DetachedMonitorProcess(
                    metrics_path,
                    run_name=cfg.run_name,
                    total_bytes=eff_total_bytes,
                    total_steps=end_step,
                    poll_interval=cfg.monitor.min_refresh_sec,
                    max_points=cfg.monitor.max_points,
                )
                scope.register(detached_gui.close)

            if phase1_english_bpb is not None and logger is not None and monitor is not None:
                baseline_rec = logger.log_baselines(
                    unigram_bpb=phase1_english_bpb,
                    bigram_bpb=phase1_english_bpb * 0.75,
                    target_bpb=min(1.60, phase1_english_bpb * 0.75),
                    split=val_split,
                    step=start_step,
                    bytes_seen=bytes_seen,
                )
                monitor.record(baseline_rec)

            watchdog = _SpikeWatchdog()
            best_val_bpb = float("inf")
            last_train_bpb = float("nan")
            last_bpb_t: torch.Tensor | None = None
            synced_last_bpb = False

            interval_t0 = time.perf_counter()
            interval_bytes = 0
            interval_steps = 0

            raw_model.train()
            step = start_step
            while end_step is None or step < end_step:
                step += 1
                scope.raise_if_stopped()

                lr_muon = cosine_warmup_lr(
                    step,
                    total_steps=end_step,
                    warmup_steps=warmup_steps,
                    base_lr=cfg.muon_lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                )
                lr_adam = cosine_warmup_lr(
                    step,
                    total_steps=end_step,
                    warmup_steps=warmup_steps,
                    base_lr=cfg.adamw_lr,
                    min_lr_ratio=cfg.min_lr_ratio,
                )
                _set_dual_lr(optimizer, muon_lr=lr_muon, adamw_lr=lr_adam)
                optimizer.zero_grad(set_to_none=True)

                step_bytes = 0
                step_tokens = 0
                ce_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
                z_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
                bpb_sum_t = torch.zeros((), device=dev, dtype=torch.float32)
                inv_accum = 1.0 / cfg.grad_accum_steps
                micro_count = 0
                exhausted = False

                no_sync_fn = getattr(train_module, "no_sync", None) if train_module is not None else None
                for micro_idx in range(cfg.grad_accum_steps):
                    batch = loader.next_batch()
                    if batch is None:
                        exhausted = True
                        break
                    is_final_micro = micro_idx == (cfg.grad_accum_steps - 1)
                    sync_ctx: AbstractContextManager[Any] = (
                        cast("AbstractContextManager[Any]", no_sync_fn())
                        if (callable(no_sync_fn) and not is_final_micro)
                        else nullcontext()
                    )
                    with sync_ctx:
                        amp_ctx = autocast_ctx(spec) if use_amp else nullcontext()
                        with amp_ctx:
                            if use_compile:
                                if batch.cu_seqlens is not None and batch.cu_seqlens.shape[0] > 1:
                                    torch._dynamo.mark_dynamic(batch.cu_seqlens, 0)
                                if (
                                    batch.chunk_indices is not None
                                    and batch.chunk_indices.shape[0] > 1
                                ):
                                    torch._dynamo.mark_dynamic(batch.chunk_indices, 0)
                            tot, ce_t, z_t, bpb_t = loss_step_fn(
                                batch.input_ids,
                                batch.targets,
                                batch.reset_mask,
                                batch.cu_seqlens,
                                batch.chunk_indices,
                            )
                        scaler.scale_loss(tot * inv_accum).backward()
                    micro_count += 1
                    step_bytes += batch.num_bytes * dist_ctx.world_size
                    step_tokens += batch.num_tokens * dist_ctx.world_size
                    ce_sum_t = ce_sum_t + ce_t.detach().float()
                    z_sum_t = z_sum_t + z_t.detach().float()
                    bpb_sum_t = bpb_sum_t + bpb_t.detach().float()

                if micro_count == 0:
                    optimizer.zero_grad(set_to_none=True)
                    step -= 1
                    break

                inv_done = 1.0 / micro_count
                ce_acc_t = dist_ctx.all_reduce_mean(ce_sum_t * inv_done)
                z_acc_t = dist_ctx.all_reduce_mean(z_sum_t * inv_done)
                bpb_acc_t = dist_ctx.all_reduce_mean(bpb_sum_t * inv_done)

                grad_norm_t = scaler.unscale_and_clip_phase2(optimizer, cfg.grad_clip)
                scaler.step_phase2(optimizer)

                bytes_seen += step_bytes
                tokens_seen += step_tokens
                interval_bytes += step_bytes
                interval_steps += 1
                last_bpb_t = bpb_acc_t
                synced_last_bpb = False

                is_last = (end_step is not None and step == end_step) or exhausted
                if step == start_step + 1 or step % cfg.log_every_steps == 0 or is_last:
                    now = time.perf_counter()
                    elapsed = max(now - interval_t0, 1e-9)
                    ce_val = float(ce_acc_t.item())
                    z_val = float(z_acc_t.item())
                    last_train_bpb = float(bpb_acc_t.item())
                    gnorm_val = float(grad_norm_t.item())
                    synced_last_bpb = True
                    watchdog.update(step, last_train_bpb)
                    if logger is not None and monitor is not None:
                        rec = logger.log_train(
                            step=step,
                            bytes_seen=bytes_seen,
                            train_bpb=last_train_bpb,
                            ce_loss=ce_val,
                            z_loss=z_val,
                            lr=lr_adam,
                            grad_norm=gnorm_val,
                            bytes_per_sec=interval_bytes / elapsed,
                            step_ms=(elapsed / max(1, interval_steps)) * 1e3,
                        )
                        monitor.record(rec)
                    interval_t0 = now
                    interval_bytes = 0
                    interval_steps = 0

                if exhausted:
                    break

                # Pause training-latency clock around eval & checkpoint I/O (zero 10k-step spikes)
                ran_maintenance = False
                pause_t0 = time.perf_counter()

                if step % cfg.eval_every_steps == 0 and (end_step is None or step < end_step):
                    ran_maintenance = True
                    if dist_ctx.is_main:
                        val_res = evaluate_mixer_bpb(
                            raw_model,
                            val_corpus,
                            seq_len=cfg.seq_len,
                            batch_size=max(cfg.batch_size, min(64, cfg.batch_size * 2)),
                            device=dev,
                            max_bytes=val_max_bytes,
                            use_autocast=use_amp,
                            forward_fn=eval_forward_fn,
                        )
                        raw_model.train()
                        if logger is not None and monitor is not None:
                            eval_rec = logger.log_eval(
                                step=step,
                                bytes_seen=bytes_seen,
                                val_bpb=val_res.bpb,
                                ce_loss=val_res.ce_nats,
                                split=val_split,
                                bytes_per_sec=val_res.bytes_per_sec,
                            )
                            monitor.record(eval_rec)
                        if val_res.bpb < best_val_bpb and logger is not None:
                            best_val_bpb = val_res.bpb
                            save_phase2_checkpoint(
                                ckpt_root / "best",
                                model=raw_model,
                                optimizer=optimizer,
                                loader=loader,
                                config=cfg,
                                step=step,
                                bytes_seen=bytes_seen,
                                tokens_seen=tokens_seen,
                                wall_time_s=logger.elapsed_s,
                                scaler=scaler,
                            )
                    dist_ctx.barrier()

                if step % cfg.checkpoint_every_steps == 0 and (end_step is None or step < end_step):
                    ran_maintenance = True
                    if dist_ctx.is_main and logger is not None:
                        save_phase2_checkpoint(
                            ckpt_root / f"step_{step:07d}",
                            model=raw_model,
                            optimizer=optimizer,
                            loader=loader,
                            config=cfg,
                            step=step,
                            bytes_seen=bytes_seen,
                            tokens_seen=tokens_seen,
                            wall_time_s=logger.elapsed_s,
                            scaler=scaler,
                        )
                        _prune_step_checkpoints(ckpt_root, cfg.keep_last_checkpoints)
                    dist_ctx.barrier()

                if ran_maintenance:
                    interval_t0 += time.perf_counter() - pause_t0

            if last_bpb_t is not None and not synced_last_bpb:
                last_train_bpb = float(last_bpb_t.item())
                watchdog.update(step, last_train_bpb)

            scope.raise_if_stopped()
            final_ckpt = ckpt_root / "final"
            if dist_ctx.is_main and logger is not None:
                final_ckpt = save_phase2_checkpoint(
                    ckpt_root / "final",
                    model=raw_model,
                    optimizer=optimizer,
                    loader=loader,
                    config=cfg,
                    step=step,
                    bytes_seen=bytes_seen,
                    tokens_seen=tokens_seen,
                    wall_time_s=logger.elapsed_s,
                    scaler=scaler,
                )
            gate_report = evaluate_phase2_gate(
                raw_model,
                val_corpus,
                code_corpus=code_corpus,
                phase1_english_bpb=phase1_english_bpb,
                seq_len=cfg.seq_len,
                batch_size=max(1, cfg.batch_size // 2),
                device=dev,
                use_autocast=use_amp,
                run_parity_probe=run_parity_probe,
                run_sample_probe=run_sample_probe,
            )
            if dist_ctx.is_main and logger is not None and monitor is not None:
                final_eval_rec = logger.log_eval(
                    step=step,
                    bytes_seen=bytes_seen,
                    val_bpb=gate_report.english_bpb,
                    ce_loss=gate_report.english_bpb * math.log(2.0),
                    split=val_split,
                )
                monitor.record(final_eval_rec)
                logger.log_record(
                    MetricRecord(
                        event="gate",
                        step=step,
                        bytes_seen=bytes_seen,
                        wall_time_s=logger.elapsed_s,
                        val_bpb=gate_report.english_bpb,
                        split=val_split,
                        extra={
                            "passed": gate_report.passed,
                            "spike_count": watchdog.spike_count,
                            "unrecovered_spikes": watchdog.unrecovered_spikes,
                        },
                    )
                )
            dist_ctx.barrier()
        finally:
            del loader, optimizer, train_module, raw_model

    if dist_ctx.is_main:
        report_tmp = out_dir / "gate_report.json.tmp"
        report_tmp.write_text(json.dumps(gate_report.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(report_tmp, out_dir / "gate_report.json")

    return Phase2TrainResult(
        gate_report=gate_report,
        final_checkpoint=final_ckpt,
        metrics_path=metrics_path,
        curve_png=curve_png,
        steps_completed=step,
        bytes_seen=bytes_seen,
        tokens_seen=tokens_seen,
        last_train_bpb=last_train_bpb,
        spike_count=watchdog.spike_count,
        unrecovered_spikes=watchdog.unrecovered_spikes,
    )
