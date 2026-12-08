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

import math
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict

from mnemos.config.phase1 import MonitorConfig
from mnemos.data.loader import PackedSequenceLoader, ShardCorpus
from mnemos.device import detect_device
from mnemos.infer import FlatLMAdapter, GenerationSession, SamplingConfig
from mnemos.models.flat_lm import MnemosFlatLM
from mnemos.optim import build_optimizer
from mnemos.runtime import make_prng_key
from mnemos.train.loop import (
    make_flat_scan_step,
    make_flat_train_step,
    resolve_flat_scan_steps,
    run_flat_training,
)
from mnemos.train.probes import evaluate_flat_bpb

if TYPE_CHECKING:
    from mnemos.config.flat import FlatTrainConfig


class FlatBenchmarkReport(BaseModel):
    """Structured systems, memory, throughput, inference, and quality benchmark report."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    device_kind: str
    backend: str
    kernel_backend: str
    param_count: int
    batch_size: int
    seq_len: int
    scan_steps: int
    benchmark_steps: int
    hw_bf16_peak_tflops: float
    host_pack_ms_per_step: float
    h2d_ms_per_step: float
    compile_s: float
    trace_count: int
    step_ms: float
    train_mb_per_sec: float
    eval_mb_per_sec: float
    peak_vram_mb: float
    achieved_tflops: float
    mfu_pct: float
    prefill_ms: float
    decode_ms: float
    infer_bytes_per_sec: float
    infer_ms_per_byte: float
    cache_bytes: int
    val_bpb: float
    parity_1x_acc: float
    parity_4x_acc: float
    nan_free: bool


def _measure_hw_bf16_peak_tflops() -> float:
    a = jax.random.normal(jax.random.key(991), (8, 2048, 384), jnp.bfloat16)
    b = jax.random.normal(jax.random.key(992), (8, 384, 2048), jnp.bfloat16)

    @jax.jit
    def _mm(x: jax.Array, y: jax.Array) -> jax.Array:
        return jnp.matmul(x, y)

    _mm(a, b).block_until_ready()
    t0 = time.perf_counter()
    iters = 16
    out = a
    for _ in range(iters):
        out = _mm(a, b)
    out.block_until_ready()
    elapsed_s = max(time.perf_counter() - t0, 1e-9)
    flops_per_call = 8.0 * 2.0 * 2048.0 * 384.0 * 2048.0
    return (flops_per_call * iters) / elapsed_s / 1e12


def run_flat_benchmark(
    cfg: FlatTrainConfig,
    shard_dir: Path | str,
    *,
    benchmark_steps: int = 12,
    warmup_steps: int = 2,
    infer_bytes: int = 64,
    quality_steps: int = 8,
) -> FlatBenchmarkReport:
    """Measure end-to-end staging, XLA compile/trace count, train/eval throughput, VRAM, MFU, and T=1 decode."""
    if benchmark_steps < 1:
        raise ValueError(f"benchmark_steps must be >= 1, got {benchmark_steps}")

    spec = detect_device()
    dev = jax.devices()[0]
    hw_peak_tflops = _measure_hw_bf16_peak_tflops()
    scan_k = max(1, resolve_flat_scan_steps(cfg))

    with (
        ShardCorpus(shard_dir, "train") as train_corpus,
        ShardCorpus(shard_dir, "val") as val_corpus,
    ):
        # 1. Host staging + H2D transfer breakdown
        n_stage = max(12, benchmark_steps)
        stage_loader = PackedSequenceLoader(
            train_corpus,
            batch_size=cfg.batch_size,
            seq_len=cfg.seq_len,
            seed=cfg.seed,
            prefetch_batches=0,
        )
        in_b = np.empty((cfg.batch_size, cfg.seq_len), dtype=np.uint16)
        tgt_b = np.empty((cfg.batch_size, cfg.seq_len), dtype=np.uint16)
        rst_b = np.empty((cfg.batch_size, cfg.seq_len), dtype=np.bool_)

        t_host0 = time.perf_counter()
        for step_idx in range(n_stage):
            stage_loader._fill_batch(step_idx, in_b, tgt_b, rst_b)
        host_pack_ms = (time.perf_counter() - t_host0) * 1000.0 / n_stage

        # Warm H2D once before timing
        d_in, d_tgt, d_rst = jax.device_put((in_b, tgt_b, rst_b), device=dev)
        jax.block_until_ready((d_in, d_tgt, d_rst))
        t_h2d0 = time.perf_counter()
        for _ in range(n_stage):
            d_in, d_tgt, d_rst = jax.device_put((in_b, tgt_b, rst_b), device=dev)
            jax.block_until_ready((d_in, d_tgt, d_rst))
        h2d_ms = (time.perf_counter() - t_h2d0) * 1000.0 / n_stage

        # 2. Steady-state training step + XLA trace count + peak VRAM + MFU
        model = MnemosFlatLM(
            cfg.model,
            key=make_prng_key(cfg.seed),
            dtype=cfg.compute_jnp_dtype(),
            kernel_backend=cfg.kernel_backend,
        )
        param_count = model.param_count()
        total_steps = max(benchmark_steps + warmup_steps + scan_k, 16)
        tx = build_optimizer(model, cfg.to_optim_config(total_steps))
        opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

        trace_count = 0
        if scan_k > 1 and cfg.grad_accum_steps == 1:
            raw_scan = make_flat_scan_step(tx, cfg.z_loss_weight, cfg.mtp_loss_weight)

            @eqx.filter_jit(donate="all-except-first")
            def _bench_scan(
                chunk: tuple[jax.Array, jax.Array, jax.Array],
                mod: MnemosFlatLM,
                st: Any,
            ) -> tuple[MnemosFlatLM, Any, jax.Array]:
                nonlocal trace_count
                trace_count += 1
                m_n, s_n, tl, _, _, _, _, _ = raw_scan(chunk, mod, st)
                return m_n, s_n, tl

            chunk_loader = PackedSequenceLoader(
                train_corpus,
                batch_size=cfg.batch_size,
                seq_len=cfg.seq_len,
                seed=cfg.seed,
                prefetch_batches=cfg.prefetch_batches,
            )
            warmup_chunks = max(1, math.ceil(warmup_steps / scan_k))
            bench_chunks = max(1, math.ceil(benchmark_steps / scan_k))
            warm_iter = chunk_loader.iter_chunks(scan_k, num_chunks=warmup_chunks)
            first_chunk = next(warm_iter)
            t_comp0 = time.perf_counter()
            model, opt_state, last_loss = _bench_scan(first_chunk, model, opt_state)
            last_loss.block_until_ready()
            compile_s = time.perf_counter() - t_comp0
            for ch in warm_iter:
                model, opt_state, last_loss = _bench_scan(ch, model, opt_state)
            last_loss.block_until_ready()

            bench_chunks_list = list(chunk_loader.iter_chunks(scan_k, num_chunks=bench_chunks))
            t_run0 = time.perf_counter()
            for ch in bench_chunks_list:
                model, opt_state, last_loss = _bench_scan(ch, model, opt_state)
            last_loss.block_until_ready()
            elapsed_s = max(time.perf_counter() - t_run0, 1e-9)
            measured_steps = bench_chunks * scan_k
        else:
            raw_step = make_flat_train_step(
                tx,
                cfg.z_loss_weight,
                cfg.mtp_loss_weight,
                grad_accum_steps=cfg.grad_accum_steps,
            )

            @eqx.filter_jit(donate="all-except-first")
            def _bench_step(
                batch: tuple[jax.Array, jax.Array, jax.Array],
                mod: MnemosFlatLM,
                st: Any,
            ) -> tuple[MnemosFlatLM, Any, jax.Array]:
                nonlocal trace_count
                trace_count += 1
                m_n, s_n, tl, _, _, _, _, _ = raw_step(batch, mod, st)
                return m_n, s_n, tl

            batch_loader = PackedSequenceLoader(
                train_corpus,
                batch_size=cfg.batch_size,
                seq_len=cfg.seq_len,
                seed=cfg.seed,
                prefetch_batches=cfg.prefetch_batches,
            )

            def _next_train_input() -> tuple[jax.Array, jax.Array, jax.Array]:
                if cfg.grad_accum_steps > 1:
                    return next(batch_loader.iter_chunks(cfg.grad_accum_steps, num_chunks=1))
                return next(batch_loader.iter_batches(num_steps=1))

            t_comp0 = time.perf_counter()
            model, opt_state, last_loss = _bench_step(_next_train_input(), model, opt_state)
            last_loss.block_until_ready()
            compile_s = time.perf_counter() - t_comp0
            for _ in range(max(0, warmup_steps - 1)):
                model, opt_state, last_loss = _bench_step(_next_train_input(), model, opt_state)
            last_loss.block_until_ready()

            pre_staged = [_next_train_input() for _ in range(benchmark_steps)]
            t_run0 = time.perf_counter()
            for item in pre_staged:
                model, opt_state, last_loss = _bench_step(item, model, opt_state)
            last_loss.block_until_ready()
            elapsed_s = max(time.perf_counter() - t_run0, 1e-9)
            measured_steps = benchmark_steps

        if trace_count != 1:
            raise RuntimeError(f"Expected XLA trace_count == 1, observed {trace_count}")

        step_ms = (elapsed_s * 1000.0) / max(1, measured_steps)
        bytes_per_step = cfg.bytes_per_step
        train_mb_per_sec = (bytes_per_step / (step_ms / 1000.0)) / 1e6
        flops_step = cfg.model.flops_per_byte(cfg.seq_len) * float(bytes_per_step)
        achieved_tflops = flops_step / (step_ms / 1000.0) / 1e12
        mfu_pct = (achieved_tflops / max(hw_peak_tflops, 1e-6)) * 100.0

        mem_stats = dev.memory_stats() or {}
        peak_vram_mb = float(mem_stats.get("peak_bytes_in_use", 0)) / (1024.0 * 1024.0)

        # 3. Eval throughput
        eval_max_bytes = max(16_384, 8 * cfg.batch_size * cfg.seq_len)
        eval_bs = max(1, min(cfg.batch_size, 16))
        _ = evaluate_flat_bpb(
            model,
            val_corpus,
            batch_size=eval_bs,
            seq_len=cfg.seq_len,
            z_loss_weight=cfg.z_loss_weight,
            mtp_weight=cfg.mtp_loss_weight,
            max_bytes=eval_max_bytes,
        )
        t_ev0 = time.perf_counter()
        eval_res = evaluate_flat_bpb(
            model,
            val_corpus,
            batch_size=eval_bs,
            seq_len=cfg.seq_len,
            z_loss_weight=cfg.z_loss_weight,
            mtp_weight=cfg.mtp_loss_weight,
            max_bytes=eval_max_bytes,
        )
        ev_s = max(time.perf_counter() - t_ev0, 1e-9)
        eval_mb_per_sec = (float(eval_res["total_bytes"]) / ev_s) / 1e6

        # 4. Warmed T=1 inference decode throughput
        adapter = FlatLMAdapter(model)
        sess = GenerationSession(
            adapter,
            sampling=SamplingConfig(temperature=0.8),
            seed=cfg.seed,
        )
        _, _ = sess.generate("The ", max_bytes=16, reset=True)
        _, gen_stats = sess.generate("The quick brown fox ", max_bytes=infer_bytes, reset=True)

        # Release benchmark model/optimizer allocations before quality smoke
        del model, opt_state

    # 5. Short matched-budget quality check (BPB + STATE parity + NaN check)
    with tempfile.TemporaryDirectory(prefix="mnemos_bench_qual_") as td:
        q_cfg = cfg.model_copy(
            update={
                "max_steps": quality_steps,
                "epochs": None,
                "total_bytes": None,
                "scan_steps_per_log": min(scan_k, quality_steps),
                "log_every_steps": max(1, quality_steps // 2),
                "eval_every_steps": quality_steps,
                "checkpoint_every_steps": quality_steps,
                "val_max_bytes": max(16_384, 4 * cfg.batch_size * cfg.seq_len),
                "monitor": MonitorConfig(enabled=False, live_plot=False, export_png=False),
            }
        )
        q_res = run_flat_training(q_cfg, shard_dir, Path(td), quick_probes=True)
        val_bpb = float(q_res.val_bpb)
        parity_1x_acc = float(q_res.gate_report.parity_1x_acc)
        parity_4x_acc = float(q_res.gate_report.parity_4x_acc)
        nan_free = bool(q_res.spike_events == 0 and math.isfinite(val_bpb))

    return FlatBenchmarkReport(
        device_kind=str(getattr(dev, "device_kind", spec.backend)),
        backend=spec.backend,
        kernel_backend=cfg.kernel_backend,
        param_count=param_count,
        batch_size=cfg.batch_size,
        seq_len=cfg.seq_len,
        scan_steps=scan_k,
        benchmark_steps=measured_steps,
        hw_bf16_peak_tflops=hw_peak_tflops,
        host_pack_ms_per_step=host_pack_ms,
        h2d_ms_per_step=h2d_ms,
        compile_s=compile_s,
        trace_count=trace_count,
        step_ms=step_ms,
        train_mb_per_sec=train_mb_per_sec,
        eval_mb_per_sec=eval_mb_per_sec,
        peak_vram_mb=peak_vram_mb,
        achieved_tflops=achieved_tflops,
        mfu_pct=mfu_pct,
        prefill_ms=gen_stats.prefill_ms,
        decode_ms=gen_stats.decode_ms,
        infer_bytes_per_sec=gen_stats.bytes_per_sec,
        infer_ms_per_byte=gen_stats.ms_per_byte,
        cache_bytes=gen_stats.cache_bytes,
        val_bpb=val_bpb,
        parity_1x_acc=parity_1x_acc,
        parity_4x_acc=parity_4x_acc,
        nan_free=nan_free,
    )
