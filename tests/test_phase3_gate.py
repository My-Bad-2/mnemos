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
import os
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.cli import eval as eval_cli, train as train_cli
from mnemos.config import (
    DataBucket,
    FlatModelConfig,
    FlatTrainConfig,
    LicenseClass,
    MonitorConfig,
)
from mnemos.data.loader import PackedSequenceLoader, ShardCorpus
from mnemos.data.sharding import ShardSourceSpec, build_shards
from mnemos.io.checkpoint import load_checkpoint
from mnemos.models import MnemosFlatLM
from mnemos.optim import build_optimizer
from mnemos.runtime import make_prng_key
from mnemos.train.loop import make_flat_scan_step, run_flat_training

if TYPE_CHECKING:
    from pathlib import Path


def _build_flat_smoke_shards(tmp_path: Path) -> Path:
    src = tmp_path / "flat_smoke.txt"
    templates = [
        "def factorial_{k}(n: int) -> int:\n    return 1 if n <= 1 else n * factorial_{k}(n - 1)",
        "Natural language text paragraph {k}: the quick brown fox jumps over the lazy dog repeatedly.",
        "Equation {k}: sum_{{i=0}}^N x_i^2 = ||x||_2^2 for every Euclidean vector x in R^d.",
    ]
    docs = [templates[i % len(templates)].format(k=i) for i in range(400)]
    src.write_text("\n\n".join(docs), encoding="utf-8")
    shard_dir = tmp_path / "shards"
    build_shards(
        [ShardSourceSpec(path=src, bucket=DataBucket.ENGLISH, license=LicenseClass.PUBLIC_DOMAIN)],
        shard_dir,
        val_frac=0.1,
        test_frac=0.1,
        shard_max_bytes=16_384,
    )
    return shard_dir


@pytest.mark.eng
def test_packed_loader_chunks_and_zero_recompiles(tmp_path: Path) -> None:
    shard_dir = _build_flat_smoke_shards(tmp_path)
    small_model_cfg = FlatModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        head_dim=32,
        ffn_hidden=128,
        conv_kernel=4,
        chunk_size=16,
        window_size=16,
        block_pattern="FA",
        ngram_buckets=128,
        mtp_heads=1,
    )
    cfg = FlatTrainConfig(
        phase="p3",
        seq_len=32,
        batch_size=4,
        max_steps=8,
        total_bytes=None,
        compute_dtype="float32",
        kernel_backend="xla",
        log_every_steps=2,
        eval_every_steps=4,
        checkpoint_every_steps=4,
        model=small_model_cfg,
        monitor=MonitorConfig(enabled=False, export_png=False),
    )

    with ShardCorpus(shard_dir, "train") as corpus:
        l_sync = PackedSequenceLoader(
            corpus, batch_size=4, seq_len=32, seed=55, prefetch_batches=0
        )
        ref = [
            (np.asarray(x), np.asarray(y), np.asarray(r))
            for x, y, r in l_sync.iter_batches(num_steps=4)
        ]

        l_chunk = PackedSequenceLoader(
            corpus, batch_size=4, seq_len=32, seed=55, prefetch_batches=2
        )
        cx, cy, cr = next(l_chunk.iter_chunks(chunk_steps=2, num_chunks=1))
        assert tuple(cx.shape) == (2, 4, 32)
        assert l_chunk.state_dict()["step"] == 2
        for k in range(2):
            assert np.array_equal(np.asarray(cx)[k], ref[k][0])
            assert np.array_equal(np.asarray(cy)[k], ref[k][1])
            assert np.array_equal(np.asarray(cr)[k], ref[k][2])

        # Verify zero XLA recompiles across repeated scan_step calls.
        model = MnemosFlatLM(cfg.model, key=make_prng_key(11), dtype=jnp.float32)
        tx = build_optimizer(model, cfg.to_optim_config(8))
        st = tx.init(eqx.filter(model, eqx.is_inexact_array))
        scan_fn = make_flat_scan_step(tx, cfg.z_loss_weight, cfg.mtp_loss_weight)

        trace_count = 0

        @eqx.filter_jit(donate="all-except-first")
        def _counted_scan(
            ch: tuple[jax.Array, jax.Array, jax.Array],
            mod: MnemosFlatLM,
            opt_s: object,
        ) -> tuple[MnemosFlatLM, object, jax.Array]:
            nonlocal trace_count
            trace_count += 1
            m_n, s_n, tot, _, _, _, _, _ = scan_fn(ch, mod, opt_s)
            return m_n, s_n, tot

        for chunk in l_chunk.iter_chunks(chunk_steps=2, num_chunks=3):
            model, st, _ = _counted_scan(chunk, model, st)
        assert trace_count == 1


@pytest.mark.eng
def test_phase3_bit_exact_resume_and_grad_accum(tmp_path: Path) -> None:
    shard_dir = _build_flat_smoke_shards(tmp_path)
    cfg = FlatTrainConfig(
        phase="p3",
        run_name="p3-resume-test",
        seed=2026,
        seq_len=32,
        batch_size=4,
        max_steps=8,
        total_bytes=None,
        compute_dtype="float32",
        kernel_backend="xla",
        log_every_steps=2,
        eval_every_steps=4,
        checkpoint_every_steps=4,
        prefetch_batches=2,
        model=FlatModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=2,
            head_dim=32,
            ffn_hidden=128,
            conv_kernel=4,
            chunk_size=16,
            window_size=16,
            block_pattern="FA",
            ngram_buckets=128,
            mtp_heads=1,
        ),
        monitor=MonitorConfig(enabled=False, export_png=False),
    )

    full_dir = tmp_path / "run_full"
    res_full = run_flat_training(cfg, shard_dir, full_dir, quick_probes=True)
    resumed_dir = tmp_path / "run_resumed"
    res_resumed = run_flat_training(
        cfg,
        shard_dir,
        resumed_dir,
        resume_dir=full_dir / "checkpoints" / "step_0000004",
        quick_probes=True,
    )

    tmpl_model = MnemosFlatLM(cfg.model, key=make_prng_key(0), dtype=jnp.float32)
    tmpl_tx = build_optimizer(tmpl_model, cfg.to_optim_config(8))
    tmpl_opt = tmpl_tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))

    l_full = load_checkpoint(
        res_full.final_checkpoint,
        model_template=tmpl_model,
        opt_state_template=tmpl_opt,
        expected_config_hash=cfg.config_hash(),
    )
    l_res = load_checkpoint(
        res_resumed.final_checkpoint,
        model_template=tmpl_model,
        opt_state_template=tmpl_opt,
        expected_config_hash=cfg.config_hash(),
    )
    deterministic = (jax.default_backend() != "gpu") or (
        "--xla_gpu_deterministic_ops=true" in os.environ.get("XLA_FLAGS", "")
    )
    if deterministic:
        assert res_resumed.val_bpb == res_full.val_bpb
        for a, b in zip(
            jax.tree.leaves(eqx.filter(l_full.model, eqx.is_array)),
            jax.tree.leaves(eqx.filter(l_res.model, eqx.is_array)),
            strict=True,
        ):
            assert np.array_equal(np.asarray(a), np.asarray(b))
    else:
        assert abs(res_resumed.val_bpb - res_full.val_bpb) < 1e-3
        for a, b in zip(
            jax.tree.leaves(eqx.filter(l_full.model, eqx.is_array)),
            jax.tree.leaves(eqx.filter(l_res.model, eqx.is_array)),
            strict=True,
        ):
            assert float(np.max(np.abs(np.asarray(a) - np.asarray(b)))) < 5e-3

    cfg_ga = cfg.model_copy(
        update={
            "grad_accum_steps": 2,
            "max_steps": 2,
            "log_every_steps": 1,
            "eval_every_steps": 2,
            "checkpoint_every_steps": 2,
        }
    )
    res_ga = run_flat_training(cfg_ga, shard_dir, tmp_path / "run_ga", quick_probes=True)
    assert res_ga.final_step == 2
    assert res_ga.tokens_seen == 2 * cfg_ga.bytes_per_step
    assert np.isfinite(res_ga.val_bpb)


@pytest.mark.bpb
def test_phase3_unified_cli_smoke_probes_and_png(tmp_path: Path) -> None:
    shard_dir = _build_flat_smoke_shards(tmp_path)
    cfg = FlatTrainConfig(
        phase="p3",
        run_name="p3-cli-smoke",
        seed=1337,
        seq_len=64,
        batch_size=4,
        max_steps=6,
        total_bytes=None,
        compute_dtype="bfloat16",
        kernel_backend="auto",
        log_every_steps=2,
        eval_every_steps=3,
        checkpoint_every_steps=6,
        model=FlatModelConfig(
            d_model=64,
            n_layers=4,
            n_heads=2,
            head_dim=32,
            ffn_hidden=128,
            conv_kernel=4,
            chunk_size=16,
            window_size=32,
            block_pattern="FFFA",
            ngram_buckets=128,
            mtp_heads=2,
        ),
        monitor=MonitorConfig(enabled=True, live_plot=False, export_png=True),
    )
    cfg_path = tmp_path / "p3_smoke.json"
    cfg.to_json(cfg_path)
    run_dir = tmp_path / "p3_run"

    rc_train = train_cli.main(
        [
            "--config",
            str(cfg_path),
            "--shard-dir",
            str(shard_dir),
            "--output-dir",
            str(run_dir),
            "--quick-probes",
        ]
    )
    assert rc_train == 0
    assert (run_dir / "gate_report.json").is_file()
    png_path = run_dir / "training_curve.png"
    assert png_path.is_file()
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["phase"] == "p3"
    assert summary["final_step"] == 6
    assert summary["gate_report"]["cache_memory_bytes"] > 0

    eval_out = tmp_path / "p3_eval.json"
    rc_eval = eval_cli.main(
        [
            "--config",
            str(cfg_path),
            "--shard-dir",
            str(shard_dir),
            "--split",
            "val",
            "--checkpoint",
            str(summary["final_checkpoint"]),
            "--probes",
            "--quick-probes",
            "--out",
            str(eval_out),
        ]
    )
    assert rc_eval == 0
    eval_payload = json.loads(eval_out.read_text(encoding="utf-8"))
    assert "gate_report" in eval_payload
    assert "char_mean_acc" in eval_payload["gate_report"]
    assert "parity_1x_acc" in eval_payload["gate_report"]
