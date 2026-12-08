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
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.cli import eval as eval_cli, train as train_cli
from mnemos.config import (
    DataBucket,
    LicenseClass,
    MonitorConfig,
    Phase1ModelConfig,
    Phase1TrainConfig,
)
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.data.sharding import ShardSourceSpec, build_shards
from mnemos.io.checkpoint import load_checkpoint
from mnemos.models.ngram import ByteMLP
from mnemos.runtime import make_prng_key
from mnemos.train.loop import (
    build_phase1_optimizer,
    make_phase1_scan_step,
    make_phase1_train_step,
    resolve_scan_steps,
    run_phase1_training,
)

if TYPE_CHECKING:
    from pathlib import Path

    import optax


def _build_structured_latin_shards(tmp_path: Path) -> Path:
    """Create structured multi-bucket Latin-script shards with long-range byte syntax."""
    src = tmp_path / "structured_latin.txt"
    templates = [
        "def compute_checksum_{k}(buffer: bytes, offset: int) -> int:\n    return (offset + {k}) ^ 0xFF",
        "The empirical entropy of natural language decreases rapidly with longer context window {k}.",
        "Le modele byte-level apprend la structure syntaxique et les prefixes de longueur {k}.",
        "Das neuronale Modell lernt strukturierte Woerter und lange Kontextabhaengigkeiten {k}.",
        "Theorem {k}: For all x in R^d, the gradient vanishes strictly outside the active mask.",
    ]
    docs = [templates[i % len(templates)].format(k=i) for i in range(600)]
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


@pytest.mark.bpb
def test_phase1_gates_2_3_5_and_unified_clis(tmp_path: Path) -> None:
    shard_dir = _build_structured_latin_shards(tmp_path)
    cfg = Phase1TrainConfig(
        run_name="p1-gate-test",
        seed=1337,
        total_bytes=None,
        max_steps=800,
        batch_size=128,
        context_len=8,
        lr=3e-3,
        log_every_steps=100,
        eval_every_steps=400,
        checkpoint_every_steps=400,
        keep_last_checkpoints=2,
        prefetch_batches=2,
        compute_dtype="bfloat16",
        model=Phase1ModelConfig(),
        monitor=MonitorConfig(enabled=True, live_plot=False, export_png=True),
    )
    cfg_path = tmp_path / "p1_cfg.json"
    cfg.to_json(cfg_path)
    run_dir = tmp_path / "run_gate"

    # Run via unified mnemos-train CLI.
    rc_train = train_cli.main(
        [
            "--config",
            str(cfg_path),
            "--shard-dir",
            str(shard_dir),
            "--output-dir",
            str(run_dir),
        ]
    )
    assert rc_train == 0

    gate_report = json.loads((run_dir / "gate_report.json").read_text(encoding="utf-8"))
    assert gate_report["bigram_gate_passed"] is True
    assert gate_report["mlp_gate_passed"] is True
    assert gate_report["all_passed"] is True
    assert gate_report["bigram_reduction_pct"] >= 15.0
    assert gate_report["mlp_reduction_pct"] >= 10.0

    png_path = run_dir / "training_curve.png"
    assert png_path.is_file()
    assert png_path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Evaluate on held-out test split via unified mnemos-eval CLI.
    eval_out = tmp_path / "test_eval.json"
    final_ckpt = run_dir / "checkpoints" / "step_0000800"
    rc_eval = eval_cli.main(
        [
            "--config",
            str(cfg_path),
            "--shard-dir",
            str(shard_dir),
            "--split",
            "test",
            "--checkpoint",
            str(final_ckpt),
            "--bigram",
            str(run_dir / "bigram.safetensors"),
            "--out",
            str(eval_out),
        ]
    )
    assert rc_eval == 0
    test_metrics = json.loads(eval_out.read_text(encoding="utf-8"))
    assert test_metrics["split"] == "test"
    assert test_metrics["gate_report"]["all_passed"] is True


@pytest.mark.bpb
def test_phase1_gate4_bit_exact_resume_and_zero_recompiles(tmp_path: Path) -> None:
    shard_dir = _build_structured_latin_shards(tmp_path)
    cfg_full = Phase1TrainConfig(
        run_name="p1-resume-test",
        seed=2026,
        total_bytes=None,
        max_steps=20,
        batch_size=64,
        context_len=8,
        lr=3e-3,
        log_every_steps=5,
        eval_every_steps=10,
        checkpoint_every_steps=10,
        keep_last_checkpoints=5,
        prefetch_batches=2,
        compute_dtype="float32",
        monitor=MonitorConfig(enabled=False, export_png=False),
    )

    # Uninterrupted 20-step run saving mid-run checkpoint at step 10 and final at step 20.
    full_dir = tmp_path / "run_full"
    res_full = run_phase1_training(cfg_full, shard_dir, full_dir)
    ckpt_mid = full_dir / "checkpoints" / "step_0000010"

    # Resume from step 10 checkpoint up to step 20.
    resumed_dir = tmp_path / "run_resumed"
    res_resumed = run_phase1_training(cfg_full, shard_dir, resumed_dir, resume_dir=ckpt_mid)

    tmpl_model = ByteMLP(cfg_full.model, key=make_prng_key(0), dtype=cfg_full.compute_jnp_dtype())
    tmpl_tx = build_phase1_optimizer(tmpl_model, cfg_full)
    tmpl_opt = tmpl_tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))

    loaded_full = load_checkpoint(
        res_full.final_checkpoint,
        model_template=tmpl_model,
        opt_state_template=tmpl_opt,
        expected_config_hash=cfg_full.config_hash(),
    )
    loaded_resumed = load_checkpoint(
        res_resumed.final_checkpoint,
        model_template=tmpl_model,
        opt_state_template=tmpl_opt,
        expected_config_hash=cfg_full.config_hash(),
    )

    assert res_resumed.val_bpb == res_full.val_bpb
    for leaf_a, leaf_b in zip(
        jax.tree.leaves(eqx.filter(loaded_full.model, eqx.is_array)),
        jax.tree.leaves(eqx.filter(loaded_resumed.model, eqx.is_array)),
        strict=True,
    ):
        assert np.array_equal(np.asarray(leaf_a), np.asarray(leaf_b))

    # Gate #5: Verify zero XLA recompiles across repeated Phase 1 train_step calls.
    with ShardCorpus(shard_dir, "train") as corpus:
        loader = ByteWindowLoader(
            corpus,
            batch_size=64,
            context_len=8,
            seed=2026,
            shuffle=True,
            prefetch_batches=2,
        )
        m = ByteMLP(cfg_full.model, key=make_prng_key(11), dtype=cfg_full.compute_jnp_dtype())
        tx = build_phase1_optimizer(m, cfg_full)
        st = tx.init(eqx.filter(m, eqx.is_inexact_array))

        trace_count = 0

        @eqx.filter_jit(donate="all-except-first")
        def _counted_step(
            b_u8: jax.Array,
            mod: ByteMLP,
            opt_s: optax.OptState,
        ) -> tuple[ByteMLP, optax.OptState, jax.Array]:
            nonlocal trace_count
            trace_count += 1
            ctx = b_u8[:, :-1].astype(jnp.int32)
            tgt = b_u8[:, -1].astype(jnp.int32)

            def _loss_fn(mm: ByteMLP) -> jax.Array:
                total_loss, _, _, _ = mm.compute_loss(ctx, tgt, z_loss_weight=1e-4)
                return total_loss

            loss_val, grads = eqx.filter_value_and_grad(_loss_fn)(mod)
            updates, next_s = tx.update(grads, opt_s, eqx.filter(mod, eqx.is_inexact_array))
            return eqx.apply_updates(mod, updates), next_s, loss_val

        step_fn = make_phase1_train_step(tx, cfg_full.z_loss_weight)
        for batch_u8, _ in loader.iter_batches(num_steps=5):
            m, st, _ = _counted_step(batch_u8, m, st)
        assert trace_count == 1

        # Also exercise the production step and lax.scan step factories without errors or recompiles.
        assert resolve_scan_steps(cfg_full) == 5
        step_fn = make_phase1_train_step(tx, cfg_full.z_loss_weight)
        for batch_u8, _ in loader.iter_batches(num_steps=5):
            m, st, _, _, _, _, _ = step_fn(batch_u8, m, st)

        scan_fn = make_phase1_scan_step(tx, cfg_full.z_loss_weight)
        for chunk_u8, _ in loader.iter_chunks(chunk_steps=5, num_chunks=3):
            m, st, _, _, _, _, _ = scan_fn(chunk_u8, m, st)


@pytest.mark.bpb
def test_phase1_epoch_training_cli_and_eval_roundtrip(tmp_path: Path) -> None:
    shard_dir = _build_structured_latin_shards(tmp_path)
    with ShardCorpus(shard_dir, "train") as train_corpus:
        num_windows = train_corpus.total_bytes - 8

    batch_size = 128
    expected_steps = math.ceil((2.0 * num_windows) / batch_size)

    # Start with a byte-budget config JSON and override via `--epochs 2`.
    base_cfg = Phase1TrainConfig(
        run_name="p1-epoch-test",
        seed=1337,
        total_bytes=1_000_000,
        batch_size=batch_size,
        context_len=8,
        lr=3e-3,
        log_every_steps=25,
        eval_every_steps=100,
        checkpoint_every_steps=100,
        keep_last_checkpoints=2,
        prefetch_batches=2,
        compute_dtype="bfloat16",
        monitor=MonitorConfig(enabled=False, export_png=False),
    )
    base_cfg_path = tmp_path / "base_cfg.json"
    base_cfg.to_json(base_cfg_path)
    run_dir = tmp_path / "run_epochs"

    rc = train_cli.main(
        [
            "--config",
            str(base_cfg_path),
            "--shard-dir",
            str(shard_dir),
            "--output-dir",
            str(run_dir),
            "--epochs",
            "2",
        ]
    )
    assert rc == 0

    summary = json.loads((run_dir / "train_summary.json").read_text(encoding="utf-8"))
    assert summary["final_step"] == expected_steps
    assert summary["total_steps"] == expected_steps
    assert summary["epochs_completed"] >= 2.0

    # Verify saved config.json has epochs=2.0 / total_bytes=None and mnemos-eval works directly.
    saved_cfg = Phase1TrainConfig.from_json(run_dir / "config.json")
    assert saved_cfg.epochs == 2.0
    assert saved_cfg.total_bytes is None

    eval_out = tmp_path / "epoch_eval.json"
    rc_eval = eval_cli.main(
        [
            "--config",
            str(run_dir / "config.json"),
            "--shard-dir",
            str(shard_dir),
            "--split",
            "val",
            "--checkpoint",
            str(summary["final_checkpoint"]),
            "--bigram",
            str(run_dir / "bigram.safetensors"),
            "--out",
            str(eval_out),
        ]
    )
    assert rc_eval == 0
    assert json.loads(eval_out.read_text(encoding="utf-8"))["step"] == expected_steps

    metric_rows = [
        json.loads(line)
        for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert metric_rows[-1]["total_epochs"] == 2.0
    assert metric_rows[-1]["epoch"] >= 2.0
