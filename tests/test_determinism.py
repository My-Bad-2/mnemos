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
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.cli import eval as eval_cli, gate as gate_cli, train as train_cli
from mnemos.config import CheckpointMeta, EngineConfig, OptimConfig
from mnemos.io.checkpoint import load_checkpoint, save_checkpoint
from mnemos.kernels.emd_rule import emd_rule_chunkwise
from mnemos.kernels.window_attn import window_sink_attention
from mnemos.nn.layers import Linear
from mnemos.optim.muon import build_optimizer
from mnemos.runtime import make_prng_key, split_key

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.eng
def test_bit_identical_checkpoint_exact_resume(tmp_path: Path) -> None:
    cfg = EngineConfig(
        d_model=16,
        n_heads=2,
        head_dim=8,
        compute_dtype="float32",
        optim=OptimConfig(
            muon_lr=5e-2,
            adamw_lr=1e-2,
            warmup_steps=2,
            total_steps=40,
            muon_ns_dtype="bfloat16",
        ),
    )
    k_model, k_data, k_tgt, k_run = split_key(make_prng_key(9001), 4)
    x = jax.random.normal(k_data, (8, 16), dtype=jnp.float32)
    y = x @ (jax.random.normal(k_tgt, (16, 16), dtype=jnp.float32) * 0.4)

    model = Linear(16, 16, key=k_model, use_bias=True, use_muon=True, dtype=jnp.float32)
    tx = build_optimizer(model, cfg.optim)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit
    def _step(mod: Linear, state: Any) -> tuple[Linear, Any, jax.Array]:
        def _loss_fn(m: Linear) -> jax.Array:
            return jnp.mean(jnp.square(m(x) - y))

        loss_val, grads = eqx.filter_value_and_grad(_loss_fn)(mod)
        updates, next_state = tx.update(grads, state, eqx.filter(mod, eqx.is_inexact_array))
        return eqx.apply_updates(mod, updates), next_state, loss_val

    ckpt_dir = tmp_path / "ckpt_step_10"
    cur_model = model
    cur_state: Any = opt_state
    uninterrupted_losses: list[float] = []

    for step_idx in range(20):
        cur_model, cur_state, loss_arr = _step(cur_model, cur_state)
        uninterrupted_losses.append(float(loss_arr))
        if step_idx == 9:
            meta = CheckpointMeta(step=10, config_hash=cfg.config_hash(), loss=uninterrupted_losses[-1])
            save_checkpoint(
                ckpt_dir,
                model=cur_model,
                opt_state=cur_state,
                prng_key=k_run,
                meta=meta,
            )

    final_uninterrupted_w = np.asarray(cur_model.weight)
    final_uninterrupted_b = np.asarray(cur_model.bias)

    tmpl_model = Linear(16, 16, key=make_prng_key(0), use_bias=True, use_muon=True, dtype=jnp.float32)
    tmpl_state = tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))
    loaded = load_checkpoint(
        ckpt_dir,
        model_template=tmpl_model,
        opt_state_template=tmpl_state,
        expected_config_hash=cfg.config_hash(),
    )

    res_model = loaded.model
    res_state = loaded.opt_state
    resumed_losses: list[float] = []
    for _ in range(10):
        res_model, res_state, loss_arr = _step(res_model, res_state)
        resumed_losses.append(float(loss_arr))

    assert resumed_losses == uninterrupted_losses[10:]
    assert np.array_equal(np.asarray(res_model.weight), final_uninterrupted_w)
    assert np.array_equal(np.asarray(res_model.bias), final_uninterrupted_b)


@pytest.mark.eng
def test_unified_clis_gate_train_eval(tmp_path: Path) -> None:
    assert gate_cli.main(["--seed", "1337"]) == 0

    cfg = EngineConfig(
        d_model=32,
        n_heads=2,
        head_dim=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
        compute_dtype="bfloat16",
        optim=OptimConfig(warmup_steps=1, total_steps=10),
    )
    cfg_path = tmp_path / "cfg.json"
    cfg.to_json(cfg_path)

    run_dir = tmp_path / "run"
    rc_train = train_cli.main(
        [
            "--config",
            str(cfg_path),
            "--phase",
            "p0-smoke",
            "--output-dir",
            str(run_dir),
            "--steps",
            "4",
        ]
    )
    assert rc_train == 0
    ckpt_dir = run_dir / "ckpt_000004"
    assert (ckpt_dir / "meta.json").is_file()

    eval_out = tmp_path / "eval_metrics.json"
    rc_eval = eval_cli.main(
        [
            "--config",
            str(cfg_path),
            "--checkpoint",
            str(ckpt_dir),
            "--phase",
            "p0-smoke",
            "--output-json",
            str(eval_out),
        ]
    )
    assert rc_eval == 0
    metrics = json.loads(eval_out.read_text(encoding="utf-8"))
    assert metrics["step"] == 4
    assert metrics["config_hash"] == cfg.config_hash()
    assert metrics["ce_loss"] > 0.0


@pytest.mark.eng
def test_buffer_donation_and_zero_recompilations() -> None:
    k_m, k_x, k_y = split_key(make_prng_key(4242), 3)
    model = Linear(16, 16, key=k_m, use_bias=True, use_muon=True, dtype=jnp.float32)
    cfg = OptimConfig(muon_lr=1e-2, adamw_lr=1e-3, warmup_steps=1, total_steps=10)
    tx = build_optimizer(model, cfg)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))
    batch = (
        jax.random.normal(k_x, (8, 16), dtype=jnp.float32),
        jax.random.normal(k_y, (8, 16), dtype=jnp.float32),
    )

    trace_count = 0

    @eqx.filter_jit(donate="all-except-first")
    def _donated_step(
        b: tuple[jax.Array, jax.Array],
        mod: Linear,
        state: Any,
    ) -> tuple[Linear, Any, jax.Array]:
        nonlocal trace_count
        trace_count += 1
        inp, tgt = b

        def _loss_fn(m: Linear) -> jax.Array:
            return jnp.mean(jnp.square(m(inp) - tgt))

        loss_val, grads = eqx.filter_value_and_grad(_loss_fn)(mod)
        updates, next_state = tx.update(grads, state, eqx.filter(mod, eqx.is_inexact_array))
        return eqx.apply_updates(mod, updates), next_state, loss_val

    old_ref = model
    cur_model, cur_state, _ = _donated_step(batch, model, opt_state)
    assert old_ref.weight.is_deleted()
    assert not batch[0].is_deleted()

    for _ in range(5):
        cur_model, cur_state, _ = _donated_step(batch, cur_model, cur_state)
    assert trace_count == 1

    # Verify Phase 0 kernels compile exactly once across repeated static-shape calls.
    emd_traces = 0
    attn_traces = 0

    @jax.jit
    def _kernels_step(
        q: jax.Array,
        k: jax.Array,
        v: jax.Array,
        w: jax.Array,
        a: jax.Array,
        e: jax.Array,
        eta: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        nonlocal emd_traces, attn_traces
        emd_traces += 1
        attn_traces += 1
        o_emd, _ = emd_rule_chunkwise(q, k, v, w, a, e, eta, chunk_size=4)
        o_attn = window_sink_attention(q, k, v, window_size=4)
        return o_emd, o_attn

    ks = split_key(make_prng_key(77), 4)
    q = jax.random.normal(ks[0], (1, 2, 8, 8), dtype=jnp.bfloat16)
    k = jax.random.normal(ks[1], (1, 2, 8, 8), dtype=jnp.bfloat16)
    v = jax.random.normal(ks[2], (1, 2, 8, 8), dtype=jnp.bfloat16)
    w = jax.random.normal(ks[3], (1, 2, 8, 8), dtype=jnp.bfloat16)
    a = jnp.full((1, 2, 8, 1), 0.9, dtype=jnp.bfloat16)
    e = jnp.full((1, 2, 8, 1), 0.5, dtype=jnp.bfloat16)
    eta = jnp.full((1, 2, 8, 1), 0.2, dtype=jnp.bfloat16)

    for _ in range(4):
        o1, o2 = _kernels_step(q, k, v, w, a, e, eta)
        q = o1 + o2
    assert emd_traces == 1
    assert attn_traces == 1
