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
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

from mnemos.config.engine import CheckpointMeta, EngineConfig, OptimConfig
from mnemos.device import detect_device
from mnemos.io.checkpoint import load_checkpoint, save_checkpoint
from mnemos.kernels.dispatch import resolve_backend
from mnemos.kernels.emd_rule import emd_rule_chunkwise, emd_rule_recurrent
from mnemos.kernels.window_attn import (
    WindowKVCache,
    window_sink_attention,
    window_sink_attention_decode_step,
)
from mnemos.nn.layers import Linear
from mnemos.ops.quote_automaton import QuoteAutomaton
from mnemos.optim.muon import build_optimizer
from mnemos.runtime import ResourceScope, make_prng_key, split_key

if TYPE_CHECKING:
    from collections.abc import Sequence


class _TinyGateModel(eqx.Module):
    proj: Linear
    norm: jax.Array

    def __init__(self, key: jax.Array) -> None:
        self.proj = Linear(16, 16, key=key, use_bias=True, use_muon=True, dtype=jnp.float32)
        self.norm = jnp.ones((16,), dtype=jnp.float32)

    def __call__(self, x: jax.Array) -> jax.Array:
        return self.proj(x) * self.norm


def _gate_emd_parity(key: jax.Array) -> dict[str, Any]:
    batch, heads, seq_len, head_dim = 2, 3, 20, 8
    ks = split_key(key, 9)
    q = jax.random.normal(ks[0], (batch, heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    k = jax.random.normal(ks[1], (batch, heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    v = jax.random.normal(ks[2], (batch, heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    w = jax.random.normal(ks[3], (batch, heads, seq_len, head_dim), dtype=jnp.float32) * 0.25
    a = jax.nn.sigmoid(jax.random.normal(ks[4], (batch, heads, seq_len, 1), dtype=jnp.float32))
    e = 2.0 * jax.nn.sigmoid(
        jax.random.normal(ks[5], (batch, heads, seq_len, 1), dtype=jnp.float32)
    )
    eta_pos = 0.9 * jax.nn.sigmoid(
        jax.random.normal(ks[6], (batch, heads, seq_len, 1), dtype=jnp.float32)
    )
    eta_zero = jnp.zeros_like(eta_pos)
    s0 = jax.random.normal(ks[7], (batch, heads, head_dim, head_dim), dtype=jnp.float32) * 0.2
    m0 = jax.random.normal(ks[8], (batch, heads, head_dim, head_dim), dtype=jnp.float32) * 0.2
    reset = (
        jnp.zeros((batch, seq_len), dtype=jnp.bool_)
        .at[0, 3]
        .set(True)
        .at[0, 11]
        .set(True)
        .at[1, 9]
        .set(True)
    )

    max_errs: dict[str, float] = {}
    for label, eta in (("eta_pos", eta_pos), ("eta_zero", eta_zero)):
        o_rec, (s_rec, m_rec) = emd_rule_recurrent(
            q, k, v, w, a, e, eta, initial_state=(s0, m0), reset_mask=reset
        )
        o_chk, (s_chk, m_chk) = emd_rule_chunkwise(
            q, k, v, w, a, e, eta, chunk_size=8, initial_state=(s0, m0), reset_mask=reset
        )
        err = float(
            max(
                jnp.max(jnp.abs(o_rec - o_chk)),
                jnp.max(jnp.abs(s_rec - s_chk)),
                jnp.max(jnp.abs(m_rec - m_chk)),
            )
        )
        max_errs[label] = err
        if err >= 1e-5:
            raise AssertionError(f"EMD-Rule parity gate failed ({label}): err={err}")
    return {"passed": True, "max_abs_err": max_errs}


def _gate_window_attn_parity(key: jax.Array) -> dict[str, Any]:
    batch, heads, seq_len, head_dim, window_size = 2, 2, 14, 8, 4
    ks = split_key(key, 3)
    q = jax.random.normal(ks[0], (batch, heads, seq_len, head_dim), dtype=jnp.float32)
    k = jax.random.normal(ks[1], (batch, heads, seq_len, head_dim), dtype=jnp.float32)
    v = jax.random.normal(ks[2], (batch, heads, seq_len, head_dim), dtype=jnp.float32)
    reset = jnp.zeros((batch, seq_len), dtype=jnp.bool_).at[0, 6].set(True).at[1, 9].set(True)

    full_out = window_sink_attention(
        q, k, v, window_size=window_size, reset_mask=reset, use_rope=False
    )
    cache = WindowKVCache.init(batch, heads, window_size, head_dim, dtype=jnp.float32)
    steps: list[jax.Array] = []
    for t in range(seq_len):
        step_out, cache = window_sink_attention_decode_step(
            q[:, :, t : t + 1, :],
            k[:, :, t : t + 1, :],
            v[:, :, t : t + 1, :],
            cache,
            reset_mask=reset[:, t],
            use_rope=False,
        )
        steps.append(step_out)
    stream_out = jnp.concatenate(steps, axis=2)
    err = float(jnp.max(jnp.abs(full_out - stream_out)))
    if err >= 1e-5:
        raise AssertionError(f"Window-Sink attention parity gate failed: err={err}")
    return {"passed": True, "max_abs_err": err}


def _gate_optim_and_resume(seed: int) -> dict[str, Any]:
    cfg = EngineConfig(
        d_model=16,
        n_heads=2,
        head_dim=8,
        compute_dtype="float32",
        optim=OptimConfig(
            muon_lr=1e-1,
            adamw_lr=2e-2,
            warmup_steps=4,
            total_steps=80,
            muon_ns_dtype="float32",
        ),
    )
    k_model, k_data, k_run = split_key(make_prng_key(seed), 3)
    x_in = jax.random.normal(k_data, (8, 16), dtype=jnp.float32)
    target = x_in @ (jax.random.normal(k_run, (16, 16), dtype=jnp.float32) * 0.5)

    model = _TinyGateModel(k_model)
    tx = build_optimizer(model, cfg.optim)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit(donate="all-except-first")
    def _step(
        batch: tuple[jax.Array, jax.Array],
        mod: _TinyGateModel,
        state: Any,
    ) -> tuple[_TinyGateModel, Any, jax.Array]:
        inp, tgt = batch

        def _loss_fn(m: _TinyGateModel) -> jax.Array:
            return jnp.mean(jnp.square(m(inp) - tgt))

        loss_val, grads = eqx.filter_value_and_grad(_loss_fn)(mod)
        updates, new_state = tx.update(
            grads,
            state,
            eqx.filter(mod, eqx.is_inexact_array),
        )
        new_mod = eqx.apply_updates(mod, updates)
        return new_mod, new_state, loss_val

    cur_model = model
    cur_state = opt_state
    cur_key = k_run
    batch_pair = (x_in, target)
    loss_start = 0.0
    loss_end = 0.0

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_dir = Path(tmpdir) / "step_15"
        resumed_ref: tuple[float, np.ndarray] | None = None
        for step_idx in range(60):
            cur_model, cur_state, loss_arr = _step(batch_pair, cur_model, cur_state)
            if step_idx == 0:
                loss_start = float(loss_arr)
            elif step_idx == 14:
                step15_loss = float(loss_arr)
                meta = CheckpointMeta(
                    step=15,
                    config_hash=cfg.config_hash(),
                    tokens_seen=15 * 8,
                    loss=step15_loss,
                    backend="xla",
                    created_utc=datetime.now(UTC).isoformat(),
                )
                save_checkpoint(
                    ckpt_dir,
                    model=cur_model,
                    opt_state=cur_state,
                    prng_key=cur_key,
                    meta=meta,
                    loader_state={"cursor": 15},
                )
            elif step_idx == 15:
                resumed_ref = (
                    float(loss_arr),
                    np.asarray(cur_model.proj.weight),
                )
            elif step_idx == 59:
                loss_end = float(loss_arr)

        if loss_end >= loss_start * 0.1:
            raise AssertionError(
                f"Muon+AdamW convergence gate failed: loss[0]={loss_start:.6f}, "
                f"loss[-1]={loss_end:.6f}"
            )

        tmpl_model = _TinyGateModel(k_model)
        tmpl_state = tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))
        loaded = load_checkpoint(
            ckpt_dir,
            model_template=tmpl_model,
            opt_state_template=tmpl_state,
            expected_config_hash=cfg.config_hash(),
        )
        next_model, _, next_loss = _step(batch_pair, loaded.model, loaded.opt_state)
        assert resumed_ref is not None
        ref_loss, ref_weight = resumed_ref
        if float(next_loss) != ref_loss or not np.array_equal(
            np.asarray(next_model.proj.weight), ref_weight
        ):
            raise AssertionError("Atomic checkpoint exact-resume gate failed bit-identity check.")

    return {
        "passed": True,
        "loss_start": loss_start,
        "loss_end": loss_end,
        "exact_resume": True,
    }


def _gate_quote_automaton(seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    alphabet = np.frombuffer(b"abcdefghijklmnopqrstuvwxyz0123456789 ", dtype=np.uint8)
    docs: list[bytes] = []
    for _ in range(100):
        length = int(rng.integers(32, 96))
        doc = bytes(rng.choice(alphabet, size=length, replace=True).tolist())
        docs.append(doc)

    sam = QuoteAutomaton(docs)
    for doc in docs:
        start = int(rng.integers(0, len(doc) - 8))
        sub = doc[start : start + 8]
        if not sam.contains(sub):
            raise AssertionError("QuoteAutomaton rejected a valid source substring.")

    doc_set_blob = docs
    checked = 0
    while checked < 10_000:
        cand = bytes(rng.integers(0, 256, size=12, dtype=np.uint8).tolist())
        if any(cand in doc for doc in doc_set_blob):
            continue
        if sam.contains(cand):
            raise AssertionError("QuoteAutomaton accepted a non-substring.")
        checked += 1

    return {"passed": True, "docs": len(docs), "rejected_non_substrings": checked}


def run_gates(seed: int = 1337, verbose: bool = False) -> dict[str, Any]:
    """Execute all Phase 0 verification gates and return structured results."""
    with ResourceScope():
        spec = detect_device()
        resolved = resolve_backend("auto", spec)
        k_emd, k_attn = split_key(make_prng_key(seed), 2)

        report: dict[str, Any] = {
            "hardware": {
                "backend": spec.backend,
                "device_kind": spec.device_kind,
                "device_count": spec.device_count,
                "compute_capability": spec.compute_capability,
                "supports_pallas": spec.supports_pallas,
                "resolved_backend": resolved,
            },
            "emd_parity": _gate_emd_parity(k_emd),
            "window_attn_parity": _gate_window_attn_parity(k_attn),
            "optim_and_resume": _gate_optim_and_resume(seed),
            "quote_automaton_halu": _gate_quote_automaton(seed),
        }
        if verbose:
            print(json.dumps(report, indent=2, sort_keys=True))
        return report


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``mnemos-gate``."""
    parser = argparse.ArgumentParser(description="MNEMOS v4 Phase 0 verification gate")
    parser.add_argument("--seed", type=int, default=1337, help="Deterministic PRNG seed")
    parser.add_argument("--verbose", action="store_true", help="Print JSON gate report")
    args = parser.parse_args(argv)
    report = run_gates(seed=args.seed, verbose=args.verbose)
    if not args.verbose:
        hw = report["hardware"]
        print(
            f"MNEMOS P0-JAX gates PASS | backend={hw['backend']} "
            f"({hw['device_kind']}) kernel={hw['resolved_backend']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
