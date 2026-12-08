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

from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.config import OptimConfig
from mnemos.nn.layers import ByteEmbedding, Linear, SwiGLU
from mnemos.optim.muon import build_muon_mask, build_optimizer, wsd_lr_schedule

if TYPE_CHECKING:
    import optax


class _RoutingProbeModel(eqx.Module):
    embed: ByteEmbedding
    mlp: SwiGLU
    head: Linear
    norm_scale: jax.Array

    def __init__(self, key: jax.Array) -> None:
        k1, k2, k3 = jax.random.split(key, 3)
        self.embed = ByteEmbedding(16, key=k1, ngram_orders=(3,), ngram_buckets=64, dtype=jnp.float32)
        self.mlp = SwiGLU(16, 32, key=k2, dtype=jnp.float32)
        self.head = Linear(16, 16, key=k3, use_bias=True, use_muon=False, dtype=jnp.float32)
        self.norm_scale = jnp.ones((16,), dtype=jnp.float32)


@pytest.mark.eng
def test_build_muon_mask_routing() -> None:
    model = _RoutingProbeModel(jax.random.key(321))
    mask = build_muon_mask(model)

    assert mask.mlp.gate_up.weight == "muon"
    assert mask.mlp.down.weight == "muon"
    assert mask.head.weight == "adamw_decay"
    assert mask.head.bias == "adamw_no_decay"
    assert mask.embed.byte_table == "adamw_decay"
    assert mask.embed.source_tag_table == "adamw_decay"
    assert mask.norm_scale == "adamw_no_decay"


@pytest.mark.eng
def test_wsd_lr_schedule_and_16x16_convergence() -> None:
    sched = wsd_lr_schedule(1.0, warmup_steps=4, total_steps=20, stable_frac=0.5, min_lr_ratio=0.1)
    assert float(np.asarray(sched(0))) == pytest.approx(0.25)
    assert float(np.asarray(sched(3))) == pytest.approx(1.0)
    assert float(np.asarray(sched(9))) == pytest.approx(1.0)
    assert float(np.asarray(sched(20))) == pytest.approx(0.1)

    k_m, k_x, k_w = jax.random.split(jax.random.key(654), 3)
    lin = Linear(16, 16, key=k_m, use_bias=True, use_muon=True, dtype=jnp.float32)
    cfg = OptimConfig(
        muon_lr=1e-1,
        adamw_lr=2e-2,
        warmup_steps=4,
        total_steps=80,
        muon_ns_dtype="float32",
    )
    tx = build_optimizer(lin, cfg)
    opt_state = tx.init(eqx.filter(lin, eqx.is_inexact_array))

    x = jax.random.normal(k_x, (8, 16), dtype=jnp.float32)
    target = x @ (jax.random.normal(k_w, (16, 16), dtype=jnp.float32) * 0.5)

    @eqx.filter_jit
    def _step(mod: Linear, state: optax.OptState) -> tuple[Linear, optax.OptState, jax.Array]:
        def _loss_fn(m: Linear) -> jax.Array:
            return jnp.mean(jnp.square(m(x) - target))

        loss_val, grads = eqx.filter_value_and_grad(_loss_fn)(mod)
        updates, next_state = tx.update(grads, state, eqx.filter(mod, eqx.is_inexact_array))
        return eqx.apply_updates(mod, updates), next_state, loss_val

    losses: list[float] = []
    cur = lin
    state: optax.OptState = opt_state
    for _ in range(60):
        cur, state, loss_arr = _step(cur, state)
        losses.append(float(loss_arr))

    assert losses[-1] < losses[0] * 0.1
