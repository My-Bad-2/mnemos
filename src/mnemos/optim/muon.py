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
from typing import TYPE_CHECKING, Any, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import optax

from mnemos.config.engine import OptimConfig, resolve_dtype
from mnemos.nn.layers import Linear

if TYPE_CHECKING:
    from jax.typing import ArrayLike

ParamGroup = Literal["muon", "adamw_decay", "adamw_no_decay"]


def _label_node(node: Any) -> Any:
    if isinstance(node, Linear):
        if eqx.is_inexact_array(node.weight):
            if node.use_muon and node.weight.ndim == 2:
                w_label: ParamGroup = "muon"
            elif node.weight.ndim >= 2:
                w_label = "adamw_decay"
            else:
                w_label = "adamw_no_decay"
        else:
            w_label = node.weight  # type: ignore[assignment]

        if node.bias is not None and eqx.is_inexact_array(node.bias):
            b_label: Any = "adamw_no_decay"
            return eqx.tree_at(lambda m: (m.weight, m.bias), node, (w_label, b_label))
        return eqx.tree_at(lambda m: m.weight, node, w_label)

    if eqx.is_inexact_array(node):
        return "adamw_decay" if node.ndim >= 2 else "adamw_no_decay"
    return node


def build_muon_mask(model: Any) -> Any:
    """Partition model parameters into ``'muon'``, ``'adamw_decay'``, and ``'adamw_no_decay'``."""
    params = eqx.filter(model, eqx.is_inexact_array)
    return jax.tree.map(
        _label_node,
        params,
        is_leaf=lambda x: isinstance(x, Linear),
    )


def wsd_lr_schedule(
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    *,
    stable_frac: float = 0.7,
    min_lr_ratio: float = 0.1,
) -> optax.Schedule:
    """Warmup-Stable-Decay schedule (linear warmup -> plateau -> cosine decay)."""
    warmup = max(0, int(warmup_steps))
    total = max(1, int(total_steps))
    stable_end = max(warmup, round(total * stable_frac))
    decay_steps = max(1, total - stable_end)

    def _schedule(step: ArrayLike) -> jax.Array:
        s = jnp.asarray(step, dtype=jnp.float32)
        if warmup > 0:
            warmup_mult = jnp.minimum(
                jnp.asarray(1.0, dtype=jnp.float32),
                (s + jnp.asarray(1.0, dtype=jnp.float32)) / jnp.asarray(float(warmup), dtype=jnp.float32),
            )
            in_warmup = s < jnp.asarray(float(warmup), dtype=jnp.float32)
        else:
            warmup_mult = jnp.asarray(1.0, dtype=jnp.float32)
            in_warmup = jnp.asarray(False, dtype=jnp.bool_)

        progress = jnp.clip(
            (s - jnp.asarray(float(stable_end), dtype=jnp.float32))
            / jnp.asarray(float(decay_steps), dtype=jnp.float32),
            0.0,
            1.0,
        )
        cosine = 0.5 * (1.0 + jnp.cos(jnp.asarray(math.pi, dtype=jnp.float32) * progress))
        decay_mult = jnp.asarray(min_lr_ratio, dtype=jnp.float32) + (
            jnp.asarray(1.0 - min_lr_ratio, dtype=jnp.float32) * cosine
        )
        in_stable = s < jnp.asarray(float(stable_end), dtype=jnp.float32)
        post_warmup_mult = jnp.where(in_stable, jnp.asarray(1.0, dtype=jnp.float32), decay_mult)
        mult = jnp.where(in_warmup, warmup_mult, post_warmup_mult)
        return jnp.asarray(peak_lr, dtype=jnp.float32) * mult

    return _schedule


def build_optimizer(
    model: Any,
    cfg: OptimConfig,
) -> optax.GradientTransformation:
    """Build chained global-norm clip + Muon / AdamW(decay) / AdamW(no_decay)."""
    param_labels = build_muon_mask(model)

    muon_sched = wsd_lr_schedule(
        cfg.muon_lr,
        cfg.warmup_steps,
        cfg.total_steps,
        stable_frac=cfg.stable_frac,
        min_lr_ratio=cfg.min_lr_ratio,
    )
    adamw_sched = wsd_lr_schedule(
        cfg.adamw_lr,
        cfg.warmup_steps,
        cfg.total_steps,
        stable_frac=cfg.stable_frac,
        min_lr_ratio=cfg.min_lr_ratio,
    )

    b1, b2 = cfg.adamw_betas
    muon_tx = optax.contrib.muon(
        learning_rate=muon_sched,
        ns_coeffs=cfg.muon_ns_coeffs,
        ns_steps=cfg.muon_ns_steps,
        beta=cfg.muon_momentum,
        eps=cfg.adamw_eps,
        weight_decay=cfg.muon_weight_decay,
        mu_dtype=resolve_dtype(cfg.muon_ns_dtype),
        nesterov=cfg.muon_nesterov,
        adam_b1=b1,
        adam_b2=b2,
        adam_weight_decay=cfg.adamw_weight_decay,
        consistent_rms=cfg.muon_consistent_rms,
    )
    adamw_decay_tx = optax.adamw(
        learning_rate=adamw_sched,
        b1=b1,
        b2=b2,
        eps=cfg.adamw_eps,
        weight_decay=cfg.adamw_weight_decay,
    )
    adamw_no_decay_tx = optax.adamw(
        learning_rate=adamw_sched,
        b1=b1,
        b2=b2,
        eps=cfg.adamw_eps,
        weight_decay=0.0,
    )

    return optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.multi_transform(
            transforms={
                "muon": muon_tx,
                "adamw_decay": adamw_decay_tx,
                "adamw_no_decay": adamw_no_decay_tx,
            },
            param_labels=lambda _params: param_labels,
        ),
    )
