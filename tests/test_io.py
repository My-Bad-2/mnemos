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

from mnemos.config import CheckpointMeta, EngineConfig, OptimConfig
from mnemos.io.checkpoint import load_checkpoint, prune_checkpoints, save_checkpoint
from mnemos.nn.layers import Linear
from mnemos.optim.muon import build_optimizer
from mnemos.runtime import make_prng_key

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.eng
def test_checkpoint_save_load_and_hash_guard(tmp_path: Path) -> None:
    cfg = EngineConfig(
        d_model=16,
        n_heads=2,
        head_dim=8,
        compute_dtype="bfloat16",
        optim=OptimConfig(muon_ns_dtype="bfloat16"),
    )
    key = make_prng_key(42)
    model = Linear(16, 16, key=key, use_bias=True, use_muon=True, dtype=jnp.bfloat16)
    tx = build_optimizer(model, cfg.optim)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    grads = jax.tree.map(lambda x: jnp.ones_like(x) * 0.05, eqx.filter(model, eqx.is_inexact_array))
    updates, opt_state = tx.update(grads, opt_state, eqx.filter(model, eqx.is_inexact_array))
    model = eqx.apply_updates(model, updates)

    ckpt_dir = tmp_path / "ckpt_000001"
    meta = CheckpointMeta(step=1, config_hash=cfg.config_hash(), tokens_seen=64, loss=0.5)
    save_checkpoint(
        ckpt_dir,
        model=model,
        opt_state=opt_state,
        prng_key=key,
        meta=meta,
        loader_state={"shard": 2, "offset": 128},
    )
    assert (ckpt_dir / "weights.safetensors").is_file()
    assert (ckpt_dir / "state.msgpack").is_file()
    assert (ckpt_dir / "meta.json").is_file()

    tmpl_model = Linear(16, 16, key=make_prng_key(0), use_bias=True, use_muon=True, dtype=jnp.bfloat16)
    tmpl_opt = tx.init(eqx.filter(tmpl_model, eqx.is_inexact_array))
    loaded = load_checkpoint(
        ckpt_dir,
        model_template=tmpl_model,
        opt_state_template=tmpl_opt,
        expected_config_hash=cfg.config_hash(),
    )
    assert loaded.meta == meta
    assert loaded.loader_state == {"shard": 2, "offset": 128}
    assert np.array_equal(np.asarray(loaded.model.weight), np.asarray(model.weight))
    assert bool(jnp.all(jax.random.key_data(loaded.prng_key) == jax.random.key_data(key)))

    with pytest.raises(ValueError, match="config_hash mismatch"):
        load_checkpoint(
            ckpt_dir,
            model_template=tmpl_model,
            opt_state_template=tmpl_opt,
            expected_config_hash="0000000000000000",
        )


@pytest.mark.eng
def test_prune_checkpoints_keeps_latest(tmp_path: Path) -> None:
    cfg = EngineConfig(d_model=16, n_heads=2, head_dim=8, compute_dtype="float32")
    key = make_prng_key(7)
    model = Linear(16, 16, key=key, dtype=jnp.float32)
    tx = build_optimizer(model, cfg.optim)
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    for step in (10, 20, 30, 40):
        meta = CheckpointMeta(step=step, config_hash=cfg.config_hash())
        save_checkpoint(
            tmp_path / f"ckpt_{step:04d}",
            model=model,
            opt_state=opt_state,
            prng_key=key,
            meta=meta,
        )

    removed = prune_checkpoints(tmp_path, keep_last=2)
    assert [p.name for p in removed] == ["ckpt_0010", "ckpt_0020"]
    remaining = sorted(p.name for p in tmp_path.iterdir())
    assert remaining == ["ckpt_0030", "ckpt_0040"]
