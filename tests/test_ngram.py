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

from pathlib import Path

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import optax
import pytest

from mnemos.config import (
    DataBucket,
    LicenseClass,
    Phase1ModelConfig,
    Phase1TrainConfig,
)
from mnemos.data.loader import ShardCorpus
from mnemos.data.sharding import ShardSourceSpec, build_shards
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.runtime import make_prng_key, split_key


@pytest.mark.bpb
def test_phase1_config_and_exact_param_count() -> None:
    cfg = Phase1TrainConfig.from_json(Path("configs/phase1.json"))
    assert cfg.model.expected_mlp_params == 1_181_952
    assert cfg.window_bytes == 9
    assert len(cfg.config_hash()) == 16

    model = ByteMLP(cfg.model, key=make_prng_key(cfg.seed), dtype=jnp.bfloat16)
    assert model.param_count() == cfg.model.expected_mlp_params == 1_181_952

    reinit = model.reset_parameters(key=make_prng_key(cfg.seed + 1))
    assert reinit.param_count() == model.param_count()
    assert not np.array_equal(np.asarray(reinit.embed_table), np.asarray(model.embed_table))

    sample_ctx = jax.random.randint(make_prng_key(7), (16, 8), 32, 127, dtype=jnp.int32)
    sample_tgt = jax.random.randint(make_prng_key(8), (16,), 32, 127, dtype=jnp.int32)
    _, _, z_loss, _ = model.compute_loss(sample_ctx, sample_tgt, z_loss_weight=cfg.z_loss_weight)
    assert float(z_loss) < 0.5


@pytest.mark.bpb
@pytest.mark.parametrize("activation", ["swiglu", "gelu"])
def test_byte_mlp_gradcheck_f64(activation: str) -> None:
    small_cfg = Phase1ModelConfig(
        vocab_size=256,
        context_len=4,
        embed_dim=8,
        hidden_dims=(16, 16),
        activation=activation,  # type: ignore[arg-type]
        use_pos_embed=True,
        use_rms_norm=True,
        use_residual=True,
        use_bias=True,
    )
    with jax.enable_x64():
        model = ByteMLP(small_cfg, key=make_prng_key(12), dtype=jnp.float64)
        assert model.param_count() == small_cfg.expected_mlp_params
        ctx = jnp.array([[65, 66, 67, 68], [97, 98, 99, 100]], dtype=jnp.int32)
        tgt = jnp.array([69, 101], dtype=jnp.int32)
        params, static = eqx.partition(model, eqx.is_inexact_array)

        def _loss_wrt_params(p: ByteMLP) -> jax.Array:
            m = eqx.combine(p, static)
            total_loss, _, _, _ = m.compute_loss(ctx, tgt, z_loss_weight=1e-3)
            return total_loss

        jax.test_util.check_grads(
            _loss_wrt_params,
            (params,),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
            eps=1e-6,
        )


@pytest.mark.bpb
def test_byte_bigram_fit_cross_shard_and_safetensors(tmp_path: Path) -> None:
    src = tmp_path / "bi.txt"
    docs = [f"abracadabra pattern {i} abracadabra!" for i in range(60)]
    src.write_text("\n\n".join(docs), encoding="utf-8")
    shard_dir = tmp_path / "shards"
    build_shards(
        [ShardSourceSpec(path=src, bucket=DataBucket.ENGLISH, license=LicenseClass.PUBLIC_DOMAIN)],
        shard_dir,
        val_frac=0.1,
        test_frac=0.1,
        shard_max_bytes=200,
    )
    with ShardCorpus(shard_dir, "train") as corpus:
        bg_small = ByteBigram.fit_corpus(corpus, smoothing=1.0, chunk_bytes=64)
        bg_large = ByteBigram.fit_corpus(corpus, smoothing=1.0, chunk_bytes=1_000_000)
        assert np.array_equal(bg_small.counts, bg_large.counts)
        assert np.array_equal(bg_small.unigram_counts, bg_large.unigram_counts)

        ckpt = tmp_path / "bigram.safetensors"
        bg_small.save(ckpt)
        loaded = ByteBigram.load(ckpt)
        assert np.array_equal(loaded.counts, bg_small.counts)
        assert loaded.smoothing == bg_small.smoothing
        assert loaded.evaluate_corpus_bpb(corpus) < ByteBigram.unigram_entropy_corpus(corpus)


@pytest.mark.bpb
def test_gate1_single_batch_overfit_under_01_bpb() -> None:
    cfg = Phase1ModelConfig()
    k_model, k_batch = split_key(make_prng_key(42), 2)
    model = ByteMLP(cfg, key=k_model, dtype=jnp.bfloat16)
    batch = jax.random.randint(k_batch, (256, 9), minval=32, maxval=127, dtype=jnp.uint8)

    tx = optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.adamw(learning_rate=3e-3, b1=0.9, b2=0.95, weight_decay=0.0),
    )
    opt_state = tx.init(eqx.filter(model, eqx.is_inexact_array))

    @eqx.filter_jit(donate="all-except-first")
    def _step(
        b: jax.Array,
        mod: ByteMLP,
        state: optax.OptState,
    ) -> tuple[ByteMLP, optax.OptState, jax.Array]:
        ctx = b[:, :-1].astype(jnp.int32)
        tgt = b[:, -1].astype(jnp.int32)

        def _loss_fn(m: ByteMLP) -> tuple[jax.Array, jax.Array]:
            total_loss, _, _, bpb = m.compute_loss(ctx, tgt, z_loss_weight=1e-4)
            return total_loss, bpb

        (_, bpb_val), grads = eqx.filter_value_and_grad(_loss_fn, has_aux=True)(mod)
        updates, next_state = tx.update(grads, state, eqx.filter(mod, eqx.is_inexact_array))
        return eqx.apply_updates(mod, updates), next_state, bpb_val

    cur_bpb = 999.0
    for step_idx in range(500):
        model, opt_state, bpb_arr = _step(batch, model, opt_state)
        if (step_idx + 1) % 50 == 0:
            cur_bpb = float(bpb_arr)
            if cur_bpb < 0.1:
                break

    assert cur_bpb < 0.1
