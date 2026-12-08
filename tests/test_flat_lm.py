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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.config import (
    FlatModelConfig,
    FlatTrainConfig,
    ModeFlag,
    SourceTag,
    SpecialByte,
)
from mnemos.models import MnemosFlatLM


@pytest.mark.eng
@pytest.mark.bpb
def test_flat_config_and_exact_23m_param_counts() -> None:
    cfg_p3 = FlatTrainConfig.from_json(Path("configs/phase3.json"))
    cfg_p2 = FlatTrainConfig.from_json(Path("configs/phase2.json"))
    assert cfg_p3.model.block_pattern == "FFFAFFFA"
    assert cfg_p2.model.block_pattern == "FFFFFFFF"

    m_p3 = MnemosFlatLM(cfg_p3.model, key=jax.random.key(0), dtype=jnp.bfloat16)
    m_p2 = MnemosFlatLM(cfg_p2.model, key=jax.random.key(0), dtype=jnp.bfloat16)
    assert m_p3.param_count() == cfg_p3.model.expected_total_params == 22_709_868
    assert m_p2.param_count() == cfg_p2.model.expected_total_params == 23_326_608
    assert cfg_p3.model.flops_per_byte(1024) > 0.0


@pytest.mark.eng
def test_flat_lm_o1_cache_streaming_parity_and_loss_masking() -> None:
    small_cfg = FlatModelConfig(
        d_model=64,
        n_layers=4,
        n_heads=2,
        head_dim=32,
        ffn_hidden=128,
        conv_kernel=4,
        chunk_size=16,
        window_size=8,
        block_pattern="FFAF",
        ngram_buckets=256,
        mtp_heads=2,
    )
    model = MnemosFlatLM(small_cfg, key=jax.random.key(42), dtype=jnp.float32)
    tokens = (
        jax.random.randint(jax.random.key(43), (1, 32), 32, 127, dtype=jnp.int32)
        .at[0, 0]
        .set(int(SpecialByte.BOS))
        .at[0, 19]
        .set(int(SpecialByte.BOS))
    )

    cache = model.init_cache(batch_size=1, state_dtype=jnp.float32)
    init_mem = cache.memory_bytes()
    with jax.default_matmul_precision("highest"):
        full_logits = model(tokens)
        step_outs: list[jax.Array] = []
        for t in range(tokens.shape[1]):
            lg_t, cache = model.call_with_cache(tokens[:, t : t + 1], cache=cache)
            assert cache is not None
            assert cache.memory_bytes() == init_mem
            step_outs.append(lg_t)
        stream_logits = jnp.concatenate(step_outs, axis=1)
        assert float(jnp.max(jnp.abs(full_logits - stream_logits))) < 2e-5

        prefill_cache = model.init_cache(batch_size=1, state_dtype=jnp.float32)
        lg_pre, prefill_cache = model.call_with_cache(
            tokens[:, :20], cache=prefill_cache, is_fresh_cache=True
        )
        assert prefill_cache is not None
        assert prefill_cache.memory_bytes() == init_mem
        tail_outs = []
        for t in range(20, 32):
            lg_t, prefill_cache = model.call_with_cache(tokens[:, t : t + 1], cache=prefill_cache)
            assert prefill_cache is not None
            tail_outs.append(lg_t)
        comb_logits = jnp.concatenate([lg_pre, *tail_outs], axis=1)
        assert float(jnp.max(jnp.abs(full_logits - comb_logits))) < 2e-5

    # Verify SourceTag zero-masking and BOS/PAD masking + gradient checkpointing.
    ckpt_cfg = small_cfg.model_copy(update={"grad_checkpointing": True})
    ckpt_model = MnemosFlatLM(ckpt_cfg, key=jax.random.key(44), dtype=jnp.bfloat16)
    in_ids = jnp.array(
        [[int(SpecialByte.BOS), 65, 66, 67, int(SpecialByte.BOS), 68, 69, int(SpecialByte.PAD)]],
        dtype=jnp.int32,
    )
    tgt_ids = jnp.array(
        [[65, 66, 67, int(SpecialByte.BOS), 68, 69, int(SpecialByte.PAD), int(SpecialByte.PAD)]],
        dtype=jnp.int32,
    )
    tags = jnp.array(
        [[0, int(SourceTag.DOCUMENT), int(SourceTag.OWN_OUTPUT), 0, 0, int(SourceTag.IMAGINED), 0, 0]],
        dtype=jnp.int32,
    )
    loss_out = ckpt_model.compute_loss(in_ids, tgt_ids, source_tags=tags, mode=ModeFlag.FACTUAL)
    assert bool(jnp.isfinite(loss_out.total_loss))
    # Only positions 0 (target=65, DOC), 1 (target=66, DOC -> WAIT pos 1 tag=DOC, pos 2 tag=OWN_OUTPUT), 4 (target=68) -> valid < total.
    assert float(loss_out.valid_tokens) == 3.0
    bpb_bt, valid_bt = ckpt_model.per_position_bpb(in_ids, tgt_ids)
    assert bpb_bt.shape == (1, 8)
    assert np.array_equal(
        np.asarray(valid_bt[0]),
        np.array([True, True, True, False, True, True, False, False]),
    )
