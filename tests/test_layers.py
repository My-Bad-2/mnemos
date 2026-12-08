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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.config import VOCAB_SIZE, ModeFlag, SourceTag, SpecialByte, UTF8Role
from mnemos.nn.layers import (
    ByteEmbedding,
    Linear,
    NGramCache,
    SwiGLU,
    build_utf8_role_lut,
    utf8_roles,
)


@pytest.mark.eng
def test_utf8_role_lut_rfc3629() -> None:
    lut = np.asarray(build_utf8_role_lut())
    assert lut.shape == (VOCAB_SIZE,)
    assert lut[0x00] == UTF8Role.ASCII
    assert lut[0x7F] == UTF8Role.ASCII
    assert lut[0x80] == UTF8Role.CONTINUATION
    assert lut[0xBF] == UTF8Role.CONTINUATION
    assert lut[0xC0] == UTF8Role.INVALID
    assert lut[0xC1] == UTF8Role.INVALID
    assert lut[0xC2] == UTF8Role.LEAD_2
    assert lut[0xDF] == UTF8Role.LEAD_2
    assert lut[0xE0] == UTF8Role.LEAD_3
    assert lut[0xEF] == UTF8Role.LEAD_3
    assert lut[0xF0] == UTF8Role.LEAD_4
    assert lut[0xF4] == UTF8Role.LEAD_4
    assert lut[0xF5] == UTF8Role.INVALID
    assert lut[0xFF] == UTF8Role.INVALID
    for sp in SpecialByte:
        assert lut[int(sp)] == UTF8Role.CONTROL

    sample = jnp.array([ord("A"), 0xC3, 0xA9, int(SpecialByte.BOS)], dtype=jnp.int32)
    roles = np.asarray(utf8_roles(sample))
    assert roles.tolist() == [
        UTF8Role.ASCII,
        UTF8Role.LEAD_2,
        UTF8Role.CONTINUATION,
        UTF8Role.CONTROL,
    ]


@pytest.mark.eng
def test_linear_and_swiglu_metadata_and_scaling() -> None:
    k1, k2 = jax.random.split(jax.random.key(88), 2)
    lin_base = Linear(32, 32, key=k1, use_muon=True, dtype=jnp.float32)
    lin_scaled = Linear(32, 32, key=k1, use_muon=False, residual_depth=8, dtype=jnp.float32)
    assert lin_base.use_muon is True
    assert lin_scaled.use_muon is False
    ratio = float(jnp.std(lin_base.weight) / jnp.std(lin_scaled.weight))
    assert math.isclose(ratio, math.sqrt(16.0), rel_tol=1e-4)

    lin_zero = Linear(16, 16, key=k1, zero_init=True, dtype=jnp.bfloat16)
    assert float(jnp.max(jnp.abs(lin_zero.weight))) == 0.0

    mlp = SwiGLU(16, 32, key=k2, residual_depth=2, dtype=jnp.bfloat16)
    assert mlp.gate_up.use_muon is True
    assert mlp.down.use_muon is True
    x = jax.random.normal(k2, (2, 5, 16), dtype=jnp.bfloat16)
    y = mlp(x)
    assert y.shape == (2, 5, 16)
    assert y.dtype == jnp.bfloat16


@pytest.mark.eng
def test_byte_embedding_bos_isolation_and_streaming_parity() -> None:
    emb = ByteEmbedding(
        d_model=24,
        key=jax.random.key(99),
        ngram_orders=(3, 4, 5, 6),
        ngram_buckets=1024,
        dtype=jnp.float32,
    )
    assert float(jnp.max(jnp.abs(emb.source_tag_table))) == 0.0
    assert float(jnp.max(jnp.abs(emb.mode_flag_table))) == 0.0

    seq = jnp.array(
        [
            [int(SpecialByte.BOS), 65, 66, 67, 68, int(SpecialByte.BOS), 65, 66, 67, 68],
            [int(SpecialByte.BOS), 90, 91, 92, 93, 94, int(SpecialByte.BOS), 65, 66, 67],
        ],
        dtype=jnp.int32,
    )
    tags = jnp.full_like(seq, int(SourceTag.DOCUMENT))

    full_out = emb(seq, source_tags=tags, mode=ModeFlag.FACTUAL)
    # Row 0 has identical BOS-prefixed sub-document at positions 0..4 and 5..9.
    assert np.array_equal(np.asarray(full_out[0, 0:5]), np.asarray(full_out[0, 5:10]))
    # Row 1 positions 6..9 match row 0 positions 0..3 despite completely different prefix.
    assert np.array_equal(np.asarray(full_out[1, 6:10]), np.asarray(full_out[0, 0:4]))

    cache = NGramCache.init(batch_size=2, max_n=6)
    steps: list[jax.Array] = []
    for t in range(seq.shape[1]):
        step_emb, cache = emb.call_with_cache(
            seq[:, t : t + 1],
            cache=cache,
            source_tags=tags[:, t : t + 1],
            mode=ModeFlag.FACTUAL,
        )
        steps.append(step_emb)
    stream_out = jnp.concatenate(steps, axis=1)
    assert np.array_equal(np.asarray(full_out), np.asarray(stream_out))
