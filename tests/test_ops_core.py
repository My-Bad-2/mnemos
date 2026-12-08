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

import jax
import jax.numpy as jnp
import jax.test_util
import numpy as np
import pytest

from mnemos.config import VOCAB_SIZE, ModeFlag, SourceTag, SpecialByte
from mnemos.kernels.norms import add_rms_norm, qk_norm, rms_norm
from mnemos.ops.losses import byte_cross_entropy_with_z_loss


@pytest.mark.eng
def test_norms_preserve_dtype_and_gradcheck_f64() -> None:
    key = jax.random.key(11)
    x_bf16 = jax.random.normal(key, (2, 8, 16), dtype=jnp.bfloat16)
    w_bf16 = jnp.ones((16,), dtype=jnp.bfloat16)
    y_bf16 = rms_norm(x_bf16, w_bf16, eps=1e-6)
    assert y_bf16.dtype == jnp.bfloat16
    assert not bool(jnp.any(jnp.isnan(y_bf16)))

    with jax.enable_x64():
        k1, k2, k3 = jax.random.split(key, 3)
        x = jax.random.normal(k1, (2, 5, 8), dtype=jnp.float64)
        res = jax.random.normal(k2, (2, 5, 8), dtype=jnp.float64)
        w = jax.random.normal(k3, (8,), dtype=jnp.float64) + 1.0

        jax.test_util.check_grads(
            lambda a, wt: rms_norm(a, wt, eps=1e-6),
            (x, w),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
        )
        jax.test_util.check_grads(
            lambda a, r, wt: add_rms_norm(a, r, wt, eps=1e-6)[0],
            (x, res, w),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
        )
        jax.test_util.check_grads(
            lambda q, k: qk_norm(q, k, eps=1e-6)[0],
            (x, res),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.eng
def test_loss_gradcheck_f64_and_mtp() -> None:
    with jax.enable_x64():
        k1, k2, k3 = jax.random.split(jax.random.key(22), 3)
        logits = jax.random.normal(k1, (2, 6, 16), dtype=jnp.float64)
        mtp1 = jax.random.normal(k2, (2, 6, 16), dtype=jnp.float64)
        mtp2 = jax.random.normal(k3, (2, 6, 16), dtype=jnp.float64)
        targets = jnp.array(
            [[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 258]],
            dtype=jnp.int32,
        )
        tags = jnp.full((2, 6), int(SourceTag.DOCUMENT), dtype=jnp.int32)

        def _loss_fn(lg: jax.Array, m1: jax.Array, m2: jax.Array) -> jax.Array:
            return byte_cross_entropy_with_z_loss(
                lg,
                targets,
                source_tags=tags,
                mode=ModeFlag.FACTUAL,
                z_loss_weight=1e-3,
                ignore_index=258,
                mtp_logits=(m1, m2),
                mtp_weight=0.1,
            ).total_loss

        jax.test_util.check_grads(
            _loss_fn,
            (logits, mtp1, mtp2),
            order=1,
            modes=("rev",),
            atol=1e-6,
            rtol=1e-6,
        )


@pytest.mark.halu
def test_halu_source_tag_exact_zero_gradients() -> None:
    logits = jax.random.normal(jax.random.key(77), (1, 8, VOCAB_SIZE), dtype=jnp.float32)
    targets = jnp.array([[65, 66, 67, 68, 69, 70, 71, int(SpecialByte.PAD)]], dtype=jnp.int32)
    tags = jnp.array(
        [
            [
                int(SourceTag.DOCUMENT),
                int(SourceTag.OWN_OUTPUT),
                int(SourceTag.UNKNOWN),
                int(SourceTag.IMAGINED),
                int(SourceTag.USER),
                int(SourceTag.TOOL),
                int(SourceTag.VERIFIED),
                int(SourceTag.TEACHER),
            ]
        ],
        dtype=jnp.int32,
    )

    def _factual_loss(lg: jax.Array) -> jax.Array:
        return byte_cross_entropy_with_z_loss(
            lg,
            targets,
            source_tags=tags,
            mode=ModeFlag.FACTUAL,
            z_loss_weight=1e-4,
        ).total_loss

    grad_factual = np.asarray(jax.grad(_factual_loss)(logits))[0]
    assert np.all(grad_factual[1] == 0.0)
    assert np.all(grad_factual[2] == 0.0)
    assert np.all(grad_factual[3] == 0.0)
    assert np.all(grad_factual[7] == 0.0)
    assert np.any(grad_factual[0] != 0.0)
    assert np.any(grad_factual[4] != 0.0)

    def _creative_loss(lg: jax.Array) -> jax.Array:
        return byte_cross_entropy_with_z_loss(
            lg,
            targets,
            source_tags=tags,
            mode=ModeFlag.CREATIVE,
            z_loss_weight=1e-4,
        ).total_loss

    grad_creative = np.asarray(jax.grad(_creative_loss)(logits))[0]
    assert np.all(grad_creative[1] == 0.0)
    assert np.all(grad_creative[2] == 0.0)
    assert np.any(grad_creative[3] != 0.0)
    assert np.all(grad_creative[7] == 0.0)
