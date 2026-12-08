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

from functools import partial

import jax
import jax.numpy as jnp
from pydantic import BaseModel, ConfigDict, Field


class SamplingConfig(BaseModel):
    """Decoding hyperparameters for streaming byte generation."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    temperature: float = Field(default=0.8, ge=0.0, le=10.0)
    top_k: int = Field(default=0, ge=0)
    top_p: float = Field(default=0.95, gt=0.0, le=1.0)
    min_p: float = Field(default=0.0, ge=0.0, le=1.0)
    repetition_penalty: float = Field(default=1.0, ge=1.0, le=10.0)


def _sample_next_byte_impl(
    logits_1d: jax.Array,
    key: jax.Array,
    *,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    allowed_mask: jax.Array | None = None,
    recent_bytes: jax.Array | None = None,
    recent_valid: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Unjitted core sampling transform shared by ``sample_next_byte`` and fused adapters."""
    vocab_size = logits_1d.shape[0]
    logits = logits_1d.astype(jnp.float32)

    if repetition_penalty > 1.0 and recent_bytes is not None and recent_valid is not None:
        safe_idx = jnp.clip(recent_bytes.astype(jnp.int32), 0, vocab_size - 1)
        seen_vec = jnp.zeros((vocab_size,), dtype=jnp.bool_)
        seen_vec = seen_vec.at[safe_idx].max(recent_valid.astype(jnp.bool_))
        pen = jnp.asarray(repetition_penalty, dtype=jnp.float32)
        penalized = jnp.where(logits > 0.0, logits / pen, logits * pen)
        logits = jnp.where(seen_vec, penalized, logits)

    if allowed_mask is not None:
        logits = jnp.where(
            allowed_mask.astype(jnp.bool_), logits, jnp.asarray(-jnp.inf, dtype=jnp.float32)
        )

    next_key, subkey = jax.random.split(key)

    if temperature <= 0.0:
        return jnp.argmax(logits).astype(jnp.int32), next_key

    scaled = logits / jnp.asarray(temperature, dtype=jnp.float32)

    if 0 < top_k < vocab_size:
        top_vals, _ = jax.lax.top_k(scaled, top_k)
        kth = top_vals[-1]
        scaled = jnp.where(scaled >= kth, scaled, jnp.asarray(-jnp.inf, dtype=jnp.float32))

    if min_p > 0.0:
        probs = jax.nn.softmax(scaled)
        max_p = jnp.max(probs)
        thresh = jnp.asarray(min_p, dtype=jnp.float32) * max_p
        top_idx = jnp.argmax(scaled)
        keep_min_p = (probs >= thresh) | (jnp.arange(vocab_size) == top_idx)
        scaled = jnp.where(keep_min_p, scaled, jnp.asarray(-jnp.inf, dtype=jnp.float32))

    if 0.0 < top_p < 1.0:
        order = jnp.argsort(-scaled)
        sorted_logits = scaled[order]
        sorted_probs = jax.nn.softmax(sorted_logits)
        cum_probs = jnp.cumsum(sorted_probs)
        keep_sorted = (cum_probs - sorted_probs) < jnp.asarray(top_p, dtype=jnp.float32)
        keep_sorted = keep_sorted.at[0].set(True)
        keep_mask = jnp.zeros((vocab_size,), dtype=jnp.bool_).at[order].set(keep_sorted)
        scaled = jnp.where(keep_mask, scaled, jnp.asarray(-jnp.inf, dtype=jnp.float32))

    sampled = jax.random.categorical(subkey, scaled).astype(jnp.int32)
    return sampled, next_key


@partial(jax.jit, static_argnames=("temperature", "top_k", "top_p", "min_p", "repetition_penalty"))
def sample_next_byte(
    logits_1d: jax.Array,
    key: jax.Array,
    *,
    temperature: float = 0.8,
    top_k: int = 0,
    top_p: float = 0.95,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    allowed_mask: jax.Array | None = None,
    recent_bytes: jax.Array | None = None,
    recent_valid: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Sample one next token ID from 1-D ``logits`` on-device with zero host syncs."""
    return _sample_next_byte_impl(
        logits_1d,
        key,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        min_p=min_p,
        repetition_penalty=repetition_penalty,
        allowed_mask=allowed_mask,
        recent_bytes=recent_bytes,
        recent_valid=recent_valid,
    )
