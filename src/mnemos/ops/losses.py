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
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp

from mnemos.config.constants import ModeFlag, SpecialByte, source_loss_weights
from mnemos.kernels.loss import fused_ce_z_loss

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mnemos.config.engine import KernelBackend


class LossOutput(NamedTuple):
    """Structured scalar loss breakdown returned by ``byte_cross_entropy_with_z_loss``."""

    total_loss: jax.Array
    ce_loss: jax.Array
    z_loss: jax.Array
    mtp_loss: jax.Array
    valid_tokens: jax.Array
    bits_per_byte: jax.Array


def _mode_tag_lut(acc_dtype: jnp.dtype) -> jax.Array:
    factual = source_loss_weights(ModeFlag.FACTUAL)
    creative = source_loss_weights(ModeFlag.CREATIVE)
    return jnp.asarray([factual, creative], dtype=acc_dtype)


def _token_weights(
    targets: jax.Array,
    source_tags: jax.Array | None,
    mode: ModeFlag | int | jax.Array,
    ignore_index: int,
    acc_dtype: jnp.dtype,
    extra_valid: jax.Array | None = None,
) -> jax.Array:
    valid_target = targets != ignore_index
    if extra_valid is not None:
        valid_target = valid_target & extra_valid
    if source_tags is None:
        return valid_target.astype(acc_dtype)
    lut = _mode_tag_lut(acc_dtype)
    mode_idx = jnp.asarray(mode, dtype=jnp.int32)
    tag_idx = jnp.clip(source_tags.astype(jnp.int32), 0, lut.shape[1] - 1)
    tag_weight = lut[mode_idx, tag_idx]
    return jnp.where(valid_target, tag_weight, jnp.asarray(0.0, dtype=acc_dtype))


def byte_cross_entropy_with_z_loss(
    logits: jax.Array,
    targets: jax.Array,
    *,
    source_tags: jax.Array | None = None,
    mode: ModeFlag | int | jax.Array = ModeFlag.FACTUAL,
    z_loss_weight: float = 1e-4,
    ignore_index: int = int(SpecialByte.PAD),
    ignore_bos: bool = False,
    reset_mask: jax.Array | None = None,
    mtp_logits: Sequence[jax.Array] | None = None,
    mtp_weight: float = 0.1,
    backend: KernelBackend = "auto",
) -> LossOutput:
    """Compute source-masked byte cross-entropy, z-loss, and document-isolated MTP loss."""
    acc_dtype = (
        jnp.dtype(jnp.float64) if logits.dtype == jnp.float64 else jnp.dtype(jnp.float32)
    )
    z_w = jnp.asarray(z_loss_weight, dtype=acc_dtype)

    extra_valid: jax.Array | None = None
    if ignore_bos:
        extra_valid = targets != int(SpecialByte.BOS)

    tok_w = _token_weights(
        targets,
        source_tags,
        mode,
        ignore_index,
        acc_dtype,
        extra_valid=extra_valid,
    )
    ce_loss, z_loss, valid_tokens = fused_ce_z_loss(
        logits,
        targets,
        tok_w,
        z_loss_weight=z_loss_weight,
        backend=backend,
    )
    total_loss = ce_loss + z_w * z_loss

    seg_id: jax.Array | None = None
    if reset_mask is not None:
        doc_start = reset_mask.astype(jnp.bool_).at[..., 0].set(True)
        seg_id = jnp.cumsum(doc_start.astype(jnp.int32), axis=-1)

    mtp_loss = jnp.asarray(0.0, dtype=acc_dtype)
    if mtp_logits:
        seq_len = targets.shape[-1]
        mtp_terms: list[jax.Array] = []
        for offset, extra_logits in enumerate(mtp_logits, start=1):
            if offset >= seq_len:
                continue
            shifted_logits = extra_logits[..., :-offset, :]
            shifted_targets = targets[..., offset:]
            shifted_tags = None if source_tags is None else source_tags[..., offset:]
            shifted_valid: jax.Array | None = None
            if ignore_bos:
                shifted_valid = shifted_targets != int(SpecialByte.BOS)
            if seg_id is not None:
                same_doc = seg_id[..., :-offset] == seg_id[..., offset:]
                shifted_valid = same_doc if shifted_valid is None else (shifted_valid & same_doc)
            m_tok_w = _token_weights(
                shifted_targets,
                shifted_tags,
                mode,
                ignore_index,
                acc_dtype,
                extra_valid=shifted_valid,
            )
            m_ce, m_z, _ = fused_ce_z_loss(
                shifted_logits,
                shifted_targets,
                m_tok_w,
                z_loss_weight=z_loss_weight,
                backend=backend,
            )
            mtp_terms.append(m_ce + z_w * m_z)
        if mtp_terms:
            mtp_loss = jnp.mean(jnp.stack(mtp_terms))
            total_loss = total_loss + jnp.asarray(mtp_weight, dtype=acc_dtype) * mtp_loss

    bits_per_byte = ce_loss / jnp.asarray(math.log(2.0), dtype=acc_dtype)
    return LossOutput(
        total_loss=total_loss,
        ce_loss=ce_loss,
        z_loss=z_loss,
        mtp_loss=mtp_loss,
        valid_tokens=valid_tokens,
        bits_per_byte=bits_per_byte,
    )
