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
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
from pydantic import BaseModel, ConfigDict

from mnemos.data.loader import ByteWindowLoader
from mnemos.models.ngram import ByteBigram

if TYPE_CHECKING:
    from mnemos.data.loader import ShardCorpus
    from mnemos.models.ngram import ByteMLP


class Phase1GateReport(BaseModel):
    """Plan 7.8 quantitative verification report for Phase 1 baselines."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    unigram_bpb: float
    bigram_bpb: float
    mlp_bpb: float
    bigram_reduction_pct: float
    mlp_reduction_pct: float
    bigram_gate_passed: bool
    mlp_gate_passed: bool
    all_passed: bool


def evaluate_unigram_bpb(
    corpus: ShardCorpus,
    *,
    vocab_size: int = 256,
    max_bytes: int | None = None,
) -> float:
    """Evaluate empirical ``float64`` Shannon unigram entropy (bits/byte)."""
    return ByteBigram.unigram_entropy_corpus(
        corpus,
        vocab_size=vocab_size,
        max_bytes=max_bytes,
    )


def evaluate_bigram_bpb(
    bigram: ByteBigram,
    corpus: ShardCorpus,
    *,
    max_bytes: int | None = None,
) -> float:
    """Evaluate exact ``float64`` byte-weighted bigram BPB."""
    return bigram.evaluate_corpus_bpb(corpus, max_bytes=max_bytes)


def evaluate_mlp_bpb(
    model: ByteMLP,
    corpus: ShardCorpus,
    *,
    batch_size: int = 256,
    context_len: int = 8,
    z_loss_weight: float = 1e-4,
    max_bytes: int | None = None,
    prefetch_batches: int = 0,
) -> dict[str, float]:
    """Evaluate exact ``float64`` byte-weighted ``ByteMLP`` BPB over ``corpus``."""
    loader = ByteWindowLoader(
        corpus,
        batch_size=batch_size,
        context_len=context_len,
        shuffle=False,
        prefetch_batches=prefetch_batches,
        max_bytes=max_bytes,
    )

    @eqx.filter_jit
    def _eval_batch(
        batch_u8: jax.Array,
        mask_f32: jax.Array,
        mod: ByteMLP,
    ) -> tuple[jax.Array, jax.Array]:
        ctx = batch_u8[:, :-1].astype(jnp.int32)
        tgt = batch_u8[:, -1].astype(jnp.int32)
        _, ce_loss, z_loss, _ = mod.compute_loss(
            ctx,
            tgt,
            z_loss_weight=z_loss_weight,
            mask=mask_f32,
        )
        valid_sum = jnp.sum(mask_f32)
        return ce_loss * valid_sum, z_loss * valid_sum

    full_mask = jnp.ones((batch_size,), dtype=jnp.float32)
    idx_vec = jnp.arange(batch_size, dtype=jnp.int32)
    total_ce_nats = 0.0
    total_z_sum = 0.0
    total_tokens = 0
    sync_group = 32
    pending_ce = jnp.asarray(0.0, dtype=jnp.float32)
    pending_z = jnp.asarray(0.0, dtype=jnp.float32)
    pending_count = 0

    for batch_u8, valid_count in loader.iter_batches():
        mask = full_mask if valid_count == batch_size else (idx_vec < valid_count).astype(jnp.float32)
        ce_sum, z_sum = _eval_batch(batch_u8, mask, model)
        pending_ce = pending_ce + ce_sum
        pending_z = pending_z + z_sum
        pending_count += 1
        total_tokens += valid_count
        if pending_count >= sync_group:
            total_ce_nats += float(pending_ce)
            total_z_sum += float(pending_z)
            pending_ce = jnp.asarray(0.0, dtype=jnp.float32)
            pending_z = jnp.asarray(0.0, dtype=jnp.float32)
            pending_count = 0

    if pending_count > 0:
        total_ce_nats += float(pending_ce)
        total_z_sum += float(pending_z)

    if total_tokens == 0:
        raise ValueError("No evaluation windows produced from corpus.")

    ce_mean = total_ce_nats / float(total_tokens)
    return {
        "bpb": ce_mean / math.log(2.0),
        "ce_loss": ce_mean,
        "z_loss": total_z_sum / float(total_tokens),
        "total_bytes": float(total_tokens),
    }


def build_phase1_gate_report(
    unigram_bpb: float,
    bigram_bpb: float,
    mlp_bpb: float,
) -> Phase1GateReport:
    """Compute Phase 1 gate reductions (Bigram >= 15% below unigram; MLP >= 10% below Bigram)."""
    bigram_red = 100.0 * (unigram_bpb - bigram_bpb) / max(unigram_bpb, 1e-12)
    mlp_red = 100.0 * (bigram_bpb - mlp_bpb) / max(bigram_bpb, 1e-12)
    bigram_ok = bigram_red >= 15.0
    mlp_ok = mlp_red >= 10.0
    return Phase1GateReport(
        unigram_bpb=unigram_bpb,
        bigram_bpb=bigram_bpb,
        mlp_bpb=mlp_bpb,
        bigram_reduction_pct=bigram_red,
        mlp_reduction_pct=mlp_red,
        bigram_gate_passed=bigram_ok,
        mlp_gate_passed=mlp_ok,
        all_passed=bigram_ok and mlp_ok,
    )
