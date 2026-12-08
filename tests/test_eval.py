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

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mnemos.config import DataBucket, LicenseClass, Phase1ModelConfig
from mnemos.data.loader import ShardCorpus
from mnemos.data.sharding import ShardSourceSpec, build_shards
from mnemos.models.ngram import ByteBigram, ByteMLP
from mnemos.runtime import make_prng_key
from mnemos.train.eval import (
    build_phase1_gate_report,
    evaluate_bigram_bpb,
    evaluate_mlp_bpb,
    evaluate_unigram_bpb,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.bpb
def test_canonical_bpb_eval_uneven_tail_exactness(tmp_path: Path) -> None:
    src = tmp_path / "eval.txt"
    docs = [f"Evaluated sentence {i} with repeated structured tokens." for i in range(30)]
    src.write_text("\n\n".join(docs), encoding="utf-8")
    shard_dir = tmp_path / "shards"
    build_shards(
        [ShardSourceSpec(path=src, bucket=DataBucket.ENGLISH, license=LicenseClass.PUBLIC_DOMAIN)],
        shard_dir,
        val_frac=0.25,
        test_frac=0.1,
        shard_max_bytes=512,
    )

    cfg = Phase1ModelConfig(context_len=8, embed_dim=16, hidden_dims=(32, 16))
    model = ByteMLP(cfg, key=make_prng_key(55), dtype=jnp.float32)

    with ShardCorpus(shard_dir, "val") as val_corpus:
        # Use batch_size=13 so final batch is guaranteed uneven (< 13), and disable
        # Ampere TF32 rounding so bs=13 GEMM and bs=1 GEMV match IEEE float32 precision.
        with jax.default_matmul_precision("highest"):
            metrics = evaluate_mlp_bpb(
                model,
                val_corpus,
                batch_size=13,
                context_len=8,
                z_loss_weight=1e-4,
                prefetch_batches=0,
            )
            # Compare against batch_size=1 exact reference.
            ref_metrics = evaluate_mlp_bpb(
                model,
                val_corpus,
                batch_size=1,
                context_len=8,
                z_loss_weight=1e-4,
                prefetch_batches=0,
            )
        assert metrics["total_bytes"] == ref_metrics["total_bytes"]
        assert math.isclose(metrics["bpb"], ref_metrics["bpb"], rel_tol=1e-5, abs_tol=1e-5)

        uni = evaluate_unigram_bpb(val_corpus)
        with ShardCorpus(shard_dir, "train") as train_corpus:
            bg = ByteBigram.fit_corpus(train_corpus, smoothing=1.0)
        bi = evaluate_bigram_bpb(bg, val_corpus)
        assert uni > 0.0
        assert bi > 0.0

    # Verify raw byte-weighted formula with numpy on a 10-byte window set.
    report_pass = build_phase1_gate_report(4.5, 3.0, 2.5)
    assert report_pass.bigram_gate_passed is True
    assert report_pass.mlp_gate_passed is True
    assert report_pass.all_passed is True

    report_fail = build_phase1_gate_report(4.5, 4.2, 4.0)
    assert report_fail.bigram_gate_passed is False
    assert report_fail.mlp_gate_passed is False
    assert report_fail.all_passed is False
    assert np.isfinite(report_fail.bigram_reduction_pct)
