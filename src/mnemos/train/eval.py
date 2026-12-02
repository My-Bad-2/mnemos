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

import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING

import torch

from mnemos.data.loader import ByteWindowLoader
from mnemos.device import autocast_ctx, probe_device
from mnemos.kernels import fused_ce_z_loss
from mnemos.models.bigram import LN2, ByteBigram

if TYPE_CHECKING:
    from mnemos.data.loader import ShardCorpus
    from mnemos.models.mlp import ByteMLP

BIGRAM_MIN_REDUCTION_OVER_UNIGRAM: float = 0.15  # >= 15% lower BPB than unigram entropy
MLP_MIN_REDUCTION_OVER_BIGRAM: float = 0.10  # >= 10% lower BPB than bigram


@dataclass(frozen=True, slots=True)
class EvalResult:
    """Canonical bits-per-byte evaluation result for a model on a held-out split."""

    model_name: str
    split: str
    bpb: float
    ce_nats: float
    num_bytes: int
    elapsed_s: float
    bytes_per_sec: float


@dataclass(frozen=True, slots=True)
class Phase1GateReport:
    """Full held-out BPB comparison and gate pass/fail report."""

    split: str
    num_bytes: int
    unigram_bpb: float
    bigram_bpb: float
    mlp_bpb: float
    bigram_reduction_pct: float
    mlp_reduction_pct: float
    bigram_gate_passed: bool
    mlp_gate_passed: bool

    @property
    def passed(self) -> bool:
        return self.bigram_gate_passed and self.mlp_gate_passed

    def to_dict(self) -> dict[str, object]:
        out = asdict(self)
        out["passed"] = self.passed
        return out


def evaluate_unigram_bpb(corpus: ShardCorpus) -> EvalResult:
    """Compute exact empirical unigram Shannon entropy (BPB) over `corpus`."""
    t0 = time.perf_counter()
    bpb, num_bytes = ByteBigram.unigram_entropy_corpus(corpus)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return EvalResult(
        model_name="unigram",
        split=corpus.split,
        bpb=bpb,
        ce_nats=bpb * LN2,
        num_bytes=num_bytes,
        elapsed_s=elapsed,
        bytes_per_sec=num_bytes / elapsed,
    )


def evaluate_bigram_bpb(bigram: ByteBigram, corpus: ShardCorpus) -> EvalResult:
    """Compute exact held-out bigram BPB across all shards of `corpus`."""
    t0 = time.perf_counter()
    bpb, num_bytes = bigram.evaluate_corpus_bpb(corpus)
    elapsed = max(time.perf_counter() - t0, 1e-9)
    return EvalResult(
        model_name="byte_bigram",
        split=corpus.split,
        bpb=bpb,
        ce_nats=bpb * LN2,
        num_bytes=num_bytes,
        elapsed_s=elapsed,
        bytes_per_sec=num_bytes / elapsed,
    )


@torch.inference_mode()
def evaluate_mlp_bpb(
    model: ByteMLP,
    corpus: ShardCorpus,
    *,
    batch_size: int = 1024,
    device: torch.device | str = "cuda",
    max_bytes: int | None = None,
    use_autocast: bool = False,
) -> EvalResult:
    """Compute exact byte-weighted BPB for `ByteMLP` over `corpus` (handles uneven tail batches).

    Accumulates summed cross-entropy on-device (single host sync at exit) and restores
    `model.training` cleanly.
    """
    if max_bytes is not None and max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1 when specified, got {max_bytes}.")

    dev = torch.device(device)
    amp_spec = probe_device(dev) if use_autocast else None
    was_training = model.training
    model.eval()

    eval_stride = 1
    if max_bytes is not None:
        num_windows = max(1, corpus.total_bytes - model.config.context_len)
        if max_bytes < num_windows:
            eval_stride = max(1, num_windows // max_bytes)

    loader = ByteWindowLoader(
        corpus,
        batch_size=batch_size,
        context_len=model.config.context_len,
        shuffle=False,
        stride=eval_stride,
        loop=False,
        drop_last=False,
        device=dev,
    )

    acc_dtype = torch.float64
    total_nats_t = torch.zeros((), device=dev, dtype=acc_dtype)
    total_bytes = 0
    t0 = time.perf_counter()
    try:
        for batch in loader:
            context = batch.context
            target = batch.target
            count = batch.num_bytes

            if max_bytes is not None and (total_bytes + count) > max_bytes:
                keep = max_bytes - total_bytes
                if keep <= 0:
                    break
                context = context[:keep]
                target = target[:keep]
                count = keep

            ctx = autocast_ctx(amp_spec) if amp_spec is not None else nullcontext()
            with ctx:
                logits = model(context)
            wt_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
            ones = torch.ones((count,), device=dev, dtype=wt_dtype)
            _, _, per_tok_ce = fused_ce_z_loss(logits, target.to(torch.long), ones)
            total_nats_t = total_nats_t + per_tok_ce.to(acc_dtype).sum()
            total_bytes += count

            if max_bytes is not None and total_bytes >= max_bytes:
                break
    finally:
        model.train(was_training)

    if total_bytes == 0:
        raise ValueError(f"Evaluated 0 bytes on split '{corpus.split}'.")

    total_nats = float(total_nats_t.item())
    elapsed = max(time.perf_counter() - t0, 1e-9)
    ce_nats = total_nats / total_bytes
    bpb = ce_nats / LN2
    return EvalResult(
        model_name="byte_mlp",
        split=corpus.split,
        bpb=bpb,
        ce_nats=ce_nats,
        num_bytes=total_bytes,
        elapsed_s=elapsed,
        bytes_per_sec=total_bytes / elapsed,
    )


def evaluate_phase1_gate(
    bigram: ByteBigram,
    mlp: ByteMLP,
    corpus: ShardCorpus,
    *,
    batch_size: int = 1024,
    device: torch.device | str = "cuda",
    max_bytes: int | None = None,
    use_autocast: bool = False,
) -> Phase1GateReport:
    """Evaluate Unigram, Model A (ByteBigram), and Model B (ByteMLP) against Plan §7.8 gates."""
    uni = evaluate_unigram_bpb(corpus)
    big = evaluate_bigram_bpb(bigram, corpus)
    mlp_res = evaluate_mlp_bpb(
        mlp,
        corpus,
        batch_size=batch_size,
        device=device,
        max_bytes=max_bytes,
        use_autocast=use_autocast,
    )

    bigram_red = ((uni.bpb - big.bpb) / uni.bpb) if uni.bpb > 0.0 else 0.0
    mlp_red = ((big.bpb - mlp_res.bpb) / big.bpb) if big.bpb > 0.0 else 0.0
    return Phase1GateReport(
        split=corpus.split,
        num_bytes=mlp_res.num_bytes,
        unigram_bpb=uni.bpb,
        bigram_bpb=big.bpb,
        mlp_bpb=mlp_res.bpb,
        bigram_reduction_pct=bigram_red * 100.0,
        mlp_reduction_pct=mlp_red * 100.0,
        bigram_gate_passed=bigram_red >= BIGRAM_MIN_REDUCTION_OVER_UNIGRAM,
        mlp_gate_passed=mlp_red >= MLP_MIN_REDUCTION_OVER_BIGRAM,
    )
