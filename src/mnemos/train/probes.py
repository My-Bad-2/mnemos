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

import re
import time
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from mnemos.config import SpecialByte
from mnemos.data.sequence_loader import PackedSequenceLoader
from mnemos.device import autocast_ctx, probe_device
from mnemos.infer import ByteGenerator, GenerationConfig, MixerLMAdapter
from mnemos.kernels import fused_ce_z_loss
from mnemos.models.bigram import LN2
from mnemos.train.eval import EvalResult

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from torch import Tensor

    from mnemos.data.loader import ShardCorpus
    from mnemos.models.mixer_lm import MnemosMixerLM

PHASE2_MAX_ENGLISH_BPB: float = 1.60
PHASE2_MAX_CODE_BPB: float = 1.30
PHASE2_MIN_REDUCTION_OVER_P1: float = 0.25  # >= 25% lower English BPB than Phase 1
PHASE2_MIN_MEMORY_GAIN: float = 0.05  # >= 5% lower BPB on [512:1024] vs [0:128]
PHASE2_MIN_PARITY_1X: float = 0.95  # >= 95% accuracy at 1x training length
PHASE2_MIN_PARITY_4X: float = 0.85  # >= 85% accuracy at 4x training length
PHASE2_MIN_WORD_VALIDITY: float = 0.80  # >= 80% real dictionary words in 200-byte samples

_BOS_ID: int = int(SpecialByte.BOS)
_ZERO_BYTE: int = ord("0")
_ONE_BYTE: int = ord("1")
_WORD_RE = re.compile(r"^[A-Za-z][A-Za-z'-]*$")
_DICT_CANDIDATES: tuple[Path, ...] = (
    Path("/usr/share/dict/words"),
    Path("/usr/share/dict/american-english"),
    Path("/usr/share/dict/british-english"),
)


@dataclass(frozen=True, slots=True)
class MemoryUtilizationReport:
    """Phase 2 Memory-Use Gate: late-sequence BPB vs. early-prefix BPB."""

    early_range: tuple[int, int]
    late_range: tuple[int, int]
    early_bpb: float
    late_bpb: float
    reduction_pct: float
    num_sequences: int
    passed: bool


@dataclass(frozen=True, slots=True)
class ParityProbeReport:
    """Phase 2 STATE Gate: running binary parity accuracy at 1x and 4x training length."""

    acc_1x: float
    acc_4x: float
    len_1x: int
    len_4x: int
    num_sequences: int
    passed: bool


@dataclass(frozen=True, slots=True)
class SampleQualityReport:
    """Phase 2 Sane Output Gate: real dictionary-word share in 200-byte generated samples."""

    num_samples: int
    sample_bytes: int
    total_words: int
    valid_words: int
    validity_ratio: float
    samples: tuple[str, ...]
    passed: bool


@dataclass(frozen=True, slots=True)
class Phase2GateReport:
    """Complete MNEMOS Plan §7.8 Phase 2 Gate verification summary."""

    english_bpb: float
    code_bpb: float | None
    phase1_english_bpb: float | None
    reduction_over_p1_pct: float | None
    memory_report: MemoryUtilizationReport
    parity_report: ParityProbeReport | None
    sample_report: SampleQualityReport | None
    flops_per_byte: float
    eval_bytes_per_sec: float
    cache_bytes_per_stream: int
    english_gate_passed: bool
    code_gate_passed: bool
    beats_phase1_passed: bool
    memory_gate_passed: bool
    parity_gate_passed: bool
    sample_gate_passed: bool

    @property
    def passed(self) -> bool:
        return (
            self.english_gate_passed
            and self.code_gate_passed
            and self.beats_phase1_passed
            and self.memory_gate_passed
            and self.parity_gate_passed
            and self.sample_gate_passed
        )

    def to_dict(self) -> dict[str, object]:
        out = asdict(self)
        out["passed"] = self.passed
        return out


@lru_cache(maxsize=1)
def load_system_dictionary() -> frozenset[str]:
    """Load lowercase English words from `/usr/share/dict/words` if present."""
    for candidate in _DICT_CANDIDATES:
        if candidate.is_file():
            words = {
                line.strip().lower()
                for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            }
            if words:
                return frozenset(words)
    return frozenset()


@torch.inference_mode()
def evaluate_mixer_bpb(
    model: MnemosMixerLM,
    corpus: ShardCorpus,
    *,
    seq_len: int = 1024,
    batch_size: int = 32,
    device: torch.device | str = "cuda",
    max_bytes: int | None = None,
    use_autocast: bool = False,
    forward_fn: Callable[[Tensor, Tensor, Tensor | None, Tensor | None], Tensor] | None = None,
) -> EvalResult:
    """Compute exact byte-weighted BPB for `MnemosMixerLM` over `corpus` (excludes BOS targets)."""
    if max_bytes is not None and max_bytes < 1:
        raise ValueError(f"max_bytes must be >= 1 when specified, got {max_bytes}.")

    dev = torch.device(device)
    amp_spec = probe_device(dev) if use_autocast else None
    was_training = model.training
    model.eval()

    acc_dtype = torch.float64
    total_nats_t = torch.zeros((), device=dev, dtype=acc_dtype)
    total_bytes = 0
    t0 = time.perf_counter()

    with PackedSequenceLoader(
        corpus,
        batch_size=batch_size,
        seq_len=seq_len,
        shuffle=False,
        loop=False,
        drop_last=False,
        prefetch_batches=2,
        device=dev,
        chunk_size=model.config.chunk_size,
        stratified_max_bytes=max_bytes,
    ) as loader:
        try:
            for batch in loader:
                if batch.num_bytes == 0:
                    continue

                amp_ctx = autocast_ctx(amp_spec) if amp_spec is not None else nullcontext()
                with amp_ctx:
                    if forward_fn is not None and batch.input_ids.shape[0] == batch_size:
                        logits = forward_fn(
                            batch.input_ids,
                            batch.reset_mask,
                            batch.cu_seqlens,
                            batch.chunk_indices,
                        )
                    else:
                        logits = model(
                            batch.input_ids,
                            reset_mask=batch.reset_mask,
                            cu_seqlens=batch.cu_seqlens,
                            chunk_indices=batch.chunk_indices,
                            scan_mode="chunkwise",
                            return_cache=False,
                        )
                valid = batch.targets < _BOS_ID
                wt_dtype = torch.float64 if logits.dtype == torch.float64 else torch.float32
                _, _, per_tok_ce = fused_ce_z_loss(
                    logits, batch.targets, valid.to(dtype=wt_dtype)
                )
                if max_bytes is not None and (total_bytes + batch.num_bytes) > max_bytes:
                    keep = max_bytes - total_bytes
                    if keep <= 0:
                        break
                    total_nats_t = total_nats_t + per_tok_ce[valid][:keep].to(acc_dtype).sum()
                    total_bytes += keep
                    break

                total_nats_t = total_nats_t + torch.where(
                    valid, per_tok_ce.to(acc_dtype), 0.0
                ).sum()
                total_bytes += batch.num_bytes

                if max_bytes is not None and total_bytes >= max_bytes:
                    break
        finally:
            model.train(was_training)

    if total_bytes == 0:
        msg = f"Evaluated 0 real UTF-8 bytes on split '{corpus.split}'."
        raise ValueError(msg)

    total_nats = float(total_nats_t.item())
    elapsed = max(time.perf_counter() - t0, 1e-9)
    ce_nats = total_nats / total_bytes
    return EvalResult(
        model_name="mnemos_mixer",
        split=corpus.split,
        bpb=ce_nats / LN2,
        ce_nats=ce_nats,
        num_bytes=total_bytes,
        elapsed_s=elapsed,
        bytes_per_sec=total_bytes / elapsed,
    )


@torch.inference_mode()
def evaluate_memory_utilization(
    model: MnemosMixerLM,
    corpus: ShardCorpus,
    *,
    seq_len: int = 1024,
    early_range: tuple[int, int] | None = None,
    late_range: tuple[int, int] | None = None,
    batch_size: int = 32,
    max_sequences: int | None = None,
    device: torch.device | str = "cuda",
    use_autocast: bool = False,
) -> MemoryUtilizationReport:
    """Compare BPB on late positions (`seq_len//2..seq_len`) vs. early prefix per Plan §7.8."""
    resolved_early = (
        early_range if early_range is not None else (0, min(128, max(1, seq_len // 4)))
    )
    resolved_late = late_range if late_range is not None else (seq_len // 2, seq_len)
    e0, e1 = resolved_early
    l0, l1 = resolved_late
    if not (0 <= e0 < e1 <= seq_len and 0 <= l0 < l1 <= seq_len):
        msg = f"Invalid early={resolved_early} or late={resolved_late} slice for seq_len={seq_len}."
        raise ValueError(msg)

    dev = torch.device(device)
    amp_spec = probe_device(dev) if use_autocast else None
    was_training = model.training
    model.eval()

    acc_dtype = torch.float64
    early_bits_t = torch.zeros((), device=dev, dtype=acc_dtype)
    late_bits_t = torch.zeros((), device=dev, dtype=acc_dtype)
    early_cnt_t = torch.zeros((), device=dev, dtype=torch.int64)
    late_cnt_t = torch.zeros((), device=dev, dtype=torch.int64)
    seqs_seen = 0

    with PackedSequenceLoader(
        corpus,
        batch_size=batch_size,
        seq_len=seq_len,
        shuffle=False,
        loop=False,
        drop_last=False,
        prefetch_batches=2,
        device=dev,
    ) as loader:
        try:
            for batch in loader:
                if max_sequences is not None and seqs_seen >= max_sequences:
                    break
                take = (
                    int(batch.input_ids.shape[0])
                    if max_sequences is None
                    else min(int(batch.input_ids.shape[0]), max_sequences - seqs_seen)
                )
                ids = batch.input_ids[:take]
                tgts = batch.targets[:take]
                rmask = batch.reset_mask[:take]

                amp_ctx = autocast_ctx(amp_spec) if amp_spec is not None else nullcontext()
                with amp_ctx:
                    pos_bpb = model.per_position_bpb(
                        ids,
                        tgts,
                        reset_mask=rmask,
                        scan_mode="chunkwise",
                    )

                valid = tgts < _BOS_ID
                v_early = valid[:, e0:e1]
                v_late = valid[:, l0:l1]
                early_bits_t = early_bits_t + torch.where(
                    v_early, pos_bpb[:, e0:e1].to(acc_dtype), 0.0
                ).sum()
                early_cnt_t = early_cnt_t + v_early.sum()
                late_bits_t = late_bits_t + torch.where(
                    v_late, pos_bpb[:, l0:l1].to(acc_dtype), 0.0
                ).sum()
                late_cnt_t = late_cnt_t + v_late.sum()

                seqs_seen += take
        finally:
            model.train(was_training)

    early_cnt = int(early_cnt_t.item())
    late_cnt = int(late_cnt_t.item())
    if early_cnt == 0 or late_cnt == 0:
        msg = "Insufficient valid byte positions to compute memory utilization."
        raise ValueError(msg)

    early_bpb = float(early_bits_t.item()) / early_cnt
    late_bpb = float(late_bits_t.item()) / late_cnt
    reduction = (early_bpb - late_bpb) / early_bpb
    return MemoryUtilizationReport(
        early_range=resolved_early,
        late_range=resolved_late,
        early_bpb=early_bpb,
        late_bpb=late_bpb,
        reduction_pct=reduction * 100.0,
        num_sequences=seqs_seen,
        passed=reduction >= PHASE2_MIN_MEMORY_GAIN,
    )


def generate_parity_batch(
    batch_size: int,
    seq_len: int,
    *,
    seed: int = 1337,
    device: torch.device | str = "cuda",
) -> tuple[Tensor, Tensor, Tensor]:
    """Generate `(input_ids, parity_targets, reset_mask)` for running mod-2 parity tracking.

    Input sequence starts with `BOS`, followed by `seq_len - 1` random ASCII `'0'` / `'1'` bits.
    Target at every position `t >= 1` is the cumulative XOR parity of bits `1..t` as `'0'` / `'1'`.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    bits = torch.randint(0, 2, (batch_size, seq_len), generator=gen, dtype=torch.long)
    bits[:, 0] = 0  # Position 0 is BOS (contributes 0 to running parity)

    input_ids = torch.where(bits == 1, _ONE_BYTE, _ZERO_BYTE)
    input_ids[:, 0] = _BOS_ID

    cum_parity = torch.cumsum(bits, dim=1) & 1
    targets = torch.where(cum_parity == 1, _ONE_BYTE, _ZERO_BYTE)
    reset_mask = input_ids == _BOS_ID

    dev = torch.device(device)
    return input_ids.to(dev), targets.to(dev), reset_mask.to(dev)


@torch.inference_mode()
def evaluate_running_parity(
    model: MnemosMixerLM,
    *,
    len_1x: int = 1024,
    len_4x: int = 4096,
    num_sequences: int = 32,
    seed: int = 2026,
    device: torch.device | str = "cuda",
    use_autocast: bool = False,
) -> ParityProbeReport:
    """Evaluate running parity accuracy at `1x` and `4x` training length (Plan §7.8 STATE gate)."""
    dev = torch.device(device)
    amp_spec = probe_device(dev) if use_autocast else None
    was_training = model.training
    model.eval()

    def _score_length(seq_len: int, run_seed: int) -> float:
        ids, tgts, rmask = generate_parity_batch(
            num_sequences,
            seq_len,
            seed=run_seed,
            device=dev,
        )
        amp_ctx = autocast_ctx(amp_spec) if amp_spec is not None else nullcontext()
        with amp_ctx:
            logits = model(ids, reset_mask=rmask, scan_mode="chunkwise", return_cache=False)
        assert isinstance(logits, torch.Tensor)
        # Compare log-odds between ASCII '0' and ASCII '1' on all post-BOS positions
        logit_0 = logits[:, 1:, _ZERO_BYTE]
        logit_1 = logits[:, 1:, _ONE_BYTE]
        pred = torch.where(logit_1 > logit_0, _ONE_BYTE, _ZERO_BYTE)
        return float((pred == tgts[:, 1:]).float().mean().item())

    try:
        acc_1x = _score_length(len_1x, seed)
        acc_4x = _score_length(len_4x, seed + 1)
    finally:
        model.train(was_training)

    return ParityProbeReport(
        acc_1x=acc_1x,
        acc_4x=acc_4x,
        len_1x=len_1x,
        len_4x=len_4x,
        num_sequences=num_sequences,
        passed=(acc_1x >= PHASE2_MIN_PARITY_1X and acc_4x >= PHASE2_MIN_PARITY_4X),
    )


def score_word_validity(
    texts: Iterable[str],
    *,
    dictionary: frozenset[str] | None = None,
) -> tuple[int, int, float]:
    """Return `(valid_words, total_words, validity_ratio)` for space-separated alphabetic tokens."""
    vocab = dictionary if dictionary is not None else load_system_dictionary()
    if not vocab:
        msg = "No English dictionary available; pass `dictionary` explicitly or install `/usr/share/dict/words`."
        raise FileNotFoundError(msg)

    total = 0
    valid = 0
    for text in texts:
        for raw_tok in text.split():
            cleaned = raw_tok.strip(".,!?;:\"'()[]{}")
            if not cleaned or not _WORD_RE.match(cleaned):
                continue
            total += 1
            if cleaned.lower() in vocab:
                valid += 1

    ratio = (valid / total) if total > 0 else 0.0
    return valid, total, ratio


@torch.inference_mode()
def evaluate_sample_word_validity(
    model: MnemosMixerLM,
    *,
    prompts: Sequence[str] = (
        "The history of science shows that ",
        "In computer science, an algorithm ",
        "During the nineteenth century, ",
        "Mathematics provides a formal language ",
    ),
    sample_bytes: int = 200,
    temperature: float = 0.7,
    top_k: int = 32,
    seed: int = 1337,
    device: torch.device | str = "cuda",
    dictionary: frozenset[str] | None = None,
) -> SampleQualityReport:
    """Generate 200-byte samples with `MixerLMAdapter` and score dictionary word validity."""
    spec = probe_device(device)
    was_training = model.training
    model.eval()
    try:
        adapter = MixerLMAdapter(
            model,
            spec=spec,
            dtype=next(model.parameters()).dtype,
            compile_model=False,
        )
        gen = ByteGenerator(adapter)
        generated_texts: list[str] = []
        for idx, prompt in enumerate(prompts):
            raw_out, _ = gen.generate_bytes(
                prompt.encode("utf-8"),
                GenerationConfig(
                    max_bytes=sample_bytes,
                    temperature=temperature,
                    top_k=top_k,
                    seed=seed + idx,
                ),
            )
            generated_texts.append(raw_out.decode("utf-8", errors="ignore"))
    finally:
        model.train(was_training)

    valid_words, total_words, ratio = score_word_validity(generated_texts, dictionary=dictionary)
    return SampleQualityReport(
        num_samples=len(generated_texts),
        sample_bytes=sample_bytes,
        total_words=total_words,
        valid_words=valid_words,
        validity_ratio=ratio,
        samples=tuple(generated_texts),
        passed=(total_words > 0 and ratio >= PHASE2_MIN_WORD_VALIDITY),
    )


def evaluate_phase2_gate(
    model: MnemosMixerLM,
    english_corpus: ShardCorpus,
    *,
    code_corpus: ShardCorpus | None = None,
    phase1_english_bpb: float | None = None,
    seq_len: int = 1024,
    batch_size: int = 32,
    max_bytes: int | None = None,
    max_sequences: int | None = None,
    device: torch.device | str = "cuda",
    use_autocast: bool = False,
    run_parity_probe: bool = False,
    run_sample_probe: bool = False,
    dictionary: frozenset[str] | None = None,
) -> Phase2GateReport:
    """Evaluate all MNEMOS Phase 2 gates (BPB, Phase 1 gain, Memory, STATE, Samples, EFF)."""
    en_res = evaluate_mixer_bpb(
        model,
        english_corpus,
        seq_len=seq_len,
        batch_size=batch_size,
        max_bytes=max_bytes,
        device=device,
        use_autocast=use_autocast,
    )
    code_res = (
        evaluate_mixer_bpb(
            model,
            code_corpus,
            seq_len=seq_len,
            batch_size=batch_size,
            max_bytes=max_bytes,
            device=device,
            use_autocast=use_autocast,
        )
        if code_corpus is not None
        else None
    )
    mem_rep = evaluate_memory_utilization(
        model,
        english_corpus,
        seq_len=seq_len,
        batch_size=batch_size,
        max_sequences=max_sequences,
        device=device,
        use_autocast=use_autocast,
    )
    parity_rep = (
        evaluate_running_parity(
            model,
            len_1x=seq_len,
            len_4x=seq_len * 4,
            device=device,
            use_autocast=use_autocast,
        )
        if run_parity_probe
        else None
    )
    sample_rep = (
        evaluate_sample_word_validity(model, device=device, dictionary=dictionary)
        if run_sample_probe
        else None
    )

    red_over_p1 = (
        ((phase1_english_bpb - en_res.bpb) / phase1_english_bpb) * 100.0
        if phase1_english_bpb is not None
        else None
    )

    # Compute O(1) per-stream cache footprint using a 1-step dummy forward
    with torch.inference_mode():
        dummy = torch.tensor([[_BOS_ID]], device=torch.device(device), dtype=torch.long)
        _, dummy_cache = model(dummy, scan_mode="recurrent", return_cache=True)
        cache_bytes = dummy_cache.memory_bytes()

    return Phase2GateReport(
        english_bpb=en_res.bpb,
        code_bpb=code_res.bpb if code_res is not None else None,
        phase1_english_bpb=phase1_english_bpb,
        reduction_over_p1_pct=red_over_p1,
        memory_report=mem_rep,
        parity_report=parity_rep,
        sample_report=sample_rep,
        flops_per_byte=model.flops_per_byte(),
        eval_bytes_per_sec=en_res.bytes_per_sec,
        cache_bytes_per_stream=cache_bytes,
        english_gate_passed=en_res.bpb <= PHASE2_MAX_ENGLISH_BPB,
        code_gate_passed=(code_res is None or code_res.bpb <= PHASE2_MAX_CODE_BPB),
        beats_phase1_passed=(
            red_over_p1 is None or (red_over_p1 / 100.0) >= PHASE2_MIN_REDUCTION_OVER_P1
        ),
        memory_gate_passed=mem_rep.passed,
        parity_gate_passed=(parity_rep is None or parity_rep.passed),
        sample_gate_passed=(sample_rep is None or sample_rep.passed),
    )
