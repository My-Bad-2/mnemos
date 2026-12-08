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
import re
from pathlib import Path
from typing import TYPE_CHECKING

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from pydantic import BaseModel, ConfigDict

from mnemos.config.constants import SpecialByte
from mnemos.infer import FlatLMAdapter, GenerationSession, SamplingConfig

if TYPE_CHECKING:
    from mnemos.data.loader import ShardCorpus
    from mnemos.models.flat_lm import MnemosFlatLM

_WORD_RE = re.compile(r"[a-zA-Z]{2,}")

_BUILTIN_WORDS = frozenset(
    {
        "the",
        "be",
        "to",
        "of",
        "and",
        "a",
        "in",
        "that",
        "have",
        "it",
        "for",
        "not",
        "on",
        "with",
        "he",
        "as",
        "you",
        "do",
        "at",
        "this",
        "but",
        "his",
        "by",
        "from",
        "they",
        "we",
        "say",
        "her",
        "she",
        "or",
        "an",
        "will",
        "my",
        "one",
        "all",
        "would",
        "there",
        "their",
        "what",
        "so",
        "up",
        "out",
        "if",
        "about",
        "who",
        "get",
        "which",
        "go",
        "me",
        "when",
        "make",
        "can",
        "like",
        "time",
        "no",
        "just",
        "him",
        "know",
        "take",
        "people",
        "into",
        "year",
        "your",
        "good",
        "some",
        "could",
        "them",
        "see",
        "other",
        "than",
        "then",
        "now",
        "look",
        "only",
        "come",
        "its",
        "over",
        "think",
        "also",
        "back",
        "after",
        "use",
        "two",
        "how",
        "our",
        "work",
        "first",
        "well",
        "way",
        "even",
        "new",
        "want",
        "because",
        "any",
        "these",
        "give",
        "day",
        "most",
        "us",
        "is",
        "are",
        "was",
        "were",
        "has",
        "had",
        "def",
        "return",
        "import",
        "class",
        "self",
        "true",
        "false",
        "none",
        "while",
        "else",
        "elif",
        "model",
        "data",
        "byte",
        "state",
    }
)


def _load_dictionary() -> frozenset[str]:
    dict_path = Path("/usr/share/dict/words")
    if dict_path.is_file():
        words = {
            w.strip().lower()
            for w in dict_path.read_text(encoding="utf-8", errors="ignore").splitlines()
            if len(w.strip()) >= 2 and w.strip().isalpha()
        }
        if words:
            return frozenset(words | _BUILTIN_WORDS)
    return _BUILTIN_WORDS


class FlatGateReport(BaseModel):
    """Phase 2/3 quantitative evaluation, probe, and efficiency report."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    val_bpb: float
    early_bpb_0_127: float
    late_bpb_512_1023: float
    memory_utilization_pct: float
    memory_gate_passed: bool
    parity_1x_acc: float
    parity_4x_acc: float
    parity_1x_passed: bool
    parity_4x_passed: bool
    char_spelling_acc: float
    char_count_acc: float
    char_reversal_acc: float
    char_arith_acc: float
    char_mean_acc: float
    sample_word_validity: float
    sample_gate_passed: bool
    cache_memory_bytes: int
    flops_per_byte: float


def evaluate_flat_bpb(
    model: MnemosFlatLM,
    corpus: ShardCorpus,
    *,
    batch_size: int = 8,
    seq_len: int = 1024,
    z_loss_weight: float = 1e-4,
    mtp_weight: float = 0.1,
    max_bytes: int | None = None,
) -> dict[str, float]:
    """Evaluate exact byte-weighted BPB and early/late context memory utilization."""
    total_avail = corpus.total_bytes if max_bytes is None else min(corpus.total_bytes, max_bytes)
    if total_avail < 1:
        raise ValueError("Evaluation corpus contains zero bytes.")
    raw = corpus.read_slice(0, total_avail)

    n_seqs = max(1, (total_avail + seq_len - 1) // seq_len)
    n_batches = (n_seqs + batch_size - 1) // batch_size

    @eqx.filter_jit
    def _eval_batch(
        in_u16: jax.Array,
        tgt_u16: jax.Array,
        rst_b: jax.Array,
        mod: MnemosFlatLM,
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        loss_out, bpb_bt, valid_bt = mod.eval_loss_and_position_bpb(
            in_u16.astype(jnp.int32),
            tgt_u16.astype(jnp.int32),
            reset_mask=rst_b,
            z_loss_weight=z_loss_weight,
            mtp_weight=mtp_weight,
        )
        return (
            loss_out.ce_loss * loss_out.valid_tokens,
            loss_out.z_loss * loss_out.valid_tokens,
            loss_out.mtp_loss * loss_out.valid_tokens,
            loss_out.valid_tokens,
            jnp.sum(jnp.where(valid_bt, bpb_bt, 0.0), axis=0),
            jnp.sum(valid_bt.astype(jnp.float32), axis=0),
        )

    bos = int(SpecialByte.BOS)
    pad = int(SpecialByte.PAD)
    in_buf = np.empty((batch_size, seq_len), dtype=np.uint16)
    tgt_buf = np.empty((batch_size, seq_len), dtype=np.uint16)
    rst_buf = np.empty((batch_size, seq_len), dtype=np.bool_)

    ce_sum = 0.0
    z_sum = 0.0
    mtp_sum = 0.0
    tok_sum = 0.0
    pos_bpb_sum = np.zeros((seq_len,), dtype=np.float64)
    pos_cnt_sum = np.zeros((seq_len,), dtype=np.float64)

    for b_idx in range(n_batches):
        in_buf.fill(pad)
        tgt_buf.fill(pad)
        rst_buf.fill(False)
        for row in range(batch_size):
            seq_idx = b_idx * batch_size + row
            if seq_idx >= n_seqs:
                break
            start = seq_idx * seq_len
            take = min(seq_len, total_avail - start)
            if take <= 0:
                continue
            rst_buf[row, 0] = start == 0
            in_buf[row, 0] = bos if start == 0 else int(raw[start - 1])
            if take > 1:
                in_buf[row, 1:take] = raw[start : start + take - 1]
            tgt_buf[row, :take] = raw[start : start + take]

        ce_b, z_b, mtp_b, tok_b, pb_vec, pc_vec = _eval_batch(
            jnp.asarray(in_buf),
            jnp.asarray(tgt_buf),
            jnp.asarray(rst_buf),
            model,
        )
        ce_sum += float(ce_b)
        z_sum += float(z_b)
        mtp_sum += float(mtp_b)
        tok_sum += float(tok_b)
        pos_bpb_sum += np.asarray(pb_vec, dtype=np.float64)
        pos_cnt_sum += np.asarray(pc_vec, dtype=np.float64)

    denom = max(tok_sum, 1.0)
    ce_mean = ce_sum / denom
    early_end = min(128, seq_len) if seq_len >= 1024 else max(1, seq_len // 4)
    late_start = min(512, seq_len - 1) if seq_len >= 1024 else max(early_end, seq_len // 2)
    late_end = min(1023, seq_len) if seq_len >= 1024 else seq_len

    early_cnt = float(np.sum(pos_cnt_sum[:early_end]))
    late_cnt = float(np.sum(pos_cnt_sum[late_start:late_end]))
    early_bpb = float(np.sum(pos_bpb_sum[:early_end])) / max(early_cnt, 1.0)
    late_bpb = float(np.sum(pos_bpb_sum[late_start:late_end])) / max(late_cnt, 1.0)
    mem_util_pct = 100.0 * (early_bpb - late_bpb) / max(early_bpb, 1e-12)

    return {
        "bpb": ce_mean / math.log(2.0),
        "ce_loss": ce_mean,
        "z_loss": z_sum / denom,
        "mtp_loss": mtp_sum / denom,
        "total_bytes": tok_sum,
        "early_bpb_0_127": early_bpb,
        "late_bpb_512_1023": late_bpb,
        "memory_utilization_pct": mem_util_pct,
    }


def evaluate_running_parity(
    adapter: FlatLMAdapter,
    *,
    lengths: tuple[int, int] = (1024, 4096),
    num_trials: int = 4,
    seed: int = 1337,
) -> dict[str, float]:
    """Evaluate zero-shot running parity (``1x`` and ``4x`` context length) via ``FlatCache``."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, 9001]))
    results: list[float] = []
    b0 = ord("0")
    b1 = ord("1")

    for length in lengths:
        correct = 0
        for _ in range(num_trials):
            bits = rng.integers(0, 2, size=(length,), dtype=np.int32)
            parity = int(np.sum(bits) % 2)
            prompt_str = "".join("1" if bit else "0" for bit in bits) + " -> "
            logits, _ = adapter.prefill(list(prompt_str.encode("utf-8")), reset=True)
            pred = 1 if float(logits[b1]) > float(logits[b0]) else 0
            if pred == parity:
                correct += 1
        results.append(float(correct) / float(max(1, num_trials)))

    return {"parity_1x_acc": results[0], "parity_4x_acc": results[1]}


def evaluate_char_suite(model: MnemosFlatLM) -> dict[str, float]:
    """Evaluate teacher-forced byte accuracy across 4 ``CHAR`` categories."""
    tasks: dict[str, list[tuple[str, str]]] = {
        "spelling": [
            ("Spell mnemos: ", "m n e m o s"),
            ("Spell apple: ", "a p p l e"),
        ],
        "char_count": [
            ("Count 'a' in banana: ", "3"),
            ("Count 'e' in element: ", "3"),
        ],
        "string_reversal": [
            ("Reverse 'abcd': ", "dcba"),
            ("Reverse 'hello': ", "olleh"),
        ],
        "multi_digit_add": [
            ("12 + 34 = ", "46"),
            ("57 + 25 = ", "82"),
        ],
    }

    @eqx.filter_jit
    def _logits(mod: MnemosFlatLM, ids: jax.Array) -> jax.Array:
        return mod(ids)[0].astype(jnp.float32)

    scores: dict[str, float] = {}
    for category, items in tasks.items():
        correct = 0
        total = 0
        for prompt_s, ans_s in items:
            p_bytes = list(prompt_s.encode("utf-8"))
            a_bytes = list(ans_s.encode("utf-8"))
            seq = [int(SpecialByte.BOS), *p_bytes, *a_bytes]
            lg = _logits(model, jnp.asarray([seq[:-1]], dtype=jnp.int32))
            offset = len(p_bytes)
            for idx, tgt in enumerate(a_bytes):
                pred = int(jnp.argmax(lg[offset + idx]))
                if pred == tgt:
                    correct += 1
                total += 1
        scores[category] = float(correct) / float(max(1, total))

    return {
        "char_spelling_acc": scores["spelling"],
        "char_count_acc": scores["char_count"],
        "char_reversal_acc": scores["string_reversal"],
        "char_arith_acc": scores["multi_digit_add"],
        "char_mean_acc": float(sum(scores.values()) / float(len(scores))),
    }


def evaluate_sample_quality(
    adapter: FlatLMAdapter,
    *,
    seed: int = 1337,
    max_bytes: int = 200,
    prompts: tuple[str, ...] = ("The ", "In the "),
) -> float:
    """Measure dictionary-word validity across generated 200-byte samples."""
    dictionary = _load_dictionary()
    session = GenerationSession(
        adapter,
        sampling=SamplingConfig(temperature=0.8, top_p=0.95),
        seed=seed,
    )
    valid_words = 0
    total_words = 0
    for prompt in prompts:
        text, _ = session.generate(prompt, max_bytes=max_bytes, reset=True)
        words = _WORD_RE.findall(prompt + text)
        for w in words:
            total_words += 1
            if w.lower() in dictionary:
                valid_words += 1
    return float(valid_words) / float(max(1, total_words))


def run_flat_probes(
    model: MnemosFlatLM,
    val_corpus: ShardCorpus,
    *,
    batch_size: int = 8,
    seq_len: int = 1024,
    z_loss_weight: float = 1e-4,
    mtp_weight: float = 0.1,
    seed: int = 1337,
    val_max_bytes: int | None = None,
    quick: bool = False,
) -> FlatGateReport:
    """Run held-out BPB, memory utilization, running parity, CHAR suite, and sample quality."""
    bpb_metrics = evaluate_flat_bpb(
        model,
        val_corpus,
        batch_size=batch_size,
        seq_len=seq_len,
        z_loss_weight=z_loss_weight,
        mtp_weight=mtp_weight,
        max_bytes=val_max_bytes,
    )
    adapter = FlatLMAdapter(model)
    parity_lengths = (128, 256) if quick else (1024, 4096)
    parity_metrics = evaluate_running_parity(
        adapter,
        lengths=parity_lengths,
        num_trials=2 if quick else 4,
        seed=seed,
    )
    char_metrics = evaluate_char_suite(model)
    sample_val = evaluate_sample_quality(
        adapter,
        seed=seed,
        max_bytes=64 if quick else 200,
        prompts=("The ",) if quick else ("The ", "In the "),
    )
    cache_bytes = model.init_cache(batch_size=1, state_dtype=jnp.float32).memory_bytes()

    return FlatGateReport(
        val_bpb=bpb_metrics["bpb"],
        early_bpb_0_127=bpb_metrics["early_bpb_0_127"],
        late_bpb_512_1023=bpb_metrics["late_bpb_512_1023"],
        memory_utilization_pct=bpb_metrics["memory_utilization_pct"],
        memory_gate_passed=bpb_metrics["memory_utilization_pct"] >= 5.0,
        parity_1x_acc=parity_metrics["parity_1x_acc"],
        parity_4x_acc=parity_metrics["parity_4x_acc"],
        parity_1x_passed=parity_metrics["parity_1x_acc"] >= 0.99,
        parity_4x_passed=parity_metrics["parity_4x_acc"] >= 0.90,
        char_spelling_acc=char_metrics["char_spelling_acc"],
        char_count_acc=char_metrics["char_count_acc"],
        char_reversal_acc=char_metrics["char_reversal_acc"],
        char_arith_acc=char_metrics["char_arith_acc"],
        char_mean_acc=char_metrics["char_mean_acc"],
        sample_word_validity=sample_val,
        sample_gate_passed=sample_val >= 0.80,
        cache_memory_bytes=cache_bytes,
        flops_per_byte=model.cfg.flops_per_byte(seq_len=seq_len),
    )
