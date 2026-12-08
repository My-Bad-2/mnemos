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

from mnemos.cli import generate as generate_cli
from mnemos.config import (
    CheckpointMeta,
    FlatModelConfig,
    FlatTrainConfig,
    Phase1ModelConfig,
    Phase1TrainConfig,
    SpecialByte,
)
from mnemos.infer import (
    ByteMLPAdapter,
    FlatLMAdapter,
    GenerationSession,
    SamplingConfig,
    load_generation_model,
)
from mnemos.io.checkpoint import save_checkpoint
from mnemos.models import ByteBigram, ByteMLP, MnemosFlatLM
from mnemos.ops.quote_automaton import QuoteAutomaton
from mnemos.runtime import make_prng_key

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.eng
def test_flat_adapter_prefill_step_parity_and_o1_memory() -> None:
    cfg = FlatModelConfig(
        d_model=64,
        n_layers=3,
        n_heads=2,
        head_dim=32,
        ffn_hidden=128,
        conv_kernel=4,
        chunk_size=16,
        window_size=8,
        block_pattern="FFA",
        ngram_buckets=256,
        mtp_heads=1,
    )
    model = MnemosFlatLM(cfg, key=jax.random.key(71), dtype=jnp.float32)
    adapter = FlatLMAdapter(model, prefill_chunk_size=16)

    prompt = [ord(c) for c in "Hello MNEMOS flat streaming adapter test!"]
    with jax.default_matmul_precision("highest"):
        full_tokens = jnp.asarray([[int(SpecialByte.BOS), *prompt]], dtype=jnp.int32)
        ref_logits = model(full_tokens)[0, -1].astype(jnp.float32)

        pref_logits, cache = adapter.prefill(prompt, reset=True)
        assert float(jnp.max(jnp.abs(ref_logits - pref_logits))) < 1e-5

        mem0 = adapter.state_memory_bytes(cache)
        nxt_logits, cache2 = adapter.step(ord("?"), cache)
        assert adapter.state_memory_bytes(cache2) == mem0
        ref_next = model(jnp.asarray([[int(SpecialByte.BOS), *prompt, ord("?")]], dtype=jnp.int32))[
            0, -1
        ].astype(jnp.float32)
        assert float(jnp.max(jnp.abs(ref_next - nxt_logits))) < 1e-5


@pytest.mark.halu
@pytest.mark.eng
def test_streaming_utf8_stop_quote_and_cli_auto_detect(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # 1. Save a FlatLM checkpoint and test mnemos-generate CLI + QuoteAutomaton + UTF-8 + stop.
    flat_cfg = FlatTrainConfig(
        phase="p3",
        run_name="gen-test-flat",
        seq_len=32,
        batch_size=2,
        max_steps=10,
        model=FlatModelConfig(
            d_model=64,
            n_layers=2,
            n_heads=2,
            head_dim=32,
            ffn_hidden=128,
            conv_kernel=4,
            chunk_size=16,
            window_size=8,
            block_pattern="FA",
            ngram_buckets=128,
            mtp_heads=1,
        ),
    )
    flat_dir = tmp_path / "flat_run"
    flat_dir.mkdir(parents=True)
    flat_cfg.to_json(flat_dir / "config.json")
    flat_ckpt = flat_dir / "checkpoints" / "step_0000010"
    flat_model = MnemosFlatLM(flat_cfg.model, key=make_prng_key(5), dtype=flat_cfg.compute_jnp_dtype())
    save_checkpoint(
        flat_ckpt,
        model=flat_model,
        opt_state={},
        prng_key=make_prng_key(6),
        meta=CheckpointMeta(step=10, config_hash=flat_cfg.config_hash(), tokens_seen=640),
    )

    loaded_flat, info = load_generation_model(flat_ckpt)
    assert info["arch"] == "flat_lm"
    assert isinstance(loaded_flat, FlatLMAdapter)

    # Test UTF-8 + QuoteAutomaton source substring constraint.
    quote_src = tmp_path / "quote.txt"
    source_text = "Café résumé naïve verified quote string in UTF-8."
    quote_src.write_text(source_text, encoding="utf-8")

    rc = generate_cli.main(
        [
            "--checkpoint",
            str(flat_ckpt),
            "--prompt",
            "Café ",
            "--max-bytes",
            "24",
            "--temperature",
            "0.7",
            "--quote-source",
            str(quote_src),
            "--stats",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr()
    assert captured.out.startswith("Café ")
    assert "[stats]" in captured.err
    # Any text emitted under --quote-source must be an exact contiguous substring of source_text.
    generated_line = captured.out.rstrip("\n")
    assert generated_line in source_text

    # Test stop sequence truncation cleanly without emitting the stop token itself.
    sam = QuoteAutomaton.from_sources(["alpha<END>beta"])
    sess = GenerationSession(
        loaded_flat,
        sampling=SamplingConfig(temperature=0.0),
        stop_text="<END>",
        quote_automaton=sam,
    )
    gen_text, _ = sess.generate("alpha", max_bytes=20, reset=True)
    assert "<END>" not in gen_text

    # 2. Verify ByteMLP and ByteBigram adapters + auto-detection also work cleanly.
    p1_cfg = Phase1TrainConfig(
        max_steps=5,
        total_bytes=None,
        batch_size=4,
        context_len=8,
        model=Phase1ModelConfig(context_len=8, embed_dim=16, hidden_dims=(32, 16)),
    )
    p1_dir = tmp_path / "p1_run"
    p1_dir.mkdir(parents=True)
    p1_cfg.to_json(p1_dir / "config.json")
    p1_ckpt = p1_dir / "checkpoints" / "step_0000005"
    p1_model = ByteMLP(p1_cfg.model, key=make_prng_key(9), dtype=p1_cfg.compute_jnp_dtype())
    save_checkpoint(
        p1_ckpt,
        model=p1_model,
        opt_state={},
        prng_key=make_prng_key(10),
        meta=CheckpointMeta(step=5, config_hash=p1_cfg.config_hash(), tokens_seen=20),
    )
    loaded_p1, info_p1 = load_generation_model(p1_ckpt)
    assert info_p1["arch"] == "p1_ngram_mlp"
    assert isinstance(loaded_p1, ByteMLPAdapter)
    p1_sess = GenerationSession(loaded_p1, sampling=SamplingConfig(temperature=0.0))
    out_p1, st_p1 = p1_sess.generate("Hello", max_bytes=12)
    assert st_p1.generated_bytes == 12
    assert isinstance(out_p1, str)

    bg_path = tmp_path / "bigram.safetensors"
    counts = np.ones((256, 256), dtype=np.int64)
    unigrams = np.ones((256,), dtype=np.int64)
    bg = ByteBigram(counts=counts, unigram_counts=unigrams, smoothing=1.0)
    bg.save(bg_path)
    loaded_bg, info_bg = load_generation_model(bg_path)
    assert info_bg["arch"] == "bigram"
    lg_bg, _ = loaded_bg.prefill([ord("A")])
    assert math.isfinite(float(lg_bg[ord("B")]))
