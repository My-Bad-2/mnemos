from __future__ import annotations

import io
import json
import signal
import sys
from typing import TYPE_CHECKING

import pytest
import torch
import torch.nn.functional as F
from safetensors.torch import save_file

from mnemos.cli.generate import main as generate_cli_main
from mnemos.config import (
    DataBucket,
    LicenseClass,
    MonitorConfig,
    Phase1ModelConfig,
    Phase2ModelConfig,
    Phase2TrainConfig,
    SpecialByte,
    TrainConfig,
)
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.device import probe_device
from mnemos.infer import (
    ByteBigramAdapter,
    ByteGenerator,
    ByteMLPAdapter,
    GenerationConfig,
    GenerationSession,
    IncrementalByteModel,
    MixerLMAdapter,
    load_generation_model,
    sample_next_byte,
)
from mnemos.models import MixerCache, MnemosMixerLM
from mnemos.models.bigram import ByteBigram
from mnemos.models.mlp import ByteMLP
from mnemos.ops import delta_rule_chunkwise, delta_rule_step
from mnemos.train.loop import save_phase1_checkpoint

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from torch import Tensor


class _ScriptedByteModel:
    """Deterministic toy byte model for exact sampling, UTF-8, and stop-sequence tests."""

    def __init__(self, script: bytes, *, vocab_size: int = 256, device: str = "cpu") -> None:
        self.script = script
        self.vocab_size = vocab_size
        self.device = torch.device(device)

    def _logits_for(self, idx: int) -> Tensor:
        logits = torch.full((self.vocab_size,), -40.0, device=self.device, dtype=torch.float32)
        if idx < len(self.script):
            target = self.script[idx]
        elif self.vocab_size > 256:
            target = int(SpecialByte.EOS)
        else:
            target = ord(" ")
        logits[target] = 10.0
        return logits

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, int]:
        _ = prompt_bytes
        return self._logits_for(0), 1

    def step(self, next_byte: Tensor, state: int) -> tuple[Tensor, int]:
        _ = next_byte
        return self._logits_for(state), state + 1


class _StatefulRecurrentDeltaAdapter:
    """Recurrent fast-weight byte model adapter using `delta_rule_step` to verify prefill parity."""

    def __init__(self, d_model: int = 8) -> None:
        torch.manual_seed(99)
        self.vocab_size = 256
        self.device = torch.device("cuda")
        self.d_model = d_model
        self.emb = torch.randn(256, d_model, device=self.device) * 0.25
        self.proj_k = torch.randn(d_model, d_model, device=self.device) * 0.2
        self.proj_v = torch.randn(d_model, d_model, device=self.device) * 0.2
        self.head = torch.randn(d_model, 256, device=self.device) * 0.2

    def _step_params(self, byte_id: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        x = self.emb[byte_id]
        q = F.normalize(x, dim=-1).view(1, 1, self.d_model)
        k = F.normalize(x @ self.proj_k, dim=-1).view(1, 1, self.d_model)
        v = (x @ self.proj_v).view(1, 1, self.d_model)
        a = torch.full((1, 1, self.d_model), 0.9, device=self.device)
        e = torch.full((1, 1, 1), 0.4, device=self.device)
        w = torch.full((1, 1, self.d_model), 0.35, device=self.device)
        return q, k, v, a, e, w

    def full_forward(self, all_bytes: Tensor) -> Tensor:
        """Compute reference logits over `(L,)` sequence via `delta_rule_chunkwise`."""
        x = self.emb[all_bytes]
        q = F.normalize(x, dim=-1).unsqueeze(0).unsqueeze(0)
        k = F.normalize(x @ self.proj_k, dim=-1).unsqueeze(0).unsqueeze(0)
        v = (x @ self.proj_v).unsqueeze(0).unsqueeze(0)
        t = all_bytes.numel()
        a = torch.full((1, 1, t, self.d_model), 0.9, device=self.device)
        e = torch.full((1, 1, t, 1), 0.4, device=self.device)
        w = torch.full((1, 1, t, self.d_model), 0.35, device=self.device)
        out, _ = delta_rule_chunkwise(q, k, v, a, e, w, chunk_size=4)
        return out[0, 0, -1] @ self.head

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, Tensor]:
        state = torch.zeros(1, 1, self.d_model, self.d_model, device=self.device)
        logits = torch.zeros(self.vocab_size, device=self.device)
        ids = (
            prompt_bytes.to(self.device)
            if prompt_bytes.numel() > 0
            else torch.tensor([ord(" ")], device=self.device, dtype=torch.long)
        )
        for b in ids:
            logits, state = self.step(b, state)
        return logits, state

    def step(self, next_byte: Tensor, state: Tensor) -> tuple[Tensor, Tensor]:
        q, k, v, a, e, w = self._step_params(next_byte.to(self.device).reshape(()))
        out_t, next_state = delta_rule_step(q, k, v, a, e, w, state)
        return (out_t[0, 0] @ self.head), next_state


@pytest.mark.eng
def test_sampling_greedy_determinism_topk_topp_minp_and_repetition_penalty() -> None:
    logits = torch.tensor([-5.0] * 256, dtype=torch.float32)
    logits[65] = 4.0  # 'A'
    logits[66] = 3.0  # 'B'
    logits[67] = 1.0  # 'C'
    logits[68] = -2.0  # 'D'

    # Temperature=0 greedy and top_k=1 agree
    assert sample_next_byte(logits, temperature=0.0) == 65
    assert sample_next_byte(logits, temperature=0.9, top_k=1) == 65

    # Seeded reproducibility
    g1 = torch.Generator().manual_seed(42)
    g2 = torch.Generator().manual_seed(42)
    s1 = [sample_next_byte(logits, temperature=1.0, top_k=3, generator=g1) for _ in range(12)]
    s2 = [sample_next_byte(logits, temperature=1.0, top_k=3, generator=g2) for _ in range(12)]
    assert s1 == s2
    assert all(tok in {65, 66, 67} for tok in s1)

    # min_p=0.5 removes 'C' (exp(1)/exp(4) = 0.049 < 0.5) and 'B' (exp(3)/exp(4)=0.367 < 0.5), keeping only 'A'
    for _ in range(10):
        assert sample_next_byte(logits, temperature=1.0, min_p=0.5) == 65

    # top_p=0.5 leaves only top token 'A' (softmax('A') ~ 0.705 >= 0.5)
    for _ in range(10):
        assert sample_next_byte(logits, temperature=1.0, top_p=0.5) == 65

    # Strong repetition penalty on 'A' flips greedy winner to 'B'
    assert sample_next_byte(logits, temperature=0.0, repetition_penalty=2.0, history_ids=[65]) == 66

    # Extended vocab masks BOS/PAD/SILENT while keeping EOS allowed
    ext = torch.full((260,), -30.0)
    ext[int(SpecialByte.BOS)] = 50.0
    ext[int(SpecialByte.EOS)] = 5.0
    assert sample_next_byte(ext, temperature=0.0) == int(SpecialByte.EOS)


@pytest.mark.eng
def test_streaming_utf8_boundaries_and_exact_stop_sequence_matching() -> None:
    # Multi-byte Latin UTF-8 stream: "Café Straße ∑!\n"
    payload = "Café Straße ∑!\nDONE".encode()
    model = _ScriptedByteModel(payload)
    gen = ByteGenerator(model)

    chunks = list(
        gen.generate_stream(
            "Dès ".encode(),
            GenerationConfig(
                max_bytes=64,
                temperature=0.0,
                stop_sequences=(b"\nDONE",),
            ),
        )
    )
    # Streaming chunks emit valid decoded characters incrementally without split-byte U+FFFD
    assert "".join(chunks) == "Café Straße ∑!"
    assert "\ufffd" not in "".join(chunks)

    # Trailing incomplete UTF-8 lead byte at max_bytes=1 still flushes cleanly with replacement
    split_model = _ScriptedByteModel("é".encode())
    split_out = ByteGenerator(split_model).generate_text("", GenerationConfig(max_bytes=1, temperature=0.0))
    assert split_out == "\ufffd"

    # Empty prompt & max_bytes=0 produces empty completion; multi-turn session preserves state
    session = GenerationSession()
    zero_out = gen.generate_text("", GenerationConfig(max_bytes=0, temperature=0.0), session=session)
    assert zero_out == ""
    assert session.last_logits is not None

    turn1 = gen.generate_text("Café", GenerationConfig(max_bytes=4, temperature=0.0), session=session)
    assert len(turn1.encode("utf-8")) <= 4


@pytest.mark.eng
def test_incremental_stateful_parity_mlp_and_recurrent_delta_rule() -> None:
    # 1. ByteMLPAdapter parity against full-context direct forward across short & long prompts
    from mnemos.device import probe_device

    torch.manual_seed(7)
    spec = probe_device("cuda")
    mlp = ByteMLP(Phase1ModelConfig(context_len=8, embed_dim=16, hidden_dims=(32, 16))).to(spec.device)
    adapter = ByteMLPAdapter(mlp, spec=spec, dtype=torch.float32)

    for prompt in (b"", b"Hi", b"The quick brown fox jumps over"):
        raw_t = torch.tensor(list(prompt), device=spec.device, dtype=torch.long)
        logits_prefill, state = adapter.prefill(raw_t)
        padded = ([ord(" ")] * max(0, 8 - len(prompt))) + list(prompt[-8:])
        ref_logits = mlp(torch.tensor([padded], device=spec.device, dtype=torch.long)).detach()[0]
        assert torch.allclose(logits_prefill, ref_logits, atol=1e-6, rtol=1e-6)

        next_b = ord("!")
        logits_step, state2 = adapter.step(torch.tensor([next_b], device=spec.device, dtype=torch.long), state)
        ref_next = mlp(torch.tensor([[*padded[1:], next_b]], device=spec.device, dtype=torch.long)).detach()[0]
        assert torch.allclose(logits_step, ref_next, atol=1e-6, rtol=1e-6)
        assert state2.shape == (1, 8)

    # 2. Recurrent fast-weight incremental prefill + step parity across prompt > chunk_size=4
    rec_model = _StatefulRecurrentDeltaAdapter(d_model=8)
    long_prompt = b"MNEMOS fast-weight streaming invariance check"
    prompt_t = torch.tensor(list(long_prompt), device=rec_model.device, dtype=torch.long)
    logits_inc, rec_state = rec_model.prefill(prompt_t)
    logits_full = rec_model.full_forward(prompt_t)
    assert torch.allclose(logits_inc, logits_full, atol=1e-5, rtol=1e-5)

    extra_b = ord("?")
    logits_step, _ = rec_model.step(torch.tensor([extra_b], device=rec_model.device, dtype=torch.long), rec_state)
    logits_full_2 = rec_model.full_forward(
        torch.tensor([*list(long_prompt), extra_b], device=rec_model.device, dtype=torch.long)
    )
    assert torch.allclose(logits_step, logits_full_2, atol=1e-5, rtol=1e-5)

    # 3. Stop callback aborts generation mid-stream cleanly
    calls = 0

    def _stop_after_3() -> bool:
        nonlocal calls
        calls += 1
        return calls > 3

    seen_chunks = list(
        ByteGenerator(rec_model).generate_stream(
            long_prompt,
            GenerationConfig(max_bytes=16, temperature=0.0),
            stop_check=_stop_after_3,
        )
    )
    assert calls == 4
    assert 1 <= len("".join(seen_chunks)) <= 3


@pytest.mark.eng
def test_load_generation_model_and_cli_modes_and_interrupt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Build minimal ByteMLP checkpoint directory (Phase 1 format) + ByteBigram safetensors
    shard_dir = tmp_path / "shards"
    with ByteShardBuilder(shard_dir, max_shard_bytes=512, min_doc_bytes=4, val_frac=0.0, test_frac=0.0) as b:
        b.add_document(
            RawDocument(
                doc_id="d0",
                text="Café MNEMOS UTF-8 test text!\n" * 6,
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url="local://d0",
                date="2026-11-29",
                bucket=DataBucket.ENGLISH,
                split="train",
            )
        )
        b.finalize()

    tcfg = TrainConfig(
        total_bytes=64,
        batch_size=32,
        model=Phase1ModelConfig(context_len=8, embed_dim=16, hidden_dims=(32,)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    mlp = ByteMLP(tcfg.model)
    ckpt_dir = tmp_path / "ckpt_final"
    with ShardCorpus(shard_dir, split="train") as corpus:
        loader = ByteWindowLoader(corpus, batch_size=32, context_len=8, shuffle=True, seed=1)
        opt = torch.optim.AdamW(mlp.parameters(), lr=1e-3)
        save_phase1_checkpoint(
            ckpt_dir,
            model=mlp,
            optimizer=opt,
            loader=loader,
            config=tcfg,
            step=1,
            bytes_seen=32,
            wall_time_s=0.1,
        )
        bigram = ByteBigram().fit_corpus(corpus)
        bigram_path = tmp_path / "bigram.safetensors"
        bigram.save(bigram_path)

    # Checkpoint dir + Bigram loading
    gen_model, _ = load_generation_model(ckpt_dir, device="cuda", dtype="fp32")
    assert isinstance(gen_model, ByteMLPAdapter)
    big_model, _ = load_generation_model(bigram_path, device="cuda")
    assert isinstance(big_model, ByteBigramAdapter)
    big_out = ByteGenerator(big_model).generate_text("Café ", GenerationConfig(max_bytes=8, temperature=0.0))
    assert len(big_out.encode("utf-8")) == 8

    # CLI batch prompt & prompt-file
    buf = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf)
    rc = generate_cli_main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--prompt",
            "Café ",
            "--max-bytes",
            "12",
            "--temperature",
            "0",
            "--device",
            "cuda",
            "--dtype",
            "fp32",
            "--echo-prompt",
        ]
    )
    assert rc == 0
    assert buf.getvalue().startswith("Café ")

    pfile = tmp_path / "prompt.txt"
    pfile.write_text("Straße ", encoding="utf-8")
    buf2 = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf2)
    rc2 = generate_cli_main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--prompt-file",
            str(pfile),
            "--max-bytes",
            "1",
            "--temperature",
            "0",
            "--device",
            "cuda",
        ]
    )
    assert rc2 == 0
    assert len(buf2.getvalue().strip("\n")) == 1

    # REPL /reset & /quit interactive loop
    repl_inputs = iter(["Hello", "/reset", "Café ", "/quit"])
    monkeypatch.setattr("builtins.input", lambda _p="": next(repl_inputs))
    buf_repl = io.StringIO()
    monkeypatch.setattr(sys, "stdout", buf_repl)
    rc_repl = generate_cli_main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--repl",
            "--max-bytes",
            "6",
            "--temperature",
            "0",
            "--device",
            "cuda",
        ]
    )
    assert rc_repl == 0
    assert "[state reset]" in buf_repl.getvalue()

    # Simulated KeyboardInterrupt mid-generation releases hardware resources cleanly
    orig_generate_stream = ByteGenerator.generate_stream

    def _raise_kbi(*_args: Any, **_kwargs: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(ByteGenerator, "generate_stream", _raise_kbi)
    rc_int = generate_cli_main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--prompt",
            "Hi",
            "--max-bytes",
            "4",
            "--device",
            "cuda",
        ]
    )
    assert rc_int == 130

    # Simulated SIGTERM mid-generation exits with 128 + SIGTERM and cleans ResourceScope
    def _sigterm_mid_stream(self: Any, prompt_bytes: bytes, config: Any = None, **kwargs: Any) -> Any:
        import os

        os.kill(os.getpid(), signal.SIGTERM)
        yield from orig_generate_stream(self, prompt_bytes, config, **kwargs)

    monkeypatch.setattr(ByteGenerator, "generate_stream", _sigterm_mid_stream)
    rc_term = generate_cli_main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--prompt",
            "Hi",
            "--max-bytes",
            "4",
            "--device",
            "cuda",
        ]
    )
    assert rc_term == 128 + int(signal.SIGTERM)
    _ = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))


@pytest.mark.eng
def test_mixer_lm_adapter_prefill_and_step_match_full_forward() -> None:
    torch.manual_seed(1337)
    cfg = Phase2ModelConfig(
        d_model=48,
        n_layers=2,
        n_heads=3,
        head_dim=16,
        ffn_hidden=96,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
    )
    model = MnemosMixerLM(cfg).cuda()
    spec = probe_device("cuda")
    adapter = MixerLMAdapter(model, spec=spec, dtype=torch.float32, prepend_bos=True)
    assert isinstance(adapter, IncrementalByteModel)

    prompt = b"The MNEMOS fast-weight"
    cont = b" mixer!"
    full_ids = torch.tensor(
        [[int(SpecialByte.BOS), *prompt, *cont]],
        device=spec.device,
        dtype=torch.long,
    )
    with torch.inference_mode():
        full_logits = model(full_ids, scan_mode="chunkwise")
        assert isinstance(full_logits, torch.Tensor)

    logits, cache = adapter.prefill(torch.tensor(list(prompt), device=spec.device, dtype=torch.long))
    assert isinstance(cache, MixerCache)
    assert torch.allclose(logits, full_logits[0, len(prompt)], atol=5e-4, rtol=2e-3)

    mem_baseline = cache.memory_bytes()
    for offset, byte_val in enumerate(cont):
        logits, cache = adapter.step(torch.tensor([byte_val], device=spec.device, dtype=torch.long), cache)
        assert cache.memory_bytes() == mem_baseline
        exp = full_logits[0, len(prompt) + 1 + offset]
        assert torch.allclose(logits, exp, atol=5e-4, rtol=2e-3)


@pytest.mark.eng
def test_load_generation_model_autodetects_mixer_checkpoint_and_streams(tmp_path: Path) -> None:
    torch.manual_seed(7)
    m_cfg = Phase2ModelConfig(
        d_model=48,
        n_layers=2,
        n_heads=3,
        head_dim=16,
        ffn_hidden=96,
        conv_kernel=4,
        chunk_size=16,
        ngram_orders=(3, 4),
        ngram_buckets=128,
    )
    t_cfg = Phase2TrainConfig(seq_len=64, model=m_cfg)
    model = MnemosMixerLM(m_cfg)

    ckpt_dir = tmp_path / "mixer_ckpt"
    ckpt_dir.mkdir()
    save_file(
        {k: v.detach().contiguous() for k, v in model.state_dict().items()},
        str(ckpt_dir / "weights.safetensors"),
    )
    (ckpt_dir / "config.json").write_text(t_cfg.to_json() + "\n", encoding="utf-8")

    adapter, _ = load_generation_model(ckpt_dir, device="cuda", dtype="fp32")
    assert isinstance(adapter, MixerLMAdapter)

    gen = ByteGenerator(adapter)
    out_bytes, updated_session = gen.generate_bytes(
        b"Hello MNEMOS",
        GenerationConfig(max_bytes=16, temperature=0.8, top_k=16, seed=42),
    )
    assert isinstance(out_bytes, bytes)
    assert isinstance(updated_session.state, MixerCache)
    assert len(out_bytes) <= 16
