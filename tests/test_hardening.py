from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import time
from typing import TYPE_CHECKING

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from pydantic import ValidationError

from mnemos import __version__
from mnemos.cli.eval import main as eval_cli_main
from mnemos.cli.gate import main as gate_cli_main
from mnemos.cli.monitor import main as monitor_cli_main
from mnemos.config import (
    DataBucket,
    EngineConfig,
    LicenseClass,
    ModeFlag,
    MonitorConfig,
    OptimConfig,
    Phase1ModelConfig,
    SourceTag,
    SpecialByte,
    TrainConfig,
    source_loss_weights,
)
from mnemos.data.loader import ByteWindowLoader, ShardCorpus
from mnemos.data.sharding import ByteShardBuilder, RawDocument, normalize_utf8_text
from mnemos.device import compile_step, get_device, probe_device
from mnemos.io.checkpoint import load_checkpoint, save_checkpoint
from mnemos.models.bigram import ByteBigram
from mnemos.models.mlp import ByteMLP
from mnemos.nn import ByteEmbedding, Linear, utf8_roles
from mnemos.ops import (
    ByteLoss,
    QuoteAutomaton,
    RMSNorm,
    delta_rule,
    delta_rule_chunkwise,
    delta_rule_recurrent,
    delta_rule_step,
)
from mnemos.optim import build_optimizer
from mnemos.runtime import ResourceScope, SignalInterrupt, terminate_process
from mnemos.train.eval import evaluate_phase1_gate
from mnemos.train.loop import train_phase1
from mnemos.viz.dashboard import LiveTrainingMonitor, format_bytes, format_duration
from mnemos.viz.logger import JsonlMetricTailer, MetricRecord, MetricsLogger

if TYPE_CHECKING:
    from pathlib import Path

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _build_corpus_fixture(tmp_path: Path, docs: list[tuple[str, str, str]]) -> Path:
    with ByteShardBuilder(
        tmp_path,
        max_shard_bytes=128,
        min_doc_bytes=4,
        val_frac=0.0,
        test_frac=0.0,
    ) as builder:
        for doc_id, text, split in docs:
            builder.add_document(
                RawDocument(
                    doc_id=doc_id,
                    text=text,
                    source="hardening_fixture",
                    license=LicenseClass.PUBLIC_DOMAIN,
                    url=f"local://{doc_id}",
                    date="2026-11-28",
                    bucket=DataBucket.ENGLISH,
                    split=split,  # type: ignore[arg-type]
                )
            )
        builder.finalize()
    return tmp_path


# ---------------------------------------------------------------------------
# 1. Byte & Hierarchy Boundary Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.eng
def test_version_and_config_hardening_guards() -> None:
    assert __version__ == "0.1.0"
    assert source_loss_weights(1) == source_loss_weights(ModeFlag.CREATIVE)

    with pytest.raises(ValidationError):
        OptimConfig(lr=float("nan"))
    with pytest.raises(ValidationError):
        OptimConfig(adam_eps=0.0)
    with pytest.raises(ValidationError):
        EngineConfig(vocab_size=300)


@pytest.mark.eng
def test_b1_t1_and_per_sample_mode_edge_cases() -> None:
    dev = torch.device("cuda")
    emb = ByteEmbedding(d_model=16).to(dev)
    norm = RMSNorm(16).to(dev)
    loss_fn = ByteLoss(z_loss_weight=1e-4).to(dev)

    ids = torch.tensor([[ord("é")]], device=dev, dtype=torch.long)  # (B=1, T=1)
    tags = torch.tensor([[int(SourceTag.IMAGINED)]], device=dev, dtype=torch.long)
    modes = torch.tensor([int(ModeFlag.CREATIVE)], device=dev, dtype=torch.long)

    x = norm(emb(ids, source_tags=tags, mode=modes))
    assert x.shape == (1, 1, 16)
    assert torch.isfinite(x).all()

    logits = torch.randn(2, 3, 260, device=dev, dtype=torch.float32, requires_grad=True)
    targets = torch.randint(0, 256, (2, 3), device=dev, dtype=torch.long)
    tags_2 = torch.full((2, 3), int(SourceTag.IMAGINED), device=dev, dtype=torch.long)
    modes_2 = torch.tensor([int(ModeFlag.FACTUAL), int(ModeFlag.CREATIVE)], device=dev, dtype=torch.long)

    out = loss_fn(logits, targets, source_tags=tags_2, mode=modes_2)
    out.total.backward()
    assert logits.grad is not None
    assert torch.count_nonzero(logits.grad[0]).item() == 0  # FACTUAL -> IMAGINED zero grad
    assert logits.grad[1].abs().sum().item() > 0.0  # CREATIVE -> IMAGINED active grad


@pytest.mark.eng
@pytest.mark.parametrize(("seq_len", "chunk_size"), [(1, 8), (5, 8), (13, 8), (33, 16)])
def test_delta_rule_scalar_erase_and_non_divisible_seq_lens(seq_len: int, chunk_size: int) -> None:
    dev = torch.device("cuda")
    b, h, d = 2, 3, 8
    q = F.normalize(torch.randn(b, h, seq_len, d, device=dev), dim=-1)
    k = F.normalize(torch.randn(b, h, seq_len, d, device=dev), dim=-1)
    v = torch.randn(b, h, seq_len, d, device=dev)
    a = torch.empty(b, h, seq_len, d, device=dev).uniform_(0.1, 0.99)
    e = torch.empty(b, h, seq_len, 1, device=dev).uniform_(0.05, 1.95)
    w = torch.empty(b, h, seq_len, d, device=dev).uniform_(0.05, 0.95)
    s0 = torch.randn(b, h, d, d, device=dev) * 0.1
    reset = torch.zeros((b, seq_len), device=dev, dtype=torch.bool)
    if seq_len >= 4:
        reset[0, 2] = True

    o_ref, s_ref = delta_rule_recurrent(q, k, v, a, e, w, initial_state=s0, reset_mask=reset)
    o_chk, s_chk = delta_rule_chunkwise(
        q, k, v, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=chunk_size
    )
    assert torch.allclose(o_chk, o_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_chk, s_ref, atol=1e-5, rtol=1e-5)


@pytest.mark.eng
def test_delta_rule_validation_guards() -> None:
    dev = torch.device("cuda")
    empty_q = torch.empty(1, 2, 0, 4, device=dev)
    with pytest.raises(ValueError, match="positive"):
        delta_rule(empty_q, empty_q, empty_q, empty_q, empty_q, empty_q)

    with pytest.raises(ValueError, match="4-D"):
        delta_rule(
            torch.randn(2, 4, device=dev),
            torch.randn(2, 4, device=dev),
            torch.randn(2, 4, device=dev),
            torch.randn(2, 4, device=dev),
            torch.randn(2, 4, device=dev),
            torch.randn(2, 4, device=dev),
        )

    q = torch.randn(1, 2, 4, 4, device=dev)
    with pytest.raises(ValueError, match="bool reset_mask"):
        delta_rule_chunkwise(
            q, q, q, q.abs() + 0.1, q.abs(), q.abs(), reset_mask=torch.zeros((1, 4), device=dev, dtype=torch.long)
        )


@pytest.mark.halu
def test_quote_cursor_close_precedence_and_edge_guards() -> None:
    sam = QuoteAutomaton('He said "hello" today.')
    cursor_close_first = sam.cursor(close_bytes=(ord('"'),), close_precedence=True)
    for b in b"He said ":
        assert cursor_close_first.step(b) is True
    assert cursor_close_first.step(ord('"')) is True
    assert cursor_close_first.closed is True

    cursor_quote_inside = sam.cursor(close_bytes=(ord('"'),), close_precedence=False)
    for b in b'He said "hello"':
        assert cursor_quote_inside.step(b) is True
    assert cursor_quote_inside.closed is False

    # Negative state and empty-source no-op
    sam.add_source(b"")
    with pytest.raises(IndexError):
        sam.next_state(-1, ord("a"))

    # Empty allowed mask raises instead of returning all -inf
    no_close_cursor = QuoteAutomaton("a").cursor(close_bytes=())
    assert no_close_cursor.step(ord("a")) is True
    with pytest.raises(ValueError, match="empty allowed mask"):
        no_close_cursor.apply_logit_mask(torch.zeros(260))


@pytest.mark.bpb
def test_multibyte_utf8_latin_doc_boundaries_and_reset_masks(tmp_path: Path) -> None:
    docs = [
        ("fr", "Café crème et naïve résumé: ∀x∈R, x² ≥ 0.\n", "train"),
        ("de", "Große Straße in Zürich: def f(x): return x * x\n", "train"),
        ("va", "Validierung für Straße café.\n", "val"),
    ]
    shard_dir = _build_corpus_fixture(tmp_path, docs)

    with ShardCorpus(shard_dir, split="train") as corpus:
        assert corpus.total_docs == 2
        doc0_len = len(normalize_utf8_text(docs[0][1]))
        assert int(corpus.doc_offsets[0]) == 0
        assert int(corpus.doc_offsets[1]) == doc0_len

        mask = corpus.document_reset_mask(np.array([0, doc0_len - 2], dtype=np.int64), seq_len=4)
        assert mask.tolist() == [
            [True, False, False, False],
            [False, False, True, False],
        ]

        # Negative start_positions must raise instead of wrapping silently
        with pytest.raises(ValueError, match="out of bounds"):
            corpus.read_windows(np.array([-1], dtype=np.int64), 4)

        loader = ByteWindowLoader(
            corpus,
            batch_size=8,
            context_len=8,
            shuffle=False,
            loop=False,
            respect_doc_boundaries=True,
        )
        expected_windows = (len(normalize_utf8_text(docs[0][1])) - 8) + (
            len(normalize_utf8_text(docs[1][1])) - 8
        )
        seen = sum(b.num_bytes for b in loader)
        assert seen == expected_windows

        # Verify UTF-8 roles on multi-byte Latin bytes
        raw = "café Straße ∑".encode()
        roles = utf8_roles(torch.tensor(list(raw), dtype=torch.long))
        assert roles.shape == (len(raw),)

    assert corpus.is_closed is True


@pytest.mark.bpb
def test_constant_corpus_zero_bpb_gate_and_extended_bigram_vocab(tmp_path: Path) -> None:
    # Constant byte corpus has 0.0 unigram/bigram BPB -> evaluate_phase1_gate must not ZeroDivisionError
    shard_dir = _build_corpus_fixture(
        tmp_path,
        [("tr", "A" * 64, "train"), ("va", "A" * 32, "val")],
    )
    with ShardCorpus(shard_dir, split="train") as tr, ShardCorpus(shard_dir, split="val") as va:
        bigram = ByteBigram(vocab_size=256, smoothing=1.0).fit_corpus(tr)
        mlp = ByteMLP(Phase1ModelConfig(vocab_size=256, context_len=8, embed_dim=8, hidden_dims=(16,))).cuda()
        report = evaluate_phase1_gate(bigram, mlp, va, batch_size=16, device="cuda")
        assert report.unigram_bpb == 0.0
        assert math.isfinite(report.bigram_reduction_pct)
        assert math.isfinite(report.mlp_reduction_pct)

    # Extended vocab > 256 in ByteBigram (e.g. SpecialByte.BOS = 256)
    ext_bigram = ByteBigram(vocab_size=260, smoothing=0.5)
    ext_bigram.update_from_array(np.array([int(SpecialByte.BOS), 65, 66, int(SpecialByte.EOS)], dtype=np.int64))
    logits = ext_bigram.forward_logits(torch.tensor([[int(SpecialByte.BOS)]], dtype=torch.long))
    assert logits.shape == (1, 260)
    assert torch.isfinite(logits).all()


# ---------------------------------------------------------------------------
# 2. Fast-Weight, Numerical Integrity & fp32/bf16 Parity
# ---------------------------------------------------------------------------


@pytest.mark.eng
def test_delta_rule_scalar_erase_f64_gradcheck_and_extreme_decay_reset() -> None:
    torch.manual_seed(12)
    dev = torch.device("cuda")
    b, h, t, d = 1, 2, 7, 4
    q = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=torch.float64), dim=-1).requires_grad_(True)
    k = F.normalize(torch.randn(b, h, t, d, device=dev, dtype=torch.float64), dim=-1).requires_grad_(True)
    v = torch.randn(b, h, t, d, device=dev, dtype=torch.float64, requires_grad=True)
    a = torch.empty(b, h, t, d, device=dev, dtype=torch.float64).uniform_(0.15, 0.95).requires_grad_(True)
    e = torch.empty(b, h, t, 1, device=dev, dtype=torch.float64).uniform_(0.1, 1.8).requires_grad_(True)
    w = torch.empty(b, h, t, d, device=dev, dtype=torch.float64).uniform_(0.1, 0.9).requires_grad_(True)
    s0 = (torch.randn(b, h, d, d, device=dev, dtype=torch.float64) * 0.1).requires_grad_(True)
    reset = torch.zeros((b, t), device=dev, dtype=torch.bool)
    reset[0, 4] = True

    assert torch.autograd.gradcheck(
        lambda q_, k_, v_, a_, e_, w_, s0_: delta_rule_chunkwise(
            q_, k_, v_, a_, e_, w_, initial_state=s0_, reset_mask=reset, chunk_size=4
        ),
        (q, k, v, a, e, w, s0),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-6,
    )

    # Extreme near-zero decay before mid-chunk reset must not corrupt post-reset segment
    a_ext = torch.full((1, 2, 8, 4), 0.9, device=dev, dtype=torch.float32)
    a_ext[:, :, :4, :] = 1e-10
    q32 = F.normalize(torch.randn(1, 2, 8, 4, device=dev), dim=-1)
    k32 = F.normalize(torch.randn(1, 2, 8, 4, device=dev), dim=-1)
    v32 = torch.randn(1, 2, 8, 4, device=dev)
    e32 = torch.ones(1, 2, 8, 1, device=dev) * 0.5
    w32 = torch.ones(1, 2, 8, 4, device=dev) * 0.5
    r8 = torch.zeros((1, 8), device=dev, dtype=torch.bool)
    r8[0, 4] = True
    o_rec, s_rec = delta_rule_recurrent(q32, k32, v32, a_ext, e32, w32, reset_mask=r8)
    o_chk, s_chk = delta_rule_chunkwise(q32, k32, v32, a_ext, e32, w32, reset_mask=r8, chunk_size=8)
    assert torch.allclose(o_chk[:, :, 4:], o_rec[:, :, 4:], atol=1e-5, rtol=1e-5)
    assert torch.allclose(s_chk, s_rec, atol=1e-5, rtol=1e-5)


@pytest.mark.eng
def test_bf16_vs_fp32_parity_across_core_modules() -> None:
    torch.manual_seed(3)
    dev = torch.device("cuda")
    norm = RMSNorm(64).to(dev)
    x = torch.randn(2, 8, 64, device=dev, dtype=torch.float32) * 10.0
    y_f32 = norm(x)
    y_bf16 = norm(x.bfloat16())
    assert y_bf16.dtype == torch.bfloat16
    assert (y_bf16.float() - y_f32).abs().max().item() < 0.1

    mlp = ByteMLP(Phase1ModelConfig(embed_dim=16, hidden_dims=(32, 16))).to(dev)
    ctx = torch.randint(0, 256, (8, 8), device=dev, dtype=torch.long)
    tgt = torch.randint(0, 256, (8,), device=dev, dtype=torch.long)
    loss_f32 = mlp.compute_loss(ctx, tgt, z_loss_weight=1e-4)
    mlp_bf16 = ByteMLP(mlp.config).to(device=dev, dtype=torch.bfloat16)
    mlp_bf16.load_state_dict({k: v.bfloat16() for k, v in mlp.state_dict().items()})
    loss_bf16 = mlp_bf16.compute_loss(ctx, tgt, z_loss_weight=1e-4)
    assert torch.isfinite(loss_bf16.total_loss)
    assert abs(loss_bf16.ce_loss.item() - loss_f32.ce_loss.item()) < 0.05


# ---------------------------------------------------------------------------
# 3. Causal, State & Serialization Equivalence
# ---------------------------------------------------------------------------


@pytest.mark.eng
def test_scalar_erase_causality_and_streaming_step_parity() -> None:
    dev = torch.device("cuda")
    b, h, t, d = 2, 2, 15, 8
    q = F.normalize(torch.randn(b, h, t, d, device=dev), dim=-1)
    k = F.normalize(torch.randn(b, h, t, d, device=dev), dim=-1)
    v = torch.randn(b, h, t, d, device=dev)
    a = torch.empty(b, h, t, d, device=dev).uniform_(0.2, 0.98)
    e = torch.empty(b, h, t, 1, device=dev).uniform_(0.1, 1.8)
    w = torch.empty(b, h, t, d, device=dev).uniform_(0.1, 0.9)
    s0 = torch.randn(b, h, d, d, device=dev) * 0.1
    reset = torch.zeros((b, t), device=dev, dtype=torch.bool)
    reset[0, 5] = True

    o1, s1 = delta_rule_chunkwise(q, k, v, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=6)

    # Future perturbation after index 7 must not alter positions <= 7
    k_alt, v_alt = k.clone(), v.clone()
    k_alt[:, :, 8:] = torch.randn_like(k_alt[:, :, 8:])
    v_alt[:, :, 8:] = torch.randn_like(v_alt[:, :, 8:])
    o2, _ = delta_rule_chunkwise(q, k_alt, v_alt, a, e, w, initial_state=s0, reset_mask=reset, chunk_size=6)
    assert torch.allclose(o1[:, :, :8], o2[:, :, :8], atol=1e-6, rtol=1e-6)

    # Streaming step parity
    s = s0.clone()
    steps = []
    for idx in range(t):
        ot, s = delta_rule_step(
            q[:, :, idx], k[:, :, idx], v[:, :, idx], a[:, :, idx], e[:, :, idx], w[:, :, idx], s, reset=reset[:, idx]
        )
        steps.append(ot)
    assert torch.allclose(torch.stack(steps, dim=-2), o1, atol=1e-5, rtol=1e-5)
    assert torch.allclose(s, s1, atol=1e-5, rtol=1e-5)


@pytest.mark.eng
def test_checkpoint_json_rng_and_phase1_atomic_roundtrip(tmp_path: Path) -> None:
    cfg = EngineConfig(d_model=16, n_heads=2, head_dim=8)
    model = Linear(16, 16, bias=True, use_muon=True)
    opt = build_optimizer(model, cfg.optim)
    x = torch.randn(4, 16)
    opt.zero_grad()
    model(x).sum().backward()
    opt.step()

    ckpt_dir = tmp_path / "eng_ckpt"
    save_checkpoint(ckpt_dir, model, cfg, step=3, optimizer=opt, save_rng=True)
    assert (ckpt_dir / "rng.json").exists()
    assert not (ckpt_dir / "rng.pt").exists()

    fresh = Linear(16, 16, bias=True, use_muon=True)
    fresh_opt = build_optimizer(fresh, cfg.optim)
    load_checkpoint(ckpt_dir, fresh, expected_config=cfg, optimizer=fresh_opt, restore_rng=False)
    assert torch.equal(fresh.weight, model.weight)


# ---------------------------------------------------------------------------
# 4. Interruption & Hardware Resource Teardown
# ---------------------------------------------------------------------------


@pytest.mark.eng
def test_resource_scope_interrupts_cleanup_and_signal_restoration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    cleaned: list[str] = []
    released: list[object] = []

    monkeypatch.setattr(
        "mnemos.runtime.release_device_memory",
        lambda device=None, destroy_dist=False: released.append((device, destroy_dist)),
    )

    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    # Simulated SIGTERM sets stop flag cleanly without raising inside signal handler,
    # then raise_if_stopped() unwinds LIFO callbacks and restores handlers at safe checkpoints.
    def _run_sigterm() -> None:
        with ResourceScope(device="cuda", install_signals=True) as scope:
            scope.register(lambda: cleaned.append("first"))
            scope.register(lambda: cleaned.append("second"))
            os.kill(os.getpid(), signal.SIGTERM)
            assert scope.stop_requested.is_set()
            assert scope.signal_received == int(signal.SIGTERM)
            scope.raise_if_stopped()

    with pytest.raises(SignalInterrupt) as exc_info:
        _run_sigterm()
    assert exc_info.value.signum == int(signal.SIGTERM)
    assert cleaned == ["second", "first"]
    assert released == [("cuda", False)]
    assert signal.getsignal(signal.SIGINT) is prev_sigint
    assert signal.getsignal(signal.SIGTERM) is prev_sigterm

    # Simulated mid-run OOM / exception in train_phase1 closes memmaps & logger
    shard_dir = _build_corpus_fixture(
        tmp_path / "shards",
        [("tr", "MNEMOS byte corpus test string.\n" * 10, "train"), ("va", "MNEMOS val string.\n" * 4, "val")],
    )
    out_dir = tmp_path / "oom_run"

    def _raise_oom(*_args: object, **_kwargs: object) -> object:
        raise RuntimeError("CUDA out of memory (simulated)")

    monkeypatch.setattr(ByteMLP, "compute_loss", _raise_oom)
    tcfg = TrainConfig(
        total_bytes=64 * 5,
        batch_size=64,
        model=Phase1ModelConfig(embed_dim=16, hidden_dims=(32,)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    with pytest.raises(RuntimeError, match="out of memory"):
        train_phase1(shard_dir, out_dir, config=tcfg, device="cuda")

    # No orphaned .tmp checkpoint dirs or leftover active handles
    assert not list((out_dir / "checkpoints").glob(".*.tmp.*"))


@pytest.mark.bpb
def test_shard_builder_abort_leaves_zero_tmp_files_on_validation_error(tmp_path: Path) -> None:
    out_dir = tmp_path / "aborted_shards"

    def _run_invalid_build() -> None:
        with ByteShardBuilder(out_dir, max_shard_bytes=128, min_doc_bytes=4) as builder:
            builder.add_document(
                RawDocument(
                    doc_id="good",
                    text="Valid document content before failure.",
                    source="fixture",
                    license=LicenseClass.PUBLIC_DOMAIN,
                    url="local://good",
                    date="2026-11-28",
                    bucket=DataBucket.ENGLISH,
                    split="train",
                )
            )
            builder.add_document(
                RawDocument(
                    doc_id="bad_date",
                    text="Document with impossible calendar date.",
                    source="fixture",
                    license=LicenseClass.PUBLIC_DOMAIN,
                    url="local://bad",
                    date="2026-02-30",
                    bucket=DataBucket.ENGLISH,
                    split="train",
                )
            )

    with pytest.raises(ValidationError):
        _run_invalid_build()

    assert not list(out_dir.glob("*.tmp"))
    assert not (out_dir / "manifest.jsonl").exists()


@pytest.mark.viz
def test_terminate_process_leaves_zero_zombie_subprocesses() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    assert proc.poll() is None
    terminate_process(proc, timeout=0.5)
    assert proc.poll() is not None


# ---------------------------------------------------------------------------
# 5. Live Plot GUI & Telemetry Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.viz
def test_monitor_handles_empty_stream_nan_inf_pause_and_window_close(tmp_path: Path) -> None:
    assert format_duration(float("nan")) == "--:--"
    assert format_duration(float("inf")) == "--:--"
    assert format_bytes(float("nan")) == "-- B"
    assert format_bytes(-5.0) == "-- B"

    # Empty stream PNG export
    empty_png = tmp_path / "empty.png"
    with LiveTrainingMonitor(
        MonitorConfig(enabled=False, save_png=True, png_dpi=100),
        output_png=empty_png,
    ) as mon:
        assert mon.train_points == 0
    assert empty_png.read_bytes().startswith(_PNG_MAGIC)

    # NaN/Inf spike round-trip through MetricsLogger -> JsonlMetricTailer -> LiveTrainingMonitor
    log_path = tmp_path / "metrics.jsonl"
    spike_png = tmp_path / "spike.png"
    with MetricsLogger(log_path) as logger:
        logger.log_train(
            step=1, bytes_seen=256, train_bpb=3.5, ce_loss=2.4, z_loss=0.01,
            lr=1e-3, grad_norm=0.5, bytes_per_sec=10_000.0, step_ms=5.0,
        )
        logger.log_train(
            step=2, bytes_seen=512, train_bpb=float("nan"), ce_loss=float("inf"), z_loss=0.01,
            lr=1e-3, grad_norm=float("nan"), bytes_per_sec=10_000.0, step_ms=5.0,
        )
        logger.log_train(
            step=3, bytes_seen=768, train_bpb=3.2, ce_loss=2.2, z_loss=0.01,
            lr=9e-4, grad_norm=0.4, bytes_per_sec=11_000.0, step_ms=4.5,
        )

    # Inject a corrupt line and verify JsonlMetricTailer skips cleanly
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write("{corrupt json line\n")

    tailer = JsonlMetricTailer(log_path)
    records = tailer.poll()
    assert len(records) == 3
    assert tailer.skipped_lines == 1

    mon2 = LiveTrainingMonitor(
        MonitorConfig(enabled=False, save_png=True, max_points=100, png_dpi=100),
        output_png=spike_png,
    )
    for rec in records:
        mon2.record(rec)
    assert mon2.non_finite_count == 1
    assert mon2._ema_bpb is not None
    assert math.isfinite(mon2._ema_bpb)

    # Interactive controls & window-close resource release
    mon2.pause()
    assert mon2.paused is True
    mon2.resume()
    assert mon2.paused is False
    mon2.set_show_raw(False)
    assert mon2.show_raw is False
    mon2.set_log_scale(True)
    assert mon2.log_scale is True

    # Manual zoom preservation: user-zoomed axis must keep its custom limits across updates
    assert mon2._axes is not None
    ax_bpb = mon2._axes[0]
    ax_bpb.set_xlim(1.0, 2.5)
    mon2._user_zoomed_axes.add(ax_bpb)
    mon2.record(
        MetricRecord(
            event="train",
            step=4,
            bytes_seen=1024,
            wall_time_s=0.4,
            train_bpb=3.0,
            ce_loss=2.08,
            z_loss=0.01,
            lr=8e-4,
            grad_norm=0.35,
            bytes_per_sec=12_000.0,
            step_ms=4.0,
        )
    )
    mon2._sync_artists()
    assert ax_bpb.get_xlim() == pytest.approx((1.0, 2.5))
    mon2.reset_zoom()
    mon2._sync_artists()
    assert ax_bpb.get_xlim()[1] > 2.5

    mon2.save_snapshot(spike_png)
    assert spike_png.read_bytes().startswith(_PNG_MAGIC)

    mon2._on_window_close(None)
    assert mon2.is_interactive is False
    assert mon2._fig is None
    assert mon2._lines == {}
    mon2.close(save_png=False)


@pytest.mark.viz
def test_monitor_high_frequency_burst_decimation_preserves_bounds(tmp_path: Path) -> None:
    cfg = MonitorConfig(enabled=False, save_png=True, max_points=120, png_dpi=80)
    out_png = tmp_path / "burst.png"
    t0 = time.perf_counter()
    with LiveTrainingMonitor(cfg, output_png=out_png) as mon:
        for step in range(1, 5001):
            gnorm = 42.0 if step == 2500 else 0.5
            mon.record(
                MetricRecord(
                    event="train",
                    step=step,
                    bytes_seen=step * 256,
                    wall_time_s=step * 0.001,
                    train_bpb=4.0 - 2.0 * (step / 5000.0),
                    ce_loss=2.5,
                    z_loss=0.01,
                    lr=1e-3,
                    grad_norm=gnorm,
                    bytes_per_sec=50_000.0,
                    step_ms=2.0,
                )
            )
        assert cfg.max_points is not None
        assert mon.train_points <= cfg.max_points
        assert max(mon._t_gnorm_raw) == 42.0  # Min-max decimation preserved the spike
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0
    assert out_png.read_bytes().startswith(_PNG_MAGIC)


@pytest.mark.viz
def test_cli_monitor_once_writes_single_png(tmp_path: Path) -> None:
    log_path = tmp_path / "m.jsonl"
    png_path = tmp_path / "m.png"
    with MetricsLogger(log_path) as logger:
        logger.log_train(
            step=1, bytes_seen=256, train_bpb=3.8, ce_loss=2.6, z_loss=0.01,
            lr=1e-3, grad_norm=0.4, bytes_per_sec=10_000.0, step_ms=2.0,
        )
    rc = monitor_cli_main(["--log", str(log_path), "--once", "--no-gui", "--save-png", str(png_path)])
    assert rc == 0
    assert png_path.read_bytes().startswith(_PNG_MAGIC)


# ---------------------------------------------------------------------------
# 6. Compiler Readiness & TorchTPU Path Checks
# ---------------------------------------------------------------------------


@pytest.mark.eng
def test_torch_compile_fullgraph_on_core_blocks() -> None:
    torch._dynamo.reset()
    dev = torch.device("cuda")
    emb = ByteEmbedding(16).to(dev)
    norm = RMSNorm(16).to(dev)
    loss_fn = ByteLoss(z_loss_weight=1e-4).to(dev)
    mlp = ByteMLP(Phase1ModelConfig(embed_dim=16, hidden_dims=(32,))).to(dev)

    def _core_fn(
        ids: torch.Tensor,
        targets: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        e: torch.Tensor,
        w: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = norm(emb(ids))
        o, _ = delta_rule_chunkwise(q, k, v, a, e, w, chunk_size=4)
        mlp_logits = mlp(ids)
        loss_out = loss_fn(mlp_logits.unsqueeze(1), targets.unsqueeze(1))
        return x, o, loss_out.total

    compiled = torch.compile(_core_fn, backend="aot_eager", fullgraph=True, dynamic=False)
    ids = torch.randint(0, 256, (2, 8), device=dev, dtype=torch.long)
    targets = torch.randint(0, 256, (2,), device=dev, dtype=torch.long)
    q = F.normalize(torch.randn(2, 2, 8, 8, device=dev), dim=-1)
    k = F.normalize(torch.randn(2, 2, 8, 8, device=dev), dim=-1)
    v = torch.randn(2, 2, 8, 8, device=dev)
    a = torch.full((2, 2, 8, 8), 0.9, device=dev)
    e_scalar = torch.full((2, 2, 8, 1), 0.5, device=dev)
    e_vec = torch.full((2, 2, 8, 8), 0.5, device=dev)
    w = torch.full((2, 2, 8, 8), 0.5, device=dev)

    x_out, o_out, tot = compiled(ids, targets, q, k, v, a, e_scalar, w)
    assert torch.isfinite(x_out).all()
    assert torch.isfinite(o_out).all()
    assert torch.isfinite(tot)

    _, o_vec, _ = compiled(ids, targets, q, k, v, a, e_vec, w)
    assert torch.allclose(o_vec, o_out, atol=1e-5, rtol=1e-5)


@pytest.mark.eng
def test_non_cuda_rejected_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in ("cpu", "tpu", "mps", "xla"):
        with pytest.raises(ValueError, match="Unsupported device"):
            get_device(bad)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(RuntimeError, match="CUDA"):
        get_device("auto")


@pytest.mark.eng
def test_cli_gate_and_eval_smoke(tmp_path: Path) -> None:
    rc = gate_cli_main(["-m", "halu", "--device", "cuda", "tests/test_config.py"])
    assert rc == 0

    shard_dir = _build_corpus_fixture(
        tmp_path / "eval_shards",
        [("tr", "MNEMOS eval smoke text.\n" * 8, "train"), ("va", "MNEMOS eval val text.\n" * 4, "val")],
    )
    out_json = tmp_path / "eval_out.json"
    rc_eval = eval_cli_main(["--shard-dir", str(shard_dir), "--split", "val", "--out", str(out_json)])
    assert rc_eval == 0
    assert json.loads(out_json.read_text(encoding="utf-8"))["split"] == "val"


@pytest.mark.eng
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_cuda_compile_bf16_parity_and_cudagraph_train_smoke(tmp_path: Path) -> None:
    torch._dynamo.reset()
    dev = torch.device("cuda")
    mlp_f32 = ByteMLP(Phase1ModelConfig(embed_dim=16, hidden_dims=(32, 16))).to(dev)
    mlp_bf16 = ByteMLP(mlp_f32.config).to(device=dev, dtype=torch.bfloat16)
    mlp_bf16.load_state_dict({k: v.bfloat16() for k, v in mlp_f32.state_dict().items()})
    ctx = torch.randint(0, 256, (16, 8), device=dev, dtype=torch.long)
    tgt = torch.randint(0, 256, (16,), device=dev, dtype=torch.long)
    loss_f32 = mlp_f32.compute_loss(ctx, tgt, z_loss_weight=1e-4)
    loss_bf16 = mlp_bf16.compute_loss(ctx, tgt, z_loss_weight=1e-4)
    assert abs(loss_bf16.ce_loss.item() - loss_f32.ce_loss.item()) < 0.05

    spec = probe_device(dev)
    compiled_fwd = compile_step(
        lambda c, t: mlp_f32.compute_loss(c, t).total_loss,
        spec,
        enable=True,
        fullgraph=True,
        dynamic=False,
    )
    compiled_loss = compiled_fwd(ctx, tgt)
    assert torch.isfinite(compiled_loss)

    prose = (
        "MNEMOS byte-level CUDA Graph smoke test corpus for Phase 1. "
        "Repeating structured Latin UTF-8 text guarantees rapid learning. "
    )
    shard_dir = _build_corpus_fixture(
        tmp_path / "cuda_shards",
        [("tr", prose * 40, "train"), ("va", prose * 8, "val")],
    )
    out_dir = tmp_path / "cuda_run"
    cfg = TrainConfig(
        run_name="cuda-graph-smoke",
        total_bytes=256 * 20,
        batch_size=256,
        window_chunk_len=64,
        lr=5e-3,
        log_every_steps=5,
        eval_every_steps=100,
        checkpoint_every_steps=10,
        compile_model=True,
        deterministic=False,
        model=Phase1ModelConfig(embed_dim=16, hidden_dims=(64, 32)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    res = train_phase1(shard_dir, out_dir, config=cfg, device="cuda", max_steps=20)
    assert res.steps_completed == 20
    assert (res.final_checkpoint / "weights.safetensors").exists()
    recs = [r for r in JsonlMetricTailer(res.metrics_path).poll() if r.event == "train"]
    assert recs[0].train_bpb is not None
    assert recs[-1].train_bpb is not None
    assert recs[-1].train_bpb < recs[0].train_bpb
