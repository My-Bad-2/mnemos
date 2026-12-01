from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from pydantic import ValidationError

from mnemos.cli.download import main as download_cli_main
from mnemos.cli.generate import main as generate_cli_main
from mnemos.cli.monitor import main as monitor_cli_main
from mnemos.cli.shard import main as shard_cli_main
from mnemos.cli.train import main as train_cli_main
from mnemos.config import (
    DataBucket,
    LicenseClass,
    MonitorConfig,
    OptimConfig,
    Phase1ModelConfig,
    TrainConfig,
)
from mnemos.data.download import download_url, stream_http_download
from mnemos.data.loader import ShardCorpus
from mnemos.data.parquet import ParquetByteIterableDataset, iter_parquet_rows
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.infer import ByteGenerator, GenerationConfig, GenerationSession
from mnemos.io.checkpoint import prune_checkpoints
from mnemos.models.mlp import ByteMLP
from mnemos.runtime import ResourceScope
from mnemos.train.loop import train_phase1
from mnemos.viz.dashboard import LiveTrainingMonitor
from mnemos.viz.logger import JsonlMetricTailer, MetricRecord

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from torch import Tensor


class _RepeatingByteModel:
    """Deterministic toy byte model outputting a fixed sequence followed by spaces."""

    def __init__(self, pattern: bytes) -> None:
        self.pattern = pattern
        self.vocab_size = 256
        self.device = torch.device("cpu")

    def _logits(self, pos: int) -> Tensor:
        logits = torch.full((256,), -30.0, dtype=torch.float32)
        logits[self.pattern[pos % len(self.pattern)]] = 10.0
        return logits

    def prefill(self, prompt_bytes: Tensor) -> tuple[Tensor, int]:
        _ = prompt_bytes
        return self._logits(0), 1

    def step(self, next_byte: Tensor, state: int) -> tuple[Tensor, int]:
        _ = next_byte
        return self._logits(state), state + 1


def _write_sample_parquet(path: Path, rows: list[str]) -> Path:
    table = pa.table({"text": pa.array(rows, type=pa.string())})
    pq.write_table(table, str(path))
    return path


@pytest.mark.eng
def test_unlimited_config_defaults_and_large_bounds() -> None:
    mcfg = Phase1ModelConfig(context_len=128, embed_dim=8, hidden_dims=(16,))
    mlp = ByteMLP(mcfg).cuda()
    logits = mlp(torch.randint(0, 256, (2, 128), device="cuda", dtype=torch.long))
    assert logits.shape == (2, 256)

    ocfg = OptimConfig(muon_ns_steps=25)
    assert ocfg.muon_ns_steps == 25

    mon_cfg = MonitorConfig(png_dpi=800)
    assert mon_cfg.max_points is None
    assert mon_cfg.png_dpi == 800

    tcfg = TrainConfig()
    assert tcfg.total_bytes is None
    assert tcfg.epochs is None
    assert tcfg.max_steps is None
    assert tcfg.keep_last_checkpoints is None
    assert tcfg.total_steps is None


@pytest.mark.viz
def test_live_monitor_and_tailer_unbounded_vs_explicit_cap(tmp_path: Path) -> None:
    # 1. Unlimited monitor keeps > 2000 train AND > 2000 eval points without decimation
    mon = LiveTrainingMonitor(MonitorConfig(enabled=False, save_png=True))
    for i in range(1, 2201):
        mon.record(
            MetricRecord(
                event="train",
                step=i,
                bytes_seen=i * 256,
                wall_time_s=i * 0.001,
                train_bpb=3.5,
                ce_loss=2.4,
                z_loss=0.01,
                lr=1e-3,
                grad_norm=0.5,
                bytes_per_sec=100_000.0,
                step_ms=2.0,
            )
        )
        mon.record(
            MetricRecord(
                event="eval",
                step=i,
                bytes_seen=i * 256,
                wall_time_s=i * 0.001,
                val_bpb=3.4,
                ce_loss=2.35,
            )
        )
    assert mon.train_points == 2200
    assert mon.eval_points == 2200
    mon.close(save_png=False)

    # 2. Explicit small max_points cap enforces strict decimation on both train & eval series
    capped_png = tmp_path / "capped.png"
    log_path = tmp_path / "long_line.jsonl"
    long_rec = MetricRecord(
        event="train",
        step=1,
        bytes_seen=256,
        wall_time_s=0.1,
        train_bpb=3.2,
        extra={"payload": "x" * 240},
    )
    log_path.write_text(long_rec.to_json() + "\n", encoding="utf-8")

    # JsonlMetricTailer with default max_line_bytes=None handles lines > max_read_bytes without skipping
    tailer_unlimited = JsonlMetricTailer(log_path, max_read_bytes=64)
    recs = tailer_unlimited.poll()
    assert len(recs) == 1
    assert tailer_unlimited.skipped_lines == 0

    # Explicit max_line_bytes skips oversized line safely
    tailer_capped = JsonlMetricTailer(log_path, max_read_bytes=64, max_line_bytes=128)
    assert tailer_capped.poll() == []
    assert tailer_capped.skipped_lines == 1

    rc = monitor_cli_main(
        [
            "--log",
            str(log_path),
            "--once",
            "--no-gui",
            "--max-points",
            "1",
            "--save-png",
            str(capped_png),
        ]
    )
    assert rc == 0
    assert capped_png.exists()


@pytest.mark.eng
def test_generation_unlimited_default_and_zero_one_caps() -> None:
    # Unbounded max_bytes=None generates > 256 bytes (past old default) until --stop
    prefix = b"A" * 310 + b"<STOP>"
    model = _RepeatingByteModel(prefix)
    gen = ByteGenerator(model)
    session = GenerationSession()
    out, updated = gen.generate_bytes(
        b"",
        GenerationConfig(temperature=0.0, stop_sequences=(b"<STOP>",)),
        session=session,
    )
    assert len(out) == 310
    assert len(updated.seen_bytes) <= 256

    # Explicit boundary caps max_bytes=0 and max_bytes=1
    assert gen.generate_bytes(b"hi", GenerationConfig(max_bytes=0, temperature=0.0))[0] == b""
    assert gen.generate_bytes(b"hi", GenerationConfig(max_bytes=1, temperature=0.0))[0] == b"A"


@pytest.mark.bpb
def test_sharding_and_parquet_unlimited_defaults_and_caps(tmp_path: Path) -> None:
    # Default min_doc_bytes=1 keeps single-byte docs & max_shard_bytes=None writes single shard
    docs_dir = tmp_path / "inputs"
    docs_dir.mkdir()
    p1 = _write_sample_parquet(docs_dir / "a.parquet", ["x", "Document alpha 123", "Document beta 456"])
    p2 = _write_sample_parquet(docs_dir / "b.parquet", ["Document gamma 789", "Document delta 012"])

    rows_all = list(iter_parquet_rows([p1, p2]))
    assert len(rows_all) == 5

    # Explicit max_rows & max_files caps (including 0 and 1)
    assert list(iter_parquet_rows([p1, p2], max_rows=0)) == []
    assert list(iter_parquet_rows([p1, p2], max_files=0)) == []
    assert len(list(iter_parquet_rows([p1, p2], max_rows=2))) == 2
    assert len(list(iter_parquet_rows([p1, p2], max_files=1))) == 3

    ds_zero = ParquetByteIterableDataset([p1, p2], seq_len=4, max_files=0)
    assert list(ds_zero) == []
    ds_one = ParquetByteIterableDataset([p1, p2], seq_len=4, max_rows=1, max_files=1, drop_last=False)
    assert len(list(ds_one)) >= 1

    # Single-byte document preserved & unrolled single shard by default
    shard_unbounded = tmp_path / "shard_unbounded"
    rc = shard_cli_main(
        [
            "--input",
            str(docs_dir),
            "--output-dir",
            str(shard_unbounded),
            "--val-frac",
            "0.0",
            "--test-frac",
            "0.0",
        ]
    )
    assert rc == 0
    meta_unbounded = json.loads((shard_unbounded / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta_unbounded["docs_written"] == 5
    assert meta_unbounded["shard_counts"]["train"] == 1

    # Explicit caps: --max-docs 0, --max-docs 1, --max-bytes 20, --max-files 1
    shard_zero = tmp_path / "shard_zero"
    assert shard_cli_main(["--input", str(docs_dir), "--output-dir", str(shard_zero), "--max-docs", "0"]) == 0
    assert json.loads((shard_zero / "dataset_meta.json").read_text(encoding="utf-8"))["docs_written"] == 0

    shard_cap = tmp_path / "shard_cap"
    rc_cap = shard_cli_main(
        [
            "--input",
            str(docs_dir),
            "--output-dir",
            str(shard_cap),
            "--max-files",
            "1",
            "--max-docs",
            "2",
            "--max-bytes",
            "100",
            "--max-shard-bytes",
            "8",
            "--val-frac",
            "0.0",
            "--test-frac",
            "0.0",
        ]
    )
    assert rc_cap == 0
    meta_cap = json.loads((shard_cap / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta_cap["docs_written"] == 2
    assert meta_cap["total_bytes"] <= 100

    # Explicit byte budget cap stops ByteShardBuilder cleanly at 0 bytes
    zero_bytes_dir = tmp_path / "zero_bytes"
    with ByteShardBuilder(zero_bytes_dir, max_bytes=0) as b:
        b.add_document(
            RawDocument(
                doc_id="d0",
                text="abc",
                source="s",
                license=LicenseClass.PUBLIC_DOMAIN,
                url="u",
                date="2026-11-29",
                bucket=DataBucket.ENGLISH,
            )
        )
        stats = b.finalize()
    assert stats.docs_written == 0


@pytest.mark.bpb
def test_training_unbounded_default_epochs_zero_steps_and_no_prune(tmp_path: Path) -> None:
    shard_dir = tmp_path / "shards"
    with ByteShardBuilder(shard_dir, val_frac=0.0, test_frac=0.0) as builder:
        for i in range(4):
            builder.add_document(
                RawDocument(
                    doc_id=f"d{i}",
                    text=f"[Doc {i}] MNEMOS unlimited training test sequence.\n" * 6,
                    source="fixture",
                    license=LicenseClass.PUBLIC_DOMAIN,
                    url=f"local://{i}",
                    date="2026-11-29",
                    bucket=DataBucket.ENGLISH,
                    split="train",
                )
            )
        builder.add_document(
            RawDocument(
                doc_id="v0",
                text="MNEMOS val text sequence for epoch check.\n" * 4,
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url="local://v",
                date="2026-11-29",
                bucket=DataBucket.ENGLISH,
                split="val",
            )
        )
        builder.finalize()

    # Create 4 fake checkpoints and verify prune_checkpoints(keep_last=None) removes 0 dirs
    ckpt_probe = tmp_path / "ckpt_probe"
    for i in range(1, 5):
        d = ckpt_probe / f"step_{i:04d}"
        d.mkdir(parents=True)
        (d / "meta.json").write_text(json.dumps({"step": i}), encoding="utf-8")
    assert prune_checkpoints(ckpt_probe) == []
    assert len(list(ckpt_probe.iterdir())) == 4
    assert len(prune_checkpoints(ckpt_probe, keep_last=2)) == 2
    assert len(list(ckpt_probe.iterdir())) == 2

    # 1. max_steps=0 runs cleanly with 0 training steps and exports final checkpoint
    out_zero = tmp_path / "run_zero"
    cfg_zero = TrainConfig(
        batch_size=32,
        model=Phase1ModelConfig(embed_dim=8, hidden_dims=(16,)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    res_zero = train_phase1(shard_dir, out_zero, config=cfg_zero, device="cuda", max_steps=0)
    assert res_zero.steps_completed == 0
    assert res_zero.bytes_seen == 0

    # 2. keep_last_checkpoints=None keeps every intermediate checkpoint; epochs bounds total_bytes
    with ShardCorpus(shard_dir, split="train") as tr:
        train_total_bytes = tr.total_bytes
    out_epochs = tmp_path / "run_epochs"
    cfg_epochs = TrainConfig(
        epochs=0.25,
        batch_size=32,
        eval_every_steps=100,
        checkpoint_every_steps=2,
        keep_last_checkpoints=None,
        model=Phase1ModelConfig(embed_dim=8, hidden_dims=(16,)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    res_ep = train_phase1(shard_dir, out_epochs, config=cfg_epochs, device="cuda")
    expected_steps = max(1, round(train_total_bytes * 0.25) // 32)
    assert res_ep.steps_completed >= 1
    assert res_ep.steps_completed <= expected_steps + 1
    kept_ckpts = list((out_epochs / "checkpoints").glob("step_*"))
    assert len(kept_ckpts) >= (res_ep.steps_completed - 1) // 2


@pytest.mark.eng
def test_downloader_unlimited_retries_and_max_caps(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from mnemos.data.download import DownloadError

    class _StubResp:
        def __init__(self, *, status_code: int, body: bytes = b"", headers: dict[str, str] | None = None) -> None:
            self.status_code = status_code
            self._body = body
            self.headers = headers or {}
            self.url = "https://example.org/file.bin"

        def iter_content(self, chunk_size: int = 8192):
            for idx in range(0, len(self._body), chunk_size):
                yield self._body[idx : idx + chunk_size]

        def close(self) -> None:
            return None

    class _StubSess:
        def __init__(self, outcomes: list[_StubResp]) -> None:
            self._outcomes = list(outcomes)
            self.calls: list[dict[str, Any]] = []

        def get(self, url: str, **kwargs: Any) -> _StubResp:
            self.calls.append({"url": url, **kwargs})
            return self._outcomes.pop(0)

        def close(self) -> None:
            return None

    # retries=None survives > 3 transient 503 responses (old cap was 3)
    outcomes = [_StubResp(status_code=503, headers={"Retry-After": "0"}) for _ in range(5)]
    outcomes.append(_StubResp(status_code=200, body=b"ok-after-5-retries"))
    sess = _StubSess(outcomes)
    dest = tmp_path / "retried.bin"
    with ResourceScope(install_signals=False) as scope:
        stream_http_download("https://example.org/f.bin", dest, scope=scope, session=sess, quiet=True)
    assert dest.read_bytes() == b"ok-after-5-retries"
    assert len(sess.calls) == 6
    assert sess.calls[0]["timeout"] is None

    # Explicit max_bytes enforcement aborts & cleans partial files
    sess_big = _StubSess([_StubResp(status_code=200, body=b"0123456789abcdef")])
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: sess_big)

    with pytest.raises(DownloadError, match="max_bytes"):
        download_url(
            "https://example.org/big.bin",
            out_dir=tmp_path,
            extract=False,
            max_bytes=8,
            quiet=True,
        )
    assert not (tmp_path / "big.bin").exists()


@pytest.mark.eng
def test_invalid_limit_flags_fail_fast(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        TrainConfig(total_bytes=0)
    with pytest.raises(ValidationError):
        TrainConfig(epochs=0.0)
    with pytest.raises(ValidationError):
        TrainConfig(max_steps=-1)
    with pytest.raises(ValidationError):
        TrainConfig(keep_last_checkpoints=-1)
    with pytest.raises(ValueError, match="max_bytes"):
        GenerationConfig(max_bytes=-1)
    with pytest.raises(ValueError, match="--max-files"):
        shard_cli_main(["--input", str(tmp_path), "--output-dir", str(tmp_path / "o"), "--max-files", "-1"])
    assert download_cli_main(["url", "https://example.org/a.txt", "--retries", "-1"]) == 1
    assert download_cli_main(["url", "https://example.org/a.txt", "--timeout", "0"]) == 1
    assert download_cli_main(["url", "https://example.org/a.txt", "--max-bytes", "-5"]) == 1
    with pytest.raises(ValueError, match="retries"):
        download_url("https://example.org/a.txt", out_dir=tmp_path, retries=-1)
    with pytest.raises(ValidationError):
        train_cli_main(
            [
                "--shard-dir",
                str(tmp_path),
                "--output-dir",
                str(tmp_path / "o"),
                "--max-steps",
                "-1",
                "--device",
                "cuda",
            ]
        )
    with pytest.raises(ValidationError):
        monitor_cli_main(["--log", str(tmp_path / "m.jsonl"), "--once", "--no-gui", "--max-points", "0"])
    with pytest.raises(ValueError, match="max_bytes"):
        generate_cli_main(["--checkpoint", str(tmp_path), "--max-bytes", "-1", "--device", "cuda"])


@pytest.mark.bpb
def test_phase2_unlimited_defaults_and_cli_flags(tmp_path: Path) -> None:
    import inspect

    from mnemos.cli.eval_p2 import build_parser as build_eval_p2_parser
    from mnemos.cli.train_p2 import build_parser as build_train_p2_parser
    from mnemos.config import Phase2TrainConfig
    from mnemos.train.probes import evaluate_memory_utilization

    p2_cfg = Phase2TrainConfig()
    assert p2_cfg.total_bytes is None
    assert p2_cfg.epochs is None
    assert p2_cfg.max_steps is None
    assert p2_cfg.keep_last_checkpoints is None
    assert p2_cfg.total_steps is None
    assert p2_cfg.warmup_steps == 0
    assert p2_cfg.monitor.max_points is None

    train_p2_args = build_train_p2_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")]
    )
    assert train_p2_args.total_bytes is None
    assert train_p2_args.epochs is None
    assert train_p2_args.max_steps is None
    assert train_p2_args.val_max_bytes is None
    assert train_p2_args.keep_last_checkpoints is None
    assert train_p2_args.max_points is None

    eval_p2_args = build_eval_p2_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--checkpoint", str(tmp_path)]
    )
    assert eval_p2_args.max_bytes is None
    assert eval_p2_args.max_sequences is None

    sig = inspect.signature(evaluate_memory_utilization)
    assert sig.parameters["early_range"].default is None
    assert sig.parameters["late_range"].default is None
    assert sig.parameters["max_sequences"].default is None
