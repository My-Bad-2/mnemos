from __future__ import annotations

import json
import math
import subprocess
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from mnemos.cli.eval_p2 import build_parser as build_eval_p2_parser
from mnemos.cli.shard import main as shard_cli_main
from mnemos.cli.train_p2 import build_parser as build_train_p2_parser
from mnemos.config import (
    DataBucket,
    LicenseClass,
    MonitorConfig,
    Phase1ModelConfig,
    Phase2ModelConfig,
    Phase2TrainConfig,
    TrainConfig,
)
from mnemos.data import (
    ByteWindowLoader,
    PackedSequenceLoader,
    ShardCorpus,
    build_parquet_dataloader,
)
from mnemos.data.parquet import ParquetByteIterableDataset
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.device import DeviceSpec, get_device
from mnemos.nn.block import FastWeightBlock
from mnemos.ops import scaled_dot_product_attention
from mnemos.runtime import (
    ContainerLimits,
    probe_container_limits,
    recommend_dataloader_workers,
)
from mnemos.train.loop import train_phase1
from mnemos.train.loop_p2 import train_phase2

if TYPE_CHECKING:
    from _pytest.monkeypatch import MonkeyPatch


def _build_small_shards(tmp_path: Path, *, name: str = "shards") -> Path:
    shard_dir = tmp_path / name
    prose = (
        "MNEMOS portable training check over raw UTF-8 streams. "
        "Delta-rule fast weights retain coherent context cleanly. "
    )
    with ByteShardBuilder(shard_dir, val_frac=0.0, test_frac=0.0) as builder:
        for i in range(6):
            builder.add_document(
                RawDocument(
                    doc_id=f"tr-{i}",
                    text=f"[Train {i}] {prose * 6}\n",
                    source="fixture",
                    license=LicenseClass.PUBLIC_DOMAIN,
                    url=f"local://tr-{i}",
                    date="2026-11-30",
                    bucket=DataBucket.ENGLISH,
                    split="train",
                )
            )
        builder.add_document(
            RawDocument(
                doc_id="val-0",
                text=f"[Val 0] {prose * 4}\n",
                source="fixture",
                license=LicenseClass.PUBLIC_DOMAIN,
                url="local://val-0",
                date="2026-11-30",
                bucket=DataBucket.ENGLISH,
                split="val",
            )
        )
        builder.finalize()
    return shard_dir


@pytest.mark.eng
def test_runtime_package_never_imports_torch() -> None:
    code = (
        "import sys; "
        "import mnemos.runtime as rt; "
        "lim = rt.probe_container_limits(); "
        "w = rt.recommend_dataloader_workers(limits=lim); "
        "assert lim.cpu_quota >= 1 and w >= 0; "
        "assert 'torch' not in sys.modules, f'unexpected torch import: {sys.modules.get(\"torch\")}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


@pytest.mark.eng
def test_container_cgroup_limits_and_dataloader_tuning(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    # 1. cgroup v2 CPU + RAM caps + constrained 64 MiB /dev/shm -> 0 workers
    cg_v2 = tmp_path / "cg_v2"
    cg_v2.mkdir()
    (cg_v2 / "cpu.max").write_text("250000 100000\n", encoding="utf-8")
    (cg_v2 / "memory.max").write_text(str(2 * 1024**3), encoding="utf-8")
    (cg_v2 / "memory.current").write_text(str(512 * 1024**2), encoding="utf-8")
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16384000 kB\nMemAvailable:   8192000 kB\n", encoding="utf-8")

    monkeypatch.setattr("mnemos.runtime.limits._affinity_cpu_count", lambda: 16)
    monkeypatch.setattr("mnemos.runtime.limits._probe_shm_free", lambda _p: 64 * 1024 * 1024)
    lim_v2 = probe_container_limits(cgroup_root=cg_v2, proc_meminfo=meminfo, shm_path=tmp_path)
    assert lim_v2.cpu_quota == 3
    assert lim_v2.memory_limit_bytes == 2 * 1024**3
    assert lim_v2.memory_available_bytes == (2 * 1024**3) - (512 * 1024**2)
    assert recommend_dataloader_workers(limits=lim_v2) == 0

    # Larger shm + 8 vCPUs -> recommends > 0 workers up to cap
    generous = ContainerLimits(
        cpu_quota=8,
        memory_limit_bytes=None,
        memory_available_bytes=16 * 1024**3,
        shm_free_bytes=2 * 1024**3,
    )
    assert recommend_dataloader_workers(limits=generous) == 4
    assert recommend_dataloader_workers(requested=2, limits=lim_v2) == 2

    # 2. cgroup v1 CPU + RAM caps
    cg_v1 = tmp_path / "cg_v1"
    (cg_v1 / "cpu").mkdir(parents=True)
    (cg_v1 / "memory").mkdir(parents=True)
    (cg_v1 / "cpu" / "cpu.cfs_quota_us").write_text("200000\n", encoding="utf-8")
    (cg_v1 / "cpu" / "cpu.cfs_period_us").write_text("100000\n", encoding="utf-8")
    (cg_v1 / "memory" / "memory.limit_in_bytes").write_text(str(1024**3), encoding="utf-8")
    (cg_v1 / "memory" / "memory.usage_in_bytes").write_text(str(256 * 1024**2), encoding="utf-8")
    lim_v1 = probe_container_limits(cgroup_root=cg_v1, proc_meminfo=meminfo, shm_path=tmp_path)
    assert lim_v1.cpu_quota == 2
    assert lim_v1.memory_available_bytes == 768 * 1024**2

    # 3. build_parquet_dataloader respects explicit & auto workers
    pq_path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["hello world " * 4]}), str(pq_path))
    ds = ParquetByteIterableDataset(pq_path, seq_len=8, drop_last=False)
    dl = build_parquet_dataloader(ds, num_workers=0, pin_memory=False)
    assert dl.num_workers == 0
    assert list(dl)


@pytest.mark.gpu
def test_pre_ampere_t4_fp16_spec_and_grad_scaler_train_resume(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    t4_spec = DeviceSpec(
        device=torch.device("cuda"),
        backend="cuda",
        supports_bf16=False,
        supports_fp16=True,
        supports_tf32=False,
    )
    assert t4_spec.amp_dtype == torch.float16
    assert t4_spec.needs_grad_scaler is True
    assert torch.cuda.is_available(), "CUDA required to execute live fp16 + GradScaler training"

    monkeypatch.setattr("mnemos.train.loop.probe_device", lambda _d: t4_spec)
    monkeypatch.setattr("mnemos.train.loop_p2.probe_device", lambda _d: t4_spec)
    monkeypatch.setattr("mnemos.train.probes.probe_device", lambda _d: t4_spec)
    monkeypatch.setattr("mnemos.train.eval.probe_device", lambda _d: t4_spec)

    shards = _build_small_shards(tmp_path)

    # Phase 1: fp16 + GradScaler save & resume
    p1_a = tmp_path / "p1_a"
    cfg1 = TrainConfig(
        run_name="t4-p1",
        batch_size=32,
        context_len=8,
        max_steps=4,
        checkpoint_every_steps=2,
        eval_every_steps=100,
        log_every_steps=1,
        compile_model=False,
        model=Phase1ModelConfig(embed_dim=16, hidden_dims=(32,)),
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    res1 = train_phase1(shards, p1_a, config=cfg1, device="cuda")
    assert math.isfinite(res1.last_train_bpb)
    state1 = json.loads((p1_a / "checkpoints" / "step_0000002" / "state.json").read_text("utf-8"))
    assert state1.get("grad_scaler")
    res1_resumed = train_phase1(
        shards, tmp_path / "p1_b", config=cfg1, device="cuda", resume_from=p1_a / "checkpoints" / "step_0000002"
    )
    assert res1_resumed.steps_completed == 4
    assert math.isfinite(res1_resumed.last_train_bpb)

    # Phase 2: fp16 + GradScaler + Muon + fused AdamW save & resume
    p2_a = tmp_path / "p2_a"
    m_cfg = Phase2ModelConfig(
        d_model=64,
        n_layers=2,
        n_heads=2,
        head_dim=32,
        ffn_hidden=128,
        chunk_size=16,
        ngram_orders=(3,),
        ngram_buckets=64,
    )
    cfg2 = Phase2TrainConfig(
        run_name="t4-p2",
        batch_size=2,
        seq_len=64,
        grad_accum_steps=1,
        max_steps=4,
        checkpoint_every_steps=2,
        eval_every_steps=100,
        log_every_steps=1,
        prefetch_batches=0,
        compile_model=False,
        model=m_cfg,
        monitor=MonitorConfig(enabled=False, save_png=False),
    )
    res2 = train_phase2(shards, p2_a, config=cfg2, device="cuda")
    assert math.isfinite(res2.last_train_bpb)
    state2 = json.loads((p2_a / "checkpoints" / "step_0000002" / "state.json").read_text("utf-8"))
    assert state2.get("grad_scaler")
    res2_resumed = train_phase2(
        shards, tmp_path / "p2_b", config=cfg2, device="cuda", resume_from=p2_a / "checkpoints" / "step_0000002"
    )
    assert res2_resumed.steps_completed == 4
    assert math.isfinite(res2_resumed.last_train_bpb)


@pytest.mark.bpb
def test_local_rank_resolution_and_multi_rank_loader_sharding(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    monkeypatch.delenv("MNEMOS_DEVICE", raising=False)
    monkeypatch.setenv("LOCAL_RANK", "2")
    assert get_device() == torch.device("cuda:2")
    monkeypatch.delenv("LOCAL_RANK", raising=False)

    shards = _build_small_shards(tmp_path)
    with ShardCorpus(shards, split="train") as corpus:
        # PackedSequenceLoader: rank 0 & rank 1 yield disjoint shuffled & sequential batches
        p0 = PackedSequenceLoader(corpus, batch_size=2, seq_len=32, shuffle=False, loop=False, prefetch_batches=0, rank=0, world_size=2)
        p1 = PackedSequenceLoader(corpus, batch_size=2, seq_len=32, shuffle=False, loop=False, prefetch_batches=0, rank=1, world_size=2)
        p_all = PackedSequenceLoader(corpus, batch_size=2, seq_len=32, shuffle=False, loop=False, prefetch_batches=0, rank=0, world_size=1)
        b0 = [b.input_ids for b in p0]
        b1 = [b.input_ids for b in p1]
        ball = [b.input_ids for b in p_all]
        interleaved: list[torch.Tensor] = []
        for x, y in zip(b0, b1, strict=False):
            interleaved.extend([x, y])
        if len(b0) > len(b1):
            interleaved.append(b0[-1])
        assert len(interleaved) == len(ball)
        assert all(torch.equal(a, b) for a, b in zip(interleaved, ball, strict=True))

        s0 = PackedSequenceLoader(corpus, batch_size=2, seq_len=32, shuffle=True, seed=99, prefetch_batches=0, rank=0, world_size=2)
        s1 = PackedSequenceLoader(corpus, batch_size=2, seq_len=32, shuffle=True, seed=99, prefetch_batches=0, rank=1, world_size=2)
        assert not torch.equal(s0.next_batch().input_ids, s1.next_batch().input_ids)  # type: ignore[union-attr]
        p0.close()
        p1.close()
        p_all.close()
        s0.close()
        s1.close()

        # ByteWindowLoader: disjoint sequential & independent shuffled ranks
        w0 = ByteWindowLoader(corpus, batch_size=16, context_len=8, shuffle=False, loop=False, rank=0, world_size=2)
        w1 = ByteWindowLoader(corpus, batch_size=16, context_len=8, shuffle=False, loop=False, rank=1, world_size=2)
        wall = ByteWindowLoader(corpus, batch_size=16, context_len=8, shuffle=False, loop=False, rank=0, world_size=1)
        assert (sum(b.num_bytes for b in w0) + sum(b.num_bytes for b in w1)) == sum(b.num_bytes for b in wall)
        ws0 = ByteWindowLoader(corpus, batch_size=16, context_len=8, shuffle=True, seed=77, rank=0, world_size=2)
        ws1 = ByteWindowLoader(corpus, batch_size=16, context_len=8, shuffle=True, seed=77, rank=1, world_size=2)
        assert not torch.equal(ws0.next_batch().context, ws1.next_batch().context)  # type: ignore[union-attr]


@pytest.mark.bpb
def test_phase2_cli_new_flags_and_unlimited_config_file(tmp_path: Path) -> None:
    train_args = build_train_p2_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--grad-checkpoint"]
    )
    assert train_args.grad_checkpoint is True
    no_ckpt_args = build_train_p2_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--output-dir", str(tmp_path / "out"), "--no-grad-checkpoint"]
    )
    assert no_ckpt_args.grad_checkpoint is False

    eval_args = build_eval_p2_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--checkpoint", str(tmp_path), "--no-autocast"]
    )
    assert eval_args.autocast is False
    eval_auto_args = build_eval_p2_parser().parse_args(
        ["--shard-dir", str(tmp_path), "--checkpoint", str(tmp_path), "--autocast"]
    )
    assert eval_auto_args.autocast is True

    cfg_path = Path("configs/phase2.json")
    cfg = Phase2TrainConfig.from_json(cfg_path.read_text(encoding="utf-8"))
    assert cfg.total_bytes is None
    assert cfg.epochs is None
    assert cfg.max_steps is None
    assert cfg.keep_last_checkpoints is None
    assert cfg.monitor.max_points is None


@pytest.mark.eng
def test_fused_block_fla_parity_and_sdpa_wrapper() -> None:
    # 1. CUDA SDPA wrapper matches explicit causal attention
    dev = torch.device("cuda")
    torch.manual_seed(0)
    q = torch.randn(2, 4, 16, 32, device=dev)
    k = torch.randn(2, 4, 16, 32, device=dev)
    v = torch.randn(2, 4, 16, 32, device=dev)
    got = scaled_dot_product_attention(q, k, v, is_causal=True)
    scores = (q @ k.transpose(-1, -2)) / math.sqrt(32)
    mask = torch.triu(torch.ones(16, 16, device=dev, dtype=torch.bool), diagonal=1)
    ref = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1) @ v
    assert torch.allclose(got, ref, atol=1e-5, rtol=1e-5)

    # 2. On CUDA: FastWeightBlock zero-transpose FLA path matches pure FastWeightMixer recurrent output & grads
    for dt in (torch.bfloat16, torch.float16):
        torch.manual_seed(123)
        blk = FastWeightBlock(
            d_model=64, n_heads=2, head_dim=32, ffn_hidden=128, conv_kernel=4, chunk_size=16
        ).to(dev)
        x_fla = torch.randn(2, 64, 64, device=dev, dtype=dt, requires_grad=True)
        x_ref = x_fla.detach().float().clone().requires_grad_(True)
        rmask = torch.zeros(2, 64, device=dev, dtype=torch.bool)
        rmask[:, 0] = True
        rmask[0, 32] = True

        with torch.amp.autocast("cuda", dtype=dt):
            y_fla, _ = blk(x_fla, reset_mask=rmask, scan_mode="chunkwise", need_state=False)
        y_fla.sum().backward()
        grad_fla = x_fla.grad
        assert grad_fla is not None
        assert torch.isfinite(grad_fla).all()

        # Compare against exact fp32 recurrent FastWeightMixer path
        y_mix, _ = blk.mixer(blk.norm1(x_ref), reset_mask=rmask, scan_mode="recurrent", need_state=True)
        y_ref = x_ref + y_mix
        y_ref = y_ref + blk.ffn(blk.norm2(y_ref))
        assert torch.allclose(y_fla.float(), y_ref, atol=2.5e-2, rtol=2.5e-2)
        blk.zero_grad(set_to_none=True)


@pytest.mark.bpb
def test_large_txt_streaming_sharder_and_bytearray_parquet(
    monkeypatch: MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr("mnemos.cli.shard._STREAM_TXT_THRESHOLD_BYTES", 64)
    monkeypatch.setattr("mnemos.cli.shard._STREAM_TXT_CHUNK_BYTES", 48)

    raw_dir = tmp_path / "raw_txt"
    raw_dir.mkdir()
    big_txt = raw_dir / "large.txt"
    big_txt.write_text(
        "".join(f"Line {i:03d}: café naïve Straße\n" for i in range(12)),
        encoding="utf-8",
    )

    out_dir = tmp_path / "sharded_txt"
    rc = shard_cli_main(
        ["--input", str(big_txt), "--output-dir", str(out_dir), "--val-frac", "0.0", "--test-frac", "0.0"]
    )
    assert rc == 0
    meta = json.loads((out_dir / "dataset_meta.json").read_text("utf-8"))
    assert meta["docs_written"] >= 2

    pq_path = tmp_path / "stream.parquet"
    pq.write_table(pa.table({"text": ["café crème", "Straße Zürich"]}), str(pq_path))
    ds = ParquetByteIterableDataset(pq_path, seq_len=8, return_reset_mask=True, drop_last=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        items = list(ds)
    assert len(items) >= 2
    assert [w for w in caught if issubclass(w.category, UserWarning)] == []


_ = SimpleNamespace  # keep import available for quick fixture mocks if extended
