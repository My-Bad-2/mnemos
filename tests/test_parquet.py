from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from torch.utils.data import DataLoader

from mnemos.cli.shard import main as shard_cli_main
from mnemos.config import SpecialByte
from mnemos.data import (
    ParquetByteIterableDataset,
    ShardCorpus,
    discover_parquet_files,
    iter_parquet_texts,
    normalize_utf8_text,
    plan_row_groups,
    resolve_text_column,
)

if TYPE_CHECKING:
    from pathlib import Path


def _write_parquet(
    path: Path,
    columns: dict[str, list[Any]],
    *,
    schema: pa.Schema | None = None,
    row_group_size: int | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.table(columns, schema=schema)
    pq.write_table(table, path, row_group_size=row_group_size)
    return path


# ---------------------------------------------------------------------------
# 1. Format & Schema Edge Cases
# ---------------------------------------------------------------------------


@pytest.mark.bpb
def test_parquet_discovery_empty_file_and_column_resolution(tmp_path: Path) -> None:
    # Single file & multi-shard directory while skipping hidden dot directories
    p1 = _write_parquet(tmp_path / "shards" / "part_000.parquet", {"content": ["alpha doc", "beta doc"]})
    p2 = _write_parquet(tmp_path / "shards" / "part_001.parquet", {"content": ["gamma doc"]})
    _write_parquet(tmp_path / "shards" / ".staging_tmp" / "ignored.parquet", {"content": ["never"]})

    assert discover_parquet_files(p1) == (p1,)
    assert discover_parquet_files(tmp_path / "shards") == (p1, p2)
    assert list(iter_parquet_texts(tmp_path / "shards")) == ["alpha doc", "beta doc", "gamma doc"]

    # Empty 0-row parquet file with valid column yields 0 items cleanly
    empty_p = _write_parquet(
        tmp_path / "empty.parquet",
        {"text": []},
        schema=pa.schema([("text", pa.string())]),
    )
    assert list(iter_parquet_texts(empty_p)) == []

    # Empty 0-row parquet file with missing column still fails schema validation
    with pytest.raises(ValueError, match="not found"):
        list(iter_parquet_texts(empty_p, text_column="missing_col"))

    # Custom text_column vs auto-detected columns and non-string type rejection
    custom_p = _write_parquet(tmp_path / "custom.parquet", {"payload": ["custom row"], "idx": [42]})
    assert list(iter_parquet_texts(custom_p, text_column="payload")) == ["custom row"]

    with pytest.raises(ValueError, match="No default text column"):
        resolve_text_column(pq.read_schema(custom_p), None)

    int_p = _write_parquet(tmp_path / "bad_type.parquet", {"text": [1, 2, 3]})
    with pytest.raises(ValueError, match="non-string type"):
        list(iter_parquet_texts(int_p))


@pytest.mark.bpb
def test_parquet_multi_row_group_batch_streaming_order(tmp_path: Path) -> None:
    rows = [f"row-{i:02d}: structured text sample" for i in range(15)]
    pq_path = _write_parquet(tmp_path / "multi_rg.parquet", {"code": rows}, row_group_size=3)

    pf = pq.ParquetFile(pq_path)
    try:
        assert pf.num_row_groups == 5
    finally:
        pf.close()

    got = list(iter_parquet_texts(pq_path, batch_size=2))
    assert got == rows


# ---------------------------------------------------------------------------
# 2. Content, Nulls, Multi-Byte UTF-8 & Sharding Parity
# ---------------------------------------------------------------------------


@pytest.mark.bpb
def test_parquet_nulls_empty_rows_and_multibyte_utf8_sharding_parity(tmp_path: Path) -> None:
    raw_texts = [
        None,
        "",
        "\x00",
        "Café\r\ncrème et naïve résumé: ∀x∈R, x² ≥ 0.\n",
        "Große Straße in Zürich:\x00 def f(x): return x * x\r\n",
    ]
    in_dir = tmp_path / "pq_in"
    _write_parquet(
        in_dir / "data_000.parquet",
        {
            "body": raw_texts,
            "split": ["train", "train", "train", "train", "val"],
        },
        schema=pa.schema([("body", pa.string()), ("split", pa.string())]),
        row_group_size=2,
    )

    # Direct streaming skips None and empty/NUL-only rows while preserving non-empty UTF-8
    streamed = list(iter_parquet_texts(in_dir, text_column="body", batch_size=2))
    assert streamed == raw_texts[3:]

    # End-to-end mnemos-shard CLI ingests .parquet directory directly into .bin/.idx shards
    shard_out = tmp_path / "shards_out"
    rc = shard_cli_main(
        [
            "--input",
            str(in_dir),
            "--output-dir",
            str(shard_out),
            "--text-column",
            "body",
            "--parquet-batch-size",
            "2",
            "--min-doc-bytes",
            "8",
        ]
    )
    assert rc == 0

    meta = json.loads((shard_out / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta["docs_written"] == 2

    with ShardCorpus(shard_out, split="train") as tr, ShardCorpus(shard_out, split="val") as va:
        assert tr.total_bytes == len(normalize_utf8_text(raw_texts[3] or ""))
        assert va.total_bytes == len(normalize_utf8_text(raw_texts[4] or ""))


@pytest.mark.bpb
def test_parquet_iterable_dataset_reset_mask_and_pad_tail(tmp_path: Path) -> None:
    doc_a = "café"
    doc_b = "Straße"
    pq_path = _write_parquet(tmp_path / "docs.parquet", {"text": [doc_a, doc_b]})

    ds = ParquetByteIterableDataset(
        pq_path,
        seq_len=16,
        eos_byte=int(SpecialByte.EOS),
        drop_last=False,
        return_reset_mask=True,
    )
    batches = list(ds)
    assert len(batches) == 1
    tokens, mask = batches[0]
    assert isinstance(tokens, torch.Tensor)
    assert isinstance(mask, torch.Tensor)
    assert tokens.shape == (16,)
    assert mask.shape == (16,)

    a_bytes = list(normalize_utf8_text(doc_a))
    b_bytes = list(normalize_utf8_text(doc_b))
    expected_prefix = [*a_bytes, int(SpecialByte.EOS), *b_bytes, int(SpecialByte.EOS)]
    pad_len = 16 - len(expected_prefix)
    assert tokens.tolist() == [*expected_prefix, *([int(SpecialByte.PAD)] * pad_len)]

    expected_mask = [False] * 16
    expected_mask[0] = True
    expected_mask[len(a_bytes) + 1] = True
    assert mask.tolist() == expected_mask


# ---------------------------------------------------------------------------
# 3. Worker/Rank Sharding & Immediate Resource Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.bpb
def test_parquet_dataloader_multiworker_and_rank_sharding_zero_dups_or_drops(tmp_path: Path) -> None:
    pq_dir = tmp_path / "multi"
    expected_docs: list[str] = []
    for shard_idx in range(2):
        shard_rows = [f"shard-{shard_idx}-row-{r:02d}!" for r in range(9)]
        expected_docs.extend(shard_rows)
        _write_parquet(pq_dir / f"s_{shard_idx}.parquet", {"text": shard_rows}, row_group_size=3)

    # Single-worker exact baseline (drop_last=True yields full fixed-size seq_len chunks)
    ds_single = ParquetByteIterableDataset(
        pq_dir,
        seq_len=16,
        batch_size=2,
        eos_byte=int(SpecialByte.EOS),
        drop_last=True,
    )
    single_loader = DataLoader(ds_single, batch_size=None, num_workers=0)
    single_bytes = [int(x) for seq in single_loader for x in seq.tolist()]
    assert len(single_bytes) > 0
    assert len(single_bytes) % 16 == 0

    # Multi-worker DataLoader (num_workers=2) sharded by row group -> zero dups or dropped docs
    ds_multi = ParquetByteIterableDataset(
        pq_dir,
        seq_len=16,  # 15-byte doc + 1 EOS = 16 bytes -> exact 1:1 document-to-chunk alignment
        batch_size=2,
        eos_byte=int(SpecialByte.EOS),
        drop_last=False,
    )
    multi_seqs = [seq.tolist() for seq in DataLoader(ds_multi, batch_size=None, num_workers=2)]
    expected_seqs = sorted(
        [*normalize_utf8_text(doc), int(SpecialByte.EOS)] for doc in expected_docs
    )
    assert len(multi_seqs) == len(expected_docs)
    assert sorted(multi_seqs) == expected_seqs
    assert len(single_bytes) > 0

    # Distributed rank sharding (world_size=2) partitions all row groups cleanly
    rg_r0 = plan_row_groups(pq_dir, rank=0, world_size=2)
    rg_r1 = plan_row_groups(pq_dir, rank=1, world_size=2)
    assert {u.global_index for u in rg_r0}.isdisjoint({u.global_index for u in rg_r1})
    assert sorted(u.global_index for u in (*rg_r0, *rg_r1)) == list(range(6))

    # start_row_group resume skips earlier row groups
    rg_resumed = plan_row_groups(pq_dir, start_row_group=4)
    assert [u.global_index for u in rg_resumed] == [4, 5]


@pytest.mark.bpb
def test_parquet_early_stop_and_keyboard_interrupt_close_all_handles(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    p1 = _write_parquet(tmp_path / "a.parquet", {"text": [f"doc-a-{i}" for i in range(10)]}, row_group_size=5)
    p2 = _write_parquet(tmp_path / "b.parquet", {"text": [f"doc-b-{i}" for i in range(10)]}, row_group_size=5)

    real_parquet_file = pq.ParquetFile
    tracker = {"opened": 0, "closed": 0}

    class _TrackedParquetFile:
        def __init__(self, source: Any, *args: Any, **kwargs: Any) -> None:
            tracker["opened"] += 1
            self._inner = real_parquet_file(source, *args, **kwargs)
            self._is_closed = False

        @property
        def schema_arrow(self) -> pa.Schema:
            return self._inner.schema_arrow

        @property
        def num_row_groups(self) -> int:
            return self._inner.num_row_groups

        @property
        def metadata(self) -> Any:
            return self._inner.metadata

        def iter_batches(self, *args: Any, **kwargs: Any) -> Any:
            return self._inner.iter_batches(*args, **kwargs)

        def close(self) -> None:
            if not self._is_closed:
                self._is_closed = True
                tracker["closed"] += 1
            self._inner.close()

    monkeypatch.setattr("mnemos.data.parquet.pq.ParquetFile", _TrackedParquetFile)

    # 1. Early break + explicit generator close
    gen = iter_parquet_texts([p1, p2], batch_size=2)
    first = next(gen)
    assert first == "doc-a-0"
    gen.close()
    assert tracker["opened"] == tracker["closed"]
    assert tracker["opened"] >= 1

    # 2. Simulated KeyboardInterrupt mid-stream
    def _interrupt_stream() -> None:
        for idx, _text in enumerate(iter_parquet_texts([p1, p2], batch_size=2)):
            if idx == 2:
                raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _interrupt_stream()
    assert tracker["opened"] == tracker["closed"]
