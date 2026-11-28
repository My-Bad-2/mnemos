from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from mnemos.cli.shard import main as shard_cli_main
from mnemos.config import DataBucket, LicenseClass, ShardManifestEntry
from mnemos.data.sharding import (
    ByteShardBuilder,
    RawDocument,
    assign_split,
    hash_document_bytes,
    normalize_utf8_text,
    read_shard_index,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.bpb
def test_normalize_utf8_line_endings_nul_and_nfc_diacritics() -> None:
    # Decomposed NFD French "cafe\u0301" must normalize to composed NFC "café"
    raw = "caf\u0065\u0301\r\nüber\x00\rline3"
    out = normalize_utf8_text(raw)
    assert out == "café\nüber\nline3".encode()
    assert b"\r" not in out
    assert b"\x00" not in out
    assert normalize_utf8_text("") == b""


@pytest.mark.bpb
def test_content_addressed_split_determinism_and_ratios() -> None:
    counts = {"train": 0, "val": 0, "test": 0}
    for i in range(10_000):
        digest, _ = hash_document_bytes(f"doc-{i:06d}".encode())
        split_a = assign_split(digest, val_frac=0.05, test_frac=0.05)
        split_b = assign_split(digest, val_frac=0.05, test_frac=0.05)
        assert split_a == split_b
        counts[split_a] += 1

    # Within +-1.5% of target 90% / 5% / 5%
    assert 8_850 <= counts["train"] <= 9_150
    assert 350 <= counts["val"] <= 650
    assert 350 <= counts["test"] <= 650

    with pytest.raises(ValueError, match="val_frac"):
        assign_split(123, val_frac=0.6, test_frac=0.5)


@pytest.mark.bpb
def test_builder_rollover_global_dedup_and_exact_byte_reconstruction(tmp_path: Path) -> None:
    builder = ByteShardBuilder(
        tmp_path,
        max_shard_bytes=120,
        min_doc_bytes=16,
        val_frac=0.0,
        test_frac=0.0,
    )
    docs = [
        RawDocument(
            doc_id="d0",
            text="The quick brown fox jumps over the lazy dog in Zurich. " * 2,
            source="common_corpus",
            license=LicenseClass.PUBLIC_DOMAIN,
            url="https://example.org/d0",
            date="2026-11-27",
            bucket=DataBucket.ENGLISH,
            split="train",
        ),
        # Exact duplicate attempting to leak into held-out val split -> must be dropped
        RawDocument(
            doc_id="d0_leak",
            text="The quick brown fox jumps over the lazy dog in Zurich. " * 2,
            source="common_corpus",
            license=LicenseClass.PUBLIC_DOMAIN,
            url="https://example.org/d0_leak",
            date="2026-11-27",
            bucket=DataBucket.ENGLISH,
            split="val",
        ),
        # Too short -> skipped
        RawDocument(
            doc_id="short",
            text="tiny",
            source="common_corpus",
            license=LicenseClass.PERMISSIVE,
            url="https://example.org/short",
            date="2026-11-27",
            bucket=DataBucket.CODE,
            split="train",
        ),
        RawDocument(
            doc_id="d1",
            text="def delta_rule(k, v, beta):\n    return k @ v * beta\n",
            source="common_pile_v0.1",
            license=LicenseClass.PERMISSIVE,
            url="https://example.org/d1",
            date="2026-11-27",
            bucket=DataBucket.CODE,
            split="train",
        ),
        RawDocument(
            doc_id="d2",
            text="Theorem: For all n >= 1, sum_{k=1}^n k = n(n+1)/2.\n",
            source="institutional_books_1.0",
            license=LicenseClass.CC_BY,
            url="https://example.org/d2",
            date="2026-11-27",
            bucket=DataBucket.MATH,
            split="val",
        ),
    ]

    expected_by_id = {d.doc_id: normalize_utf8_text(d.text) for d in docs}
    builder.add_documents(docs)
    stats = builder.finalize()

    assert stats.docs_seen == 5
    assert stats.docs_written == 3
    assert stats.docs_deduped == 1
    assert stats.docs_skipped_short == 1
    assert stats.shard_counts["train"] == 2  # d0 (110B) + d1 (52B) > 120B triggers rollover
    assert stats.shard_counts["val"] == 1
    assert stats.shard_counts["test"] == 0

    # Verify manifest entries reconstruct every byte verbatim from `.bin` + `.idx`
    manifest_lines = (tmp_path / "manifest.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(manifest_lines) == 3

    for line in manifest_lines:
        entry = ShardManifestEntry.from_jsonl(line)
        stem = f"{entry.split}_{entry.shard_id:05d}"
        idx_path = tmp_path / f"{stem}.idx"
        bin_path = tmp_path / f"{stem}.bin"
        header, offsets = read_shard_index(idx_path, verify_bin=True)
        assert header.total_bytes == bin_path.stat().st_size

        raw_mmap = np.memmap(bin_path, dtype=np.uint8, mode="r")
        recovered = raw_mmap[entry.byte_offset : entry.byte_offset + entry.num_bytes].tobytes()
        assert recovered == expected_by_id[entry.doc_id]
        assert int(entry.byte_offset) in offsets


@pytest.mark.bpb
def test_read_shard_index_rejects_corrupt_header_and_size_mismatch(tmp_path: Path) -> None:
    bad_idx = tmp_path / "train_00000.idx"
    bad_idx.write_bytes(b"BADMAGIC" + b"\x00" * 32)
    with pytest.raises(ValueError, match="bad magic"):
        read_shard_index(bad_idx, verify_bin=False)

    # Valid build then corrupt paired `.bin` by truncating 1 byte
    builder = ByteShardBuilder(tmp_path / "valid", max_shard_bytes=1024, min_doc_bytes=8)
    builder.add_document(
        RawDocument(
            doc_id="x0",
            text="Hello MNEMOS byte-level language model!",
            source="local",
            license=LicenseClass.PUBLIC_DOMAIN,
            url="local://x0",
            date="2026-11-27",
            bucket=DataBucket.ENGLISH,
            split="train",
        )
    )
    builder.finalize()
    bin_path = tmp_path / "valid" / "train_00000.bin"
    bin_path.write_bytes(bin_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="mismatch"):
        read_shard_index(tmp_path / "valid" / "train_00000.idx", verify_bin=True)


@pytest.mark.bpb
def test_mnemos_shard_cli_jsonl_and_txt_end_to_end(tmp_path: Path) -> None:
    in_dir = tmp_path / "raw"
    out_dir = tmp_path / "shards"
    in_dir.mkdir()

    (in_dir / "sample.txt").write_text(
        "MNEMOS operates directly on raw UTF-8 bytes with zero tokenizer artifacts.\n",
        encoding="utf-8",
    )
    jsonl_records = [
        {
            "doc_id": "j1",
            "text": "for i in range(10): print(i * i)\n",
            "bucket": "code",
            "license": "permissive",
            "split": "train",
        },
        {
            "doc_id": "j2",
            "text": "Euler's identity: e^(i*pi) + 1 = 0.\n",
            "bucket": "math",
            "license": "cc_by",
            "split": "val",
        },
    ]
    (in_dir / "mixed.jsonl").write_text(
        "\n".join(json.dumps(r) for r in jsonl_records) + "\n",
        encoding="utf-8",
    )

    rc = shard_cli_main(["--input", str(in_dir), "--output-dir", str(out_dir)])
    assert rc == 0

    meta = json.loads((out_dir / "dataset_meta.json").read_text(encoding="utf-8"))
    assert meta["docs_written"] == 3
    assert meta["docs_deduped"] == 0
    assert (out_dir / "manifest.jsonl").exists()
