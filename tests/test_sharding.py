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

import json
from typing import TYPE_CHECKING

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import zstandard as zstd

from mnemos.cli import shard as shard_cli
from mnemos.config import DataBucket, LicenseClass
from mnemos.data.sharding import (
    IDX_MAGIC,
    IDX_VERSION,
    DatasetMeta,
    ShardSourceSpec,
    assign_split,
    build_shards,
    discover_source_files,
    doc_digest64,
    infer_split_from_path,
    normalize_split_name,
    normalize_text,
    read_shard_index,
    validate_license,
)

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.bpb
def test_license_normalization_and_split_determinism() -> None:
    assert validate_license("permissive") is LicenseClass.PERMISSIVE
    assert validate_license("cc-by-sa") is LicenseClass.CC_BY_SA
    for bad in ("cc_by_nc", "cc_by_nd", "proprietary", "all_rights_reserved"):
        with pytest.raises(ValueError, match="Rejected non-open"):
            validate_license(bad)

    assert normalize_text("hello\r\nworld\x00!") == b"hello\nworld!"
    decomposed = "Cafe\u0301"
    assert normalize_text(decomposed) == "Caf\u00e9".encode()

    d = doc_digest64(b"mnemos sample document")
    assert d == doc_digest64(b"mnemos sample document")
    assert assign_split(d, val_frac=0.1, test_frac=0.1) == assign_split(d, val_frac=0.1, test_frac=0.1)


@pytest.mark.bpb
def test_build_shards_all_formats_dedup_and_cli(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    txt_path = raw_dir / "en.txt"
    txt_docs = [f"English paragraph number {i} with structured grammar." for i in range(40)]
    # Repeat first doc to verify cross-document exact deduplication.
    txt_docs.append(txt_docs[0])
    txt_path.write_text("\n\n".join(txt_docs), encoding="utf-8")

    jsonl_path = raw_dir / "code.jsonl"
    jsonl_lines = [
        json.dumps({"text": f"def fn_{i}(x: int) -> int:\n    return x + {i}"})
        for i in range(40)
    ]
    jsonl_path.write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")

    zst_path = raw_dir / "fr.jsonl.zst"
    zst_payload = "\n".join(
        json.dumps({"text": f"Le modele numerique numero {i} apprend vite."})
        for i in range(40)
    ).encode("utf-8")
    zst_path.write_bytes(zstd.ZstdCompressor().compress(zst_payload))

    pq_path = raw_dir / "de.parquet"
    table = pa.table(
        {"text": [f"Das Modell Nummer {i} lernt strukturierte Sprache." for i in range(40)]}
    )
    pq.write_table(table, pq_path)

    specs = [
        ShardSourceSpec(path=txt_path, bucket=DataBucket.ENGLISH, license=LicenseClass.PUBLIC_DOMAIN),
        ShardSourceSpec(path=jsonl_path, bucket=DataBucket.CODE, license=LicenseClass.PERMISSIVE),
        ShardSourceSpec(path=zst_path, bucket=DataBucket.FRENCH, license=LicenseClass.CC_BY),
        ShardSourceSpec(path=pq_path, bucket=DataBucket.GERMAN, license=LicenseClass.CC_BY_SA),
    ]
    out_dir = tmp_path / "shards"
    meta = build_shards(
        specs,
        out_dir,
        val_frac=0.15,
        test_frac=0.15,
        shard_max_bytes=512,
    )
    assert meta.deduped_docs == 1
    assert meta.total_docs == 160
    assert (out_dir / "manifest.jsonl").is_file()
    assert (out_dir / "dataset_meta.json").is_file()

    # Check .idx validation and zero train->val/test leakage.
    split_docs: dict[str, set[bytes]] = {"train": set(), "val": set(), "test": set()}
    for split_name in ("train", "val", "test"):
        split_dir = out_dir / split_name
        for idx_file in sorted(split_dir.glob("*.idx")):
            idx = read_shard_index(idx_file, verify_bin=True)
            assert idx.magic == IDX_MAGIC
            assert idx.version == IDX_VERSION
            raw_bin = idx_file.with_suffix(".bin").read_bytes()
            for doc_i in range(idx.num_docs):
                doc_slice = raw_bin[int(idx.offsets[doc_i]) : int(idx.offsets[doc_i + 1])]
                split_docs[split_name].add(doc_slice)

    assert len(split_docs["train"] & split_docs["val"]) == 0
    assert len(split_docs["train"] & split_docs["test"]) == 0
    assert len(split_docs["val"] & split_docs["test"]) == 0

    cli_out = tmp_path / "cli_shards"
    rc = shard_cli.main(
        [
            "--source",
            f"{txt_path}:english:public_domain",
            "--output-dir",
            str(cli_out),
            "--val-frac",
            "0.2",
            "--test-frac",
            "0.2",
        ]
    )
    assert rc == 0
    assert (cli_out / "dataset_meta.json").is_file()


def _read_split_docs(out_dir: Path) -> dict[str, set[bytes]]:
    split_docs: dict[str, set[bytes]] = {"train": set(), "val": set(), "test": set()}
    for split_name in ("train", "val", "test"):
        split_dir = out_dir / split_name
        for idx_file in sorted(split_dir.glob("*.idx")):
            idx = read_shard_index(idx_file, verify_bin=True)
            raw_bin = idx_file.with_suffix(".bin").read_bytes()
            for doc_i in range(idx.num_docs):
                split_docs[split_name].add(
                    raw_bin[int(idx.offsets[doc_i]) : int(idx.offsets[doc_i + 1])]
                )
    return split_docs


@pytest.mark.bpb
def test_infer_split_and_discover_source_files(tmp_path: Path) -> None:
    root = tmp_path / "corpus"
    corpus_files = [
        "train/part0.parquet",
        "validation/part0.jsonl",
        "test/part0.txt",
        "train-00000-of-00004.parquet",
        "validation-00000-of-00001.parquet",
        "test-00000-of-00001.parquet",
        "dev/sample.jsonl.zst",
        "eval/sample.txt",
        "valid/sample.jsonl",
        "contest.txt",
        "retrain.txt",
        "details.jsonl",
        "subdir/corpus_00.txt",
    ]
    ignored_files = [
        "download_manifest.json",
        "dataset_meta.json",
        "manifest.jsonl",
        "README.md",
        "README.txt",
        "LICENSE.txt",
        ".git/config",
        ".hidden/secret.txt",
        ".DS_Store",
    ]
    for rel in corpus_files + ignored_files:
        file_path = root / rel
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text("placeholder\n", encoding="utf-8")

    discovered = discover_source_files(root)
    discovered_rels = [p.relative_to(root).as_posix() for p in discovered]
    assert discovered_rels == sorted(corpus_files)

    assert normalize_split_name("Training") == "train"
    assert normalize_split_name("Validation") == "val"
    assert normalize_split_name("eval") == "test"
    assert normalize_split_name("contest") is None

    expected_splits: dict[str, str | None] = {
        "train/part0.parquet": "train",
        "validation/part0.jsonl": "val",
        "test/part0.txt": "test",
        "train-00000-of-00004.parquet": "train",
        "validation-00000-of-00001.parquet": "val",
        "test-00000-of-00001.parquet": "test",
        "dev/sample.jsonl.zst": "val",
        "eval/sample.txt": "test",
        "valid/sample.jsonl": "val",
        "contest.txt": None,
        "retrain.txt": None,
        "details.jsonl": None,
        "subdir/corpus_00.txt": None,
    }
    for rel, expected in expected_splits.items():
        assert infer_split_from_path(root / rel, root) == expected


@pytest.mark.bpb
def test_positional_cli_default_output_and_hf_flat_parquet_preserved(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    proj_root = tmp_path / "proj"
    proj_root.mkdir()
    (proj_root / "pyproject.toml").write_text("[project]\nname = 'mnemos'\n", encoding="utf-8")

    src_dir = proj_root / "datasets" / "minipile"
    src_dir.mkdir(parents=True)
    (src_dir / "download_manifest.json").write_text("{}", encoding="utf-8")
    (src_dir / "README.md").write_text("# minipile\n", encoding="utf-8")

    train_texts = [f"Train document number {i} for MNEMOS sharding." for i in range(25)]
    val_texts = [f"Validation document {i} for MNEMOS." for i in range(4)] + [train_texts[0]]
    test_texts = [f"Test document {i} for MNEMOS." for i in range(4)]

    pq.write_table(pa.table({"text": train_texts}), src_dir / "train-00000-of-00001.parquet")
    pq.write_table(pa.table({"text": val_texts}), src_dir / "validation-00000-of-00001.parquet")
    pq.write_table(pa.table({"text": test_texts}), src_dir / "test-00000-of-00001.parquet")

    rc = shard_cli.main([str(src_dir)])
    assert rc == 0
    captured = capsys.readouterr()
    assert "preserved pre-existing dataset splits" in captured.out
    assert "minipile" in captured.out

    out_dir = proj_root / "data" / "minipile"
    meta_path = out_dir / "dataset_meta.json"
    assert meta_path.is_file()
    meta = DatasetMeta.model_validate_json(meta_path.read_text(encoding="utf-8"))
    assert meta.split_mode == "preserved"
    assert meta.source_name == "minipile"
    assert meta.deduped_docs == 1
    assert meta.splits["train"]["num_docs"] == 25
    assert meta.splits["val"]["num_docs"] == 4
    assert meta.splits["test"]["num_docs"] == 4

    docs = _read_split_docs(out_dir)
    assert len(docs["train"] & docs["val"]) == 0
    assert len(docs["train"] & docs["test"]) == 0
    assert len(docs["val"] & docs["test"]) == 0
    assert train_texts[1].encode("utf-8") in docs["train"]
    assert val_texts[0].encode("utf-8") in docs["val"]
    assert test_texts[0].encode("utf-8") in docs["test"]


@pytest.mark.bpb
def test_nested_dirs_explicit_jsonl_split_and_force_resplit(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    corpus = tmp_path / "custom_corpus"
    (corpus / "train").mkdir(parents=True)
    (corpus / "val").mkdir(parents=True)

    train_lines = [f"Nested train paragraph {i}." for i in range(6)]
    (corpus / "train" / "a.txt").write_text("\n\n".join(train_lines), encoding="utf-8")

    val_lines = [f"Nested val paragraph {i}." for i in range(3)]
    (corpus / "val" / "b.txt").write_text("\n\n".join(val_lines), encoding="utf-8")

    contest_lines = [f"Unrelated contest paragraph {i}." for i in range(4)]
    (corpus / "contest.txt").write_text("\n\n".join(contest_lines), encoding="utf-8")

    jsonl_records = [
        {"text": "Explicit test sample zero.", "split": "test"},
        {"text": "Explicit test sample one.", "split": "eval"},
        {"text": "Explicit val sample zero.", "split": "validation"},
        {"text": "Unsplit JSONL fallback zero."},
    ]
    (corpus / "mixed.jsonl").write_text(
        "\n".join(json.dumps(rec) for rec in jsonl_records) + "\n",
        encoding="utf-8",
    )

    out_mixed = tmp_path / "out_mixed"
    rc1 = shard_cli.main(
        [
            "--input",
            str(corpus),
            "--output-dir",
            str(out_mixed),
            "--val-frac",
            "0.2",
            "--test-frac",
            "0.2",
        ]
    )
    assert rc1 == 0
    capsys.readouterr()

    meta_mixed = DatasetMeta.model_validate_json(
        (out_mixed / "dataset_meta.json").read_text(encoding="utf-8")
    )
    assert meta_mixed.split_mode == "mixed"
    mixed_docs = _read_split_docs(out_mixed)
    for text in train_lines:
        assert text.encode("utf-8") in mixed_docs["train"]
    for text in val_lines:
        assert text.encode("utf-8") in mixed_docs["val"]
    assert b"Explicit test sample zero." in mixed_docs["test"]
    assert b"Explicit test sample one." in mixed_docs["test"]
    assert b"Explicit val sample zero." in mixed_docs["val"]

    out_resplit = tmp_path / "out_resplit"
    rc2 = shard_cli.main(
        [
            str(corpus),
            "--output-dir",
            str(out_resplit),
            "--force-resplit",
            "--val-frac",
            "0.2",
            "--test-frac",
            "0.2",
        ]
    )
    assert rc2 == 0
    out_resplit_stdout = capsys.readouterr().out
    assert "hash-split deterministically" in out_resplit_stdout

    meta_resplit = DatasetMeta.model_validate_json(
        (out_resplit / "dataset_meta.json").read_text(encoding="utf-8")
    )
    assert meta_resplit.split_mode == "hash"
    assert meta_resplit.total_docs == meta_mixed.total_docs
