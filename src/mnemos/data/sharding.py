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

import hashlib
import io
import json
import os
import re
import struct
import tempfile
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, field_validator

from mnemos.config.constants import DataBucket, LicenseClass
from mnemos.io.atomic import atomic_write_text

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

try:
    import xxhash as _xxhash
except ImportError:
    _xxhash = None

SplitName = Literal["train", "val", "test"]
SplitMode = Literal["preserved", "hash", "mixed"]
TxtMode = Literal["paragraph", "line", "file"]

_SPLIT_ALIASES: dict[str, SplitName] = {
    "train": "train",
    "training": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
    "eval": "test",
}
_SPLIT_TOKEN_RE = re.compile(r"[^a-z0-9]+")
_SUPPORTED_EXTENSIONS: tuple[str, ...] = (".parquet", ".jsonl.zst", ".jsonl", ".txt")
_SKIP_METADATA_FILENAMES = frozenset(
    {
        "download_manifest.json",
        "dataset_meta.json",
        "manifest.jsonl",
    }
)

IDX_MAGIC = b"MNEMIDX1"
IDX_VERSION = 1
IDX_HEADER_STRUCT = struct.Struct("<8sQQQ")
_WRITE_BUFFER_BYTES = 1024 * 1024


@dataclass(frozen=True, slots=True)
class ShardIndex:
    """Validated binary offset table loaded from a ``.idx`` shard index."""

    magic: bytes
    version: int
    num_docs: int
    total_bytes: int
    offsets: np.ndarray


@dataclass(frozen=True, slots=True)
class ShardDocument:
    """Single normalized UTF-8 document with bucket and optional pre-assigned split."""

    data: bytes
    bucket: DataBucket
    split: SplitName | None = None


def normalize_split_name(raw: object) -> SplitName | None:
    """Map common split names/aliases to ``'train'``, ``'val'``, or ``'test'``."""
    if not isinstance(raw, str):
        return None
    return _SPLIT_ALIASES.get(raw.strip().lower())


def _strip_supported_suffix(filename: str) -> str:
    lower = filename.lower()
    for ext in _SUPPORTED_EXTENSIONS:
        if lower.endswith(ext):
            return filename[: -len(ext)]
    dot = filename.rfind(".")
    return filename[:dot] if dot > 0 else filename


def infer_split_from_path(file_path: Path, root_dir: Path) -> SplitName | None:
    """Infer split from directory segments and filename tokens using word boundaries."""
    try:
        rel = file_path.resolve().relative_to(root_dir.resolve())
    except ValueError:
        try:
            rel = file_path.relative_to(root_dir)
        except ValueError:
            rel = Path(file_path.name)

    for segment in rel.parts[:-1]:
        for token in _SPLIT_TOKEN_RE.split(segment.lower()):
            matched = _SPLIT_ALIASES.get(token)
            if matched is not None:
                return matched

    stem = _strip_supported_suffix(rel.name)
    for token in _SPLIT_TOKEN_RE.split(stem.lower()):
        matched = _SPLIT_ALIASES.get(token)
        if matched is not None:
            return matched

    return None


def _is_skipped_path(rel_path: Path) -> bool:
    if any(part.startswith(".") for part in rel_path.parts):
        return True
    lower_name = rel_path.name.lower()
    if lower_name in _SKIP_METADATA_FILENAMES:
        return True
    if lower_name == "readme" or lower_name.startswith("readme."):
        return True
    return lower_name == "license" or lower_name.startswith("license.")


def discover_source_files(root_dir: Path | str) -> list[Path]:
    """Recursively discover shardable source files, skipping hidden and metadata files."""
    root_path = Path(root_dir)
    if not root_path.exists():
        raise FileNotFoundError(f"Source directory does not exist: {root_path}")
    if not root_path.is_dir():
        raise NotADirectoryError(f"Expected a directory, got: {root_path}")

    discovered: list[Path] = []
    for candidate in root_path.rglob("*"):
        if not candidate.is_file():
            continue
        rel = candidate.relative_to(root_path)
        if _is_skipped_path(rel):
            continue
        lower_name = candidate.name.lower()
        if any(lower_name.endswith(ext) for ext in _SUPPORTED_EXTENSIONS):
            discovered.append(candidate)

    discovered.sort(key=lambda p: p.relative_to(root_path).as_posix())
    return discovered


class ShardSourceSpec(BaseModel):
    """Input corpus file specification with mandatory open-license check."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    path: Path
    bucket: DataBucket
    license: LicenseClass
    text_field: str = Field(default="text", min_length=1)
    txt_mode: TxtMode = "paragraph"
    split: SplitName | None = None

    @field_validator("license", mode="before")
    @classmethod
    def _check_license(cls, value: object) -> LicenseClass:
        return validate_license(value)

    @field_validator("split", mode="before")
    @classmethod
    def _check_split(cls, value: object) -> SplitName | None:
        if value is None:
            return None
        normalized = normalize_split_name(value)
        if normalized is None:
            raise ValueError(f"Unsupported split value {value!r}; expected train, val, or test")
        return normalized


class ShardManifestEntry(BaseModel):
    """One immutable entry in ``manifest.jsonl``."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    split: SplitName
    shard_id: int = Field(ge=0)
    bucket: DataBucket
    bin_relpath: str
    idx_relpath: str
    num_docs: int = Field(ge=1)
    total_bytes: int = Field(ge=1)
    sha256: str = Field(min_length=64, max_length=64)


class DatasetMeta(BaseModel):
    """Summary metadata persisted atomically to ``dataset_meta.json``."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    format_version: int = Field(default=1, ge=1)
    val_frac: float = Field(ge=0.0, lt=1.0)
    test_frac: float = Field(ge=0.0, lt=1.0)
    shard_max_bytes: int = Field(ge=1)
    total_docs: int = Field(ge=0)
    total_bytes: int = Field(ge=0)
    deduped_docs: int = Field(ge=0)
    split_mode: SplitMode = "hash"
    source_name: str = ""
    splits: dict[str, dict[str, int]]
    sources: list[dict[str, str]]


def validate_license(raw: object) -> LicenseClass:
    """Validate that a dataset license is open/permissive (reject NC/ND/proprietary)."""
    if isinstance(raw, LicenseClass):
        return raw
    if not isinstance(raw, str):
        raise ValueError(f"License must be a string or LicenseClass, got {type(raw)!r}")
    normalized = raw.strip().lower().replace("-", "_")
    try:
        return LicenseClass(normalized)
    except ValueError as exc:
        allowed = ", ".join(item.value for item in LicenseClass)
        raise ValueError(
            f"Rejected non-open or disallowed license {raw!r}; allowed: {allowed}"
        ) from exc


def normalize_text(text: str) -> bytes:
    """Normalize text to UTF-8 bytes with fast ASCII bypass and NFC for Latin diacritics."""
    cleaned = text.replace("\x00", "")
    if "\r" in cleaned:
        cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    if cleaned.isascii():
        return cleaned.encode("ascii")
    return unicodedata.normalize("NFC", cleaned).encode("utf-8")


def doc_digest64(data: bytes) -> int:
    """Compute a deterministic 64-bit hash digest using xxhash64 (blake2b-64 fallback)."""
    if _xxhash is not None:
        return int(_xxhash.xxh64_intdigest(data))
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), "little")


def assign_split(
    digest: int,
    val_frac: float = 0.02,
    test_frac: float = 0.02,
) -> SplitName:
    """Deterministically map a 64-bit document digest to ``train`` / ``val`` / ``test``."""
    if val_frac < 0.0 or test_frac < 0.0 or (val_frac + test_frac) >= 1.0:
        raise ValueError(
            f"Invalid split fractions val={val_frac}, test={test_frac}; must sum < 1.0"
        )
    unit = (digest & 0xFFFFFFFFFFFFFFFF) / 18446744073709551616.0
    if unit < test_frac:
        return "test"
    if unit < test_frac + val_frac:
        return "val"
    return "train"


def read_shard_index(idx_path: Path | str, *, verify_bin: bool = True) -> ShardIndex:
    """Read and validate a 32-byte-header ``.idx`` offset table."""
    path = Path(idx_path)
    raw = path.read_bytes()
    if len(raw) < IDX_HEADER_STRUCT.size:
        raise ValueError(f"Shard index {path} too small ({len(raw)} bytes)")

    magic, version, num_docs, total_bytes = IDX_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != IDX_MAGIC:
        raise ValueError(f"Invalid shard index magic {magic!r} in {path}")
    if version != IDX_VERSION:
        raise ValueError(f"Unsupported shard index version {version} in {path}")

    expected_size = IDX_HEADER_STRUCT.size + (num_docs + 1) * 8
    if len(raw) != expected_size:
        raise ValueError(
            f"Corrupt shard index {path}: expected {expected_size} bytes, got {len(raw)}"
        )

    offsets = np.frombuffer(raw, dtype="<u8", offset=IDX_HEADER_STRUCT.size).copy()
    if offsets[0] != 0 or offsets[-1] != total_bytes:
        raise ValueError(
            f"Invalid offsets bounds in {path}: start={offsets[0]}, "
            f"end={offsets[-1]}, total_bytes={total_bytes}"
        )
    if np.any(offsets[1:] < offsets[:-1]):
        raise ValueError(f"Non-monotonic document offsets in {path}")

    if verify_bin:
        bin_path = path.with_suffix(".bin")
        if not bin_path.is_file():
            raise FileNotFoundError(f"Missing shard binary file {bin_path}")
        actual_bin_size = bin_path.stat().st_size
        if actual_bin_size != total_bytes:
            raise ValueError(
                f"Shard binary size mismatch for {bin_path}: "
                f"index expects {total_bytes}, got {actual_bin_size}"
            )

    return ShardIndex(
        magic=magic,
        version=version,
        num_docs=int(num_docs),
        total_bytes=int(total_bytes),
        offsets=offsets,
    )


def _iter_txt_docs(path: Path, txt_mode: TxtMode) -> Iterator[str]:
    text = path.read_text(encoding="utf-8", errors="replace")
    if txt_mode == "file":
        if text:
            yield text
        return
    if txt_mode == "line":
        for line in text.splitlines():
            if line.strip():
                yield line
        return
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    for para in normalized.split("\n\n"):
        if para.strip():
            yield para


def _iter_jsonl_records(
    stream: io.TextIOBase,
    text_field: str,
) -> Iterator[tuple[str, SplitName | None]]:
    for raw_line in stream:
        stripped = raw_line.strip()
        if not stripped:
            continue
        record = json.loads(stripped)
        if not isinstance(record, dict):
            continue
        val = record.get(text_field)
        if isinstance(val, str) and val:
            rec_split = normalize_split_name(record.get("split"))
            yield val, rec_split


def iter_source_records(
    spec: ShardSourceSpec,
    *,
    force_resplit: bool = False,
) -> Iterator[ShardDocument]:
    """Stream normalized UTF-8 documents with optional pre-assigned splits."""
    path = spec.path
    lower_name = path.name.lower()
    fallback_split: SplitName | None = None if force_resplit else spec.split

    if lower_name.endswith(".txt"):
        for text in _iter_txt_docs(path, spec.txt_mode):
            data = normalize_text(text)
            if data:
                yield ShardDocument(data=data, bucket=spec.bucket, split=fallback_split)
        return

    if lower_name.endswith(".jsonl"):
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            for text, rec_split in _iter_jsonl_records(handle, spec.text_field):
                data = normalize_text(text)
                if data:
                    effective_split: SplitName | None = (
                        None
                        if force_resplit
                        else (rec_split if rec_split is not None else fallback_split)
                    )
                    yield ShardDocument(data=data, bucket=spec.bucket, split=effective_split)
        return

    if lower_name.endswith(".jsonl.zst"):
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with (
            path.open("rb") as raw_handle,
            dctx.stream_reader(raw_handle) as reader,
            io.TextIOWrapper(reader, encoding="utf-8", errors="replace") as text_stream,
        ):
            for text, rec_split in _iter_jsonl_records(text_stream, spec.text_field):
                data = normalize_text(text)
                if data:
                    effective_split = (
                        None
                        if force_resplit
                        else (rec_split if rec_split is not None else fallback_split)
                    )
                    yield ShardDocument(data=data, bucket=spec.bucket, split=effective_split)
        return

    if lower_name.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(path)
        has_split_col = (not force_resplit) and ("split" in pf.schema_arrow.names)
        columns = [spec.text_field, "split"] if has_split_col else [spec.text_field]
        for batch in pf.iter_batches(columns=columns):
            texts = batch.column(0).to_pylist()
            splits = batch.column(1).to_pylist() if has_split_col else None
            for idx, item in enumerate(texts):
                if isinstance(item, str) and item:
                    data = normalize_text(item)
                    if not data:
                        continue
                    rec_split = normalize_split_name(splits[idx]) if splits is not None else None
                    effective_split = (
                        None
                        if force_resplit
                        else (rec_split if rec_split is not None else fallback_split)
                    )
                    yield ShardDocument(data=data, bucket=spec.bucket, split=effective_split)
        return

    raise ValueError(
        f"Unsupported source extension for {path}; expected .txt, .jsonl, .jsonl.zst, or .parquet"
    )


def iter_source_documents(spec: ShardSourceSpec) -> Iterator[bytes]:
    """Stream normalized UTF-8 documents from ``.txt``, ``.jsonl``, ``.jsonl.zst``, or ``.parquet``."""
    for record in iter_source_records(spec):
        yield record.data


class _SplitShardWriter:
    """Buffered atomic shard writer producing ``.bin`` + ``.idx`` pairs per split."""

    def __init__(
        self,
        root_dir: Path,
        split: SplitName,
        shard_max_bytes: int,
    ) -> None:
        self._root_dir = root_dir
        self._split: SplitName = split
        self._split_dir = root_dir / split
        self._split_dir.mkdir(parents=True, exist_ok=True)
        self._shard_max_bytes = shard_max_bytes

        self._shard_id = 0
        self._current_bucket: DataBucket = DataBucket.ENGLISH
        self._bin_fd: int | None = None
        self._bin_tmp: Path | None = None
        self._bin_handle: io.BufferedWriter | None = None
        self._hasher = hashlib.sha256()
        self._buf = bytearray()
        self._offsets: list[int] = [0]
        self._byte_cursor = 0
        self.entries: list[ShardManifestEntry] = []

    def _open_new_shard(self, bucket: DataBucket) -> None:
        self._current_bucket = bucket
        fd, tmp_name = tempfile.mkstemp(
            dir=self._split_dir,
            prefix=f".shard_{self._shard_id:05d}.",
            suffix=".bin.tmp",
        )
        self._bin_fd = fd
        self._bin_tmp = Path(tmp_name)
        self._bin_handle = os.fdopen(fd, "wb")
        self._hasher = hashlib.sha256()
        self._buf.clear()
        self._offsets = [0]
        self._byte_cursor = 0

    def _flush_buffer(self) -> None:
        if not self._buf or self._bin_handle is None:
            return
        chunk = bytes(self._buf)
        self._bin_handle.write(chunk)
        self._hasher.update(chunk)
        self._buf.clear()

    def _finalize_shard(self) -> None:
        if self._bin_handle is None or self._bin_tmp is None:
            return
        self._flush_buffer()
        self._bin_handle.flush()
        os.fsync(self._bin_handle.fileno())
        self._bin_handle.close()
        self._bin_handle = None

        stem = f"shard_{self._shard_id:05d}"
        bin_target = self._split_dir / f"{stem}.bin"
        idx_target = self._split_dir / f"{stem}.idx"
        os.replace(self._bin_tmp, bin_target)
        self._bin_tmp = None

        num_docs = len(self._offsets) - 1
        header = IDX_HEADER_STRUCT.pack(IDX_MAGIC, IDX_VERSION, num_docs, self._byte_cursor)
        offsets_bytes = np.asarray(self._offsets, dtype="<u8").tobytes()
        idx_fd, idx_tmp_name = tempfile.mkstemp(
            dir=self._split_dir,
            prefix=f".{stem}.",
            suffix=".idx.tmp",
        )
        idx_tmp = Path(idx_tmp_name)
        try:
            with os.fdopen(idx_fd, "wb") as idx_handle:
                idx_handle.write(header)
                idx_handle.write(offsets_bytes)
                idx_handle.flush()
                os.fsync(idx_handle.fileno())
            os.replace(idx_tmp, idx_target)
        except BaseException:
            if idx_tmp.exists():
                idx_tmp.unlink(missing_ok=True)
            raise

        self.entries.append(
            ShardManifestEntry(
                split=self._split,
                shard_id=self._shard_id,
                bucket=self._current_bucket,
                bin_relpath=str(bin_target.relative_to(self._root_dir)),
                idx_relpath=str(idx_target.relative_to(self._root_dir)),
                num_docs=num_docs,
                total_bytes=self._byte_cursor,
                sha256=self._hasher.hexdigest(),
            )
        )
        self._shard_id += 1

    def write_doc(self, doc_bytes: bytes, bucket: DataBucket) -> None:
        if self._bin_handle is None:
            self._open_new_shard(bucket)
        elif self._byte_cursor > 0 and (
            self._byte_cursor + len(doc_bytes) > self._shard_max_bytes
            or bucket != self._current_bucket
        ):
            self._finalize_shard()
            self._open_new_shard(bucket)

        self._buf.extend(doc_bytes)
        self._byte_cursor += len(doc_bytes)
        self._offsets.append(self._byte_cursor)
        if len(self._buf) >= _WRITE_BUFFER_BYTES:
            self._flush_buffer()

    def close(self) -> None:
        if self._bin_handle is not None:
            if len(self._offsets) > 1:
                self._finalize_shard()
            else:
                self._bin_handle.close()
                self._bin_handle = None
                if self._bin_tmp is not None and self._bin_tmp.exists():
                    self._bin_tmp.unlink(missing_ok=True)
                    self._bin_tmp = None


class ByteShardBuilder:
    """Streaming shard builder with global xxhash64 deduplication and split preservation."""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        val_frac: float = 0.02,
        test_frac: float = 0.02,
        shard_max_bytes: int = 128 * 1024 * 1024,
        min_doc_bytes: int = 1,
        force_resplit: bool = False,
        source_name: str = "",
    ) -> None:
        if shard_max_bytes < 1:
            raise ValueError(f"shard_max_bytes must be >= 1, got {shard_max_bytes}")
        if not (0.0 <= val_frac < 1.0 and 0.0 <= test_frac < 1.0 and val_frac + test_frac < 1.0):
            raise ValueError(
                f"Invalid split fractions val_frac={val_frac}, test_frac={test_frac}"
            )
        self._root_dir = Path(output_dir)
        self._root_dir.mkdir(parents=True, exist_ok=True)
        self._val_frac = val_frac
        self._test_frac = test_frac
        self._shard_max_bytes = shard_max_bytes
        self._min_doc_bytes = min_doc_bytes
        self._force_resplit = force_resplit
        self._source_name = source_name

        self._writers: dict[SplitName, _SplitShardWriter] = {
            "train": _SplitShardWriter(self._root_dir, "train", shard_max_bytes),
            "val": _SplitShardWriter(self._root_dir, "val", shard_max_bytes),
            "test": _SplitShardWriter(self._root_dir, "test", shard_max_bytes),
        }
        self._seen_digests: set[int] = set()
        self._total_docs = 0
        self._total_bytes = 0
        self._deduped_docs = 0
        self._preserved_docs = 0
        self._hashed_docs = 0
        self._sources: list[dict[str, str]] = []
        self._closed = False

    def add_document(self, doc: ShardDocument) -> SplitName | None:
        """Normalize-checked document write with global cross-split dedup."""
        if len(doc.data) < self._min_doc_bytes:
            return None
        digest = doc_digest64(doc.data)
        if digest in self._seen_digests:
            self._deduped_docs += 1
            return None
        self._seen_digests.add(digest)

        if doc.split is not None and not self._force_resplit:
            split = doc.split
            self._preserved_docs += 1
        else:
            split = assign_split(digest, val_frac=self._val_frac, test_frac=self._test_frac)
            self._hashed_docs += 1

        self._writers[split].write_doc(doc.data, doc.bucket)
        self._total_docs += 1
        self._total_bytes += len(doc.data)
        return split

    def add_source(self, spec: ShardSourceSpec) -> None:
        """Stream all records from ``spec`` into the shard builder."""
        source_entry: dict[str, str] = {
            "path": str(spec.path),
            "bucket": spec.bucket.value,
            "license": spec.license.value,
        }
        if spec.split is not None and not self._force_resplit:
            source_entry["split"] = spec.split
        self._sources.append(source_entry)

        for doc in iter_source_records(spec, force_resplit=self._force_resplit):
            self.add_document(doc)

    def close(self) -> None:
        """Flush and finalize any open shard writers."""
        if self._closed:
            return
        self._closed = True
        for writer in self._writers.values():
            writer.close()

    def finalize(self) -> DatasetMeta:
        """Close writers and atomically persist ``manifest.jsonl`` and ``dataset_meta.json``."""
        self.close()

        all_entries: list[ShardManifestEntry] = []
        split_stats: dict[str, dict[str, int]] = {}
        for split_name, writer in self._writers.items():
            all_entries.extend(writer.entries)
            split_stats[split_name] = {
                "num_shards": len(writer.entries),
                "num_docs": sum(e.num_docs for e in writer.entries),
                "total_bytes": sum(e.total_bytes for e in writer.entries),
            }

        manifest_lines = "".join(entry.model_dump_json() + "\n" for entry in all_entries)
        atomic_write_text(self._root_dir / "manifest.jsonl", manifest_lines)

        if self._preserved_docs > 0 and self._hashed_docs > 0:
            split_mode: SplitMode = "mixed"
        elif self._preserved_docs > 0:
            split_mode = "preserved"
        else:
            split_mode = "hash"

        meta = DatasetMeta(
            val_frac=self._val_frac,
            test_frac=self._test_frac,
            shard_max_bytes=self._shard_max_bytes,
            total_docs=self._total_docs,
            total_bytes=self._total_bytes,
            deduped_docs=self._deduped_docs,
            split_mode=split_mode,
            source_name=self._source_name,
            splits=split_stats,
            sources=self._sources,
        )
        atomic_write_text(
            self._root_dir / "dataset_meta.json",
            meta.model_dump_json(indent=2) + "\n",
        )
        return meta


def build_shards(
    sources: Sequence[ShardSourceSpec],
    output_dir: Path | str,
    *,
    val_frac: float = 0.02,
    test_frac: float = 0.02,
    shard_max_bytes: int = 128 * 1024 * 1024,
    min_doc_bytes: int = 1,
    force_resplit: bool = False,
    source_name: str = "",
) -> DatasetMeta:
    """Ingest open-licensed corpora, deduplicate globally, and write binary shards + manifest."""
    builder = ByteShardBuilder(
        output_dir,
        val_frac=val_frac,
        test_frac=test_frac,
        shard_max_bytes=shard_max_bytes,
        min_doc_bytes=min_doc_bytes,
        force_resplit=force_resplit,
        source_name=source_name,
    )
    try:
        for spec in sources:
            builder.add_source(spec)
        return builder.finalize()
    except BaseException:
        builder.close()
        raise
