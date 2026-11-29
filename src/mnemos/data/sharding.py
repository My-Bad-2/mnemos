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
import json
import os
import struct
import unicodedata
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO

import numpy as np

from mnemos.config import DataBucket, LicenseClass, ShardManifestEntry

if TYPE_CHECKING:
    from collections.abc import Iterable
    from io import BufferedWriter
    from types import TracebackType
    from typing import Literal

    SplitName = Literal["train", "val", "test"]

try:
    import xxhash as _xxhash

    XXHASH_AVAILABLE = True
except ImportError:
    _xxhash = None
    XXHASH_AVAILABLE = False

# Binary `.idx` header: magic (8B), version (u32), flags (u32), num_docs (u64), total_bytes (u64)
INDEX_MAGIC: bytes = b"MNEMIDX1"
INDEX_VERSION: int = 1
_INDEX_HEADER_STRUCT = struct.Struct("<8sIIQQ")
_WRITE_BUFFER_BYTES: int = 1 << 20  # 1 MiB buffered I/O
_SPLIT_SCALE: int = 10_000
_VALID_SPLITS: frozenset[str] = frozenset({"train", "val", "test"})


@dataclass(frozen=True, slots=True)
class RawDocument:
    """Normalized input document before UTF-8 encoding, deduplication, and sharding."""

    doc_id: str
    text: str
    source: str
    license: LicenseClass
    url: str
    date: str
    bucket: DataBucket
    split: SplitName | None = None


@dataclass(frozen=True, slots=True)
class ShardIndexHeader:
    """Decoded 32-byte header from a `.idx` shard offset file."""

    version: int
    flags: int
    num_docs: int
    total_bytes: int


@dataclass(frozen=True, slots=True)
class ShardBuildStats:
    """Summary telemetry emitted upon finalizing a shard build."""

    docs_seen: int
    docs_written: int
    docs_deduped: int
    docs_skipped_short: int
    total_bytes: int
    split_docs: dict[str, int]
    split_bytes: dict[str, int]
    bucket_bytes: dict[str, int]
    shard_counts: dict[str, int]


def normalize_utf8_text(text: str) -> bytes:
    """Canonicalize line endings, strip NUL bytes, apply Unicode NFC, and encode to UTF-8.

    NFC ensures canonical byte representations for Latin-script diacritics without altering
    whitespace or indentation.
    """
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    if not cleaned:
        return b""

    # Fast path: pure ASCII is already NFC-normalized
    if cleaned.isascii():
        return cleaned.encode("ascii")

    return unicodedata.normalize("NFC", cleaned).encode("utf-8")


def hash_document_bytes(data: bytes) -> tuple[int, str]:
    """Return `(uint64_digest, 16_char_hex)` using xxhash64 (blake2b fallback)."""
    if _xxhash is not None:
        digest = _xxhash.xxh64_intdigest(data)
        return digest, f"{digest:016x}"

    raw = hashlib.blake2b(data, digest_size=8).digest()
    digest = int.from_bytes(raw, byteorder="big", signed=False)
    return digest, f"{digest:016x}"


def assign_split(digest_int: int, *, val_frac: float = 0.02, test_frac: float = 0.02) -> SplitName:
    """Deterministic, order-independent content-addressed split assignment."""
    if val_frac < 0.0 or test_frac < 0.0 or (val_frac + test_frac) >= 1.0:
        raise ValueError(
            f"Expected val_frac >= 0, test_frac >= 0, val+test < 1; got {val_frac}, {test_frac}."
        )

    slot = digest_int % _SPLIT_SCALE
    test_cutoff = round(test_frac * _SPLIT_SCALE)
    val_cutoff = test_cutoff + round(val_frac * _SPLIT_SCALE)
    if slot < test_cutoff:
        return "test"
    if slot < val_cutoff:
        return "val"
    return "train"


def close_memmap(arr: np.ndarray | None) -> None:
    """Close the underlying mmap descriptor of a NumPy memmap array if present."""
    if arr is None:
        return
    mm = getattr(arr, "_mmap", None)
    if mm is not None and not getattr(mm, "closed", True):
        try:
            mm.close()
        except Exception:
            pass


def read_shard_index(
    idx_path: Path,
    *,
    verify_bin: bool = True,
) -> tuple[ShardIndexHeader, np.ndarray]:
    """Memory-map a `.idx` offset table in O(1) time and validate header integrity.

    Returns `(header, offsets)` where `offsets` is a read-only `<u8` memmap of length `num_docs + 1`.
    """
    idx_path = Path(idx_path)
    file_size = idx_path.stat().st_size
    if file_size < _INDEX_HEADER_STRUCT.size:
        raise ValueError(f"Corrupt shard index {idx_path}: file smaller than 32-byte header.")

    with idx_path.open("rb") as fh:
        raw_header = fh.read(_INDEX_HEADER_STRUCT.size)

    magic, version, flags, num_docs, total_bytes = _INDEX_HEADER_STRUCT.unpack(raw_header)
    if magic != INDEX_MAGIC:
        raise ValueError(
            f"Corrupt shard index {idx_path}: bad magic {magic!r} (expected {INDEX_MAGIC!r})."
        )
    if version != INDEX_VERSION:
        raise ValueError(f"Unsupported shard index version {version} in {idx_path}.")

    expected_size = _INDEX_HEADER_STRUCT.size + (num_docs + 1) * 8
    if file_size != expected_size:
        raise ValueError(
            f"Corrupt shard index {idx_path}: size {file_size} != expected {expected_size}."
        )

    offsets = np.memmap(
        idx_path,
        dtype="<u8",
        mode="r",
        offset=_INDEX_HEADER_STRUCT.size,
        shape=(num_docs + 1,),
    )
    try:
        if int(offsets[0]) != 0 or int(offsets[-1]) != total_bytes:
            raise ValueError(
                f"Corrupt shard index {idx_path}: boundary mismatch ({offsets[0]}..{offsets[-1]} vs {total_bytes})."
            )
        if num_docs > 0 and not bool(np.all(offsets[:-1] <= offsets[1:])):
            raise ValueError(f"Corrupt shard index {idx_path}: non-monotonic document offsets.")

        if verify_bin:
            bin_path = idx_path.with_suffix(".bin")
            if not bin_path.exists():
                raise FileNotFoundError(f"Missing paired shard data file: {bin_path}.")
            bin_size = bin_path.stat().st_size
            if bin_size != total_bytes:
                raise ValueError(
                    f"Shard byte-length mismatch: {bin_path} has {bin_size} bytes, index says {total_bytes}."
                )
    except BaseException:
        close_memmap(offsets)
        raise

    return (
        ShardIndexHeader(version=version, flags=flags, num_docs=num_docs, total_bytes=total_bytes),
        offsets,
    )


class _SplitShardWriter:
    """Buffered, atomic shard writer for a single dataset split (`train` / `val` / `test`)."""

    __slots__ = (
        "_bin_fh",
        "_bin_tmp_path",
        "_byte_offset",
        "_max_shard_bytes",
        "_offsets",
        "_output_dir",
        "_shard_id",
        "_shards_completed",
        "_split",
    )

    def __init__(self, output_dir: Path, split: SplitName, max_shard_bytes: int | None = None) -> None:
        self._output_dir = output_dir
        self._split: SplitName = split
        self._max_shard_bytes = max_shard_bytes
        self._shard_id = 0
        self._shards_completed = 0
        self._bin_fh: BufferedWriter | BinaryIO | None = None
        self._bin_tmp_path: Path | None = None
        self._offsets: array[int] = array("Q")
        self._byte_offset = 0

    @property
    def shards_completed(self) -> int:
        return self._shards_completed

    def _open_new_shard(self) -> None:
        stem = f"{self._split}_{self._shard_id:05d}"
        tmp_path = self._output_dir / f"{stem}.bin.tmp"
        self._bin_fh = tmp_path.open("wb", buffering=_WRITE_BUFFER_BYTES)
        self._bin_tmp_path = tmp_path
        self._offsets = array("Q", [0])
        self._byte_offset = 0

    def _close_current_shard(self) -> None:
        if self._bin_fh is None or self._bin_tmp_path is None:
            return

        stem = f"{self._split}_{self._shard_id:05d}"
        final_bin = self._output_dir / f"{stem}.bin"
        tmp_idx = self._output_dir / f"{stem}.idx.tmp"
        final_idx = self._output_dir / f"{stem}.idx"

        self._bin_fh.flush()
        self._bin_fh.close()
        os.replace(self._bin_tmp_path, final_bin)

        num_docs = len(self._offsets) - 1
        header = _INDEX_HEADER_STRUCT.pack(
            INDEX_MAGIC,
            INDEX_VERSION,
            0,
            num_docs,
            self._byte_offset,
        )
        offset_bytes = np.asarray(self._offsets, dtype="<u8").tobytes()
        try:
            with tmp_idx.open("wb", buffering=_WRITE_BUFFER_BYTES) as idx_fh:
                idx_fh.write(header)
                idx_fh.write(offset_bytes)
            os.replace(tmp_idx, final_idx)
        except BaseException:
            tmp_idx.unlink(missing_ok=True)
            raise

        self._bin_fh = None
        self._bin_tmp_path = None
        self._shard_id += 1
        self._shards_completed += 1

    def write(self, payload: bytes) -> tuple[int, int]:
        """Append `payload` bytes, rolling over shards if `max_shard_bytes` is exceeded."""
        if (
            self._max_shard_bytes is not None
            and self._bin_fh is not None
            and self._byte_offset > 0
            and (self._byte_offset + len(payload) > self._max_shard_bytes)
        ):
            self._close_current_shard()

        if self._bin_fh is None:
            self._open_new_shard()

        assert self._bin_fh is not None
        start_offset = self._byte_offset
        self._bin_fh.write(payload)
        self._byte_offset += len(payload)
        self._offsets.append(self._byte_offset)
        return self._shard_id, start_offset

    def close(self) -> None:
        if self._bin_fh is not None:
            self._close_current_shard()

    def abort(self) -> None:
        """Close open handle and delete any uncommitted `.tmp` files for this split."""
        if self._bin_fh is not None:
            try:
                self._bin_fh.close()
            except Exception:
                pass
            self._bin_fh = None
        if self._bin_tmp_path is not None:
            self._bin_tmp_path.unlink(missing_ok=True)
            self._bin_tmp_path = None
        stem = f"{self._split}_{self._shard_id:05d}"
        (self._output_dir / f"{stem}.idx.tmp").unlink(missing_ok=True)


class ByteShardBuilder:
    """Streaming, globally deduplicated uint8 byte-shard builder with JSONL provenance manifest."""

    def __init__(
        self,
        output_dir: Path | str,
        *,
        max_shard_bytes: int | None = None,
        min_doc_bytes: int = 1,
        val_frac: float = 0.02,
        test_frac: float = 0.02,
        max_docs: int | None = None,
        max_bytes: int | None = None,
    ) -> None:
        if max_shard_bytes is not None and max_shard_bytes <= 0:
            raise ValueError(f"max_shard_bytes must be positive when set, got {max_shard_bytes}.")
        if min_doc_bytes < 1:
            raise ValueError(f"min_doc_bytes must be >= 1, got {min_doc_bytes}.")
        if max_docs is not None and max_docs < 0:
            raise ValueError(f"max_docs must be non-negative when set, got {max_docs}.")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError(f"max_bytes must be non-negative when set, got {max_bytes}.")
        if val_frac < 0.0 or test_frac < 0.0 or (val_frac + test_frac) >= 1.0:
            raise ValueError(
                f"Expected val_frac >= 0, test_frac >= 0, val+test < 1; got {val_frac}, {test_frac}."
            )

        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.max_shard_bytes = max_shard_bytes
        self.min_doc_bytes = min_doc_bytes
        self.val_frac = val_frac
        self.test_frac = test_frac
        self.max_docs = max_docs
        self.max_bytes = max_bytes

        self._writers: dict[SplitName, _SplitShardWriter] = {
            "train": _SplitShardWriter(self.output_dir, "train", max_shard_bytes),
            "val": _SplitShardWriter(self.output_dir, "val", max_shard_bytes),
            "test": _SplitShardWriter(self.output_dir, "test", max_shard_bytes),
        }
        self._seen_hashes: set[int] = set()
        self._manifest_tmp = self.output_dir / "manifest.jsonl.tmp"
        self._manifest_fh = self._manifest_tmp.open(
            "w", encoding="utf-8", buffering=_WRITE_BUFFER_BYTES
        )

        self._docs_seen = 0
        self._docs_written = 0
        self._docs_deduped = 0
        self._docs_skipped_short = 0
        self._total_bytes = 0
        self._split_docs: dict[str, int] = {"train": 0, "val": 0, "test": 0}
        self._split_bytes: dict[str, int] = {"train": 0, "val": 0, "test": 0}
        self._bucket_bytes: dict[str, int] = {b.value: 0 for b in DataBucket}
        self._finalized = False
        self._aborted = False

    @property
    def limit_reached(self) -> bool:
        """Return True when configured `max_docs` or `max_bytes` cap has been reached."""
        if self.max_docs is not None and self._docs_written >= self.max_docs:
            return True
        return self.max_bytes is not None and self._total_bytes >= self.max_bytes

    def add_document(self, doc: RawDocument) -> ShardManifestEntry | None:
        """Normalize, deduplicate across all splits, write to shard, and log provenance."""
        if self._finalized:
            raise RuntimeError(
                "Cannot add documents after ByteShardBuilder.finalize() has been called."
            )
        if self._aborted:
            raise RuntimeError("Cannot add documents after ByteShardBuilder.abort() has been called.")
        if self.max_docs is not None and self._docs_written >= self.max_docs:
            return None

        self._docs_seen += 1
        raw_bytes = normalize_utf8_text(doc.text)
        if len(raw_bytes) < self.min_doc_bytes:
            self._docs_skipped_short += 1
            return None
        if self.max_bytes is not None and (self._total_bytes + len(raw_bytes) > self.max_bytes):
            return None

        digest_int, digest_hex = hash_document_bytes(raw_bytes)
        if digest_int in self._seen_hashes:
            self._docs_deduped += 1
            return None

        split: SplitName = (
            doc.split
            if doc.split is not None
            else assign_split(digest_int, val_frac=self.val_frac, test_frac=self.test_frac)
        )
        if split not in _VALID_SPLITS:
            raise ValueError(f"Unsupported split '{split}'. Expected one of {sorted(_VALID_SPLITS)}.")

        # Validate provenance fields before mutating shard files
        candidate_entry = ShardManifestEntry(
            doc_id=doc.doc_id,
            source=doc.source,
            license=doc.license,
            url=doc.url,
            date=doc.date,
            bucket=doc.bucket,
            split=split,
            num_bytes=len(raw_bytes),
            xxhash64=digest_hex,
            shard_id=0,
            byte_offset=0,
        )

        self._seen_hashes.add(digest_int)
        shard_id, byte_offset = self._writers[split].write(raw_bytes)
        entry = candidate_entry.model_copy(
            update={"shard_id": shard_id, "byte_offset": byte_offset}
        )
        self._manifest_fh.write(entry.to_jsonl() + "\n")

        self._docs_written += 1
        self._total_bytes += len(raw_bytes)
        self._split_docs[split] += 1
        self._split_bytes[split] += len(raw_bytes)
        self._bucket_bytes[doc.bucket.value] += len(raw_bytes)
        return entry

    def add_documents(self, docs: Iterable[RawDocument]) -> int:
        """Stream an iterable of `RawDocument` objects. Returns count of documents written."""
        written = 0
        for doc in docs:
            if self.limit_reached:
                break
            if self.add_document(doc) is not None:
                written += 1
            if self.limit_reached:
                break
        return written

    def finalize(self) -> ShardBuildStats:
        """Flush all active shards, atomically commit `manifest.jsonl` and `dataset_meta.json`."""
        if self._finalized:
            msg = "ByteShardBuilder.finalize() has already been called."
            raise RuntimeError(msg)
        if self._aborted:
            raise RuntimeError("Cannot finalize after ByteShardBuilder.abort() has been called.")
        self._finalized = True

        for writer in self._writers.values():
            writer.close()

        self._manifest_fh.flush()
        self._manifest_fh.close()
        os.replace(self._manifest_tmp, self.output_dir / "manifest.jsonl")

        shard_counts = {split: writer.shards_completed for split, writer in self._writers.items()}
        stats = ShardBuildStats(
            docs_seen=self._docs_seen,
            docs_written=self._docs_written,
            docs_deduped=self._docs_deduped,
            docs_skipped_short=self._docs_skipped_short,
            total_bytes=self._total_bytes,
            split_docs=dict(self._split_docs),
            split_bytes=dict(self._split_bytes),
            bucket_bytes={k: v for k, v in self._bucket_bytes.items() if v > 0},
            shard_counts=shard_counts,
        )

        meta_tmp = self.output_dir / "dataset_meta.json.tmp"
        meta_payload = {
            "schema_version": INDEX_VERSION,
            "hash_algorithm": "xxhash64" if XXHASH_AVAILABLE else "blake2b-64",
            "max_shard_bytes": self.max_shard_bytes,
            "min_doc_bytes": self.min_doc_bytes,
            "docs_seen": stats.docs_seen,
            "docs_written": stats.docs_written,
            "docs_deduped": stats.docs_deduped,
            "docs_skipped_short": stats.docs_skipped_short,
            "total_bytes": stats.total_bytes,
            "split_docs": stats.split_docs,
            "split_bytes": stats.split_bytes,
            "bucket_bytes": stats.bucket_bytes,
            "shard_counts": stats.shard_counts,
        }
        try:
            meta_tmp.write_text(json.dumps(meta_payload, indent=2) + "\n", encoding="utf-8")
            os.replace(meta_tmp, self.output_dir / "dataset_meta.json")
        except BaseException:
            meta_tmp.unlink(missing_ok=True)
            raise
        return stats

    def abort(self) -> None:
        """Close open handles and remove uncommitted `.tmp` artifacts on interruption/failure."""
        if self._aborted or self._finalized:
            return
        self._aborted = True
        for writer in self._writers.values():
            writer.abort()
        if not self._manifest_fh.closed:
            try:
                self._manifest_fh.close()
            except Exception:
                pass
        self._manifest_tmp.unlink(missing_ok=True)
        (self.output_dir / "dataset_meta.json.tmp").unlink(missing_ok=True)

    def close(self) -> None:
        if not self._finalized:
            self.abort()

    def __enter__(self) -> ByteShardBuilder:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
