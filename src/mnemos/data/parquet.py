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

import contextlib
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch import Tensor
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from mnemos.config import VOCAB_SIZE, DataBucket, LicenseClass, SpecialByte
from mnemos.data.sharding import RawDocument, normalize_utf8_text
from mnemos.runtime import can_pin_host_bytes, recommend_dataloader_workers

if TYPE_CHECKING:
    from collections.abc import Generator, Iterator, Mapping, Sequence

DEFAULT_TEXT_COLUMNS: tuple[str, ...] = ("text", "content", "code", "document", "body")
DEFAULT_PARQUET_BATCH_SIZE: int = 4096
_OPTIONAL_META_COLUMNS: tuple[str, ...] = (
    "doc_id",
    "source",
    "license",
    "url",
    "date",
    "bucket",
    "split",
)


@dataclass(frozen=True, slots=True)
class ParquetRowGroupUnit:
    """Deterministic `(file, row_group)` work unit assigned across ranks and workers."""

    path: Path
    row_group: int
    global_index: int


def _is_string_arrow_type(dtype: pa.DataType) -> bool:
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return True
    is_string_view = getattr(pa.types, "is_string_view", None)
    if callable(is_string_view) and is_string_view(dtype):
        return True
    if pa.types.is_dictionary(dtype):
        return _is_string_arrow_type(dtype.value_type)
    return False


def _format_schema_columns(schema: pa.Schema) -> str:
    return ", ".join(f"{field.name}:{field.type}" for field in schema)


def resolve_text_column(schema: pa.Schema, text_column: str | None = None) -> str:
    """Resolve and type-check the text column from an Arrow schema."""
    if text_column is not None:
        idx = schema.get_field_index(text_column)
        if idx == -1:
            raise ValueError(
                f"Parquet text column {text_column!r} not found. "
                f"Available columns: [{_format_schema_columns(schema)}]."
            )
        field = schema.field(idx)
        if not _is_string_arrow_type(field.type):
            raise ValueError(
                f"Parquet column {text_column!r} has non-string type {field.type}; expected string."
            )
        return text_column

    for candidate in DEFAULT_TEXT_COLUMNS:
        idx = schema.get_field_index(candidate)
        if idx == -1:
            continue
        field = schema.field(idx)
        if not _is_string_arrow_type(field.type):
            raise ValueError(
                f"Auto-detected column {candidate!r} has non-string type {field.type}; "
                "pass --text-column explicitly."
            )
        return candidate

    raise ValueError(
        f"No default text column ({', '.join(DEFAULT_TEXT_COLUMNS)}) found in Parquet schema. "
        f"Available columns: [{_format_schema_columns(schema)}]. Pass --text-column explicitly."
    )


def discover_parquet_files(
    paths: Path | str | Sequence[Path | str],
    *,
    max_files: int | None = None,
) -> tuple[Path, ...]:
    """Discover `.parquet` files from single paths or directories in deterministic order."""
    if max_files is not None and max_files < 0:
        raise ValueError(f"max_files must be non-negative when set, got {max_files}.")
    if max_files == 0:
        return ()

    raw_list: Sequence[Path | str] = [paths] if isinstance(paths, (Path, str)) else paths
    discovered: list[Path] = []
    seen: set[Path] = set()

    for raw in raw_list:
        if max_files is not None and len(discovered) >= max_files:
            break
        p = Path(raw)
        if p.is_dir():
            for child in sorted(p.rglob("*")):
                if not child.is_file() or child.suffix.lower() != ".parquet":
                    continue
                rel_parts = child.relative_to(p).parts
                if any(part.startswith(".") for part in rel_parts):
                    continue
                resolved = child.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    discovered.append(child)
                    if max_files is not None and len(discovered) >= max_files:
                        break
        elif p.is_file():
            if p.suffix.lower() != ".parquet":
                raise ValueError(f"Expected a .parquet file, got {p}.")
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                discovered.append(p)
        else:
            raise FileNotFoundError(f"Parquet input path does not exist: {p}")

    if not discovered:
        raise FileNotFoundError("No .parquet files found in input path(s).")
    return tuple(discovered)


def plan_row_groups(
    paths: Path | str | Sequence[Path | str],
    *,
    rank: int = 0,
    world_size: int = 1,
    worker_id: int = 0,
    num_workers: int = 1,
    start_row_group: int = 0,
    max_files: int | None = None,
) -> tuple[ParquetRowGroupUnit, ...]:
    """Deterministically shard Parquet row groups across `(world_size * num_workers)` consumers."""
    if world_size < 1 or not (0 <= rank < world_size):
        raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}.")
    if num_workers < 1 or not (0 <= worker_id < num_workers):
        raise ValueError(f"Invalid worker_id/num_workers: {worker_id}/{num_workers}.")
    if start_row_group < 0:
        raise ValueError(f"start_row_group must be non-negative, got {start_row_group}.")

    files = discover_parquet_files(paths, max_files=max_files)
    total_shards = world_size * num_workers
    shard_id = rank * num_workers + worker_id

    assigned: list[ParquetRowGroupUnit] = []
    global_idx = 0
    for file_path in files:
        pf = pq.ParquetFile(file_path)
        try:
            num_rg = pf.num_row_groups
        finally:
            with contextlib.suppress(Exception):
                pf.close()

        for rg in range(num_rg):
            if global_idx >= start_row_group and (global_idx % total_shards) == shard_id:
                assigned.append(
                    ParquetRowGroupUnit(path=file_path, row_group=rg, global_index=global_idx)
                )
            global_idx += 1

    return tuple(assigned)


def iter_parquet_rows(
    paths: Path | str | Sequence[Path | str],
    *,
    text_column: str | None = None,
    extra_columns: Sequence[str] = (),
    batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
    row_groups_by_file: Mapping[Path, Sequence[int]] | None = None,
    skip_empty: bool = True,
    max_rows: int | None = None,
    max_files: int | None = None,
) -> Generator[tuple[Path, int, str, dict[str, Any]], None, None]:
    """Stream `(path, row_index, text, extras)` from Parquet files with bounded RAM & FD cleanup."""
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if max_rows is not None and max_rows < 0:
        raise ValueError(f"max_rows must be non-negative when set, got {max_rows}.")
    if max_files is not None and max_files < 0:
        raise ValueError(f"max_files must be non-negative when set, got {max_files}.")
    if max_rows == 0 or max_files == 0:
        return

    files = discover_parquet_files(paths, max_files=max_files)
    yielded = 0
    for file_path in files:
        if row_groups_by_file is not None:
            rgs = row_groups_by_file.get(file_path)
            if rgs is not None and len(rgs) == 0:
                continue
        else:
            rgs = None

        pf = pq.ParquetFile(file_path)
        try:
            schema = pf.schema_arrow
            col_name = resolve_text_column(schema, text_column)
            if pf.num_row_groups == 0 or pf.metadata.num_rows == 0:
                continue

            present_extras = [
                c for c in extra_columns if c != col_name and schema.get_field_index(c) != -1
            ]
            cols = [col_name, *present_extras]

            row_idx = 0
            rg_arg = list(rgs) if rgs is not None else None
            for batch in pf.iter_batches(batch_size=batch_size, columns=cols, row_groups=rg_arg):
                text_vals = batch.column(0).to_pylist()
                extra_cols_data = {
                    name: batch.column(pos + 1).to_pylist()
                    for pos, name in enumerate(present_extras)
                }
                for i, raw_val in enumerate(text_vals):
                    current_idx = row_idx
                    row_idx += 1
                    if raw_val is None:
                        continue
                    text_str = raw_val if isinstance(raw_val, str) else str(raw_val)
                    if skip_empty and not normalize_utf8_text(text_str):
                        continue
                    extras = {name: vals[i] for name, vals in extra_cols_data.items()}
                    yield file_path, current_idx, text_str, extras
                    yielded += 1
                    if max_rows is not None and yielded >= max_rows:
                        return
        finally:
            with contextlib.suppress(Exception):
                pf.close()


def iter_parquet_texts(
    paths: Path | str | Sequence[Path | str],
    *,
    text_column: str | None = None,
    batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
    skip_empty: bool = True,
    max_rows: int | None = None,
    max_files: int | None = None,
) -> Generator[str, None, None]:
    """Stream non-empty UTF-8 text entries from one or more `.parquet` files."""
    gen = iter_parquet_rows(
        paths,
        text_column=text_column,
        batch_size=batch_size,
        skip_empty=skip_empty,
        max_rows=max_rows,
        max_files=max_files,
    )
    try:
        for _, _, text_str, _ in gen:
            yield text_str
    finally:
        gen.close()


def iter_parquet_documents(
    paths: Path | str | Sequence[Path | str],
    *,
    default_source: str,
    default_license: LicenseClass,
    default_bucket: DataBucket,
    default_date: str,
    text_column: str | None = None,
    batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
    max_rows: int | None = None,
    max_files: int | None = None,
) -> Generator[RawDocument, None, None]:
    """Stream `RawDocument` records from Parquet files for `ByteShardBuilder`."""
    gen = iter_parquet_rows(
        paths,
        text_column=text_column,
        extra_columns=_OPTIONAL_META_COLUMNS,
        batch_size=batch_size,
        skip_empty=True,
        max_rows=max_rows,
        max_files=max_files,
    )
    try:
        for file_path, row_idx, text_str, extras in gen:
            doc_id_raw = extras.get("doc_id")
            source_raw = extras.get("source")
            license_raw = extras.get("license")
            url_raw = extras.get("url")
            date_raw = extras.get("date")
            bucket_raw = extras.get("bucket")
            split_raw = extras.get("split")

            yield RawDocument(
                doc_id=str(doc_id_raw) if doc_id_raw else f"{file_path.stem}-{row_idx}",
                text=text_str,
                source=str(source_raw) if source_raw else default_source,
                license=LicenseClass(license_raw) if license_raw else default_license,
                url=str(url_raw) if url_raw else f"local://{file_path.name}#{row_idx}",
                date=str(date_raw) if date_raw else default_date,
                bucket=DataBucket(bucket_raw) if bucket_raw else default_bucket,
                split=split_raw if split_raw is not None else None,
            )
    finally:
        gen.close()


class ParquetByteIterableDataset(IterableDataset[Tensor | tuple[Tensor, Tensor]]):
    """Streaming PyTorch `IterableDataset` yielding fixed-length UTF-8 byte sequences from Parquet.

    Shards work deterministically by row group across `(rank, world_size)` and `DataLoader`
    workers (`get_worker_info()`), keeping peak memory bounded and closing Parquet handles
    immediately on stop or interrupt.
    """

    def __init__(
        self,
        paths: Path | str | Sequence[Path | str],
        *,
        seq_len: int,
        text_column: str | None = None,
        batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
        rank: int = 0,
        world_size: int = 1,
        start_row_group: int = 0,
        eos_byte: int | None = int(SpecialByte.EOS),
        drop_last: bool = True,
        return_reset_mask: bool = False,
        max_rows: int | None = None,
        max_files: int | None = None,
    ) -> None:
        super().__init__()
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}.")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if world_size < 1 or not (0 <= rank < world_size):
            raise ValueError(f"Invalid rank/world_size: {rank}/{world_size}.")
        if start_row_group < 0:
            raise ValueError(f"start_row_group must be non-negative, got {start_row_group}.")
        if eos_byte is not None and not (0 <= eos_byte < VOCAB_SIZE):
            raise ValueError(f"eos_byte must be in [0, {VOCAB_SIZE}), got {eos_byte}.")
        if max_rows is not None and max_rows < 0:
            raise ValueError(f"max_rows must be non-negative when set, got {max_rows}.")
        if max_files is not None and max_files < 0:
            raise ValueError(f"max_files must be non-negative when set, got {max_files}.")

        self.files: tuple[Path, ...] = discover_parquet_files(paths, max_files=max_files)
        self.seq_len = seq_len
        self.text_column = text_column
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.start_row_group = start_row_group
        self.eos_byte = eos_byte
        self.drop_last = drop_last
        self.return_reset_mask = return_reset_mask
        self.max_rows = max_rows
        self.max_files = max_files

    def __iter__(self) -> Iterator[Tensor | tuple[Tensor, Tensor]]:
        if not self.files or self.max_rows == 0:
            return
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        num_workers = worker_info.num_workers if worker_info is not None else 1

        units = plan_row_groups(
            self.files,
            rank=self.rank,
            world_size=self.world_size,
            worker_id=worker_id,
            num_workers=num_workers,
            start_row_group=self.start_row_group,
        )
        if not units:
            return

        rg_map: dict[Path, list[int]] = {}
        for unit in units:
            rg_map.setdefault(unit.path, []).append(unit.row_group)

        buf: array[int] = array("H")
        rbuf = bytearray()
        pos = 0
        compact_threshold = max(4096, self.seq_len * 4)

        gen = iter_parquet_rows(
            list(rg_map),
            text_column=self.text_column,
            batch_size=self.batch_size,
            row_groups_by_file=rg_map,
            skip_empty=True,
            max_rows=self.max_rows,
        )
        try:
            for _, _, text_str, _ in gen:
                raw_bytes = normalize_utf8_text(text_str)
                if not raw_bytes:
                    continue
                buf.frombytes(np.frombuffer(raw_bytes, dtype=np.uint8).astype(np.uint16).tobytes())
                if self.return_reset_mask:
                    rbuf.append(1)
                    if len(raw_bytes) > 1:
                        rbuf.extend(b"\x00" * (len(raw_bytes) - 1))

                if self.eos_byte is not None:
                    buf.append(self.eos_byte)
                    if self.return_reset_mask:
                        rbuf.append(0)

                while (len(buf) - pos) >= self.seq_len:
                    end = pos + self.seq_len
                    seq_arr = np.frombuffer(memoryview(buf)[pos:end], dtype=np.uint16).astype(np.int64)
                    seq_t = torch.from_numpy(seq_arr)
                    if self.return_reset_mask:
                        mask_t = torch.frombuffer(bytearray(rbuf[pos:end]), dtype=torch.bool)
                        yield seq_t, mask_t
                    else:
                        yield seq_t
                    pos = end

                if pos >= compact_threshold:
                    del buf[:pos]
                    if self.return_reset_mask:
                        del rbuf[:pos]
                    pos = 0

            rem = len(buf) - pos
            if not self.drop_last and rem > 0:
                pad_len = self.seq_len - rem
                tail = array("H", buf[pos:])
                tail.extend([int(SpecialByte.PAD)] * pad_len)
                seq_t = torch.from_numpy(np.frombuffer(tail, dtype=np.uint16).astype(np.int64))
                if self.return_reset_mask:
                    tail_mask = bytearray(rbuf[pos:])
                    tail_mask.extend(b"\x00" * pad_len)
                    yield seq_t, torch.frombuffer(tail_mask, dtype=torch.bool)
                else:
                    yield seq_t
        finally:
            gen.close()


def build_parquet_dataloader(
    dataset: ParquetByteIterableDataset,
    *,
    batch_size: int | None = None,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    prefetch_factor: int = 2,
) -> DataLoader[Any]:
    """Build a container-quota-aware `DataLoader` over `ParquetByteIterableDataset`."""
    resolved_workers = recommend_dataloader_workers(num_workers)
    est_bytes = (batch_size or 64) * dataset.seq_len * 8
    resolved_pin = (
        (torch.cuda.is_available() and can_pin_host_bytes(est_bytes))
        if pin_memory is None
        else pin_memory
    )
    kwargs: dict[str, Any] = {
        "batch_size": batch_size,
        "num_workers": resolved_workers,
        "pin_memory": resolved_pin,
    }
    if resolved_workers > 0:
        kwargs["prefetch_factor"] = max(1, prefetch_factor)
    return DataLoader(dataset, **kwargs)
