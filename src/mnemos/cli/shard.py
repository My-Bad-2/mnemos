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

import argparse
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import DataBucket, LicenseClass
from mnemos.data.parquet import DEFAULT_PARQUET_BATCH_SIZE, iter_parquet_documents
from mnemos.data.sharding import ByteShardBuilder, RawDocument
from mnemos.runtime import ResourceScope, SignalInterrupt

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


def _iter_input_files(paths: Sequence[Path], *, max_files: int | None = None) -> Iterator[Path]:
    if max_files is not None and max_files < 0:
        raise ValueError(f"--max-files must be non-negative, got {max_files}.")
    if max_files == 0:
        return
    yielded = 0
    for path in paths:
        if max_files is not None and yielded >= max_files:
            return
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if not child.is_file():
                    continue
                if any(part.startswith(".") for part in child.relative_to(path).parts):
                    continue
                suffix = child.suffix.lower()
                if suffix in {".txt", ".jsonl", ".parquet"} or child.name.endswith(".jsonl.zst"):
                    yield child
                    yielded += 1
                    if max_files is not None and yielded >= max_files:
                        return
        elif path.is_file():
            yield path
            yielded += 1
        else:
            msg = f"Input path does not exist: {path}"
            raise FileNotFoundError(msg)


def _iter_jsonl_lines(path: Path) -> Iterator[str]:
    if path.name.endswith(".jsonl.zst"):
        import zstandard as zstd  # type: ignore[import-not-found]

        with (
            path.open("rb") as raw_fh,
            zstd.ZstdDecompressor().stream_reader(raw_fh) as reader,
            io.TextIOWrapper(reader, encoding="utf-8") as text_stream,
        ):
            yield from text_stream
    else:
        with path.open("r", encoding="utf-8") as fh:
            yield from fh


_STREAM_TXT_THRESHOLD_BYTES: int = 32 * 1024 * 1024
_STREAM_TXT_CHUNK_BYTES: int = 16 * 1024 * 1024


def _iter_txt_documents(
    file_path: Path,
    *,
    default_source: str,
    default_license: LicenseClass,
    default_bucket: DataBucket,
    default_date: str,
) -> Iterator[RawDocument]:
    if file_path.stat().st_size <= _STREAM_TXT_THRESHOLD_BYTES:
        yield RawDocument(
            doc_id=file_path.stem,
            text=file_path.read_text(encoding="utf-8"),
            source=default_source,
            license=default_license,
            url=f"local://{file_path.name}",
            date=default_date,
            bucket=default_bucket,
        )
        return

    chunk_parts: list[str] = []
    chunk_bytes = 0
    part_idx = 0
    with file_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            chunk_parts.append(line)
            chunk_bytes += len(line.encode("utf-8"))
            if chunk_bytes >= _STREAM_TXT_CHUNK_BYTES:
                yield RawDocument(
                    doc_id=f"{file_path.stem}-{part_idx:05d}",
                    text="".join(chunk_parts),
                    source=default_source,
                    license=default_license,
                    url=f"local://{file_path.name}#{part_idx}",
                    date=default_date,
                    bucket=default_bucket,
                )
                chunk_parts.clear()
                chunk_bytes = 0
                part_idx += 1
    if chunk_parts:
        yield RawDocument(
            doc_id=f"{file_path.stem}-{part_idx:05d}",
            text="".join(chunk_parts),
            source=default_source,
            license=default_license,
            url=f"local://{file_path.name}#{part_idx}",
            date=default_date,
            bucket=default_bucket,
        )


def _iter_documents(
    paths: Sequence[Path],
    *,
    default_source: str,
    default_license: LicenseClass,
    default_bucket: DataBucket,
    default_date: str,
    text_column: str | None = None,
    parquet_batch_size: int = DEFAULT_PARQUET_BATCH_SIZE,
    max_files: int | None = None,
) -> Iterator[RawDocument]:
    for file_path in _iter_input_files(paths, max_files=max_files):
        suffix = file_path.suffix.lower()
        if suffix == ".txt":
            yield from _iter_txt_documents(
                file_path,
                default_source=default_source,
                default_license=default_license,
                default_bucket=default_bucket,
                default_date=default_date,
            )
            continue

        if suffix == ".parquet":
            yield from iter_parquet_documents(
                file_path,
                default_source=default_source,
                default_license=default_license,
                default_bucket=default_bucket,
                default_date=default_date,
                text_column=text_column,
                batch_size=parquet_batch_size,
            )
            continue

        for line_idx, line in enumerate(_iter_jsonl_lines(file_path), start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                record = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {file_path}:{line_idx}: {exc}") from exc
            yield RawDocument(
                doc_id=str(record.get("doc_id") or f"{file_path.stem}-{line_idx - 1}"),
                text=str(record["text"]),
                source=str(record.get("source") or default_source),
                license=LicenseClass(record.get("license") or default_license),
                url=str(record.get("url") or f"local://{file_path.name}#{line_idx - 1}"),
                date=str(record.get("date") or default_date),
                bucket=DataBucket(record.get("bucket") or default_bucket),
                split=record.get("split"),
            )


def build_parser() -> argparse.ArgumentParser:
    today = datetime.now(tz=UTC).date().isoformat()
    parser = argparse.ArgumentParser(
        prog="mnemos-shard",
        description="Build deduplicated uint8 byte shards (.bin + .idx) and provenance manifest.",
    )
    parser.add_argument(
        "--input",
        dest="inputs",
        type=Path,
        nargs="+",
        required=True,
        help="Input .txt, .jsonl, .jsonl.zst, .parquet files or directories.",
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="Output shard directory.")
    parser.add_argument("--source", default="local_corpus", help="Default source name.")
    parser.add_argument(
        "--license",
        type=LicenseClass,
        default=LicenseClass.PUBLIC_DOMAIN,
        choices=list(LicenseClass),
        help="Default open-license class.",
    )
    parser.add_argument(
        "--bucket",
        type=DataBucket,
        default=DataBucket.ENGLISH,
        choices=list(DataBucket),
        help="Default Latin-script data bucket.",
    )
    parser.add_argument("--date", default=today, help="Default ISO-8601 date (YYYY-MM-DD).")
    parser.add_argument(
        "--text-column",
        default=None,
        help="Parquet text column name (auto-detects text/content/code/document/body if omitted).",
    )
    parser.add_argument(
        "--parquet-batch-size",
        type=int,
        default=DEFAULT_PARQUET_BATCH_SIZE,
        help=f"Arrow row batch size for streaming .parquet inputs (default: {DEFAULT_PARQUET_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--max-shard-bytes",
        type=int,
        default=None,
        help="Optional max bytes per .bin shard before rollover (default: unlimited single shard per split).",
    )
    parser.add_argument(
        "--min-doc-bytes",
        type=int,
        default=1,
        help="Minimum normalized UTF-8 byte length to keep a document (default: 1).",
    )
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="Optional maximum number of written documents (default: unlimited).",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Optional maximum total written bytes (default: unlimited).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional maximum input files to scan (default: unlimited).",
    )
    parser.add_argument("--val-frac", type=float, default=0.02, help="Validation split fraction.")
    parser.add_argument("--test-frac", type=float, default=0.02, help="Test split fraction.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.parquet_batch_size < 1:
        raise ValueError(f"--parquet-batch-size must be >= 1, got {args.parquet_batch_size}.")
    if args.max_files is not None and args.max_files < 0:
        raise ValueError(f"--max-files must be non-negative, got {args.max_files}.")
    try:
        with (
            ResourceScope(install_signals=True) as scope,
            ByteShardBuilder(
                output_dir=args.output_dir,
                max_shard_bytes=args.max_shard_bytes,
                min_doc_bytes=args.min_doc_bytes,
                val_frac=args.val_frac,
                test_frac=args.test_frac,
                max_docs=args.max_docs,
                max_bytes=args.max_bytes,
            ) as builder,
        ):
            scope.register(builder.close)
            docs = _iter_documents(
                args.inputs,
                default_source=args.source,
                default_license=args.license,
                default_bucket=args.bucket,
                default_date=args.date,
                text_column=args.text_column,
                parquet_batch_size=args.parquet_batch_size,
                max_files=args.max_files,
            )

            def _interruptible_docs():
                for doc in docs:
                    scope.raise_if_stopped()
                    yield doc

            builder.add_documents(_interruptible_docs())
            scope.raise_if_stopped()
            stats = builder.finalize()
    except SignalInterrupt as exc:
        print(f"[mnemos-shard] interrupted ({exc}); cleaned temporary files.", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("[mnemos-shard] interrupted; cleaned temporary files.", file=sys.stderr)
        return 130

    print(
        f"[mnemos-shard] wrote {stats.docs_written:,} docs ({stats.total_bytes:,} bytes) "
        f"| deduped={stats.docs_deduped:,} | skipped_short={stats.docs_skipped_short:,} "
        f"| shards={stats.shard_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
