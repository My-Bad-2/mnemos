from __future__ import annotations

import argparse
import io
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import DataBucket, LicenseClass
from mnemos.data.sharding import ByteShardBuilder, RawDocument

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence


def _iter_input_files(paths: Sequence[Path]) -> Iterator[Path]:
    for path in paths:
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if child.is_file() and (
                    child.suffix in {".txt", ".jsonl"} or child.name.endswith(".jsonl.zst")
                ):
                    yield child
        elif path.is_file():
            yield path
        else:
            msg = f"Input path does not exist: {path}"
            raise FileNotFoundError(msg)


def _iter_jsonl_lines(path: Path) -> Iterator[str]:
    if path.name.endswith(".jsonl.zst"):
        import zstandard as zstd

        with path.open("rb") as raw_fh, zstd.ZstdDecompressor().stream_reader(raw_fh) as reader:
            text_stream = io.TextIOWrapper(reader, encoding="utf-8")
            yield from text_stream
    else:
        with path.open("r", encoding="utf-8") as fh:
            yield from fh


def _iter_documents(
    paths: Sequence[Path],
    *,
    default_source: str,
    default_license: LicenseClass,
    default_bucket: DataBucket,
    default_date: str,
) -> Iterator[RawDocument]:
    for file_path in _iter_input_files(paths):
        if file_path.suffix == ".txt":
            yield RawDocument(
                doc_id=file_path.stem,
                text=file_path.read_text(encoding="utf-8"),
                source=default_source,
                license=default_license,
                url=f"local://{file_path.name}",
                date=default_date,
                bucket=default_bucket,
            )
            continue

        for line_idx, line in enumerate(_iter_jsonl_lines(file_path)):
            stripped = line.strip()
            if not stripped:
                continue
            record = json.loads(stripped)
            yield RawDocument(
                doc_id=str(record.get("doc_id") or f"{file_path.stem}-{line_idx}"),
                text=str(record["text"]),
                source=str(record.get("source") or default_source),
                license=LicenseClass(record.get("license") or default_license),
                url=str(record.get("url") or f"local://{file_path.name}#{line_idx}"),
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
        help="Input .txt, .jsonl, .jsonl.zst files or directories.",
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
        "--max-shard-bytes",
        type=int,
        default=64 * 1024 * 1024,
        help="Maximum bytes per .bin shard before rollover (default: 64 MiB).",
    )
    parser.add_argument(
        "--min-doc-bytes",
        type=int,
        default=16,
        help="Minimum normalized UTF-8 byte length to keep a document.",
    )
    parser.add_argument("--val-frac", type=float, default=0.02, help="Validation split fraction.")
    parser.add_argument("--test-frac", type=float, default=0.02, help="Test split fraction.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    builder = ByteShardBuilder(
        output_dir=args.output_dir,
        max_shard_bytes=args.max_shard_bytes,
        min_doc_bytes=args.min_doc_bytes,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
    )
    docs = _iter_documents(
        args.inputs,
        default_source=args.source,
        default_license=args.license,
        default_bucket=args.bucket,
        default_date=args.date,
    )
    builder.add_documents(docs)
    stats = builder.finalize()
    print(
        f"[mnemos-shard] wrote {stats.docs_written:,} docs ({stats.total_bytes:,} bytes) "
        f"| deduped={stats.docs_deduped:,} | skipped_short={stats.docs_skipped_short:,} "
        f"| shards={stats.shard_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
