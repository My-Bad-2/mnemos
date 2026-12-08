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
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config.constants import DataBucket, LicenseClass
from mnemos.data.download import resolve_project_root
from mnemos.data.sharding import (
    ShardSourceSpec,
    build_shards,
    discover_source_files,
    infer_split_from_path,
    validate_license,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def _parse_source_arg(raw: str, *, default_text_field: str, default_txt_mode: str) -> ShardSourceSpec:
    parts = raw.split(":", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Expected --source format 'PATH:BUCKET:LICENSE', got {raw!r}"
        )
    path_str, bucket_str, license_str = parts
    return ShardSourceSpec(
        path=Path(path_str),
        bucket=DataBucket(bucket_str),
        license=license_str,  # type: ignore[arg-type]
        text_field=default_text_field,
        txt_mode=default_txt_mode,  # type: ignore[arg-type]
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``mnemos-shard``."""
    parser = argparse.ArgumentParser(
        description="MNEMOS streaming byte shard builder",
        epilog="Example: mnemos-shard datasets/minipile",
    )
    parser.add_argument(
        "source_dir",
        nargs="?",
        type=Path,
        default=None,
        help="Directory of corpus files (.parquet, .jsonl, .jsonl.zst, .txt)",
    )
    parser.add_argument(
        "--input",
        dest="input_dir",
        type=Path,
        default=None,
        help="Alias for positional source_dir",
    )
    parser.add_argument(
        "--source",
        action="append",
        default=None,
        help=(
            "Dataset source name when using source_dir (defaults to source_dir.name), "
            "or repeatable 'PATH:BUCKET:LICENSE' spec when source_dir is omitted"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output shard root directory (defaults to <project_root>/data/<source_dir.name>)",
    )
    parser.add_argument(
        "--bucket",
        type=str,
        default=DataBucket.ENGLISH.value,
        choices=tuple(bucket.value for bucket in DataBucket),
        help="Data bucket for directory inputs (default: english)",
    )
    parser.add_argument(
        "--license",
        type=str,
        default=LicenseClass.PERMISSIVE.value,
        help="License tag for directory inputs (default: permissive)",
    )
    parser.add_argument(
        "--force-resplit",
        action="store_true",
        help="Ignore pre-existing train/val/test splits and re-split deterministically by xxhash64",
    )
    parser.add_argument("--val-frac", type=float, default=0.02, help="Validation split fraction")
    parser.add_argument("--test-frac", type=float, default=0.02, help="Test split fraction")
    parser.add_argument(
        "--shard-max-mb",
        type=int,
        default=128,
        help="Maximum shard size in MiB",
    )
    parser.add_argument("--min-doc-bytes", type=int, default=1, help="Minimum document length")
    parser.add_argument("--text-field", type=str, default="text", help="JSONL/Parquet text column")
    parser.add_argument(
        "--txt-mode",
        type=str,
        default="paragraph",
        choices=("paragraph", "line", "file"),
        help="Plain text document segmentation mode",
    )
    args = parser.parse_args(argv)

    if (
        args.source_dir is not None
        and args.input_dir is not None
        and args.source_dir.resolve() != args.input_dir.resolve()
    ):
        parser.error("Cannot specify different directories for source_dir and --input")
    raw_dir: Path | None = args.source_dir if args.source_dir is not None else args.input_dir

    if raw_dir is not None:
        resolved_dir = raw_dir.resolve()
        if args.source is not None:
            if len(args.source) != 1 or ":" in args.source[0]:
                parser.error(
                    "With source_dir, --source expects a single dataset name rather than PATH:BUCKET:LICENSE"
                )
            source_name = args.source[0]
        else:
            source_name = resolved_dir.name

        bucket = DataBucket(args.bucket)
        license_class = validate_license(args.license)
        files = discover_source_files(resolved_dir)
        if not files:
            parser.error(
                f"No supported corpus files (.parquet, .jsonl, .jsonl.zst, .txt) found in {resolved_dir}"
            )
        specs = [
            ShardSourceSpec(
                path=file_path,
                bucket=bucket,
                license=license_class,
                text_field=args.text_field,
                txt_mode=args.txt_mode,
                split=None if args.force_resplit else infer_split_from_path(file_path, resolved_dir),
            )
            for file_path in files
        ]
        output_dir = (
            args.output_dir
            if args.output_dir is not None
            else resolve_project_root(resolved_dir) / "data" / resolved_dir.name
        )
    else:
        if not args.source:
            parser.error("Provide <source_dir> (or --input) or repeatable --source PATH:BUCKET:LICENSE")
        if args.output_dir is None:
            parser.error("--output-dir is required when using --source PATH:BUCKET:LICENSE")
        specs = [
            _parse_source_arg(
                item,
                default_text_field=args.text_field,
                default_txt_mode=args.txt_mode,
            )
            for item in args.source
        ]
        for spec in specs:
            assert isinstance(spec.license, LicenseClass)
        output_dir = args.output_dir
        source_name = ""

    meta = build_shards(
        specs,
        output_dir,
        val_frac=args.val_frac,
        test_frac=args.test_frac,
        shard_max_bytes=args.shard_max_mb * 1024 * 1024,
        min_doc_bytes=args.min_doc_bytes,
        force_resplit=args.force_resplit,
        source_name=source_name,
    )

    mode_desc = {
        "preserved": "preserved pre-existing dataset splits",
        "hash": "hash-split deterministically via xxhash64",
        "mixed": "mixed (preserved pre-existing splits + xxhash64 fallback)",
    }[meta.split_mode]
    label = meta.source_name or str(output_dir)
    print(f"Sharded {label} -> {output_dir} ({mode_desc})")
    print(
        f"Total: {meta.total_docs} docs, {meta.total_bytes} bytes, {meta.deduped_docs} deduped"
    )
    for split_name in ("train", "val", "test"):
        stats = meta.splits[split_name]
        print(
            f"  {split_name}: {stats['num_docs']} docs, "
            f"{stats['total_bytes']} bytes, {stats['num_shards']} shards"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
