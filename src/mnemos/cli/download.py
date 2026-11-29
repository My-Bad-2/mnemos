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

from mnemos.data.download import (
    DownloadError,
    download_hf,
    download_kaggle,
    download_url,
)
from mnemos.runtime import SignalInterrupt

if TYPE_CHECKING:
    from collections.abc import Sequence

_EXAMPLES = """\
examples:
  mnemos-download hf Salesforce/wikitext --subset wikitext-103-raw-v1 --split train
  mnemos-download kaggle owner/dataset
  mnemos-download kaggle titanic --competition --file train.csv
  mnemos-download url https://example.org/corpus.tar.gz --resume
"""


def _add_common_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--name",
        default=None,
        help="Target directory name under --out-dir (auto-derived if omitted).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Destination root directory (default: $project_root/datasets).",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace destination directory if it already exists.",
    )
    parser.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Optional maximum download size in bytes (default: unlimited).",
    )
    parser.add_argument(
        "--max-files",
        type=int,
        default=None,
        help="Optional maximum staged file count (default: unlimited).",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live byte-rate progress output.",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-download",
        description="Download datasets from Hugging Face, Kaggle, or direct HTTP(S) URLs.",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="source", required=True, metavar="{hf,kaggle,url}")

    # 1. Hugging Face
    hf_p = sub.add_parser(
        "hf",
        help="Download a Hugging Face dataset repository or subset/split.",
    )
    hf_p.add_argument("repo_id", help="Hugging Face dataset ID (e.g. 'owner/dataset').")
    hf_p.add_argument("--subset", "--config", dest="subset", default=None, help="Dataset config/subset name.")
    hf_p.add_argument("--split", default=None, help="Specific dataset split to export as Parquet.")
    hf_p.add_argument("--revision", default=None, help="Git branch, tag, or commit hash.")
    hf_p.add_argument(
        "--allow-pattern",
        dest="allow_patterns",
        action="append",
        default=None,
        help="Glob filter for snapshot downloads (repeatable).",
    )
    _add_common_flags(hf_p)

    # 2. Kaggle
    kg_p = sub.add_parser(
        "kaggle",
        help="Download a Kaggle dataset ('owner/dataset') or competition archive.",
    )
    kg_p.add_argument("slug", help="Kaggle dataset ('owner/dataset') or competition slug.")
    kg_p.add_argument(
        "--competition",
        action="store_true",
        help="Treat slug as a Kaggle competition identifier.",
    )
    kg_p.add_argument("--file", dest="file_name", default=None, help="Single file inside dataset/competition.")
    kg_p.add_argument(
        "--extract",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Unpack downloaded archives safely (default: enabled).",
    )
    kg_p.add_argument("--retries", type=int, default=None, help="Optional HTTP retry cap (default: unlimited).")
    kg_p.add_argument("--timeout", type=float, default=None, help="Optional HTTP timeout in seconds (default: unlimited).")
    _add_common_flags(kg_p)

    # 3. Direct URL
    url_p = sub.add_parser(
        "url",
        help="Download a file or archive from an http:// or https:// URL.",
    )
    url_p.add_argument("url", help="Full http:// or https:// download URL.")
    url_p.add_argument("--filename", default=None, help="Override derived output filename.")
    url_p.add_argument(
        "--extract",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Unpack downloaded archives safely (default: enabled).",
    )
    url_p.add_argument(
        "--resume",
        action="store_true",
        help="Resume interrupted download using HTTP Range requests.",
    )
    url_p.add_argument("--retries", type=int, default=None, help="Optional HTTP retry cap (default: unlimited).")
    url_p.add_argument("--timeout", type=float, default=None, help="Optional HTTP timeout in seconds (default: unlimited).")
    _add_common_flags(url_p)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.source == "hf":
            res = download_hf(
                args.repo_id,
                subset=args.subset,
                split=args.split,
                revision=args.revision,
                allow_patterns=args.allow_patterns,
                name=args.name,
                out_dir=args.out_dir,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes,
                max_files=args.max_files,
                quiet=args.quiet,
            )
        elif args.source == "kaggle":
            res = download_kaggle(
                args.slug,
                competition=args.competition,
                file_name=args.file_name,
                extract=args.extract,
                name=args.name,
                out_dir=args.out_dir,
                overwrite=args.overwrite,
                retries=args.retries,
                timeout=args.timeout,
                max_bytes=args.max_bytes,
                max_files=args.max_files,
                quiet=args.quiet,
            )
        elif args.source == "url":
            res = download_url(
                args.url,
                filename=args.filename,
                extract=args.extract,
                resume=args.resume,
                retries=args.retries,
                timeout=args.timeout,
                name=args.name,
                out_dir=args.out_dir,
                overwrite=args.overwrite,
                max_bytes=args.max_bytes,
                max_files=args.max_files,
                quiet=args.quiet,
            )
        else:
            raise ValueError(f"Unsupported source {args.source!r}.")
    except SignalInterrupt as exc:
        print(f"[mnemos-download] interrupted ({exc}); cleaned staging files.", file=sys.stderr)
        return 128 + exc.signum
    except KeyboardInterrupt:
        print("[mnemos-download] interrupted; cleaned staging files.", file=sys.stderr)
        return 130
    except (DownloadError, FileExistsError, ValueError) as exc:
        print(f"[mnemos-download] error: {exc}", file=sys.stderr)
        return 1

    print(
        f"[mnemos-download] {res.source} -> {res.dataset_dir} "
        f"({res.manifest.file_count} files, {res.manifest.total_bytes:,} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
