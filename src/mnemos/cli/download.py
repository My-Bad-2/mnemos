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
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.data.download import (
    DownloadError,
    download_hf,
    download_kaggle,
    download_url,
)

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    """Construct the ``mnemos-download`` argument parser."""
    parser = argparse.ArgumentParser(
        prog="mnemos-download",
        description="MNEMOS dataset downloader (Hugging Face Hub, Kaggle, HTTP/HTTPS URL)",
    )
    sub = parser.add_subparsers(dest="source", required=True)

    # Hugging Face Hub
    p_hf = sub.add_parser("hf", help="Download a dataset from Hugging Face Hub")
    p_hf.add_argument("repo_id", help="Hugging Face repo ID (e.g. 'owner/dataset')")
    p_hf.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    p_hf.add_argument("--subset", type=str, default=None, help="Optional repo subfolder")
    p_hf.add_argument("--revision", type=str, default=None, help="Git branch, tag, or commit")
    p_hf.add_argument("--allow", nargs="+", default=None, help="Glob allow patterns")
    p_hf.add_argument("--ignore", nargs="+", default=None, help="Glob ignore patterns")
    p_hf.add_argument("--max-bytes", type=int, default=None, help="Maximum total bytes")
    p_hf.add_argument("--max-files", type=int, default=None, help="Maximum file count")
    p_hf.add_argument("--overwrite", action="store_true", help="Overwrite non-empty target dir")

    # Kaggle
    p_kg = sub.add_parser("kaggle", help="Download a Kaggle dataset or competition bundle")
    p_kg.add_argument("slug", help="Kaggle 'owner/dataset' slug or competition slug")
    p_kg.add_argument(
        "--competition",
        action="store_true",
        help="Treat slug as a Kaggle competition rather than owner/dataset",
    )
    p_kg.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    p_kg.add_argument("--max-bytes", type=int, default=None, help="Maximum total bytes")
    p_kg.add_argument("--max-files", type=int, default=None, help="Maximum file count")
    p_kg.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout seconds")
    p_kg.add_argument("--overwrite", action="store_true", help="Overwrite non-empty target dir")

    # Direct HTTP/HTTPS URL
    p_url = sub.add_parser("url", help="Stream-download a dataset from an HTTP/HTTPS URL")
    p_url.add_argument("url", help="Source http:// or https:// URL")
    p_url.add_argument("--out-dir", type=Path, default=None, help="Output directory")
    p_url.add_argument("--filename", type=str, default=None, help="Override downloaded filename")
    p_url.add_argument(
        "--no-extract",
        action="store_true",
        help="Do not auto-extract supported archive files",
    )
    p_url.add_argument("--max-bytes", type=int, default=None, help="Maximum total bytes")
    p_url.add_argument("--max-files", type=int, default=None, help="Maximum extracted file count")
    p_url.add_argument("--timeout", type=float, default=30.0, help="HTTP timeout seconds")
    p_url.add_argument("--overwrite", action="store_true", help="Overwrite non-empty target dir")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``mnemos-download``."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.source == "hf":
            result = download_hf(
                args.repo_id,
                subset=args.subset,
                revision=args.revision,
                allow_patterns=args.allow,
                ignore_patterns=args.ignore,
                out_dir=args.out_dir,
                max_bytes=args.max_bytes,
                max_files=args.max_files,
                overwrite=args.overwrite,
            )
        elif args.source == "kaggle":
            result = download_kaggle(
                args.slug,
                competition=args.competition,
                out_dir=args.out_dir,
                max_bytes=args.max_bytes,
                max_files=args.max_files,
                timeout=args.timeout,
                overwrite=args.overwrite,
                progress=True,
            )
        elif args.source == "url":
            result = download_url(
                args.url,
                filename=args.filename,
                out_dir=args.out_dir,
                timeout=args.timeout,
                max_bytes=args.max_bytes,
                max_files=args.max_files,
                extract=not args.no_extract,
                overwrite=args.overwrite,
                progress=True,
            )
        else:
            parser.error(f"Unknown source: {args.source}")
            return 2
    except (DownloadError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        json.dumps(
            {
                "out_dir": str(result.out_dir),
                "manifest_path": str(result.manifest_path),
                "source": result.manifest.source,
                "identifier": result.manifest.identifier,
                "num_files": result.manifest.num_files,
                "total_bytes": result.manifest.total_bytes,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
