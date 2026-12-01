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
import os
import sys

from mnemos import __version__
from mnemos.device import probe_device


def main(argv: list[str] | None = None) -> int:
    """Entry point for `mnemos-gate` running the Phase 0 verification loop."""
    try:
        import pytest
    except ImportError as exc:
        print(
            "mnemos-gate requires pytest (install dev dependencies: uv sync --group dev).",
            file=sys.stderr,
        )
        raise SystemExit(2) from exc

    parser = argparse.ArgumentParser(description="Run MNEMOS Phase 0 gate verification suite.")
    parser.add_argument(
        "-m",
        "--markers",
        default="eng or halu",
        help="Pytest marker expression to run (default: 'eng or halu').",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Optional CUDA device override (e.g. cuda, cuda:0).",
    )
    args, extra = parser.parse_known_args(argv)

    spec = probe_device(args.device)
    print(
        f"MNEMOS v{__version__} · Phase 0 Gate · device={spec.device} "
        f"(bf16={spec.supports_bf16}, fp16={spec.supports_fp16}, tf32={spec.supports_tf32}, "
        f"sdpa_flash={spec.supports_sdpa_flash})"
    )

    prev_device = os.environ.get("MNEMOS_DEVICE")
    if args.device is not None:
        os.environ["MNEMOS_DEVICE"] = str(spec.device)

    try:
        return int(pytest.main(["-m", args.markers, "-v", *extra]))
    finally:
        if args.device is not None:
            if prev_device is None:
                os.environ.pop("MNEMOS_DEVICE", None)
            else:
                os.environ["MNEMOS_DEVICE"] = prev_device


if __name__ == "__main__":
    sys.exit(main())
