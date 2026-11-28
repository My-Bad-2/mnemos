"""
Copyright [2026] [Yash Verms]

   Licensed under the Apache License, Version 2.0 (the "License");
   you may not use this file except in compliance with the License.
   You may obtain a copy of the License at

       http://www.apache.org/licenses/LICENSE-2.0
   Unless required by applicable law or agreed to in writing, software
   distributed under the License is distributed on an "AS IS" BASIS,
   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
   See the License for the specific language governing permissions and
"""

from __future__ import annotations

import argparse
import sys

import pytest

from mnemos import __version__
from mnemos.device import probe_device


def main(argv: list[str] | None = None) -> int:
    """Entry point for `mnemos-gate` running the Phase 0 verification loop."""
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
        help="Optional preferred device override (cpu, cuda, tpu).",
    )
    args, extra = parser.parse_known_args(argv)

    spec = probe_device(args.device)
    print(
        f"MNEMOS v{__version__} · Phase 0 Gate · backend={spec.backend} "
        f"(bf16={spec.supports_bf16}, tf32={spec.supports_tf32}, fla={spec.supports_fla})"
    )
    exit_code = int(pytest.main(["-m", args.markers, "-v", *extra]))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
