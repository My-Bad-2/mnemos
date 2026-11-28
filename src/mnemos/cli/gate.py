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
