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
import time
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.runtime import ResourceScope
from mnemos.viz.dashboard import LiveTrainingMonitor
from mnemos.viz.logger import JsonlMetricTailer

if TYPE_CHECKING:
    from collections.abc import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for ``mnemos-monitor``."""
    parser = argparse.ArgumentParser(description="MNEMOS live/headless JSONL training monitor")
    parser.add_argument("--metrics", type=Path, required=True, help="Path to metrics.jsonl")
    parser.add_argument("--png", type=Path, default=None, help="Optional PNG export path")
    parser.add_argument("--title", type=str, default="MNEMOS Training Monitor", help="Chart title")
    parser.add_argument("--unigram-bpb", type=float, default=None, help="Unigram baseline BPB")
    parser.add_argument("--bigram-bpb", type=float, default=None, help="Bigram baseline BPB")
    parser.add_argument("--total-steps", type=int, default=None, help="Optional total steps for ETA")
    parser.add_argument("--refresh-hz", type=float, default=2.0, help="Polling rate in Hz")
    parser.add_argument("--dpi", type=int, default=140, help="PNG output DPI")
    parser.add_argument("--headless", action="store_true", help="Render offscreen without GUI window")
    parser.add_argument("--once", action="store_true", help="Read current metrics, export, and exit")
    args = parser.parse_args(argv)

    tailer = JsonlMetricTailer(args.metrics)
    monitor = LiveTrainingMonitor(
        title=args.title,
        unigram_bpb=args.unigram_bpb,
        bigram_bpb=args.bigram_bpb,
        total_steps=args.total_steps,
        dpi=args.dpi,
        headless=bool(args.headless or args.once),
    )

    sleep_s = 1.0 / max(0.1, args.refresh_hz)
    try:
        with ResourceScope(clear_caches_on_exit=False) as scope:
            while not scope.interrupted:
                records = tailer.poll()
                if records:
                    monitor.update(records)
                    if args.png is not None:
                        monitor.export_png(args.png)
                if args.once:
                    if args.png is not None and not args.png.exists():
                        monitor.export_png(args.png)
                    break
                time.sleep(sleep_s)
    finally:
        if args.png is not None:
            monitor.export_png(args.png)
        monitor.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
