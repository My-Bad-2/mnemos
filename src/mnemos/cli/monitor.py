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
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig
from mnemos.runtime import ResourceScope, SignalInterrupt
from mnemos.train.logger import JsonlMetricTailer
from mnemos.train.monitor import LiveTrainingMonitor

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mnemos-monitor",
        description="Live Matplotlib telemetry dashboard tailing a MNEMOS metrics.jsonl log.",
    )
    parser.add_argument("--log", type=Path, required=True, help="Path to metrics.jsonl.")
    parser.add_argument("--run-name", default="mnemos-p1-ngram-1m", help="Header display title.")
    parser.add_argument("--total-bytes", type=int, default=None, help="Target byte budget for ETA.")
    parser.add_argument(
        "--total-steps", type=int, default=None, help="Target step count for progress."
    )
    parser.add_argument(
        "--poll-interval", type=float, default=0.25, help="File poll interval (seconds)."
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=None,
        help="Optional max plotted points per series before decimation (default: unlimited).",
    )
    parser.add_argument(
        "--save-png", type=Path, default=None, help="Path to export final PNG summary."
    )
    parser.add_argument(
        "--no-gui", action="store_true", help="Run headless (Agg) without opening a window."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Ingest existing log once, export PNG if requested, and exit immediately.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.poll_interval <= 0.0:
        raise ValueError(f"--poll-interval must be positive, got {args.poll_interval}.")

    cfg = MonitorConfig(
        enabled=not args.no_gui and not args.once,
        save_png=args.save_png is not None,
        min_refresh_sec=max(0.05, args.poll_interval),
        update_every_steps=1,
        max_points=args.max_points,
    )
    tailer = JsonlMetricTailer(args.log)

    try:
        with ResourceScope(install_signals=True) as scope:
            monitor = LiveTrainingMonitor(
                cfg,
                run_name=args.run_name,
                total_bytes=args.total_bytes,
                total_steps=args.total_steps,
                output_png=args.save_png,
            )
            scope.register(monitor.close)

            monitor.record_many(tailer.poll())

            if args.once or not monitor.is_interactive:
                return 0

            def _poll_once() -> None:
                records = tailer.poll()
                if records:
                    monitor.record_many(records)

            monitor.run_event_loop(
                poll_callback=_poll_once,
                poll_interval_s=args.poll_interval,
                should_stop=scope.stop_requested.is_set,
            )
    except (SignalInterrupt, KeyboardInterrupt):
        pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
