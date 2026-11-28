from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import TYPE_CHECKING

from mnemos.config import MonitorConfig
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
    cfg = MonitorConfig(
        enabled=not args.no_gui and not args.once,
        save_png=args.save_png is not None,
        min_refresh_sec=max(0.05, args.poll_interval),
        update_every_steps=1,
    )
    tailer = JsonlMetricTailer(args.log)

    with LiveTrainingMonitor(
        cfg,
        run_name=args.run_name,
        total_bytes=args.total_bytes,
        total_steps=args.total_steps,
        output_png=args.save_png,
    ) as monitor:
        for rec in tailer.poll():
            monitor.record(rec)

        if args.once or not monitor.is_interactive:
            if args.save_png is not None:
                monitor.save_snapshot(args.save_png)
            return 0

        try:
            while monitor.is_interactive:
                for rec in tailer.poll():
                    monitor.record(rec)
                monitor.pump_events()
                time.sleep(args.poll_interval)
        except KeyboardInterrupt:
            pass

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
