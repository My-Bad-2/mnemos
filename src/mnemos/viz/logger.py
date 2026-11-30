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

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from io import TextIOWrapper
    from types import TracebackType

MetricEvent = Literal["train", "eval", "baseline", "gate"]


def _json_safe_value(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0.0 else "-Infinity"
        return value
    if isinstance(value, dict):
        return {k: _json_safe_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe_value(v) for v in value]
    return value


def _opt_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, str):
        if value == "NaN":
            return float("nan")
        if value in ("Infinity", "Inf"):
            return float("inf")
        if value in ("-Infinity", "-Inf"):
            return float("-inf")
    return float(value)


@dataclass(frozen=True, slots=True)
class MetricRecord:
    """Unified telemetry record shared by MetricsLogger, LiveTrainingMonitor, and mnemos-monitor."""

    event: MetricEvent
    step: int
    bytes_seen: int
    wall_time_s: float
    train_bpb: float | None = None
    val_bpb: float | None = None
    ce_loss: float | None = None
    z_loss: float | None = None
    lr: float | None = None
    grad_norm: float | None = None
    bytes_per_sec: float | None = None
    step_ms: float | None = None
    unigram_bpb: float | None = None
    bigram_bpb: float | None = None
    target_bpb: float | None = None
    split: str | None = None
    extra: dict[str, float | int | str | bool] | None = None

    def to_json(self) -> str:
        """Serialize to strict RFC-8259 compact JSON, preserving non-finite spikes as tokens."""
        payload = {k: _json_safe_value(v) for k, v in asdict(self).items() if v is not None}
        return json.dumps(payload, separators=(",", ":"), allow_nan=False)

    @classmethod
    def from_json(cls, line: str) -> MetricRecord:
        """Parse a single JSONL line into a `MetricRecord`."""
        raw: dict[str, Any] = json.loads(line)
        wall_val = _opt_float(raw["wall_time_s"])
        return cls(
            event=raw["event"],
            step=int(raw["step"]),
            bytes_seen=int(raw["bytes_seen"]),
            wall_time_s=0.0 if wall_val is None else wall_val,
            train_bpb=_opt_float(raw.get("train_bpb")),
            val_bpb=_opt_float(raw.get("val_bpb")),
            ce_loss=_opt_float(raw.get("ce_loss")),
            z_loss=_opt_float(raw.get("z_loss")),
            lr=_opt_float(raw.get("lr")),
            grad_norm=_opt_float(raw.get("grad_norm")),
            bytes_per_sec=_opt_float(raw.get("bytes_per_sec")),
            step_ms=_opt_float(raw.get("step_ms")),
            unigram_bpb=_opt_float(raw.get("unigram_bpb")),
            bigram_bpb=_opt_float(raw.get("bigram_bpb")),
            target_bpb=_opt_float(raw.get("target_bpb")),
            split=str(raw["split"]) if raw.get("split") is not None else None,
            extra=raw.get("extra"),
        )


class MetricsLogger:
    """Line-buffered, append-only JSONL telemetry writer for zero-stall training & live tailing."""

    __slots__ = ("_fh", "_path", "_start_time", "_wall_offset_s")

    def __init__(self, path: Path | str, *, wall_time_offset_s: float = 0.0) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # Line-buffered so standalone `mnemos-monitor` sees every record immediately
        self._fh: TextIOWrapper = self._path.open("a", encoding="utf-8", buffering=1)
        self._start_time = time.perf_counter()
        self._wall_offset_s = float(wall_time_offset_s)

    @property
    def path(self) -> Path:
        return self._path

    @property
    def is_closed(self) -> bool:
        return self._fh.closed

    @property
    def elapsed_s(self) -> float:
        return self._wall_offset_s + (time.perf_counter() - self._start_time)

    def log_record(self, record: MetricRecord) -> MetricRecord:
        if self._fh.closed:
            raise ValueError("Cannot write to closed MetricsLogger.")
        self._fh.write(record.to_json() + "\n")
        return record

    def log_baselines(
        self,
        *,
        unigram_bpb: float,
        bigram_bpb: float,
        target_bpb: float,
        split: str = "val",
        step: int = 0,
        bytes_seen: int = 0,
    ) -> MetricRecord:
        return self.log_record(
            MetricRecord(
                event="baseline",
                step=step,
                bytes_seen=bytes_seen,
                wall_time_s=self.elapsed_s,
                unigram_bpb=unigram_bpb,
                bigram_bpb=bigram_bpb,
                target_bpb=target_bpb,
                split=split,
            )
        )

    def log_train(
        self,
        *,
        step: int,
        bytes_seen: int,
        train_bpb: float,
        ce_loss: float,
        z_loss: float,
        lr: float,
        grad_norm: float,
        bytes_per_sec: float,
        step_ms: float,
    ) -> MetricRecord:
        return self.log_record(
            MetricRecord(
                event="train",
                step=step,
                bytes_seen=bytes_seen,
                wall_time_s=self.elapsed_s,
                train_bpb=train_bpb,
                ce_loss=ce_loss,
                z_loss=z_loss,
                lr=lr,
                grad_norm=grad_norm,
                bytes_per_sec=bytes_per_sec,
                step_ms=step_ms,
            )
        )

    def log_eval(
        self,
        *,
        step: int,
        bytes_seen: int,
        val_bpb: float,
        ce_loss: float,
        split: str = "val",
        bytes_per_sec: float | None = None,
    ) -> MetricRecord:
        return self.log_record(
            MetricRecord(
                event="eval",
                step=step,
                bytes_seen=bytes_seen,
                wall_time_s=self.elapsed_s,
                val_bpb=val_bpb,
                ce_loss=ce_loss,
                split=split,
                bytes_per_sec=bytes_per_sec,
            )
        )

    def close(self) -> None:
        if not self._fh.closed:
            try:
                self._fh.flush()
            finally:
                self._fh.close()

    def __enter__(self) -> MetricsLogger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class JsonlMetricTailer:
    """Incremental byte-offset JSONL reader resilient to rotation, partial writes, and bad lines."""

    __slots__ = (
        "_dropping_overlong",
        "_inode",
        "_max_line_bytes",
        "_max_read_bytes",
        "_offset",
        "_path",
        "_pending",
        "_skipped_lines",
    )

    def __init__(
        self,
        path: Path | str,
        *,
        max_read_bytes: int = 4 * 1024 * 1024,
        max_line_bytes: int | None = None,
    ) -> None:
        if max_read_bytes <= 0:
            raise ValueError(f"max_read_bytes must be positive, got {max_read_bytes}.")
        if max_line_bytes is not None and max_line_bytes <= 0:
            raise ValueError(f"max_line_bytes must be positive when set, got {max_line_bytes}.")
        self._path = Path(path)
        self._max_read_bytes = max_read_bytes
        self._max_line_bytes = max_line_bytes
        self._offset = 0
        self._inode: tuple[int, int] | None = None
        self._pending = bytearray()
        self._dropping_overlong = False
        self._skipped_lines = 0

    @property
    def path(self) -> Path:
        return self._path

    @property
    def skipped_lines(self) -> int:
        return self._skipped_lines

    def poll(self) -> list[MetricRecord]:
        """Read and parse all newly appended complete lines since the last poll."""
        if not self._path.exists():
            return []

        stat = self._path.stat()
        inode = (stat.st_dev, stat.st_ino)
        file_size = stat.st_size
        if self._inode != inode or file_size < self._offset:
            # File was created, rotated, or truncated by a new run
            self._offset = 0
            self._inode = inode
            self._pending.clear()
            self._dropping_overlong = False
        if file_size <= self._offset:
            return []

        records: list[MetricRecord] = []
        with self._path.open("rb") as fh:
            fh.seek(self._offset)
            while self._offset < file_size:
                chunk = fh.read(self._max_read_bytes)
                if not chunk:
                    break
                self._offset += len(chunk)

                if self._dropping_overlong:
                    first_nl = chunk.find(b"\n")
                    if first_nl == -1:
                        continue
                    self._dropping_overlong = False
                    chunk = chunk[first_nl + 1 :]
                    if not chunk:
                        continue

                self._pending.extend(chunk)

                last_nl = self._pending.rfind(b"\n")
                if last_nl == -1:
                    if (
                        self._max_line_bytes is not None
                        and len(self._pending) > self._max_line_bytes
                    ):
                        self._pending.clear()
                        self._dropping_overlong = True
                        self._skipped_lines += 1
                    continue

                complete = bytes(self._pending[: last_nl + 1])
                del self._pending[: last_nl + 1]

                for raw_line in complete.splitlines():
                    stripped = raw_line.strip()
                    if not stripped:
                        continue
                    if self._max_line_bytes is not None and len(raw_line) > self._max_line_bytes:
                        self._skipped_lines += 1
                        continue
                    try:
                        records.append(MetricRecord.from_json(stripped.decode("utf-8")))
                    except (
                        UnicodeDecodeError,
                        json.JSONDecodeError,
                        KeyError,
                        TypeError,
                        ValueError,
                    ):
                        self._skipped_lines += 1

        return records
