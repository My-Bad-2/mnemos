from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from io import TextIOWrapper
    from types import TracebackType
    from typing import Any, Literal

    MetricEvent = Literal["train", "eval", "baseline", "gate"]


def _opt_float(value: Any) -> float | None:
    return None if value is None else float(value)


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
        """Serialize to compact single-line JSON, omitting unset `None` fields."""
        payload = {k: v for k, v in asdict(self).items() if v is not None}
        return json.dumps(payload, separators=(",", ":"))

    @classmethod
    def from_json(cls, line: str) -> MetricRecord:
        """Parse a single JSONL line into a `MetricRecord`."""
        raw: dict[str, Any] = json.loads(line)
        return cls(
            event=raw["event"],
            step=int(raw["step"]),
            bytes_seen=int(raw["bytes_seen"]),
            wall_time_s=float(raw["wall_time_s"]),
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
    def elapsed_s(self) -> float:
        return self._wall_offset_s + (time.perf_counter() - self._start_time)

    def log_record(self, record: MetricRecord) -> MetricRecord:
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
            self._fh.flush()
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
    """Incremental byte-offset JSON reader that safely skips incomplete trailing writes."""

    __slots__ = ("_offset", "_path")

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._offset = 0

    @property
    def path(self) -> Path:
        return self._path

    def poll(self) -> list[MetricRecord]:
        """Read and parse all newly appended complete lines since the last poll."""
        if not self._path.exists():
            return []

        file_size = self._path.stat().st_size
        if file_size < self._offset:
            # File was truncated or replaced by a new run
            self._offset = 0
        if file_size == self._offset:
            return []

        records: list[MetricRecord] = []
        with self._path.open("rb") as fh:
            fh.seek(self._offset)
            chunk = fh.read()

        if not chunk:
            return []

        last_nl = chunk.rfind(b"\n")
        if last_nl == -1:
            # Incomplete line still being flushed by writer; wait for next poll
            return []

        complete = chunk[: last_nl + 1]
        self._offset += len(complete)

        for raw_line in complete.splitlines():
            stripped = raw_line.strip()
            if stripped:
                records.append(MetricRecord.from_json(stripped.decode("utf-8")))
        return records
