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
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import TracebackType


class MetricsLogger:
    """Line-buffered append-only JSONL telemetry writer."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a", encoding="utf-8", buffering=1)

    def log(self, record: Mapping[str, Any]) -> None:
        """Append one JSON object line and flush immediately."""
        self._handle.write(json.dumps(dict(record), separators=(",", ":")) + "\n")
        self._handle.flush()

    def close(self) -> None:
        """Flush and close the underlying JSONL file handle."""
        if not self._handle.closed:
            self._handle.flush()
            self._handle.close()

    def __enter__(self) -> MetricsLogger:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


class JsonlMetricTailer:
    """Partial-write-safe byte-offset tailer for JSONL metric files."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self._offset = 0
        self._partial = bytearray()

    def poll(self) -> list[dict[str, Any]]:
        """Read any newly completed JSONL lines without failing on partial trailing lines."""
        if not self.path.is_file():
            return []
        size = self.path.stat().st_size
        if size < self._offset:
            self._offset = 0
            self._partial.clear()
        if size == self._offset:
            return []

        with self.path.open("rb") as handle:
            handle.seek(self._offset)
            chunk = handle.read()
        self._offset += len(chunk)
        if not chunk:
            return []

        self._partial.extend(chunk)
        records: list[dict[str, Any]] = []
        while True:
            nl_idx = self._partial.find(b"\n")
            if nl_idx < 0:
                break
            raw_line = bytes(self._partial[:nl_idx]).strip()
            del self._partial[: nl_idx + 1]
            if not raw_line:
                continue
            decoded = json.loads(raw_line.decode("utf-8"))
            if isinstance(decoded, dict):
                records.append(decoded)
        return records
