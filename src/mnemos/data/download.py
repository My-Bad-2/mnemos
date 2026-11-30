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

import contextlib
import gzip
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tarfile
import tempfile
import time
import zipfile
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol
from urllib.parse import unquote, urlsplit

import requests

from mnemos.io.checkpoint import atomic_swap_dir
from mnemos.runtime import ResourceScope

if TYPE_CHECKING:
    from collections.abc import Iterable

DownloadSource = Literal["hf", "kaggle", "url"]

_CHUNK_BYTES = 256 * 1024
_RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_TARGET_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_UNSAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_TAR_SUFFIXES = (".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz", ".tar")
_ARCHIVE_SUFFIXES = (".zip", *_TAR_SUFFIXES, ".gz", ".zst")


class DownloadError(RuntimeError):
    """Base error for dataset download, validation, or extraction failures."""


class CredentialsError(DownloadError):
    """Raised when required Hugging Face or Kaggle credentials are missing or rejected."""


class ArchiveSecurityError(DownloadError):
    """Raised when an archive contains path traversal, absolute paths, or unsafe links."""


@dataclass(frozen=True, slots=True)
class FileChecksum:
    """Relative file path, byte length, and SHA-256 hex digest inside a dataset directory."""

    path: str
    bytes: int
    sha256: str


@dataclass(frozen=True, slots=True)
class DownloadManifest:
    """Provenance and checksum manifest written to `<dataset_dir>/manifest.json`."""

    schema_version: int
    source: DownloadSource
    identifier: str
    options: dict[str, Any]
    downloaded_at_utc: str
    total_bytes: int
    file_count: int
    files: tuple[FileChecksum, ...]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["files"] = [asdict(f) for f in self.files]
        return payload

    def write_json(self, path: Path) -> None:
        fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.tmp.", dir=str(path.parent))
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(json.dumps(self.to_dict(), indent=2) + "\n")
            os.replace(tmp_path, path)
        except BaseException:
            tmp_path.unlink(missing_ok=True)
            raise


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Completed dataset download location and manifest metadata."""

    source: DownloadSource
    identifier: str
    dataset_dir: Path
    manifest_path: Path
    manifest: DownloadManifest


def _is_mnemos_pyproject(pyproject_path: Path) -> bool:
    try:
        text = pyproject_path.read_text(encoding="utf-8")
    except OSError:
        return False
    return bool(re.search(r'(?m)^name\s*=\s*"mnemos"\s*$', text))


def resolve_project_root(start: Path | None = None) -> Path:
    """Locate `$project_root` regardless of CWD (env override -> MNEMOS pyproject/.git -> package anchor)."""
    env_root = os.environ.get("MNEMOS_PROJECT_ROOT", "").strip()
    if env_root:
        return Path(env_root).expanduser().resolve()

    cursor = (start or Path.cwd()).resolve()
    if cursor.is_file():
        cursor = cursor.parent

    # Prefer explicit MNEMOS pyproject.toml when walking upward from CWD
    git_fallback: Path | None = None
    generic_pyproject: Path | None = None
    for parent in (cursor, *cursor.parents):
        pyproject = parent / "pyproject.toml"
        if pyproject.is_file():
            if _is_mnemos_pyproject(pyproject):
                return parent
            if generic_pyproject is None:
                generic_pyproject = parent
        if git_fallback is None and (parent / ".git").exists():
            git_fallback = parent

    if generic_pyproject is not None:
        return generic_pyproject
    if git_fallback is not None:
        return git_fallback

    # Fallback when invoked from outside the repository tree
    pkg_cursor = Path(__file__).resolve()
    for parent in pkg_cursor.parents:
        if (parent / "pyproject.toml").is_file() or (parent / ".git").exists():
            return parent

    return cursor


def default_datasets_dir(project_root: Path | None = None) -> Path:
    """Return `$project_root/datasets`."""
    return (project_root or resolve_project_root()) / "datasets"


def validate_target_name(name: str) -> str:
    """Validate an explicit or derived dataset directory name against path traversal."""
    cleaned = name.strip()
    if not cleaned or cleaned in {".", ".."} or "/" in cleaned or "\\" in cleaned or "\x00" in cleaned:
        raise ValueError(f"Invalid dataset directory name: {name!r}.")
    if not _SAFE_TARGET_RE.fullmatch(cleaned):
        raise ValueError(
            f"Dataset directory name {name!r} must start with [A-Za-z0-9] and contain only [A-Za-z0-9._-]."
        )
    return cleaned


def sanitize_filename(raw: str, *, fallback: str = "download.bin") -> str:
    """Strip paths/control bytes and return a safe single filename."""
    decoded = unquote(raw).replace("\x00", "").strip().strip("\"'")
    # Extract basename across both POSIX and Windows separators
    leaf = decoded.replace("\\", "/").rstrip("/").rsplit("/", maxsplit=1)[-1]
    cleaned = _UNSAFE_FILENAME_RE.sub("_", leaf).lstrip("._")
    if not cleaned or cleaned in {".", ".."}:
        return fallback
    return cleaned


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate Hugging Face dataset ID (`owner/dataset` or `dataset`)."""
    cleaned = repo_id.strip()
    parts = cleaned.split("/")
    if not cleaned or len(parts) > 2 or any(not _SAFE_SEGMENT_RE.fullmatch(p) for p in parts):
        raise ValueError(
            f"Invalid Hugging Face dataset identifier {repo_id!r}; expected 'owner/dataset' or 'dataset'."
        )
    return cleaned


def validate_kaggle_slug(slug: str, *, competition: bool = False) -> tuple[str, ...]:
    """Validate Kaggle dataset (`owner/dataset`) or competition (`slug`) identifier."""
    cleaned = slug.strip().strip("/")
    parts = cleaned.split("/")
    if competition:
        if len(parts) != 1 or not _SAFE_SEGMENT_RE.fullmatch(parts[0]):
            raise ValueError(
                f"Invalid Kaggle competition slug {slug!r}; expected a single identifier like 'titanic'."
            )
        return (parts[0],)

    if len(parts) != 2 or any(not _SAFE_SEGMENT_RE.fullmatch(p) for p in parts):
        raise ValueError(
            f"Invalid Kaggle dataset slug {slug!r}; expected 'owner/dataset'."
        )
    return (parts[0], parts[1])


def validate_http_url(url: str) -> str:
    """Validate that `url` uses http:// or https:// and includes a network host."""
    cleaned = url.strip()
    parsed = urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ValueError(
            f"Unsupported URL scheme {parsed.scheme!r}; only 'http://' and 'https://' are allowed."
        )
    if not parsed.netloc or any(c.isspace() for c in cleaned):
        raise ValueError(f"Malformed HTTP(S) URL: {url!r}.")
    return cleaned


def parse_content_disposition_filename(header: str | None) -> str | None:
    """Extract and sanitize a filename from an HTTP Content-Disposition header."""
    if not header:
        return None

    rfc5987 = re.search(r"filename\*\s*=\s*([^;]+)", header, flags=re.IGNORECASE)
    if rfc5987:
        value = rfc5987.group(1).strip().strip("\"'")
        if "''" in value:
            value = value.split("''", maxsplit=1)[1]
        return sanitize_filename(value)

    plain = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\s]+)', header, flags=re.IGNORECASE)
    if plain:
        raw_name = plain.group(1) or plain.group(2) or ""
        return sanitize_filename(raw_name)
    return None


def _format_bytes_rate(num_bytes: int, total_bytes: int | None, elapsed_s: float) -> str:
    def _fmt(n: float) -> str:
        if n >= 1e9:
            return f"{n / 1e9:.2f} GB"
        if n >= 1e6:
            return f"{n / 1e6:.2f} MB"
        if n >= 1e3:
            return f"{n / 1e3:.1f} kB"
        return f"{n:.0f} B"

    rate = num_bytes / max(elapsed_s, 1e-6)
    if total_bytes and total_bytes > 0:
        pct = min(100.0, 100.0 * num_bytes / total_bytes)
        return f"{_fmt(num_bytes)} / {_fmt(total_bytes)} ({pct:5.1f}%) · {_fmt(rate)}/s"
    return f"{_fmt(num_bytes)} · {_fmt(rate)}/s"


class _ProgressReporter:
    """Low-overhead single-line stderr progress indicator for TTYs."""

    def __init__(self, label: str, *, total_bytes: int | None = None, quiet: bool = False) -> None:
        self.label = label
        self.total_bytes = total_bytes
        self.quiet = quiet
        self.is_tty = bool(not quiet and sys.stderr.isatty())
        self.start_t = time.monotonic()
        self.last_emit_t = 0.0
        self.bytes_done = 0

    def update(self, chunk_len: int, *, force: bool = False) -> None:
        self.bytes_done += chunk_len
        if self.quiet or not self.is_tty:
            return
        now = time.monotonic()
        if not force and (now - self.last_emit_t) < 0.15:
            return
        self.last_emit_t = now
        msg = _format_bytes_rate(self.bytes_done, self.total_bytes, now - self.start_t)
        sys.stderr.write(f"\r{self.label}: {msg}   ")
        sys.stderr.flush()

    def finish(self) -> None:
        if self.quiet or not self.is_tty:
            return
        now = time.monotonic()
        msg = _format_bytes_rate(self.bytes_done, self.total_bytes, now - self.start_t)
        sys.stderr.write(f"\r{self.label}: {msg}\n")
        sys.stderr.flush()


def is_archive_path(path: Path) -> bool:
    """Return True when `path` has a supported archive or single-file compression suffix."""
    lower = path.name.lower()
    return any(lower.endswith(ext) for ext in _ARCHIVE_SUFFIXES)


def _archive_stem_dir(name: str) -> str:
    lower = name.lower()
    for ext in _ARCHIVE_SUFFIXES:
        if lower.endswith(ext):
            stem = name[: len(name) - len(ext)]
            return sanitize_filename(stem, fallback="dataset")
    return sanitize_filename(name, fallback="dataset")


def _safe_member_dest(dest_root: Path, member_name: str) -> Path:
    normalized = member_name.replace("\\", "/")
    if not normalized or normalized.startswith("/") or "\x00" in normalized:
        raise ArchiveSecurityError(f"Unsafe archive entry path: {member_name!r}.")
    if len(normalized) >= 2 and normalized[1] == ":" and normalized[0].isalpha():
        raise ArchiveSecurityError(f"Drive-prefixed archive entry path rejected: {member_name!r}.")

    rel_parts = [p for p in normalized.split("/") if p not in {"", "."}]
    if any(part == ".." for part in rel_parts):
        raise ArchiveSecurityError(f"Path traversal in archive entry: {member_name!r}.")

    root_resolved = dest_root.resolve()
    target = (root_resolved / Path(*rel_parts)).resolve() if rel_parts else root_resolved
    try:
        target.relative_to(root_resolved)
    except ValueError as exc:
        raise ArchiveSecurityError(f"Archive entry escapes target directory: {member_name!r}.") from exc
    return target


def safe_extract_archive(
    archive_path: Path,
    dest_dir: Path,
    *,
    remove_archive: bool = True,
) -> list[Path]:
    """Extract `.zip`, `.tar.*`, `.gz`, or `.zst` archives with zip-slip/tar-slip protection."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    lower = archive_path.name.lower()
    extracted: list[Path] = []

    if lower.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o170000
                if stat.S_ISLNK(mode):
                    raise ArchiveSecurityError(f"Symlink entry rejected in zip: {info.filename!r}.")
                target = _safe_member_dest(dest_dir, info.filename)
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=_CHUNK_BYTES)
                extracted.append(target)

    elif any(lower.endswith(ext) for ext in _TAR_SUFFIXES):
        with tarfile.open(archive_path, "r:*") as tf:
            for member in tf.getmembers():
                if member.issym() or member.islnk():
                    raise ArchiveSecurityError(f"Link entry rejected in tar: {member.name!r}.")
                if member.isdev() or member.ischr() or member.isblk() or member.isfifo():
                    raise ArchiveSecurityError(f"Special device entry rejected in tar: {member.name!r}.")
                target = _safe_member_dest(dest_dir, member.name)
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                if not member.isreg():
                    raise ArchiveSecurityError(f"Unsupported tar entry type for {member.name!r}.")
                fileobj = tf.extractfile(member)
                if fileobj is None:
                    raise ArchiveSecurityError(f"Unable to read tar entry {member.name!r}.")
                target.parent.mkdir(parents=True, exist_ok=True)
                with fileobj, target.open("wb") as dst:
                    shutil.copyfileobj(fileobj, dst, length=_CHUNK_BYTES)
                extracted.append(target)

    elif lower.endswith(".gz"):
        out_name = sanitize_filename(archive_path.name[:-3], fallback="payload")
        target = _safe_member_dest(dest_dir, out_name)
        with gzip.open(archive_path, "rb") as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=_CHUNK_BYTES)
        extracted.append(target)

    elif lower.endswith(".zst"):
        import zstandard as zstd  # type: ignore[import-not-found]

        out_name = sanitize_filename(archive_path.name[:-4], fallback="payload")
        target = _safe_member_dest(dest_dir, out_name)
        with (
            archive_path.open("rb") as raw_fh,
            zstd.ZstdDecompressor().stream_reader(raw_fh) as src,
            target.open("wb") as dst,
        ):
            shutil.copyfileobj(src, dst, length=_CHUNK_BYTES)
        extracted.append(target)

    else:
        raise DownloadError(f"Unsupported archive format: {archive_path.name}.")

    if remove_archive:
        archive_path.unlink(missing_ok=True)
    return extracted


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(_CHUNK_BYTES)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _validate_download_limits(max_bytes: int | None, max_files: int | None) -> None:
    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative when set, got {max_bytes}.")
    if max_files is not None and max_files < 0:
        raise ValueError(f"max_files must be non-negative when set, got {max_files}.")


def _build_and_write_manifest(
    *,
    source: DownloadSource,
    identifier: str,
    options: dict[str, Any],
    staging_dir: Path,
    max_bytes: int | None = None,
    max_files: int | None = None,
) -> tuple[Path, DownloadManifest]:
    files: list[FileChecksum] = []
    total_bytes = 0
    for file_path in sorted(p for p in staging_dir.rglob("*") if p.is_file()):
        rel = file_path.relative_to(staging_dir).as_posix()
        if rel == "manifest.json" or rel.startswith(".cache/"):
            continue
        size = file_path.stat().st_size
        files.append(FileChecksum(path=rel, bytes=size, sha256=_sha256_file(file_path)))
        total_bytes += size
        if max_files is not None and len(files) > max_files:
            raise DownloadError(
                f"Staged file count ({len(files)}) exceeds max_files limit ({max_files})."
            )
        if max_bytes is not None and total_bytes > max_bytes:
            raise DownloadError(
                f"Staged size ({total_bytes:,} bytes) exceeds max_bytes limit ({max_bytes:,})."
            )

    manifest = DownloadManifest(
        schema_version=1,
        source=source,
        identifier=identifier,
        options=options,
        downloaded_at_utc=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        total_bytes=total_bytes,
        file_count=len(files),
        files=tuple(files),
    )
    manifest_path = staging_dir / "manifest.json"
    manifest.write_json(manifest_path)
    return manifest_path, manifest


def _prepare_target_dir(out_dir: Path | None, dir_name: str, *, overwrite: bool) -> tuple[Path, Path]:
    base_dir = (out_dir or default_datasets_dir()).resolve()
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_name = validate_target_name(dir_name)
    target_dir = base_dir / safe_name
    if target_dir.exists() and not overwrite:
        raise FileExistsError(
            f"Dataset directory already exists: {target_dir} (pass --overwrite to replace)."
        )
    return base_dir, target_dir


class HttpSessionLike(Protocol):
    """Minimal HTTP session protocol implemented by `requests.Session` and test stubs."""

    def get(self, url: str, **kwargs: Any) -> Any: ...

    def close(self) -> Any: ...


def stream_http_download(
    url: str,
    dest_path: Path,
    *,
    scope: ResourceScope,
    session: HttpSessionLike | None = None,
    headers: dict[str, str] | None = None,
    params: dict[str, str] | None = None,
    auth: tuple[str, str] | None = None,
    resume: bool = False,
    retries: int | None = None,
    timeout: float | None = None,
    backoff_base: float = 0.5,
    max_bytes: int | None = None,
    label: str = "download",
    quiet: bool = False,
) -> tuple[Path, str | None, str]:
    """Stream an HTTP(S) download to `dest_path` with retries (`None` = unlimited), resume, and cleanup.

    Returns `(dest_path, content_disposition_header, final_url)`.
    """
    validated_url = validate_http_url(url)
    if retries is not None and retries < 0:
        raise ValueError(f"retries must be >= 0 when set, got {retries}.")
    if timeout is not None and timeout <= 0.0:
        raise ValueError(f"timeout must be > 0 when set, got {timeout}.")
    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes must be >= 0 when set, got {max_bytes}.")

    own_session = session is None
    sess = session or requests.Session()
    if own_session:
        scope.register(sess.close)

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    active_fh: Any = None
    active_resp: Any = None

    def _cleanup_open_handles() -> None:
        if active_resp is not None:
            with contextlib.suppress(Exception):
                active_resp.close()
        if active_fh is not None and not getattr(active_fh, "closed", True):
            with contextlib.suppress(Exception):
                active_fh.close()

    def _retry_delay(attempt_idx: int) -> float:
        return float(min(backoff_base * (2 ** min(attempt_idx, 20)), 60.0))

    scope.register(_cleanup_open_handles)

    completed = False
    try:
        attempt = 0
        while retries is None or attempt <= retries:
            existing_bytes = dest_path.stat().st_size if (resume and dest_path.exists()) else 0
            req_headers = dict(headers or {})
            if existing_bytes > 0:
                req_headers["Range"] = f"bytes={existing_bytes}-"

            try:
                active_resp = sess.get(
                    validated_url,
                    headers=req_headers,
                    params=params,
                    auth=auth,
                    stream=True,
                    allow_redirects=True,
                    timeout=timeout,
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                can_retry = (retries is None or attempt < retries) and not scope.stop_requested.is_set()
                if can_retry:
                    if scope.stop_requested.wait(_retry_delay(attempt)):
                        scope.raise_if_stopped()
                    attempt += 1
                    continue
                raise DownloadError(f"Network error downloading {validated_url}: {exc}") from exc
            except requests.RequestException as exc:
                raise DownloadError(f"Request failed for {validated_url}: {exc}") from exc

            status = int(active_resp.status_code)
            can_retry_status = (retries is None or attempt < retries) and not scope.stop_requested.is_set()
            if status in _RETRY_STATUS_CODES and can_retry_status:
                retry_after = active_resp.headers.get("Retry-After")
                delay = (
                    min(float(retry_after), 60.0)
                    if retry_after and retry_after.isdigit()
                    else _retry_delay(attempt)
                )
                active_resp.close()
                active_resp = None
                if scope.stop_requested.wait(delay):
                    scope.raise_if_stopped()
                attempt += 1
                continue

            if status == 416 and resume and existing_bytes > 0:
                content_disp = active_resp.headers.get("Content-Disposition")
                final_url = str(getattr(active_resp, "url", validated_url))
                active_resp.close()
                active_resp = None
                if max_bytes is not None and existing_bytes > max_bytes:
                    raise DownloadError(
                        f"Download size ({existing_bytes:,} bytes) exceeds max_bytes limit ({max_bytes:,})."
                    )
                completed = True
                return dest_path, content_disp, final_url

            if status in {401, 403}:
                active_resp.close()
                active_resp = None
                raise CredentialsError(
                    f"HTTP {status} unauthorized for {validated_url}. Verify access credentials."
                )

            if status >= 400:
                active_resp.close()
                active_resp = None
                raise DownloadError(f"HTTP {status} while downloading {validated_url}.")

            append_mode = resume and status == 206 and existing_bytes > 0
            file_mode = "ab" if append_mode else "wb"
            content_len_raw = active_resp.headers.get("Content-Length")
            total_bytes: int | None = None
            if content_len_raw and content_len_raw.isdigit():
                total_bytes = int(content_len_raw) + (existing_bytes if append_mode else 0)
                if max_bytes is not None and total_bytes > max_bytes:
                    active_resp.close()
                    active_resp = None
                    raise DownloadError(
                        f"Download size ({total_bytes:,} bytes) exceeds max_bytes limit ({max_bytes:,})."
                    )

            reporter = _ProgressReporter(label, total_bytes=total_bytes, quiet=quiet)
            streamed = existing_bytes if append_mode else 0
            if append_mode:
                reporter.bytes_done = existing_bytes

            content_disp = active_resp.headers.get("Content-Disposition")
            final_url = str(getattr(active_resp, "url", validated_url))

            try:
                active_fh = dest_path.open(file_mode)
                for chunk in active_resp.iter_content(chunk_size=_CHUNK_BYTES):
                    scope.raise_if_stopped()
                    if not chunk:
                        continue
                    streamed += len(chunk)
                    if max_bytes is not None and streamed > max_bytes:
                        raise DownloadError(
                            f"Download size ({streamed:,} bytes) exceeds max_bytes limit ({max_bytes:,})."
                        )
                    active_fh.write(chunk)
                    reporter.update(len(chunk))
                active_fh.flush()
                active_fh.close()
                active_fh = None
                active_resp.close()
                active_resp = None
                reporter.finish()
                completed = True
                return dest_path, content_disp, final_url
            except (requests.ConnectionError, requests.Timeout) as exc:
                _cleanup_open_handles()
                active_fh = None
                active_resp = None
                can_retry_stream = (retries is None or attempt < retries) and not scope.stop_requested.is_set()
                if can_retry_stream:
                    if scope.stop_requested.wait(_retry_delay(attempt)):
                        scope.raise_if_stopped()
                    attempt += 1
                    continue
                raise DownloadError(f"Stream interrupted for {validated_url}: {exc}") from exc

        raise DownloadError(f"Exceeded retry budget ({retries}) for {validated_url}.")
    finally:
        _cleanup_open_handles()
        if not completed and not resume:
            dest_path.unlink(missing_ok=True)


def resolve_kaggle_credentials() -> tuple[tuple[str, str] | None, dict[str, str]]:
    """Resolve Kaggle credentials from env vars or `~/.kaggle/kaggle.json`."""
    api_token = os.environ.get("KAGGLE_API_TOKEN", "").strip()
    if api_token:
        return None, {"Authorization": f"Bearer {api_token}"}

    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_user and env_key:
        return (env_user, env_key), {}

    config_dir = Path(os.environ.get("KAGGLE_CONFIG_DIR", "~/.kaggle")).expanduser()
    kaggle_json = config_dir / "kaggle.json"
    if kaggle_json.is_file():
        try:
            data = json.loads(kaggle_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CredentialsError(f"Failed to parse {kaggle_json}: {exc}") from exc
        token = str(data.get("token") or "").strip()
        if token:
            return None, {"Authorization": f"Bearer {token}"}
        user = str(data.get("username") or "").strip()
        key = str(data.get("key") or "").strip()
        if user and key:
            return (user, key), {}

    raise CredentialsError(
        "Kaggle credentials not found. Set KAGGLE_USERNAME and KAGGLE_KEY "
        "(or KAGGLE_API_TOKEN), or place credentials at ~/.kaggle/kaggle.json."
    )


def _is_hf_auth_error(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in {401, 403}:
        return True
    name = type(exc).__name__.lower()
    msg = str(exc).lower()
    return any(
        needle in name or needle in msg
        for needle in ("gatedrepo", "401", "403", "unauthorized", "authentication", "hf_token")
    )


def download_hf(
    repo_id: str,
    *,
    subset: str | None = None,
    split: str | None = None,
    revision: str | None = None,
    allow_patterns: Iterable[str] | None = None,
    name: str | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
    token: str | None = None,
    max_bytes: int | None = None,
    max_files: int | None = None,
    quiet: bool = False,
) -> DownloadResult:
    """Download a Hugging Face dataset snapshot or materialize a subset/split as Parquet."""
    _validate_download_limits(max_bytes, max_files)
    repo = validate_hf_repo_id(repo_id)
    parts = ["hf", *repo.split("/")]
    if subset:
        parts.append(sanitize_filename(subset, fallback="subset"))
    if split:
        parts.append(sanitize_filename(split, fallback="split"))
    default_name = "__".join(parts)
    base_dir, target_dir = _prepare_target_dir(out_dir, name or default_name, overwrite=overwrite)

    resolved_token = token or os.environ.get("HF_TOKEN") or None
    patterns_list = list(allow_patterns) if allow_patterns is not None else None

    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{target_dir.name}_", dir=str(base_dir))
    )
    committed = False
    try:
        with ResourceScope(install_signals=True) as scope:
            scope.register(lambda: shutil.rmtree(staging_dir, ignore_errors=True) if not committed else None)
            if subset is not None or split is not None:
                from datasets import load_dataset

                try:
                    loaded = load_dataset(
                        repo,
                        name=subset,
                        split=split,
                        revision=revision,
                        token=resolved_token,
                    )
                except Exception as exc:
                    if _is_hf_auth_error(exc):
                        raise CredentialsError(
                            f"Hugging Face authentication required for '{repo}'. "
                            "Set HF_TOKEN or run `hf auth login`."
                        ) from exc
                    raise DownloadError(f"Hugging Face dataset load failed for '{repo}': {exc}") from exc

                if isinstance(loaded, dict):
                    for split_key, ds in loaded.items():
                        safe_split = sanitize_filename(str(split_key), fallback="split")
                        ds.to_parquet(str(staging_dir / f"{safe_split}.parquet"))
                else:
                    safe_split = sanitize_filename(split or "data", fallback="data")
                    loaded.to_parquet(str(staging_dir / f"{safe_split}.parquet"))
            else:
                from huggingface_hub import snapshot_download

                try:
                    snapshot_download(
                        repo_id=repo,
                        repo_type="dataset",
                        revision=revision,
                        allow_patterns=patterns_list,
                        local_dir=str(staging_dir),
                        token=resolved_token,
                    )
                except Exception as exc:
                    if _is_hf_auth_error(exc):
                        raise CredentialsError(
                            f"Hugging Face authentication required for '{repo}'. "
                            "Set HF_TOKEN or run `hf auth login`."
                        ) from exc
                    raise DownloadError(f"Hugging Face download failed for '{repo}': {exc}") from exc

                hf_cache = staging_dir / ".cache"
                if hf_cache.exists():
                    shutil.rmtree(hf_cache, ignore_errors=True)

            scope.raise_if_stopped()

            manifest_path, manifest = _build_and_write_manifest(
                source="hf",
                identifier=repo,
                options={
                    "subset": subset,
                    "split": split,
                    "revision": revision,
                    "allow_patterns": patterns_list,
                },
                staging_dir=staging_dir,
                max_bytes=max_bytes,
                max_files=max_files,
            )
            atomic_swap_dir(staging_dir, target_dir)
            committed = True
            _ = manifest_path
    except BaseException:
        if not committed:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    if not quiet:
        sys.stderr.flush()
    return DownloadResult(
        source="hf",
        identifier=repo,
        dataset_dir=target_dir,
        manifest_path=target_dir / "manifest.json",
        manifest=manifest,
    )


def download_kaggle(
    slug: str,
    *,
    competition: bool = False,
    file_name: str | None = None,
    extract: bool = True,
    name: str | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
    retries: int | None = None,
    timeout: float | None = None,
    max_bytes: int | None = None,
    max_files: int | None = None,
    quiet: bool = False,
) -> DownloadResult:
    """Download a Kaggle dataset (`owner/dataset`) or competition (`--competition`) archive/file."""
    _validate_download_limits(max_bytes, max_files)
    if retries is not None and retries < 0:
        raise ValueError(f"retries must be >= 0 when set, got {retries}.")
    if timeout is not None and timeout <= 0.0:
        raise ValueError(f"timeout must be > 0 when set, got {timeout}.")
    parts = validate_kaggle_slug(slug, competition=competition)
    auth, auth_headers = resolve_kaggle_credentials()

    if competition:
        comp_slug = parts[0]
        default_name = f"kaggle__comp__{comp_slug}"
        if file_name:
            safe_file = sanitize_filename(file_name, fallback="file.zip")
            url = f"https://www.kaggle.com/api/v1/competitions/data/download/{comp_slug}/{safe_file}"
            params = None
        else:
            safe_file = f"{comp_slug}.zip"
            url = f"https://www.kaggle.com/api/v1/competitions/data/download-all/{comp_slug}"
            params = None
    else:
        owner, dataset = parts
        default_name = f"kaggle__{owner}__{dataset}"
        url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{dataset}"
        if file_name:
            safe_file = sanitize_filename(file_name, fallback="file.bin")
            params = {"fileName": file_name}
        else:
            safe_file = f"{dataset}.zip"
            params = None

    base_dir, target_dir = _prepare_target_dir(out_dir, name or default_name, overwrite=overwrite)
    staging_dir = Path(
        tempfile.mkdtemp(prefix=f".staging_{target_dir.name}_", dir=str(base_dir))
    )
    committed = False
    try:
        with ResourceScope(install_signals=True) as scope:
            scope.register(lambda: shutil.rmtree(staging_dir, ignore_errors=True) if not committed else None)
            tmp_archive = staging_dir / safe_file
            try:
                _, content_disp, _ = stream_http_download(
                    url,
                    tmp_archive,
                    scope=scope,
                    headers=auth_headers,
                    params=params,
                    auth=auth,
                    resume=False,
                    retries=retries,
                    timeout=timeout,
                    max_bytes=max_bytes,
                    label=f"kaggle:{slug}",
                    quiet=quiet,
                )
            except CredentialsError as exc:
                raise CredentialsError(
                    f"Kaggle rejected credentials for '{slug}' ({exc}). "
                    "Verify KAGGLE_USERNAME/KAGGLE_KEY, KAGGLE_API_TOKEN, or ~/.kaggle/kaggle.json "
                    "(competitions also require accepting competition rules on Kaggle)."
                ) from exc

            resolved_name = parse_content_disposition_filename(content_disp) or safe_file
            final_archive = staging_dir / resolved_name
            if final_archive != tmp_archive:
                os.replace(tmp_archive, final_archive)

            if extract and is_archive_path(final_archive):
                safe_extract_archive(final_archive, staging_dir, remove_archive=True)

            _, manifest = _build_and_write_manifest(
                source="kaggle",
                identifier=slug,
                options={
                    "competition": competition,
                    "file": file_name,
                    "extract": extract,
                },
                staging_dir=staging_dir,
                max_bytes=max_bytes,
                max_files=max_files,
            )
            atomic_swap_dir(staging_dir, target_dir)
            committed = True
    except BaseException:
        if not committed:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return DownloadResult(
        source="kaggle",
        identifier=slug,
        dataset_dir=target_dir,
        manifest_path=target_dir / "manifest.json",
        manifest=manifest,
    )


def _derive_url_names(url: str, filename: str | None) -> tuple[str, str]:
    parsed = urlsplit(url)
    url_leaf = unquote(parsed.path.rstrip("/").rsplit("/", maxsplit=1)[-1])
    raw_file = filename or url_leaf or f"{parsed.netloc}.bin"
    safe_file = sanitize_filename(raw_file, fallback="download.bin")
    default_dir = _archive_stem_dir(safe_file)
    return safe_file, default_dir


def download_url(
    url: str,
    *,
    filename: str | None = None,
    extract: bool = True,
    resume: bool = False,
    retries: int | None = None,
    timeout: float | None = None,
    name: str | None = None,
    out_dir: Path | None = None,
    overwrite: bool = False,
    max_bytes: int | None = None,
    max_files: int | None = None,
    quiet: bool = False,
) -> DownloadResult:
    """Download a file or archive from an HTTP(S) URL into `$project_root/datasets/<dir>`."""
    _validate_download_limits(max_bytes, max_files)
    if retries is not None and retries < 0:
        raise ValueError(f"retries must be >= 0 when set, got {retries}.")
    if timeout is not None and timeout <= 0.0:
        raise ValueError(f"timeout must be > 0 when set, got {timeout}.")
    validated_url = validate_http_url(url)
    initial_file, default_dir = _derive_url_names(validated_url, filename)
    base_dir, target_dir = _prepare_target_dir(out_dir, name or default_dir, overwrite=overwrite)

    if resume:
        staging_dir = base_dir / f".partial_{target_dir.name}"
        staging_dir.mkdir(parents=True, exist_ok=True)
    else:
        staging_dir = Path(
            tempfile.mkdtemp(prefix=f".staging_{target_dir.name}_", dir=str(base_dir))
        )

    committed = False
    try:
        with ResourceScope(install_signals=True) as scope:
            if not resume:
                scope.register(
                    lambda: shutil.rmtree(staging_dir, ignore_errors=True) if not committed else None
                )

            part_path = staging_dir / f"{initial_file}.part"
            _, content_disp, final_url = stream_http_download(
                validated_url,
                part_path,
                scope=scope,
                resume=resume,
                retries=retries,
                timeout=timeout,
                max_bytes=max_bytes,
                label=initial_file,
                quiet=quiet,
            )

            resolved_name = (
                sanitize_filename(filename)
                if filename
                else (parse_content_disposition_filename(content_disp) or initial_file)
            )
            payload_path = staging_dir / resolved_name
            os.replace(part_path, payload_path)

            if extract and is_archive_path(payload_path):
                safe_extract_archive(payload_path, staging_dir, remove_archive=True)

            _, manifest = _build_and_write_manifest(
                source="url",
                identifier=validated_url,
                options={
                    "final_url": final_url,
                    "filename": resolved_name,
                    "extract": extract,
                    "resume": resume,
                },
                staging_dir=staging_dir,
                max_bytes=max_bytes,
                max_files=max_files,
            )
            atomic_swap_dir(staging_dir, target_dir)
            committed = True
    except BaseException:
        if not committed and not resume:
            shutil.rmtree(staging_dir, ignore_errors=True)
        raise

    return DownloadResult(
        source="url",
        identifier=validated_url,
        dataset_dir=target_dir,
        manifest_path=target_dir / "manifest.json",
        manifest=manifest,
    )
