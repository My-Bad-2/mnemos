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

import fnmatch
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
import urllib.parse
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Literal

import requests
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFolder
from pydantic import BaseModel, ConfigDict, Field

from mnemos.io.atomic import atomic_write_text

if TYPE_CHECKING:
    from collections.abc import Sequence

CHUNK_SIZE_BYTES = 1024 * 1024
MANIFEST_FILENAME = "download_manifest.json"

_SAFE_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
_SAFE_FILENAME_CHAR_RE = re.compile(r"[^A-Za-z0-9._-]+")
_ARCHIVE_SUFFIXES = (
    ".tar.zst",
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tgz",
    ".tbz2",
    ".txz",
    ".tzst",
    ".tar",
    ".zip",
)


class DownloadError(RuntimeError):
    """Base error for dataset download failures."""


class CredentialsError(DownloadError):
    """Raised when required authentication credentials are missing or rejected."""


class ArchiveSecurityError(DownloadError):
    """Raised on ZipSlip path traversal, symlink, hardlink, or special-file archive entries."""


class ByteLimitExceededError(DownloadError):
    """Raised when a download or archive extraction exceeds ``max_bytes`` or ``max_files``."""


class FileChecksum(BaseModel):
    """SHA-256 checksum and size record for one downloaded file."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    relpath: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    sha256: str = Field(min_length=64, max_length=64)


class DownloadManifest(BaseModel):
    """Integrity manifest written atomically alongside every dataset download."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    format_version: int = Field(default=1, ge=1)
    source: Literal["hf", "kaggle", "url"]
    identifier: str = Field(min_length=1)
    downloaded_utc: str = Field(min_length=1)
    total_bytes: int = Field(ge=0)
    num_files: int = Field(ge=0)
    files: list[FileChecksum]
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)

    def to_json(self, path: Path | str) -> Path:
        """Atomically write ``DownloadManifest`` as formatted JSON."""
        return atomic_write_text(path, self.model_dump_json(indent=2) + "\n")

    @classmethod
    def from_json(cls, path: Path | str) -> DownloadManifest:
        """Load and validate ``DownloadManifest`` from a JSON file."""
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True, slots=True)
class DownloadResult:
    """Return value from ``download_hf``, ``download_kaggle``, and ``download_url``."""

    out_dir: Path
    manifest_path: Path
    manifest: DownloadManifest


def resolve_project_root(start: Path | str | None = None) -> Path:
    """Locate the MNEMOS project root by walking up to ``pyproject.toml`` or ``.git``."""
    cur = Path.cwd() if start is None else Path(start).resolve()
    if cur.is_file():
        cur = cur.parent
    for candidate in (cur, *cur.parents):
        if (candidate / "pyproject.toml").is_file() or (candidate / ".git").exists():
            return candidate
    return cur


def default_datasets_dir(project_root: Path | str | None = None) -> Path:
    """Return the default gitignored ``datasets/`` directory at the project root."""
    root = resolve_project_root() if project_root is None else Path(project_root)
    return root / "datasets"


def validate_target_name(name: str) -> str:
    """Validate a single-level dataset target folder name (blocking path traversal)."""
    cleaned = name.strip()
    if not cleaned or cleaned in (".", ".."):
        raise ValueError(f"Invalid dataset target name: {name!r}")
    if any(ch in cleaned for ch in ("/", "\\", "\x00", ":")) or any(
        ord(ch) < 32 for ch in cleaned
    ):
        raise ValueError(f"Target name contains forbidden characters: {name!r}")
    if not _SAFE_SEGMENT_RE.match(cleaned):
        raise ValueError(f"Target name must match [A-Za-z0-9][A-Za-z0-9._-]*: {name!r}")
    return cleaned


def validate_hf_repo_id(repo_id: str) -> str:
    """Validate a Hugging Face Hub repository identifier (``owner/name`` or ``name``)."""
    cleaned = repo_id.strip()
    if not cleaned or "\\" in cleaned or "\x00" in cleaned or any(ord(c) <= 32 for c in cleaned):
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    parts = cleaned.split("/")
    if len(parts) > 2 or any(not p or p in (".", "..") for p in parts):
        raise ValueError(f"Invalid Hugging Face repo_id: {repo_id!r}")
    for part in parts:
        if not _SAFE_SEGMENT_RE.match(part):
            raise ValueError(f"Invalid Hugging Face repo_id segment {part!r} in {repo_id!r}")
    return cleaned


def validate_kaggle_slug(slug: str, *, competition: bool = False) -> str:
    """Validate a Kaggle dataset slug (``owner/dataset``) or competition slug."""
    cleaned = slug.strip()
    if not cleaned or "\\" in cleaned or "\x00" in cleaned or any(ord(c) <= 32 for c in cleaned):
        raise ValueError(f"Invalid Kaggle slug: {slug!r}")
    parts = cleaned.split("/")
    expected_parts = 1 if competition else 2
    if len(parts) != expected_parts or any(not p or p in (".", "..") for p in parts):
        kind = "competition" if competition else "owner/dataset"
        raise ValueError(f"Kaggle {kind} slug expected, got {slug!r}")
    for part in parts:
        if not _SAFE_SEGMENT_RE.match(part):
            raise ValueError(f"Invalid Kaggle slug segment {part!r} in {slug!r}")
    return cleaned


def validate_http_url(url: str) -> str:
    """Validate that ``url`` is a well-formed ``http://`` or ``https://`` URL."""
    cleaned = url.strip()
    if not cleaned or any(ord(c) <= 32 for c in cleaned):
        raise ValueError(f"Invalid URL: {url!r}")
    parsed = urllib.parse.urlsplit(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are supported, got scheme {parsed.scheme!r}")
    if not parsed.netloc:
        raise ValueError(f"URL is missing host/netloc: {url!r}")
    return cleaned


def sanitize_filename(name: str, *, default: str = "download.bin") -> str:
    """Sanitize an untrusted filename into a safe single basename."""
    raw = name.replace("\x00", "").strip().strip('"').strip("'")
    raw = PureWindowsPath(raw).name
    raw = PurePosixPath(raw).name
    if not raw or raw in (".", ".."):
        return default
    cleaned = _SAFE_FILENAME_CHAR_RE.sub("_", raw).strip(".")
    if not cleaned or cleaned in (".", ".."):
        return default
    return cleaned[:200]


def is_supported_archive(path: Path | str) -> bool:
    """Return True if ``path`` ends with a supported archive extension."""
    lowered = Path(path).name.lower()
    return any(lowered.endswith(ext) for ext in _ARCHIVE_SUFFIXES)


def sha256_file(path: Path | str) -> tuple[int, str]:
    """Stream-hash a file in 1 MiB chunks returning ``(size_bytes, sha256_hex)``."""
    target = Path(path)
    hasher = hashlib.sha256()
    total = 0
    with target.open("rb") as handle:
        while True:
            chunk = handle.read(CHUNK_SIZE_BYTES)
            if not chunk:
                break
            total += len(chunk)
            hasher.update(chunk)
    return total, hasher.hexdigest()


def _prepare_output_dir(
    out_dir: Path | str | None,
    default_name: str,
    *,
    overwrite: bool,
) -> Path:
    if out_dir is None:
        safe_name = validate_target_name(default_name)
        target = default_datasets_dir() / safe_name
    else:
        target = Path(out_dir)

    if target.exists():
        if not target.is_dir():
            raise DownloadError(f"Target path exists and is not a directory: {target}")
        if any(target.iterdir()) and not overwrite:
            raise DownloadError(
                f"Target directory {target} is not empty; pass overwrite=True/--overwrite to replace."
            )
    target.mkdir(parents=True, exist_ok=True)
    return target.resolve()


def _validate_archive_member_path(member_name: str, dest_root: Path) -> Path:
    if not member_name or "\x00" in member_name:
        raise ArchiveSecurityError(f"Unsafe archive member name: {member_name!r}")
    win_path = PureWindowsPath(member_name)
    posix_path = PurePosixPath(member_name)
    if win_path.is_absolute() or posix_path.is_absolute() or win_path.drive:
        raise ArchiveSecurityError(f"Absolute archive member path rejected: {member_name!r}")
    parts = win_path.parts if "\\" in member_name else posix_path.parts
    if any(part == ".." for part in parts):
        raise ArchiveSecurityError(f"Path traversal ('..') rejected in archive: {member_name!r}")
    clean_parts = [part for part in parts if part not in ("", ".")]
    if not clean_parts:
        raise ArchiveSecurityError(f"Empty archive member path: {member_name!r}")
    candidate = dest_root.joinpath(*clean_parts).resolve()
    if not candidate.is_relative_to(dest_root):
        raise ArchiveSecurityError(f"Archive member escapes destination directory: {member_name!r}")
    return candidate


def _write_stream_atomic(
    reader: Any,
    dest_path: Path,
    *,
    running_bytes: int,
    max_bytes: int | None,
) -> int:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest_path.parent,
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    written = 0
    try:
        with os.fdopen(fd, "wb") as handle:
            while True:
                chunk = reader.read(CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                written += len(chunk)
                if max_bytes is not None and running_bytes + written > max_bytes:
                    raise ByteLimitExceededError(
                        f"Extracted bytes ({running_bytes + written}) exceed max_bytes={max_bytes}"
                    )
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return written


def _extract_tar_stream(
    tf: tarfile.TarFile,
    dest_root: Path,
    *,
    max_bytes: int | None,
    max_files: int | None,
) -> list[Path]:
    extracted: list[Path] = []
    total_bytes = 0
    for member in tf:
        if (
            member.issym()
            or member.islnk()
            or member.isdev()
            or member.ischr()
            or member.isblk()
            or member.isfifo()
        ):
            raise ArchiveSecurityError(
                f"Unsafe link/special file rejected in archive: {member.name!r}"
            )
        if member.isdir():
            if member.name not in (".", "./"):
                target_dir = _validate_archive_member_path(member.name, dest_root)
                target_dir.mkdir(parents=True, exist_ok=True)
            continue
        if not member.isreg():
            raise ArchiveSecurityError(f"Unsupported tar member type for {member.name!r}")

        target_file = _validate_archive_member_path(member.name, dest_root)
        if max_files is not None and len(extracted) + 1 > max_files:
            raise ByteLimitExceededError(f"Archive file count exceeds max_files={max_files}")
        if max_bytes is not None and total_bytes + member.size > max_bytes:
            raise ByteLimitExceededError(
                f"Archive member {member.name!r} ({member.size} B) exceeds max_bytes={max_bytes}"
            )
        reader = tf.extractfile(member)
        if reader is None:
            raise ArchiveSecurityError(f"Could not read tar member stream: {member.name!r}")
        with reader:
            total_bytes += _write_stream_atomic(
                reader,
                target_file,
                running_bytes=total_bytes,
                max_bytes=max_bytes,
            )
        extracted.append(target_file)
    return extracted


def safe_extract_archive(
    archive_path: Path | str,
    dest_dir: Path | str,
    *,
    max_bytes: int | None = None,
    max_files: int | None = None,
) -> list[Path]:
    """Safely extract ``.zip`` or ``.tar*`` (incl. ``.tar.zst``) blocking ZipSlip and links."""
    archive = Path(archive_path)
    dest_root = Path(dest_dir).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)
    lower = archive.name.lower()

    if lower.endswith(".zip"):
        extracted: list[Path] = []
        total_bytes = 0
        with zipfile.ZipFile(archive, "r") as zf:
            for info in zf.infolist():
                mode = (info.external_attr >> 16) & 0o170000
                if mode == stat.S_IFLNK:
                    raise ArchiveSecurityError(
                        f"Symlink entry rejected in zip archive: {info.filename!r}"
                    )
                if info.is_dir():
                    if info.filename not in (".", "./"):
                        _validate_archive_member_path(info.filename, dest_root).mkdir(
                            parents=True, exist_ok=True
                        )
                    continue
                target_file = _validate_archive_member_path(info.filename, dest_root)
                if max_files is not None and len(extracted) + 1 > max_files:
                    raise ByteLimitExceededError(f"Archive file count exceeds max_files={max_files}")
                if max_bytes is not None and total_bytes + info.file_size > max_bytes:
                    raise ByteLimitExceededError(
                        f"Archive member {info.filename!r} exceeds max_bytes={max_bytes}"
                    )
                with zf.open(info, "r") as reader:
                    total_bytes += _write_stream_atomic(
                        reader,
                        target_file,
                        running_bytes=total_bytes,
                        max_bytes=max_bytes,
                    )
                extracted.append(target_file)
        return extracted

    if lower.endswith((".tar.zst", ".tzst")):
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        with (
            archive.open("rb") as raw_handle,
            dctx.stream_reader(raw_handle) as zst_stream,
            tarfile.open(fileobj=zst_stream, mode="r|") as tf,
        ):
            return _extract_tar_stream(tf, dest_root, max_bytes=max_bytes, max_files=max_files)

    if lower.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tbz2", ".tar.xz", ".txz")):
        with tarfile.open(archive, "r:*") as tf:
            return _extract_tar_stream(tf, dest_root, max_bytes=max_bytes, max_files=max_files)

    raise ArchiveSecurityError(f"Unsupported archive format: {archive.name!r}")


def _build_and_save_manifest(
    target_dir: Path,
    *,
    source: Literal["hf", "kaggle", "url"],
    identifier: str,
    metadata: dict[str, str | int | float | bool] | None = None,
) -> DownloadResult:
    file_entries: list[FileChecksum] = []
    total_bytes = 0
    for file_path in sorted(p for p in target_dir.rglob("*") if p.is_file()):
        if file_path.name == MANIFEST_FILENAME:
            continue
        relpath = file_path.relative_to(target_dir).as_posix()
        size_bytes, digest = sha256_file(file_path)
        total_bytes += size_bytes
        file_entries.append(
            FileChecksum(relpath=relpath, size_bytes=size_bytes, sha256=digest)
        )

    manifest = DownloadManifest(
        source=source,
        identifier=identifier,
        downloaded_utc=datetime.now(UTC).isoformat(),
        total_bytes=total_bytes,
        num_files=len(file_entries),
        files=file_entries,
        metadata=metadata or {},
    )
    manifest_path = target_dir / MANIFEST_FILENAME
    manifest.to_json(manifest_path)
    return DownloadResult(
        out_dir=target_dir,
        manifest_path=manifest_path,
        manifest=manifest,
    )


def _filename_from_response(
    url: str,
    headers: Any,
    explicit_filename: str | None,
) -> str:
    if explicit_filename is not None:
        return sanitize_filename(explicit_filename)
    cd = str(headers.get("Content-Disposition") or headers.get("content-disposition") or "")
    if cd:
        match_ext = re.search(r"filename\*\s*=\s*(?:UTF-8''|utf-8'')?([^;\s]+)", cd)
        if match_ext:
            return sanitize_filename(urllib.parse.unquote(match_ext.group(1)))
        match_basic = re.search(r'filename\s*=\s*"([^"]+)"|filename\s*=\s*([^;\s]+)', cd)
        if match_basic:
            raw_name = match_basic.group(1) or match_basic.group(2)
            return sanitize_filename(raw_name)
    url_path = urllib.parse.urlsplit(url).path
    base = PurePosixPath(urllib.parse.unquote(url_path)).name
    return sanitize_filename(base)


def _stream_http_to_file(
    response: requests.Response,
    dest_path: Path,
    *,
    max_bytes: int | None,
    progress: bool,
) -> int:
    content_len = response.headers.get("Content-Length") or response.headers.get("content-length")
    if content_len is not None and max_bytes is not None:
        try:
            declared = int(content_len)
        except ValueError:
            declared = -1
        if declared > max_bytes:
            raise ByteLimitExceededError(
                f"Remote Content-Length ({declared} B) exceeds max_bytes={max_bytes}"
            )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=dest_path.parent,
        prefix=f".{dest_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    downloaded = 0
    t0 = time.monotonic()
    try:
        with os.fdopen(fd, "wb") as handle:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE_BYTES):
                if not chunk:
                    continue
                downloaded += len(chunk)
                if max_bytes is not None and downloaded > max_bytes:
                    raise ByteLimitExceededError(
                        f"Streamed download ({downloaded} B) exceeds max_bytes={max_bytes}"
                    )
                handle.write(chunk)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    if progress:
        elapsed = max(time.monotonic() - t0, 1e-6)
        mb_s = (downloaded / (1024.0 * 1024.0)) / elapsed
        print(
            f"Downloaded {dest_path.name}: {downloaded} bytes ({mb_s:.2f} MiB/s)",
            file=sys.stderr,
        )
    return downloaded


def download_url(
    url: str,
    *,
    filename: str | None = None,
    out_dir: Path | str | None = None,
    timeout: float = 30.0,
    max_bytes: int | None = None,
    max_files: int | None = None,
    extract: bool = True,
    overwrite: bool = False,
    progress: bool = False,
) -> DownloadResult:
    """Stream-download a dataset from an HTTP/HTTPS URL with optional safe extraction."""
    valid_url = validate_http_url(url)
    parsed = urllib.parse.urlsplit(valid_url)
    default_stem = sanitize_filename(PurePosixPath(parsed.path).stem or parsed.netloc)
    target_dir = _prepare_output_dir(out_dir, default_stem, overwrite=overwrite)

    try:
        with requests.get(valid_url, stream=True, timeout=timeout) as resp:
            if resp.status_code in (401, 403):
                raise CredentialsError(
                    f"Authentication rejected (HTTP {resp.status_code}) for {valid_url}"
                )
            resp.raise_for_status()
            resolved_name = _filename_from_response(valid_url, resp.headers, filename)
            dest_file = target_dir / resolved_name
            _stream_http_to_file(resp, dest_file, max_bytes=max_bytes, progress=progress)
    except DownloadError:
        raise
    except requests.RequestException as exc:
        raise DownloadError(f"HTTP download failed for {valid_url}: {exc}") from exc

    extracted_flag = False
    if extract and is_supported_archive(dest_file):
        safe_extract_archive(dest_file, target_dir, max_bytes=max_bytes, max_files=max_files)
        dest_file.unlink(missing_ok=True)
        extracted_flag = True

    return _build_and_save_manifest(
        target_dir,
        source="url",
        identifier=valid_url,
        metadata={"extracted": extracted_flag},
    )


def _match_patterns(
    relpath: str,
    allow_patterns: Sequence[str] | None,
    ignore_patterns: Sequence[str] | None,
) -> bool:
    if allow_patterns and not any(fnmatch.fnmatch(relpath, pat) for pat in allow_patterns):
        return False
    return not (ignore_patterns and any(fnmatch.fnmatch(relpath, pat) for pat in ignore_patterns))


def _is_hf_auth_error(exc: BaseException) -> bool:
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status in (401, 403):
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("401", "403", "unauthorized", "gated", "authentication"))


def download_hf(
    repo_id: str,
    *,
    subset: str | None = None,
    revision: str | None = None,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    out_dir: Path | str | None = None,
    max_bytes: int | None = None,
    max_files: int | None = None,
    overwrite: bool = False,
    repo_type: Literal["dataset", "model", "space"] = "dataset",
    token: str | None = None,
) -> DownloadResult:
    """Download filtered files from Hugging Face Hub into ``datasets/<repo>`` with manifest."""
    valid_repo = validate_hf_repo_id(repo_id)
    default_name = valid_repo.replace("/", "__")
    target_dir = _prepare_output_dir(out_dir, default_name, overwrite=overwrite)

    api = HfApi(token=token)
    try:
        tree = api.list_repo_tree(
            repo_id=valid_repo,
            revision=revision,
            repo_type=repo_type,
            recursive=True,
        )
        candidates: list[tuple[str, int]] = []
        subset_prefix = None if subset is None else subset.strip("/")
        for entry in tree:
            if isinstance(entry, RepoFolder):
                continue
            relpath = str(getattr(entry, "path", ""))
            if not relpath:
                continue
            if subset_prefix is not None and not (
                relpath == subset_prefix or relpath.startswith(f"{subset_prefix}/")
            ):
                continue
            if not _match_patterns(relpath, allow_patterns, ignore_patterns):
                continue
            size_val = int(getattr(entry, "size", 0) or 0)
            candidates.append((relpath, size_val))
    except HfHubHTTPError as exc:
        if _is_hf_auth_error(exc):
            raise CredentialsError(
                f"Hugging Face authentication/access denied for {valid_repo!r}: "
                f"set HF_TOKEN or run `hf auth login`."
            ) from exc
        raise DownloadError(f"Failed to list Hugging Face repo {valid_repo!r}: {exc}") from exc
    except Exception as exc:
        if _is_hf_auth_error(exc):
            raise CredentialsError(
                f"Hugging Face authentication/access denied for {valid_repo!r}."
            ) from exc
        raise DownloadError(f"Failed to list Hugging Face repo {valid_repo!r}: {exc}") from exc

    if max_files is not None and len(candidates) > max_files:
        raise ByteLimitExceededError(
            f"Matched {len(candidates)} files in {valid_repo!r}, exceeding max_files={max_files}"
        )
    planned_bytes = sum(sz for _, sz in candidates)
    if max_bytes is not None and planned_bytes > max_bytes:
        raise ByteLimitExceededError(
            f"Matched {planned_bytes} bytes in {valid_repo!r}, exceeding max_bytes={max_bytes}"
        )

    downloaded_bytes = 0
    for relpath, _ in candidates:
        try:
            local_file = Path(
                hf_hub_download(
                    repo_id=valid_repo,
                    filename=relpath,
                    revision=revision,
                    repo_type=repo_type,
                    local_dir=str(target_dir),
                    token=token,
                )
            )
        except HfHubHTTPError as exc:
            if _is_hf_auth_error(exc):
                raise CredentialsError(
                    f"Hugging Face authentication denied downloading {relpath!r} from {valid_repo!r}."
                ) from exc
            raise DownloadError(
                f"Failed to download {relpath!r} from {valid_repo!r}: {exc}"
            ) from exc
        if local_file.is_file():
            downloaded_bytes += local_file.stat().st_size
            if max_bytes is not None and downloaded_bytes > max_bytes:
                raise ByteLimitExceededError(
                    f"Downloaded bytes ({downloaded_bytes}) exceed max_bytes={max_bytes}"
                )

    meta: dict[str, str | int | float | bool] = {"repo_type": repo_type}
    if revision is not None:
        meta["revision"] = revision
    if subset is not None:
        meta["subset"] = subset
    return _build_and_save_manifest(
        target_dir,
        source="hf",
        identifier=valid_repo,
        metadata=meta,
    )


def _load_kaggle_credentials() -> tuple[str, str]:
    env_user = os.environ.get("KAGGLE_USERNAME", "").strip()
    env_key = os.environ.get("KAGGLE_KEY", "").strip()
    if env_user and env_key:
        return env_user, env_key

    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    if kaggle_json.is_file():
        try:
            payload = json.loads(kaggle_json.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CredentialsError(f"Failed to parse {kaggle_json}: {exc}") from exc
        if isinstance(payload, dict):
            u = str(payload.get("username", "")).strip()
            k = str(payload.get("key", "")).strip()
            if u and k:
                return u, k

    raise CredentialsError(
        "Kaggle credentials not found. Set KAGGLE_USERNAME/KAGGLE_KEY or configure "
        "~/.kaggle/kaggle.json."
    )


def download_kaggle(
    slug: str,
    *,
    competition: bool = False,
    out_dir: Path | str | None = None,
    max_bytes: int | None = None,
    max_files: int | None = None,
    overwrite: bool = False,
    timeout: float = 30.0,
    progress: bool = False,
) -> DownloadResult:
    """Stream-download a Kaggle dataset or competition bundle into ``datasets/<slug>``."""
    valid_slug = validate_kaggle_slug(slug, competition=competition)
    username, api_key = _load_kaggle_credentials()

    default_name = valid_slug.replace("/", "__")
    target_dir = _prepare_output_dir(out_dir, default_name, overwrite=overwrite)
    if competition:
        endpoint = f"https://www.kaggle.com/api/v1/competitions/data/download-all/{valid_slug}"
    else:
        endpoint = f"https://www.kaggle.com/api/v1/datasets/download/{valid_slug}"

    archive_tmp_dir = Path(tempfile.mkdtemp(prefix=".mnemos_kaggle_", dir=target_dir.parent))
    try:
        with requests.get(
            endpoint,
            auth=(username, api_key),
            stream=True,
            timeout=timeout,
        ) as resp:
            if resp.status_code in (401, 403):
                raise CredentialsError(
                    f"Kaggle authentication rejected (HTTP {resp.status_code}) for {valid_slug!r}"
                )
            resp.raise_for_status()
            archive_name = _filename_from_response(
                endpoint,
                resp.headers,
                f"{default_name}.zip" if "content-disposition" not in {
                    k.lower() for k in resp.headers
                } else None,
            )
            archive_path = archive_tmp_dir / archive_name
            _stream_http_to_file(resp, archive_path, max_bytes=max_bytes, progress=progress)

        if is_supported_archive(archive_path):
            safe_extract_archive(
                archive_path,
                target_dir,
                max_bytes=max_bytes,
                max_files=max_files,
            )
        else:
            os.replace(archive_path, target_dir / archive_path.name)
    except DownloadError:
        raise
    except requests.RequestException as exc:
        raise DownloadError(f"Kaggle download failed for {valid_slug!r}: {exc}") from exc
    finally:
        shutil.rmtree(archive_tmp_dir, ignore_errors=True)

    return _build_and_save_manifest(
        target_dir,
        source="kaggle",
        identifier=valid_slug,
        metadata={"competition": competition},
    )
