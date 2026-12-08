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

import hashlib
import io
import json
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import requests
import zstandard as zstd
from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.hf_api import RepoFile, RepoFolder

from mnemos.cli import download as download_cli
from mnemos.data import (
    ArchiveSecurityError,
    ByteLimitExceededError,
    CredentialsError,
    DownloadError,
    DownloadManifest,
    default_datasets_dir,
    download_hf,
    download_kaggle,
    download_url,
    resolve_project_root,
    safe_extract_archive,
    sanitize_filename,
    validate_hf_repo_id,
    validate_http_url,
    validate_kaggle_slug,
    validate_target_name,
)

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import TracebackType


class _FakeResponse:
    def __init__(
        self,
        payload: bytes,
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
        chunk_size: int = 7,
    ) -> None:
        self._payload = payload
        self.status_code = status_code
        self.headers = headers or {}
        self._chunk_size = chunk_size
        self.request: Any = None
        self.url: str = ""

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}", response=self)  # type: ignore[arg-type]

    def iter_content(self, chunk_size: int = 1024) -> Iterator[bytes]:
        step = min(self._chunk_size, chunk_size)
        for idx in range(0, len(self._payload), step):
            yield self._payload[idx : idx + step]


def _make_zip_bytes(entries: list[tuple[str, bytes, int | None]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data, mode in entries:
            info = zipfile.ZipInfo(name)
            if mode is not None:
                info.external_attr = (mode & 0xFFFF) << 16
            zf.writestr(info, data)
    return buf.getvalue()


def _make_tar_gz_bytes(entries: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in entries:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def test_validators_and_project_root() -> None:
    root = resolve_project_root()
    assert (root / "pyproject.toml").is_file()
    assert default_datasets_dir(root) == root / "datasets"

    assert validate_target_name("open_web_1") == "open_web_1"
    for bad_name in ("", ".", "..", "../escape", "a/b", "a\\b", "c:bad", "bad\x00name"):
        with pytest.raises(ValueError):
            validate_target_name(bad_name)

    assert validate_hf_repo_id("HuggingFaceFW/fineweb") == "HuggingFaceFW/fineweb"
    assert validate_hf_repo_id("squad") == "squad"
    for bad_repo in ("", "../x", "a/b/c", "bad\\repo", "bad repo"):
        with pytest.raises(ValueError):
            validate_hf_repo_id(bad_repo)

    assert validate_kaggle_slug("owner/my-dataset") == "owner/my-dataset"
    assert validate_kaggle_slug("titanic", competition=True) == "titanic"
    with pytest.raises(ValueError):
        validate_kaggle_slug("only_one", competition=False)
    with pytest.raises(ValueError):
        validate_kaggle_slug("owner/comp", competition=True)

    assert validate_http_url("https://example.org/data.zip") == "https://example.org/data.zip"
    for bad_url in ("ftp://example.org/x", "file:///etc/passwd", "https://", "http://bad url/"):
        with pytest.raises(ValueError):
            validate_http_url(bad_url)

    assert sanitize_filename("../../dir/train data.jsonl") == "train_data.jsonl"
    assert sanitize_filename("..") == "download.bin"


def test_safe_extract_archive_valid_and_security_guards(tmp_path: Path) -> None:
    # 1. Valid zip, tar.gz, and tar.zst extraction
    zip_path = tmp_path / "good.zip"
    zip_path.write_bytes(_make_zip_bytes([("sub/hello.txt", b"hello zip", None)]))
    out_zip = tmp_path / "out_zip"
    extracted_zip = safe_extract_archive(zip_path, out_zip)
    assert [p.relative_to(out_zip).as_posix() for p in extracted_zip] == ["sub/hello.txt"]
    assert (out_zip / "sub/hello.txt").read_bytes() == b"hello zip"

    tar_gz_path = tmp_path / "good.tar.gz"
    tar_gz_path.write_bytes(_make_tar_gz_bytes([("a/b.txt", b"hello tgz")]))
    out_tgz = tmp_path / "out_tgz"
    safe_extract_archive(tar_gz_path, out_tgz)
    assert (out_tgz / "a/b.txt").read_bytes() == b"hello tgz"

    tar_raw = io.BytesIO()
    with tarfile.open(fileobj=tar_raw, mode="w") as tf:
        info = tarfile.TarInfo("z/item.txt")
        info.size = 9
        tf.addfile(info, io.BytesIO(b"hello zst"))
    zst_path = tmp_path / "good.tar.zst"
    zst_path.write_bytes(zstd.ZstdCompressor().compress(tar_raw.getvalue()))
    out_zst = tmp_path / "out_zst"
    safe_extract_archive(zst_path, out_zst)
    assert (out_zst / "z/item.txt").read_bytes() == b"hello zst"

    # 2. ZipSlip (..) and absolute path rejection
    evil_zip = tmp_path / "evil_slip.zip"
    evil_zip.write_bytes(_make_zip_bytes([("../escaped.txt", b"pwn", None)]))
    with pytest.raises(ArchiveSecurityError, match="Path traversal"):
        safe_extract_archive(evil_zip, tmp_path / "d1")

    abs_zip = tmp_path / "evil_abs.zip"
    abs_zip.write_bytes(_make_zip_bytes([("/etc/passwd", b"pwn", None)]))
    with pytest.raises(ArchiveSecurityError, match="Absolute"):
        safe_extract_archive(abs_zip, tmp_path / "d2")

    # 3. Symlink rejection in zip
    sym_zip = tmp_path / "evil_sym.zip"
    sym_zip.write_bytes(_make_zip_bytes([("link.txt", b"/etc/passwd", stat.S_IFLNK | 0o777)]))
    with pytest.raises(ArchiveSecurityError, match="Symlink"):
        safe_extract_archive(sym_zip, tmp_path / "d3")

    # 4. Symlink and hardlink rejection in tar
    sym_tar = tmp_path / "evil_sym.tar"
    with tarfile.open(sym_tar, "w") as tf:
        ti = tarfile.TarInfo("bad_link")
        ti.type = tarfile.SYMTYPE
        ti.linkname = "/etc/passwd"
        tf.addfile(ti)
    with pytest.raises(ArchiveSecurityError, match="Unsafe link"):
        safe_extract_archive(sym_tar, tmp_path / "d4")

    hard_tar = tmp_path / "evil_hard.tar"
    with tarfile.open(hard_tar, "w") as tf:
        ti = tarfile.TarInfo("hard_link")
        ti.type = tarfile.LNKTYPE
        ti.linkname = "other"
        tf.addfile(ti)
    with pytest.raises(ArchiveSecurityError, match="Unsafe link"):
        safe_extract_archive(hard_tar, tmp_path / "d5")

    # 5. ByteLimitExceededError during extraction
    with pytest.raises(ByteLimitExceededError):
        safe_extract_archive(zip_path, tmp_path / "d6", max_bytes=4)
    with pytest.raises(ByteLimitExceededError):
        safe_extract_archive(zip_path, tmp_path / "d7", max_files=0)


def test_download_url_streaming_manifest_limits_and_overwrite(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _make_zip_bytes([("corpus/doc.txt", b"mnemos streaming test", None)])

    def _fake_get(url: str, **kwargs: Any) -> _FakeResponse:
        return _FakeResponse(
            payload,
            headers={
                "Content-Disposition": 'attachment; filename="bundle.zip"',
                "Content-Length": str(len(payload)),
            },
        )

    monkeypatch.setattr(requests, "get", _fake_get)
    target = tmp_path / "url_out"
    res = download_url("https://example.org/files/ignored.bin", out_dir=target)
    extracted_file = target / "corpus/doc.txt"
    assert extracted_file.read_bytes() == b"mnemos streaming test"
    assert not (target / "bundle.zip").exists()

    manifest = DownloadManifest.from_json(res.manifest_path)
    assert manifest.source == "url"
    assert manifest.num_files == 1
    assert manifest.total_bytes == len(b"mnemos streaming test")
    assert manifest.files[0].sha256 == hashlib.sha256(b"mnemos streaming test").hexdigest()

    # Non-empty dir requires overwrite=True.
    with pytest.raises(DownloadError, match="not empty"):
        download_url("https://example.org/files/ignored.bin", out_dir=target, overwrite=False)

    # extract=False preserves archive directly.
    res_raw = download_url(
        "https://example.org/files/ignored.bin",
        out_dir=target,
        extract=False,
        overwrite=True,
    )
    assert (target / "bundle.zip").read_bytes() == payload
    assert any(f.relpath == "bundle.zip" for f in res_raw.manifest.files)

    # max_bytes enforcement
    with pytest.raises(ByteLimitExceededError):
        download_url(
            "https://example.org/files/ignored.bin",
            out_dir=tmp_path / "url_small",
            max_bytes=5,
        )

    # HTTP 403 -> CredentialsError
    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kw: _FakeResponse(b"denied", status_code=403),
    )
    with pytest.raises(CredentialsError):
        download_url("https://example.org/private.txt", out_dir=tmp_path / "url_auth")


def test_download_hf_mocked_filters_limits_and_auth(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_files: dict[str, bytes] = {
        "README.md": b"readme",
        "en/train_00.parquet": b"parquet-bytes-1234",
        "en/ignore.tmp": b"skip-me",
        "fr/train_00.parquet": b"french-bytes",
    }

    class _FakeHfApi:
        def __init__(self, *, token: str | None = None) -> None:
            self.token = token

        def list_repo_tree(self, **_kwargs: Any) -> list[Any]:
            return [
                RepoFolder(path="en", oid="dir1"),
                *[
                    RepoFile(path=path, size=len(data), oid=f"oid-{i}")
                    for i, (path, data) in enumerate(repo_files.items())
                ],
            ]

    def _fake_hf_download(
        *,
        repo_id: str,
        filename: str,
        local_dir: str,
        **_kwargs: Any,
    ) -> str:
        dest = Path(local_dir) / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(repo_files[filename])
        return str(dest)

    monkeypatch.setattr("mnemos.data.download.HfApi", _FakeHfApi)
    monkeypatch.setattr("mnemos.data.download.hf_hub_download", _fake_hf_download)

    out_dir = tmp_path / "hf_out"
    res = download_hf(
        "owner/mnemos-corpus",
        subset="en",
        allow_patterns=["*.parquet"],
        ignore_patterns=["*.tmp"],
        out_dir=out_dir,
    )
    assert res.manifest.source == "hf"
    assert res.manifest.num_files == 1
    assert res.manifest.files[0].relpath == "en/train_00.parquet"
    assert res.manifest.files[0].sha256 == hashlib.sha256(b"parquet-bytes-1234").hexdigest()

    cli_hf_dir = tmp_path / "cli_hf"
    assert (
        download_cli.main(
            [
                "hf",
                "owner/mnemos-corpus",
                "--out-dir",
                str(cli_hf_dir),
                "--allow",
                "*.parquet",
                "--ignore",
                "fr/*",
            ]
        )
        == 0
    )
    assert (cli_hf_dir / "en/train_00.parquet").is_file()

    with pytest.raises(ByteLimitExceededError):
        download_hf("owner/mnemos-corpus", out_dir=tmp_path / "hf_lim1", max_bytes=10)
    with pytest.raises(ByteLimitExceededError):
        download_hf("owner/mnemos-corpus", out_dir=tmp_path / "hf_lim2", max_files=1)

    class _AuthFailApi:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        def list_repo_tree(self, **_kwargs: Any) -> list[Any]:
            resp = _FakeResponse(b"unauthorized", status_code=401)
            raise HfHubHTTPError("401 Unauthorized", response=resp)  # type: ignore[arg-type]

    monkeypatch.setattr("mnemos.data.download.HfApi", _AuthFailApi)
    with pytest.raises(CredentialsError):
        download_hf("owner/private-corpus", out_dir=tmp_path / "hf_auth")


def test_download_kaggle_credentials_and_cli(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setattr("pathlib.Path.home", lambda: tmp_path / "empty_home")

    with pytest.raises(CredentialsError, match="Kaggle credentials not found"):
        download_kaggle("owner/dataset", out_dir=tmp_path / "kg_missing")

    # Test ~/.kaggle/kaggle.json credential discovery
    fake_home = tmp_path / "home"
    (fake_home / ".kaggle").mkdir(parents=True)
    (fake_home / ".kaggle" / "kaggle.json").write_text(
        json.dumps({"username": "yash", "key": "secret-key"}),
        encoding="utf-8",
    )
    monkeypatch.setattr("pathlib.Path.home", lambda: fake_home)

    zip_bytes = _make_zip_bytes([("train.txt", b"kaggle sample text", None)])
    seen_calls: list[tuple[str, tuple[str, str]]] = []

    def _fake_kaggle_get(url: str, **kwargs: Any) -> _FakeResponse:
        auth = kwargs.get("auth")
        if auth is not None:
            seen_calls.append((url, auth))
        return _FakeResponse(
            zip_bytes,
            headers={"Content-Disposition": 'attachment; filename="dataset.zip"'},
        )

    monkeypatch.setattr(requests, "get", _fake_kaggle_get)

    kg_out = tmp_path / "kg_ok"
    res = download_kaggle("owner/dataset", out_dir=kg_out)
    assert seen_calls[0][0] == "https://www.kaggle.com/api/v1/datasets/download/owner/dataset"
    assert seen_calls[0][1] == ("yash", "secret-key")
    assert (kg_out / "train.txt").read_bytes() == b"kaggle sample text"
    assert res.manifest.source == "kaggle"

    # CLI tests for url, kaggle, and hf subcommands
    cli_url_dir = tmp_path / "cli_url"
    assert (
        download_cli.main(
            [
                "url",
                "https://example.org/dataset.zip",
                "--out-dir",
                str(cli_url_dir),
                "--no-extract",
            ]
        )
        == 0
    )
    assert (cli_url_dir / "dataset.zip").is_file()

    cli_kg_dir = tmp_path / "cli_kg"
    assert (
        download_cli.main(
            [
                "kaggle",
                "titanic",
                "--competition",
                "--out-dir",
                str(cli_kg_dir),
            ]
        )
        == 0
    )
    assert (
        seen_calls[-1][0]
        == "https://www.kaggle.com/api/v1/competitions/data/download-all/titanic"
    )

    monkeypatch.setattr(
        requests,
        "get",
        lambda url, **kw: _FakeResponse(b"forbidden", status_code=401),
    )
    assert (
        download_cli.main(
            ["kaggle", "owner/dataset", "--out-dir", str(tmp_path / "cli_kg_fail")]
        )
        == 1
    )
