from __future__ import annotations

import gzip
import hashlib
import io
import json
import os
import signal
import stat
import tarfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import requests

from mnemos.cli.download import main as download_cli_main
from mnemos.data.download import (
    ArchiveSecurityError,
    CredentialsError,
    default_datasets_dir,
    download_hf,
    download_kaggle,
    download_url,
    parse_content_disposition_filename,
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


class _FakeStreamResponse:
    def __init__(
        self,
        *,
        status_code: int = 200,
        body: bytes = b"",
        headers: dict[str, str] | None = None,
        url: str = "https://example.org/file.bin",
        chunk_size: int = 16,
        interrupt_after_chunks: int | None = None,
        error_during_iter: BaseException | None = None,
    ) -> None:
        self.status_code = status_code
        self._body = body
        self.headers = headers or {}
        self.url = url
        self._chunk_size = chunk_size
        self._interrupt_after = interrupt_after_chunks
        self._error_during_iter = error_during_iter
        self.closed = False

    def iter_content(self, chunk_size: int = 1024) -> Iterator[bytes]:
        step = min(chunk_size, self._chunk_size) if self._chunk_size > 0 else chunk_size
        for count, pos in enumerate(range(0, len(self._body), max(1, step))):
            if self._interrupt_after is not None and count >= self._interrupt_after:
                os.kill(os.getpid(), signal.SIGINT)
            if self._error_during_iter is not None and count >= 1:
                raise self._error_during_iter
            yield self._body[pos : pos + max(1, step)]

    def close(self) -> None:
        self.closed = True


class _FakeSession:
    def __init__(self, outcomes: list[_FakeStreamResponse | BaseException]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.closed = False

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
        auth: tuple[str, str] | None = None,
        stream: bool = True,
        allow_redirects: bool = True,
        timeout: float | None = None,
    ) -> _FakeStreamResponse:
        self.calls.append(
            {
                "url": url,
                "headers": dict(headers or {}),
                "params": params,
                "auth": auth,
                "stream": stream,
                "allow_redirects": allow_redirects,
                "timeout": timeout,
            }
        )
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def close(self) -> None:
        self.closed = True


def _make_tar_gz_bytes(entries: list[tuple[str, bytes, int]]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name=name)
            info.type = bytes([kind]) if isinstance(kind, int) else tarfile.REGTYPE
            if kind in (tarfile.SYMTYPE, tarfile.LNKTYPE):
                info.linkname = "/etc/passwd"
                tf.addfile(info)
            else:
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


# ---------------------------------------------------------------------------
# 1. Source Routing, Validation & Credential Checks
# ---------------------------------------------------------------------------


@pytest.mark.bpb
def test_identifier_and_url_validation_guards() -> None:
    assert validate_hf_repo_id("Salesforce/wikitext") == "Salesforce/wikitext"
    assert validate_hf_repo_id("squad") == "squad"
    for bad_hf in ("", "../escape", "a/b/c", "/leading"):
        with pytest.raises(ValueError, match="Hugging Face"):
            validate_hf_repo_id(bad_hf)

    assert validate_kaggle_slug("owner/my-dataset") == ("owner", "my-dataset")
    assert validate_kaggle_slug("titanic", competition=True) == ("titanic",)
    for bad_kg in ("noslash", "../bad/slug", "a/b/c"):
        with pytest.raises(ValueError, match="Kaggle"):
            validate_kaggle_slug(bad_kg)
    with pytest.raises(ValueError, match="competition"):
        validate_kaggle_slug("owner/comp", competition=True)

    assert validate_http_url("https://example.org/data.tar.gz") == "https://example.org/data.tar.gz"
    for bad_url in ("file:///etc/passwd", "ftp://host/file", "https://", "not_a_url", "http://bad host/a"):
        with pytest.raises(ValueError):
            validate_http_url(bad_url)


@pytest.mark.bpb
def test_kaggle_missing_and_file_credentials(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(tmp_path / "missing_kaggle"))

    with pytest.raises(CredentialsError, match="KAGGLE_USERNAME"):
        download_kaggle("owner/slug", out_dir=tmp_path)

    # Reads ~/.kaggle/kaggle.json via KAGGLE_CONFIG_DIR and maps HTTP 401 to CredentialsError
    kdir = tmp_path / "kcfg"
    kdir.mkdir()
    (kdir / "kaggle.json").write_text(json.dumps({"username": "alice", "key": "secret"}), encoding="utf-8")
    monkeypatch.setenv("KAGGLE_CONFIG_DIR", str(kdir))

    fake_sess = _FakeSession([_FakeStreamResponse(status_code=401)])
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: fake_sess)

    with pytest.raises(CredentialsError, match="Kaggle rejected credentials"):
        download_kaggle("owner/slug", out_dir=tmp_path / "out", quiet=True)
    assert fake_sess.calls[0]["auth"] == ("alice", "secret")
    assert fake_sess.closed is True


@pytest.mark.bpb
def test_huggingface_snapshot_and_subset_split_mocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Snapshot mode strips `.cache` and writes manifest.json with SHA-256
    def _fake_snapshot_download(
        *,
        repo_id: str,
        repo_type: str,
        revision: str | None,
        allow_patterns: list[str] | None,
        local_dir: str,
        token: str | None,
    ) -> str:
        assert repo_id == "org/corpus"
        assert repo_type == "dataset"
        assert revision == "v1"
        assert allow_patterns == ["*.txt"]
        assert token == "hf_secret"
        root = Path(local_dir)
        (root / ".cache").mkdir()
        (root / ".cache" / "junk.lock").write_text("temp", encoding="utf-8")
        (root / "train.txt").write_bytes(b"hello mnemos\n")
        return local_dir

    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setattr("huggingface_hub.snapshot_download", _fake_snapshot_download)

    res = download_hf(
        "org/corpus",
        revision="v1",
        allow_patterns=["*.txt"],
        out_dir=tmp_path,
        quiet=True,
    )
    assert res.dataset_dir == tmp_path / "hf__org__corpus"
    assert not (res.dataset_dir / ".cache").exists()
    assert res.manifest.file_count == 1
    assert res.manifest.files[0].sha256 == hashlib.sha256(b"hello mnemos\n").hexdigest()

    # 2. 401/gated error raises actionable CredentialsError
    def _raise_gated(**_kwargs: Any) -> str:
        raise RuntimeError("401 Unauthorized: gated repo requires HF_TOKEN")

    monkeypatch.setattr("huggingface_hub.snapshot_download", _raise_gated)
    with pytest.raises(CredentialsError, match="HF_TOKEN"):
        download_hf("org/gated", out_dir=tmp_path, quiet=True)

    # 3. Subset/split mode exports Parquet via datasets.load_dataset
    class _FakeDataset:
        def to_parquet(self, path: str) -> None:
            Path(path).write_bytes(b"PAR1fake_parquet")

    monkeypatch.setattr(
        "datasets.load_dataset",
        lambda repo, name=None, split=None, revision=None, token=None: _FakeDataset(),
    )
    res_split = download_hf(
        "Salesforce/wikitext",
        subset="wikitext-103-raw-v1",
        split="train",
        out_dir=tmp_path,
        quiet=True,
    )
    assert res_split.dataset_dir == tmp_path / "hf__Salesforce__wikitext__wikitext-103-raw-v1__train"
    assert (res_split.dataset_dir / "train.parquet").is_file()


# ---------------------------------------------------------------------------
# 2. Path Resolution, Sanitization & Archive Security
# ---------------------------------------------------------------------------


@pytest.mark.bpb
def test_project_root_resolution_from_nested_subdir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("MNEMOS_PROJECT_ROOT", raising=False)
    nested = Path(__file__).resolve().parent
    resolved = resolve_project_root(nested)
    assert (resolved / "pyproject.toml").is_file()
    assert default_datasets_dir(resolved) == resolved / "datasets"

    # Explicit MNEMOS_PROJECT_ROOT overrides CWD lookup even from a nested directory
    fake_root = tmp_path / "proj"
    deep_cwd = fake_root / "a" / "b" / "c"
    deep_cwd.mkdir(parents=True)
    monkeypatch.setenv("MNEMOS_PROJECT_ROOT", str(fake_root))
    monkeypatch.chdir(deep_cwd)
    assert resolve_project_root() == fake_root.resolve()
    assert default_datasets_dir() == fake_root.resolve() / "datasets"


@pytest.mark.bpb
def test_path_traversal_and_content_disposition_sanitization() -> None:
    for bad_name in ("../escape", "/abs/dir", ".hidden", "sub/dir", "a\\b"):
        with pytest.raises(ValueError):
            validate_target_name(bad_name)

    assert sanitize_filename("../../etc/passwd") == "passwd"
    assert parse_content_disposition_filename('attachment; filename="../../evil/corpus.txt"') == "corpus.txt"
    assert parse_content_disposition_filename("attachment; filename*=UTF-8''caf%C3%A9%20data.zip") == "caf_data.zip"


@pytest.mark.bpb
def test_zip_slip_and_tar_slip_rejected(tmp_path: Path) -> None:
    # 1. Zip-slip traversal
    bad_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../outside.txt", "pwned")
    with pytest.raises(ArchiveSecurityError, match="traversal"):
        safe_extract_archive(bad_zip, tmp_path / "dest1")
    assert not (tmp_path / "outside.txt").exists()

    # 2. Zip symlink entry
    sym_zip = tmp_path / "sym.zip"
    with zipfile.ZipFile(sym_zip, "w") as zf:
        zi = zipfile.ZipInfo("link.txt")
        zi.external_attr = (stat.S_IFLNK | 0o777) << 16
        zf.writestr(zi, "/etc/passwd")
    with pytest.raises(ArchiveSecurityError, match="Symlink"):
        safe_extract_archive(sym_zip, tmp_path / "dest2")

    # 3. Tar-slip traversal, absolute path, symlink, hardlink
    bad_tar = tmp_path / "slip.tar.gz"
    bad_tar.write_bytes(_make_tar_gz_bytes([("../escape.txt", b"x", 0)]))
    with pytest.raises(ArchiveSecurityError, match="traversal"):
        safe_extract_archive(bad_tar, tmp_path / "dest3")

    abs_tar = tmp_path / "abs.tar.gz"
    abs_tar.write_bytes(_make_tar_gz_bytes([("/tmp/abs.txt", b"x", 0)]))
    with pytest.raises(ArchiveSecurityError, match="Unsafe"):
        safe_extract_archive(abs_tar, tmp_path / "dest4")

    sym_tar = tmp_path / "sym.tar.gz"
    with tarfile.open(sym_tar, "w:gz") as tf:
        info = tarfile.TarInfo("evil_sym")
        info.type = tarfile.SYMTYPE
        info.linkname = "/etc/passwd"
        tf.addfile(info)
    with pytest.raises(ArchiveSecurityError, match="Link entry"):
        safe_extract_archive(sym_tar, tmp_path / "dest5")


@pytest.mark.bpb
def test_safe_extract_zip_tar_and_gzip(tmp_path: Path) -> None:
    zpath = tmp_path / "good.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("sub/a.txt", "alpha")
    out_z = tmp_path / "out_z"
    extracted_z = safe_extract_archive(zpath, out_z)
    assert not zpath.exists()
    assert (out_z / "sub" / "a.txt").read_text(encoding="utf-8") == "alpha"
    assert len(extracted_z) == 1

    gpath = tmp_path / "single.txt.gz"
    with gzip.open(gpath, "wb") as gf:
        gf.write(b"compressed line\n")
    out_g = tmp_path / "out_g"
    safe_extract_archive(gpath, out_g)
    assert (out_g / "single.txt").read_bytes() == b"compressed line\n"


# ---------------------------------------------------------------------------
# 3. Reliability, Retries, Resume, Overwrite & Interruption Cleanup
# ---------------------------------------------------------------------------


@pytest.mark.bpb
def test_url_retries_content_disposition_resume_and_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Build a valid tar.gz payload
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:gz") as tf:
        data = b"corpus row 1\ncorpus row 2\n"
        info = tarfile.TarInfo("corpus.txt")
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))
    archive_bytes = tar_buf.getvalue()

    fake_sess = _FakeSession(
        [
            requests.ConnectionError("transient reset"),
            _FakeStreamResponse(status_code=503, headers={"Retry-After": "0"}),
            _FakeStreamResponse(
                status_code=200,
                body=archive_bytes,
                headers={
                    "Content-Disposition": 'attachment; filename="bundle.tar.gz"',
                    "Content-Length": str(len(archive_bytes)),
                },
                url="https://cdn.example.org/final/bundle.tar.gz",
            ),
        ]
    )
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: fake_sess)

    res = download_url(
        "https://example.org/redirect",
        out_dir=tmp_path,
        name="my_corpus",
        retries=3,
        quiet=True,
    )
    assert res.dataset_dir == tmp_path / "my_corpus"
    assert (res.dataset_dir / "corpus.txt").read_bytes() == b"corpus row 1\ncorpus row 2\n"
    assert res.manifest.options["final_url"] == "https://cdn.example.org/final/bundle.tar.gz"
    assert fake_sess.closed is True

    # Existing dataset refuses overwrite by default
    with pytest.raises(FileExistsError, match="--overwrite"):
        download_url("https://example.org/redirect", out_dir=tmp_path, name="my_corpus", quiet=True)

    # Resume flow: interrupt after first chunk, then resume remaining bytes with Range header
    partial_body = b"0123456789abcdef"
    sess_part1 = _FakeSession(
        [
            _FakeStreamResponse(
                status_code=200,
                body=partial_body,
                chunk_size=6,
                interrupt_after_chunks=1,
            )
        ]
    )
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: sess_part1)
    with pytest.raises(KeyboardInterrupt):
        download_url(
            "https://example.org/data.bin",
            out_dir=tmp_path,
            name="resumable",
            extract=False,
            resume=True,
            quiet=True,
        )
    assert sess_part1.closed is True
    part_file = tmp_path / ".partial_resumable" / "data.bin.part"
    assert part_file.read_bytes() == b"012345"

    sess_part2 = _FakeSession(
        [
            _FakeStreamResponse(
                status_code=206,
                body=partial_body[6:],
                headers={"Content-Length": str(len(partial_body[6:]))},
            )
        ]
    )
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: sess_part2)
    res_resumed = download_url(
        "https://example.org/data.bin",
        out_dir=tmp_path,
        name="resumable",
        extract=False,
        resume=True,
        quiet=True,
    )
    assert sess_part2.calls[0]["headers"]["Range"] == "bytes=6-"
    assert (res_resumed.dataset_dir / "data.bin").read_bytes() == partial_body
    assert not (tmp_path / ".partial_resumable").exists()

    # Overwrite replaces atomically
    sess_ow = _FakeSession([_FakeStreamResponse(status_code=200, body=b"new content")])
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: sess_ow)
    res_ow = download_url(
        "https://example.org/data.bin",
        out_dir=tmp_path,
        name="resumable",
        extract=False,
        overwrite=True,
        quiet=True,
    )
    assert (res_ow.dataset_dir / "data.bin").read_bytes() == b"new content"


@pytest.mark.bpb
def test_interrupt_mid_download_cleans_staging_and_preserves_existing_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    existing_dir = tmp_path / "stable_ds"
    existing_dir.mkdir()
    (existing_dir / "keep.txt").write_text("intact", encoding="utf-8")

    fake_resp = _FakeStreamResponse(
        status_code=200,
        body=b"A" * 64,
        chunk_size=16,
        interrupt_after_chunks=1,
    )
    fake_sess = _FakeSession([fake_resp])
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: fake_sess)

    with pytest.raises(KeyboardInterrupt):
        download_url(
            "https://example.org/big.bin",
            out_dir=tmp_path,
            name="stable_ds",
            overwrite=True,
            extract=False,
            resume=False,
            quiet=True,
        )

    assert fake_resp.closed is True
    assert fake_sess.closed is True
    assert not list(tmp_path.glob(".staging_*"))
    assert (existing_dir / "keep.txt").read_text(encoding="utf-8") == "intact"


@pytest.mark.bpb
def test_cli_download_end_to_end_hf_kaggle_url_and_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("MNEMOS_PROJECT_ROOT", str(tmp_path))

    # 1. URL CLI smoke (stores under $project_root/datasets/<stem>)
    sess_url = _FakeSession([_FakeStreamResponse(status_code=200, body=b"url bytes")])
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: sess_url)
    rc_url = download_cli_main(["url", "https://example.org/sample.txt", "--quiet"])
    assert rc_url == 0
    assert (tmp_path / "datasets" / "sample.txt" / "sample.txt").read_bytes() == b"url bytes"

    # 2. Kaggle CLI smoke with archive extraction
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as zf:
        zf.writestr("train.csv", "a,b\n1,2\n")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "tok123")
    sess_kg = _FakeSession([_FakeStreamResponse(status_code=200, body=zbuf.getvalue())])
    monkeypatch.setattr("mnemos.data.download.requests.Session", lambda: sess_kg)
    rc_kg = download_cli_main(["kaggle", "alice/demo-ds", "--quiet"])
    assert rc_kg == 0
    assert sess_kg.calls[0]["headers"]["Authorization"] == "Bearer tok123"
    assert (tmp_path / "datasets" / "kaggle__alice__demo-ds" / "train.csv").read_text(
        encoding="utf-8"
    ) == "a,b\n1,2\n"

    # 3. HF CLI smoke
    monkeypatch.setattr(
        "huggingface_hub.snapshot_download",
        lambda **kw: Path(kw["local_dir"]).joinpath("data.jsonl").write_text("{}\n", encoding="utf-8")
        and kw["local_dir"],
    )
    rc_hf = download_cli_main(["hf", "owner/ds", "--quiet"])
    assert rc_hf == 0
    assert (tmp_path / "datasets" / "hf__owner__ds" / "manifest.json").is_file()

    # 4. Invalid URL scheme exits cleanly with code 1 and clear stderr message
    rc_bad = download_cli_main(["url", "ftp://example.org/file.bin"])
    assert rc_bad == 1
    assert "Unsupported URL scheme" in capsys.readouterr().err
