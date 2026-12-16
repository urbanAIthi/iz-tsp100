# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Download, check and unpack a small deposit of the same structure, from a directory and over HTTP with resuming."""

import hashlib
import http.server
import io
import tarfile
import threading
from functools import partial
from pathlib import Path

import pytest

from iztsp import paths
from iztsp.dataset import download, verify


def deposit(tmp_path: Path) -> Path:
    """A deposit with the parts index-scenarios and decisions, and its checksum files."""
    dep = tmp_path / "deposit"
    dep.mkdir()
    files = {"index-scenarios": {"episodes.parquet": b"index", "static/a__1.json": b"{}"}, "decisions": {}}
    files["decisions"] = {f"decisions/a__{i}.parquet": bytes(range(256)) * 4000 * (i + 1) for i in range(3)}
    sums, archives = [], []
    for part, members in files.items():
        with tarfile.open(dep / download.archive(part), "w") as t:
            for name, data in members.items():
                info = tarfile.TarInfo(download.PREFIX + name)
                info.size = len(data)
                t.addfile(info, io.BytesIO(data))
                sums.append(f"{hashlib.sha256(data).hexdigest()}  {name}")
        archives.append(f"{download.sha256(dep / download.archive(part))}  {download.archive(part)}")
    for name in download.FILES:
        if name not in ("ARCHIVES.sha256", "CHECKSUMS.sha256"):
            (dep / name).write_text(name)
            sums.append(f"{hashlib.sha256(name.encode()).hexdigest()}  {name}")
    (dep / "CHECKSUMS.sha256").write_text("\n".join(sums) + "\n")
    (dep / "ARCHIVES.sha256").write_text("\n".join(archives) + "\n")
    return dep


def test_from_directory(tmp_path):
    root = tmp_path / "data" / "iz_tsp100"
    download.download(root, ["index-scenarios", "decisions"], str(deposit(tmp_path)))
    assert (root / "decisions" / "a__2.parquet").read_bytes() == bytes(range(256)) * 4000 * 3
    assert (root / "static" / "a__1.json").is_file()
    assert not list((root / ".download").glob("*.tar"))
    assert verify.verify(root, 2, files=["decisions/a__0.parquet", "README.md"]) == []
    download.download(root, ["decisions"], str(tmp_path / "nowhere"))  # complete parts are skipped


def test_corrupt_archive(tmp_path):
    dep = deposit(tmp_path)
    with open(dep / download.archive("decisions"), "r+b") as f:
        f.seek(2000)
        f.write(b"x")
    root = tmp_path / "root"
    with pytest.raises(SystemExit, match="differs from ARCHIVES"):
        download.download(root, ["index-scenarios", "decisions"], str(dep))
    assert not (root / ".download" / download.archive("decisions")).exists()


class RangeHandler(http.server.SimpleHTTPRequestHandler):
    """Static files with single byte ranges `bytes=N-`."""

    def send_head(self):
        start = self.headers.get("Range", "").removeprefix("bytes=").rstrip("-")
        path = Path(self.translate_path(self.path))
        if not start or not path.is_file():
            return super().send_head()
        f = open(path, "rb")
        f.seek(int(start))
        self.send_response(206)
        self.send_header("Content-Length", str(path.stat().st_size - int(start)))
        self.end_headers()
        return f

    def log_message(self, format, *args):
        pass


def test_resume_over_http(tmp_path):
    dep = deposit(tmp_path)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), partial(RangeHandler, directory=str(dep)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        root = tmp_path / "root"
        name = download.archive("decisions")
        partial_file = root / ".download" / (name + ".part")
        partial_file.parent.mkdir(parents=True)
        partial_file.write_bytes((dep / name).read_bytes()[:5000])  # an interrupted download
        download.download(root, ["index-scenarios", "decisions"], f"http://127.0.0.1:{server.server_port}")
        assert (root / ".download" / "decisions.done").is_file()
    finally:
        server.shutdown()


def test_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("IZTSP_ROOT", raising=False)
    assert paths.dataset_root() == Path("data/iz_tsp100")
    (tmp_path / ".env").write_text("# where the data are\nIZTSP_ROOT='/big/disk/iz_tsp100'  # unpacked\n")
    assert paths.dataset_root() == Path("/big/disk/iz_tsp100")
    monkeypatch.setenv("IZTSP_ROOT", "/other")
    assert paths.dataset_root() == Path("/other")
    assert paths.dataset_root("given") == Path("given")
