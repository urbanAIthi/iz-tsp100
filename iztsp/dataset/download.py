# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Download IZ-TSP100 from Zenodo, check every archive, unpack it into the dataset directory and verify the files.

    uv run python -m iztsp.dataset.download                                   # all parts (27.7 GB) into IZTSP_ROOT
    uv run python -m iztsp.dataset.download --parts index-scenarios decisions checkpoints

Parts: index-scenarios (0.08 GB, always), decisions (0.29 GB), crossings (2.2 GB), vehicles (24.8 GB), checkpoints
(0.37 GB, the RL policies). An interrupted download continues where it stopped when run again; a part that is
complete is skipped. Each archive is deleted after unpacking unless --keep-archives is given, so a part needs its
archive size twice while it is unpacked.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

from ..paths import dataset_root
from .verify import sha256, verify

VERSION = "1.0.0"
RECORD = 25012857  # Zenodo record of the deposit (DOI 10.5281/zenodo.25012857)
# part -> archive size in GB
PARTS = {"index-scenarios": 0.08, "decisions": 0.29, "crossings": 2.17, "vehicles": 24.75, "checkpoints": 0.37}
FILES = "ARCHIVES.sha256 CHECKSUMS.sha256 README.md LAYOUT.md CHANGELOG.md LICENSE NOTICE VERSION".split()
PREFIX = "iz_tsp100/"  # top-level folder inside every archive


def archive(part: str) -> str:
    """File name of the archive of a part, e.g. "iz_tsp100-1.0.0-decisions.tar"."""
    return f"iz_tsp100-{VERSION}-{part}.tar"


def url(source: str, name: str) -> str:
    """URL of a file of the deposit.

    Args:
        source: a Zenodo record id (digits only), a base URL, or a local directory holding the deposit files.
        name: file name within the deposit.

    Returns:
        The Zenodo API download URL, `<base URL>/<name>`, or a `file://` URI of the local file.
    """
    if source.isdigit():
        return f"https://zenodo.org/api/records/{source}/files/{name}/content"
    if "://" in source:
        return f"{source.rstrip('/')}/{name}"
    return (Path(source).expanduser().resolve() / name).as_uri()


def fetch(link: str, path: Path) -> None:
    """Download `link` to `path`, resuming a partial download.

    The data are written to `<path>.part`, which is renamed to `path` when complete. If a `.part` file exists, the
    request asks for the remaining bytes only; a server that does not answer with 206 (partial content) sends the
    whole file, which then replaces the partial one. For files above 1 GiB the progress is printed to stderr.

    Args:
        link: URL to download (http(s) or file).
        path: destination file.
    """
    partial_path = path.with_name(path.name + ".part")
    bytes_present = partial_path.stat().st_size if partial_path.exists() else 0
    request = urllib.request.Request(link, headers={"Range": f"bytes={bytes_present}-"} if bytes_present else {})
    with urllib.request.urlopen(request) as response:
        resumed = bytes_present and getattr(response, "status", None) == 206
        total_bytes = int(response.headers.get("Content-Length") or 0) + (bytes_present if resumed else 0)
        bytes_done, last_shown = (bytes_present if resumed else 0), -1
        # on a terminal, one line rewritten every 1 %; in a log, a new line every 10 %
        percent_step, is_tty = (1, True) if sys.stderr.isatty() else (10, False)
        with open(partial_path, "ab" if resumed else "wb") as file:
            while chunk := response.read(1 << 22):
                file.write(chunk)
                bytes_done += len(chunk)
                if total_bytes > 1 << 30 and bytes_done * 100 // total_bytes // percent_step > last_shown:
                    last_shown = bytes_done * 100 // total_bytes // percent_step
                    line = f"  {path.name}: {bytes_done / 1e9:.2f} / {total_bytes / 1e9:.2f} GB"
                    print("\r" + line if is_tty else line, end="" if is_tty else "\n", file=sys.stderr)
    if last_shown >= 0 and is_tty:
        print(file=sys.stderr)
    partial_path.replace(path)


def unpack(tar: Path, root: Path) -> list[str]:
    """Unpack the `iz_tsp100/` tree of an archive into `root` (the prefix is stripped).

    Args:
        tar: the archive of a part.
        root: the dataset directory.

    Returns:
        The regular files written, as paths relative to `root`.
    """
    written_files = []
    with tarfile.open(tar) as archive_file:
        members = []
        for member in archive_file:
            if not member.name.startswith(PREFIX) or member.name == PREFIX:
                continue
            member.name = member.name[len(PREFIX) :]
            members.append(member)
            if member.isfile():
                written_files.append(member.name)
        archive_file.extractall(root, members=members, filter="data")
    return written_files


def download(root: Path, parts: list[str], source: str, keep_archives: bool = False, workers: int = 4) -> None:
    """Download, check, unpack and verify parts of the deposit into `root`.

    The top-level files (README, checksums, ...) are fetched first. Each part is then downloaded to
    `root/.download/`, checked against ARCHIVES.sha256, unpacked and its files checked against CHECKSUMS.sha256;
    a marker `<part>.done` makes later runs skip it. Exits with a message if there is not enough disk space, an
    archive is corrupt (it is deleted) or an unpacked file differs.

    Args:
        root: the dataset directory (created if needed).
        parts: names of the parts (keys of PARTS), in download order.
        source: Zenodo record id, base URL or local directory of the deposit (see `url`).
        keep_archives: keep the .tar files after unpacking.
        workers: threads that compute checksums of the unpacked files.
    """
    root.mkdir(parents=True, exist_ok=True)
    work_dir = root / ".download"
    work_dir.mkdir(exist_ok=True)
    for file_name in FILES:
        if not (root / file_name).is_file():
            fetch(url(source, file_name), root / file_name)
    lines = (root / "ARCHIVES.sha256").read_text().splitlines()
    expected_hash = {name: digest for digest, name in (line.split("  ", 1) for line in lines if line)}
    for part in parts:
        archive_name, done_marker = archive(part), work_dir / f"{part}.done"
        if done_marker.exists():
            print(f"{part}: already there")
            continue
        archive_path = work_dir / archive_name
        # an archive still to download needs its size twice: the archive and the unpacked files
        bytes_needed = PARTS[part] * 1e9 * (1 if archive_path.exists() else 2)
        bytes_free = shutil.disk_usage(root).free
        if bytes_free < bytes_needed:
            sys.exit(
                f"{part} needs about {bytes_needed / 1e9:.1f} GB free in {root}, there are {bytes_free / 1e9:.1f} GB"
            )
        if not archive_path.exists():
            print(f"{part}: downloading {PARTS[part]:.2f} GB")
            fetch(url(source, archive_name), archive_path)
        if sha256(archive_path) != expected_hash[archive_name]:
            archive_path.unlink()
            sys.exit(f"{archive_name} differs from ARCHIVES.sha256 and was deleted; run again to download it anew")
        print(f"{part}: unpacking")
        unpacked_files = unpack(archive_path, root)
        failed = verify(root, workers, files=unpacked_files)
        if failed:
            sys.exit(f"{part}: {len(failed)} files differ from CHECKSUMS.sha256: {failed[:5]}")
        if not keep_archives:
            archive_path.unlink()
        done_marker.write_text(f"{len(unpacked_files)} files verified\n")
        print(f"{part}: {len(unpacked_files)} files verified")
    print(f"done: {root}")


def main(argv: list[str] | None = None) -> None:
    """Command line: download the chosen parts (index-scenarios always first) into the dataset directory."""
    parser = argparse.ArgumentParser(description="Download, check and unpack IZ-TSP100.")
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("--parts", nargs="+", choices=list(PARTS), default=list(PARTS), help="parts (default: all)")
    parser.add_argument("--source", default=None, help="Zenodo record id, base URL or local directory of the deposit")
    parser.add_argument("--keep-archives", action="store_true", help="keep the .tar files after unpacking")
    parser.add_argument("--workers", type=int, default=4, help="threads for the checksums")
    args = parser.parse_args(argv)
    source = args.source or (str(RECORD) if RECORD else None)
    if source is None:
        sys.exit("the Zenodo record is not published yet: pass --source <record id, URL or directory>")
    parts = ["index-scenarios"] + [part for part in args.parts if part != "index-scenarios"]
    download(dataset_root(args.root), parts, source, args.keep_archives, args.workers)


if __name__ == "__main__":
    main()
