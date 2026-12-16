# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Verify a downloaded IZ-TSP100 tree against its CHECKSUMS.sha256 (same result as `sha256sum -c`).

uv run python -m iztsp.dataset.verify [--root <dataset>] [--workers N] [--present]

--present checks only the files that are there, e.g. after downloading some of the parts.
"""

import argparse
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..paths import dataset_root


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks of 16 MiB."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while chunk := file.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def verify(root: Path, workers: int = 4, present: bool = False, files: list[str] | None = None) -> list[str]:
    """Check the files listed in `root`/CHECKSUMS.sha256.

    Args:
        root: the dataset directory.
        workers: threads that compute checksums in parallel.
        present: check only the listed files that exist (missing files are not reported).
        files: check only these paths relative to `root` (a path the list does not name fails); default: all listed.

    Returns:
        The relative paths that are missing or whose SHA-256 differs; empty if all files are verified.
    """
    # each line of CHECKSUMS.sha256 is "<expected hash>  <relative path>"
    entries = [line.split("  ", 1) for line in (root / "CHECKSUMS.sha256").read_text().splitlines() if line]
    if files is not None:
        listed_hash = {relative_path: expected_hash for expected_hash, relative_path in entries}
        entries = [[listed_hash.get(file), file] for file in files]
    if present:
        entries = [entry for entry in entries if (root / entry[1]).is_file()]

    def failed_path(entry):
        """The entry's relative path if its file is missing or differs, else None."""
        expected_hash, relative_path = entry
        path = root / relative_path
        return None if path.is_file() and sha256(path) == expected_hash else relative_path

    with ThreadPoolExecutor(workers) as executor:
        return [result for result in executor.map(failed_path, entries) if result]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify a download against CHECKSUMS.sha256.")
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--present", action="store_true", help="check only the files that are there")
    args = parser.parse_args()
    bad = verify(dataset_root(args.root), args.workers, args.present)
    print("OK" if not bad else f"{len(bad)} files missing or different: {bad[:10]}")
    sys.exit(1 if bad else 0)
