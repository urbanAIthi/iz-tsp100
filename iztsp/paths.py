# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Where the dataset and the IntersectionZoo networks are.

A path given to a function or a command comes first, then the environment variable, then `.env` in the current
directory, then the default:

- `IZTSP_ROOT`: the unpacked dataset, default `data/iz_tsp100`
- `INTERSECTION_ZOO_DATA_PATH`: the IntersectionZoo networks (city folders), default `dataset/` of the installed
  `intersection_zoo` package, which holds the 100 intersections of the dataset
"""

from __future__ import annotations

import os
from pathlib import Path

DEFAULT_ROOT = Path("data") / "iz_tsp100"


def setting(name: str) -> str | None:
    """Look up a setting in the environment, then in `.env` of the current directory.

    Args:
        name: name of the variable, e.g. "IZTSP_ROOT".

    Returns:
        The value of the environment variable if it is set and not empty; else the value of the line
        `NAME=value` (optionally `export NAME=value`) in `.env`, without quotes and trailing ` # comment`;
        else None.
    """
    if os.environ.get(name):
        return os.environ[name]
    env_file = Path(".env")
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, separator, value = line.partition("=")
            if separator and key.strip().removeprefix("export ").strip() == name:
                return value.split(" #")[0].strip().strip("\"'") or None
    return None


def dataset_root(root: str | Path | None = None) -> Path:
    """The dataset directory: `root` if given, else IZTSP_ROOT, else data/iz_tsp100 (`~` expanded)."""
    return Path(root or setting("IZTSP_ROOT") or DEFAULT_ROOT).expanduser()


def iz_dataset(path: str | Path | None = None) -> Path:
    """The directory of IntersectionZoo networks (one folder per city, one sub-folder per intersection).

    `path` if given, else INTERSECTION_ZOO_DATA_PATH, else `dataset/` of the installed `intersection_zoo` package.
    """
    value = path or setting("INTERSECTION_ZOO_DATA_PATH")
    if value:
        return Path(value).expanduser()
    from intersection_zoo.config import ROOT_PATH

    return Path(ROOT_PATH) / "dataset"
