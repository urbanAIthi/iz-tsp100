"""The IntersectionZoo root resolves without a ``.env``."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def _root(**env: str) -> subprocess.CompletedProcess[str]:
    """Print ROOT_PATH in a fresh interpreter with only the given root variables set (env)."""
    environment = {name: value for name, value in os.environ.items()
                   if name not in {"INTERSECTION_ZOO_ROOT_PATH", "INTERSECTION_ZOO_PATH"}}
    environment["PYTHONPATH"] = str(REPO)
    return subprocess.run(
        [sys.executable, "-W", "always::DeprecationWarning", "-c",
         "import intersection_zoo.config as c; print(c.ROOT_PATH)"],
        env={**environment, **env}, cwd=REPO.parent, capture_output=True, text=True, check=True,
    )


def test_root_defaults_to_this_checkout() -> None:
    result = _root()
    assert Path(result.stdout.strip()) == REPO
    assert (REPO / "resources" / "fuel_models" / "idling_consumption.csv").exists()


def test_root_path_variable_wins(tmp_path: Path) -> None:
    result = _root(INTERSECTION_ZOO_ROOT_PATH=f"{tmp_path}/", INTERSECTION_ZOO_PATH="/elsewhere/")
    assert Path(result.stdout.strip()) == tmp_path
    assert "DeprecationWarning" not in result.stderr


def test_deprecated_variable_is_still_read(tmp_path: Path) -> None:
    result = _root(INTERSECTION_ZOO_PATH=str(tmp_path))
    assert Path(result.stdout.strip()) == tmp_path
    assert "INTERSECTION_ZOO_PATH is deprecated" in result.stderr
