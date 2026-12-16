# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regenerate scenario files of the dataset and compare their SHA-256 with the hashes the episodes recorded.

uv run python scripts/check_scenarios.py out.csv --sample 30
uv run python scripts/check_scenarios.py out.csv --workers 16        # all 2,000 (intersection, route) pairs
"""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from iztsp import paths, scenario
from iztsp.dataset.verify import sha256


def check(job: tuple[Path, str, int, str, str]) -> dict:
    """Regenerate the scenario of one (site, route) in a temporary folder and compare its hashes.

    Args:
        job: (IntersectionZoo dataset directory, site as city/id, route seed, recorded network SHA-256, recorded route
            file SHA-256).

    Returns:
        Dict with site, route, net_equal and route_equal.
    """
    iz_dataset, site, route, net_sha256, route_sha256 = job
    with tempfile.TemporaryDirectory() as tmp_dir:
        net_file, route_file = scenario.generate(iz_dataset, Path(tmp_dir), site, route)
        return dict(
            site=site,
            route=route,
            net_equal=sha256(net_file) == net_sha256,
            route_equal=sha256(route_file) == route_sha256,
        )


def main() -> None:
    """Check all or a random sample of the (site, route) pairs in parallel and write one CSV row per pair."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("out", type=Path, help="output CSV")
    parser.add_argument("--sample", type=int, default=None, help="number of random pairs (default: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--iz-dataset", type=Path, default=None, help="IntersectionZoo dataset directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    pairs = pd.read_csv(scenario.HASHES)
    if args.sample is not None:
        pairs = pairs.sample(args.sample, random_state=args.seed)
    iz_dataset = args.iz_dataset or paths.iz_dataset()
    rows = pairs.to_dict("records")
    jobs = [(iz_dataset, pair["site"], int(pair["route"]), pair["net_sha256"], pair["route_sha256"]) for pair in rows]
    with ProcessPoolExecutor(args.workers) as pool:
        result = pd.DataFrame(pool.map(check, jobs))
    result.to_csv(args.out, index=False)
    print(
        f"{len(result)} pairs: {int(result.net_equal.sum())} networks and {int(result.route_equal.sum())} route files "
        "equal to the recorded hashes"
    )


if __name__ == "__main__":
    main()
