# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Compare replayed episodes with the released records.

A replay is an episode folder written by the logger of the simulation environment (metadata.json, steps.parquet,
vehicles.parquet, vehicle_events.parquet). Each one is matched to its episode of the dataset by intersection, arm,
route and bus weight. The logger's tables are then computed from the released records (`iztsp.archive.reconstruct`)
and compared column by column; a column passes if it is equal, or within the storage resolution of the release for
the fixed-point columns (`iztsp.archive.reconstruct.TOLERANCE`).

    uv run python scripts/check_replay.py replays/ out.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from iztsp.archive import convert, reconstruct
from iztsp.dataset import Dataset
from iztsp.paths import dataset_root

TABLES = ("steps", "vehicles", "vehicle_events")


def arm_of(meta: dict) -> str:
    """Dataset arm of a replayed episode: `morl<recipe>_s<training seed>` for an RL policy, else the controller arm.

    Args:
        meta: the episode's metadata.json.

    Returns:
        The arm name as in episodes.arm.
    """
    logging_metadata = meta["source_config"]["dataset_logging"]["metadata"]
    if meta.get("policy_training_seed") is not None:
        return f"morl{logging_metadata['teacher_recipe'].split('_')[0]}_s{int(meta['policy_training_seed'])}"
    return logging_metadata["controller_arm"]


def compare_episode(dataset: Dataset, folder: Path) -> dict:
    """Compare one replayed episode folder with its episode in the dataset.

    Args:
        dataset: the released dataset.
        folder: the replayed episode folder (`.../episodes/episode-*`).

    Returns:
        Dict with site, arm, route, w, the matched episode key, whether the scenario hashes agree, the row count of
        each replayed table and `result` ("identical", "differs: <tables / columns>" or "no such episode ...").
    """
    meta, steps, vehicles, events = convert.read_episode(folder)
    site = meta["source_config"]["intersection_id"]
    row = dict(site=site, arm=arm_of(meta), route=int(meta["route_seed"]), w=float(meta["preference_weight"]))
    matches = dataset.episodes(site=site, arm=row["arm"], route=row["route"])
    matches = matches[(matches.w - row["w"]).abs() < 1e-9]
    if len(matches) != 1:
        return row | dict(result="no such episode in the dataset")
    episode = matches.iloc[0].to_dict()
    row |= dict(
        episode=episode["episode"],
        net_equal=meta["net_file_hash"] == episode["net_sha256"],
        route_equal=meta["route_file_hash"] == episode["route_sha256"],
    )
    lanes = pd.read_parquet(dataset.root / "lanes.parquet", filters=[("site", "=", site)])
    exceptions = pd.read_parquet(
        dataset.root / "crossing_exceptions.parquet", filters=[("episode", "=", episode["episode"])]
    )
    tables = {
        table_name: dataset.table(table_name, episode["episode"])
        for table_name in ("decisions", "vehicles", "crossings")
    }
    released = reconstruct.reconstruct(
        episode,
        tables["decisions"],
        tables["vehicles"],
        tables["crossings"],
        dataset.route_vehicles(site, episode["route"]),
        dataset.static(site),
        lanes,
        exceptions,
    )
    # the logger's tables in the order `reconstruct.reconstruct` returns them
    replayed = (
        steps,
        vehicles.sort_values(["step_idx", "vehicle_id"]).reset_index(drop=True),
        events.sort_values("vehicle_id").reset_index(drop=True),
    )
    failed = []
    for name, replayed_table, released_table in zip(TABLES, replayed, released):
        row[f"{name}_rows"] = len(replayed_table)
        if len(replayed_table) != len(released_table):
            failed.append(f"{name}: {len(replayed_table)} rows, released {len(released_table)}")
            continue
        for comparison in reconstruct.compare(
            replayed_table.drop(columns="episode_id"),
            released_table[replayed_table.columns].drop(columns="episode_id"),
            name,
        ):
            # max_dev is NaN for non-numeric columns (NaN != NaN): count it as no deviation
            deviation = comparison["max_dev"] if comparison["max_dev"] == comparison["max_dev"] else 0.0
            if (
                comparison["null_mismatch"]
                or comparison["mismatches"]
                or deviation > reconstruct.TOLERANCE.get(comparison["column"], 0.0)
            ):
                failed.append(f"{name}.{comparison['column']}")
    return row | dict(result="identical" if not failed else "differs: " + ", ".join(failed))


def main() -> None:
    """Compare every replayed episode below the replays directory; write one CSV row per episode."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("replays", type=Path, help="directory that contains the replayed episode folders")
    parser.add_argument("out", type=Path, help="output CSV")
    args = parser.parse_args()
    args.root = dataset_root(args.root)
    dataset = Dataset(args.root)
    folders = sorted(path.parent for path in args.replays.rglob("episodes/episode-*/metadata.json"))
    result = pd.DataFrame([compare_episode(dataset, folder) for folder in folders])
    result.to_csv(args.out, index=False)
    identical = result.result == "identical"
    hashes_equal = result.net_equal.eq(True) & result.route_equal.eq(True)
    print(f"{len(result)} replayed episodes: {int(hashes_equal.sum())} with the recorded scenario hashes,")
    print(f"{int(identical.sum())} identical to the released records within their resolution")
    if not identical.all():
        print(result[~identical][["site", "arm", "route", "w", "result"]].to_string(index=False))


if __name__ == "__main__":
    main()
