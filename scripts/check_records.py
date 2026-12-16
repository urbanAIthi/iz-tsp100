# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Integrity and coverage checks of the released records, one row per episode.

Decisions: 1,800 rows 4 s apart, executed action inside the mask, no empty mask. Crossings: no vehicle twice, no
exit before entry, outcome counts by vehicle class. Coverage: decisions with more than one feasible phase, switches
at these decisions, entropy of the chosen phase and the longest red. The index is checked for one network and one
route file per (intersection, route) over all arms.

    uv run python scripts/check_records.py out_dir --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iztsp.dataset import Dataset
from iztsp.paths import dataset_root

TELEPORTED = (2, 3)  # crossings.censor_reason codes of teleported vehicles


def site_rows(job: tuple[Path, str]) -> list[dict]:
    """Integrity and coverage checks of all episodes of one site.

    Args:
        job: (dataset root, site as city/id).

    Returns:
        One dict per episode: counts of the integrity checks, the coverage measures and the crossing outcomes per
        vehicle class.
    """
    root, site = job
    dataset = Dataset(root)
    episodes = dataset.episodes(site=site).sort_values("episode")
    num_phases = len(dataset.static(site)["green_phase_ids"])
    decisions = dataset.table("decisions", episodes.episode.to_numpy())
    crossings = dataset.table("crossings", episodes.episode.to_numpy())
    rows = []
    episode: Any
    for episode in episodes.itertuples():
        episode_decisions = decisions[decisions.episode == episode.episode]
        episode_crossings = crossings[crossings.episode == episode.episode]
        route_vehicles = dataset.route_vehicles(site, episode.route).set_index("vehicle")
        observed_vehicles = dataset.table("vehicles", episode.episode, columns=["step"]).vehicle.unique()
        action = episode_decisions.executed_action.to_numpy()
        mask = np.array(
            [[bool(bits >> phase & 1) for phase in range(num_phases)] for bits in episode_decisions.action_mask]
        )
        has_choice = mask.sum(1) > 1  # more than one feasible phase
        is_switch = action != episode_decisions.current_phase.to_numpy()
        # entropy of the phase chosen at decisions with a choice
        chosen_count = np.bincount(action[has_choice], minlength=num_phases)
        share = chosen_count[chosen_count > 0] / max(1, chosen_count.sum())
        # vehicle class by the dataset's rule: a bus only if it has vehicle rows
        is_bus = (
            route_vehicles.is_bus.reindex(episode_crossings.vehicle).to_numpy()
            & episode_crossings.vehicle.isin(observed_vehicles).to_numpy()
        )
        reason = episode_crossings.censor_reason.to_numpy()
        rows.append(
            dict(
                episode=episode.episode,
                site=site,
                arm=episode.arm,
                route=episode.route,
                w=episode.w,
                decisions=len(episode_decisions),
                steps_regular=bool((episode_decisions.step.to_numpy() == np.arange(len(episode_decisions))).all()),
                action_outside_mask=int((~mask[np.arange(len(episode_decisions)), action]).sum()),
                mask_empty=int((~mask.any(1)).sum()),
                switches=int(is_switch.sum()),
                free_decisions=int(has_choice.sum()),
                free_switches=int((is_switch & has_choice).sum()),
                entropy_bits=float(-(share * np.log2(share)).sum()) if len(share) else 0.0,
                max_red_s=float(max(max(ages) for ages in episode_decisions.phase_last_seen)),
                crossings=len(episode_crossings),
                duplicate_vehicles=int(episode_crossings.vehicle.duplicated().sum()),
                exit_before_entry=int((episode_crossings.exit_time < episode_crossings.entry_time).sum()),
                car_completed=int(((reason == 0) & ~is_bus).sum()),
                bus_completed=int(((reason == 0) & is_bus).sum()),
                car_censored_episode_end=int(((reason == 1) & ~is_bus).sum()),
                bus_censored_episode_end=int(((reason == 1) & is_bus).sum()),
                car_censored_teleported=int((np.isin(reason, TELEPORTED) & ~is_bus).sum()),
                bus_censored_teleported=int((np.isin(reason, TELEPORTED) & is_bus).sum()),
            )
        )
    return rows


def main() -> None:
    """Check the selected sites in parallel; write record_checks.csv.gz and record_checks_summary.csv."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--sites", nargs="+", default=None, help="intersections as city/id (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.root = dataset_root(args.root)
    index = Dataset(args.root).index
    sites = args.sites or sorted(index.site.unique())
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [
            row for site_result in pool.map(site_rows, [(args.root, site) for site in sites]) for row in site_result
        ]
    result = pd.DataFrame(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out / "record_checks.csv.gz", index=False)
    # every arm of an (intersection, route) must have run on the same network and route file
    pairs = index[index.site.isin(sites)].groupby(["site", "route"])
    hashes = pairs.agg(arms=("arm", "nunique"), networks=("net_sha256", "nunique"), routes=("route_sha256", "nunique"))
    summary = {
        "episodes": len(result),
        "episodes with 1,800 regular decisions": int(((result.decisions == 1800) & result.steps_regular).sum()),
        "executed actions outside the mask": int(result.action_outside_mask.sum()),
        "empty masks": int(result.mask_empty.sum()),
        "vehicles twice in a crossing table": int(result.duplicate_vehicles.sum()),
        "exits before entry": int(result.exit_before_entry.sum()),
        "(intersection, route) pairs": len(hashes),
        "pairs with one route file and one network over all arms": int(
            ((hashes.networks == 1) & (hashes.routes == 1)).sum()
        ),
    }
    pd.Series(summary).to_csv(args.out / "record_checks_summary.csv", header=["value"])
    for name, value in summary.items():
        print(f"{value:>10,}  {name}")


if __name__ == "__main__":
    main()
