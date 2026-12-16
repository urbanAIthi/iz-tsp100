# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Run the released policies on the logged states of their own episodes and compare with the logged actions.

For every policy file and every episode it produced on the chosen routes, the observation is rebuilt from the
tables, the greedy action under the logged mask is computed and compared with the executed action. Where they
differ, the score gap between the two actions is reported (differences are ties at float32 precision).

    uv run python scripts/check_policies.py out_dir --routes 6611 --workers 8
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from iztsp.dataset import Dataset
from iztsp.learning import policy, state
from iztsp.paths import dataset_root


def check(job: tuple[Path, dict, list[int]]) -> tuple[dict, list[dict]]:
    """Replay one released policy on the logged states of its own episodes.

    Args:
        job: (dataset root, the policy's row of checkpoints.csv, routes to check).

    Returns:
        (summary, ties): summary counts the episodes, decisions and decisions whose greedy action differs from the
        executed one; ties lists each such decision with the score gap between the chosen and the logged action.
    """
    root, entry, routes = job
    dataset = Dataset(root)
    static = dataset.static(entry["site"])
    released_policy = policy.Policy.load(root / entry["file"])
    episodes = dataset.episodes(site=entry["site"], arm=entry["arm"], route=routes)
    num_decisions = differing = 0
    ties = []
    episode: Any
    for episode in episodes.itertuples():
        decision_rows, vehicle_rows = (
            dataset.table(table_name, episode.episode) for table_name in ("decisions", "vehicles")
        )
        # rebuild the policy's observation from the tables, as the offline view does
        vehicle_data = state.vehicle_arrays(vehicle_rows, dataset.route_vehicles(episode.site, episode.route), static)
        movement = state.movement_state(static, len(decision_rows), vehicle_data)
        phase = state.phase_state(static, state.decision_arrays(decision_rows), movement, episode.max_green)
        observation = policy.sc_observation(static, movement, phase, episode.max_green)
        # greedy action under the logged mask (bit i of action_mask: phase i feasible)
        mask = np.array(
            [
                [bool(bits >> phase_index & 1) for phase_index in range(released_policy.phases)]
                for bits in decision_rows.action_mask
            ]
        )
        scores = np.where(mask, released_policy.scores(observation, episode.w), -np.inf)
        chosen, logged = scores.argmax(1), decision_rows.executed_action.to_numpy()
        num_decisions += len(decision_rows)
        for step in np.flatnonzero(chosen != logged):
            differing += 1
            gap = float(scores[step, chosen[step]] - scores[step, logged[step]])
            ties.append(
                dict(site=episode.site, seed=entry["seed"], route=episode.route, w=episode.w, step=int(step),
                     chosen=int(chosen[step]), logged=int(logged[step]), gap=gap,
                     relative_gap=gap / abs(float(scores[step, chosen[step]])))
            )  # fmt: skip
    summary = dict(site=entry["site"], seed=entry["seed"], episodes=len(episodes))
    return summary | dict(decisions=num_decisions, differing=differing), ties


def main() -> None:
    """Check the selected policies in parallel and write policy_actions.csv and policy_action_ties.csv."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--routes", nargs="+", type=int, default=[6611])
    parser.add_argument("--sites", nargs="+", default=None, help="intersections as city/id (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.root = dataset_root(args.root)
    checkpoints = pd.read_csv(args.root / "checkpoints" / "checkpoints.csv")
    if args.sites:
        checkpoints = checkpoints[checkpoints.site.isin(args.sites)]
    jobs = [(args.root, entry, args.routes) for entry in checkpoints.to_dict("records")]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(check, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([result[0] for result in results])
    ties = pd.DataFrame([tie for result in results for tie in result[1]])
    summary.to_csv(args.out / "policy_actions.csv", index=False)
    ties.to_csv(args.out / "policy_action_ties.csv", index=False)
    total, differing = int(summary.decisions.sum()), int(summary.differing.sum())
    print(f"{total - differing} of {total} logged actions reproduced")
    if len(ties):
        print(f"largest score gap {ties.gap.max():.3g} (relative {ties.relative_gap.abs().max():.3g})")


if __name__ == "__main__":
    main()
