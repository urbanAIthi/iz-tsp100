# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""One episode from the tables to an observation, a reward and the two masks.

    uv run python examples/quickstart.py [--root <dataset directory>] [--site atlanta/140] [--route 6611] [--w 0.5]

Loads one episode of a per-site RL policy, joins the three tables, rebuilds the observation of the policy and
checks that the released policy chooses the logged actions, then builds the learning view of the episode.
Expected for the default episode: all 1,800 actions reproduced (at most two near-ties differ in other episodes),
and `masks_max_red` equal to the logged mask at every decision.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iztsp.dataset import Dataset
from iztsp.learning import policy, state, view


def main():
    """Walk through one episode and print what each step gives (see the module docstring)."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("--site", default="atlanta/140")
    parser.add_argument("--route", type=int, default=6611)
    parser.add_argument("--w", type=float, default=0.5)
    args = parser.parse_args()
    dataset = Dataset(args.root)
    root = dataset.root

    # the site's released RL policy and one of its episodes
    checkpoint = pd.read_csv(root / "checkpoints" / "checkpoints.csv")
    checkpoint = checkpoint[checkpoint.site == args.site].iloc[0]
    episode = dataset.episodes(site=args.site, arm=checkpoint.arm, route=args.route, w=args.w).iloc[0]
    decisions, vehicles, crossings = (
        dataset.table(table_name, episode.episode) for table_name in ("decisions", "vehicles", "crossings")
    )
    print(
        f"episode {episode.episode}: {len(decisions)} decisions, {len(vehicles)} vehicle rows, "
        f"{len(crossings)} crossing records"
    )

    # the three tables share the keys (episode, step) and (episode, vehicle)
    in_region = vehicles.groupby("step").size().reindex(decisions.step, fill_value=0)
    outcome = vehicles.merge(crossings[["vehicle", "censor_reason"]], on="vehicle")
    print(f"vehicles in the region per decision: mean {in_region.mean():.1f}, max {in_region.max()}")
    print(f"vehicle rows of vehicles that completed their crossing: {(outcome.censor_reason == 0).mean():.1%}")

    # observation of the RL policy and its actions
    static = dataset.static(args.site)
    route_vehicles = dataset.route_vehicles(args.site, episode.route)
    movement = state.movement_state(static, len(decisions), state.vehicle_arrays(vehicles, route_vehicles, static))
    phase = state.phase_state(static, state.decision_arrays(decisions), movement, episode.max_green)
    observation = policy.sc_observation(static, movement, phase, episode.max_green)
    released_policy = policy.Policy.load(root / checkpoint.file)
    # action_mask is a bit field: bit i set = phase i feasible
    logged_mask = np.array(
        [
            [bool(bits >> phase_index & 1) for phase_index in range(released_policy.phases)]
            for bits in decisions.action_mask
        ]
    )
    reproduced = released_policy.act(observation, episode.w, logged_mask) == decisions.executed_action.to_numpy()
    print(
        f"observation {observation.shape}; released policy reproduces {reproduced.sum()} of {len(decisions)} "
        "logged actions"
    )

    # learning view of the episode: features, two-objective reward, both masks
    site_units = pd.read_parquet(root / "sites.parquet").set_index("site").loc[args.site]
    unit = {
        "scales": {
            "mean_delay_bus": [site_units.unit_lo_bus, site_units.unit_hi_bus],
            "mean_delay_nonbus": [site_units.unit_lo_car, site_units.unit_hi_car],
        },
        "guardrail": {"coefficient": site_units.unit_pen_coef, "scale": site_units.unit_pen_scale},
    }
    learning_view = view.episode_view(
        dataset, episode.to_dict(), unit, root / "networks" / f"{args.site.replace('/', '__')}.net.xml"
    )
    assert learning_view is not None, (
        "the view leaves this episode out (a logged action is infeasible under 10 / 120 s)"
    )
    print(
        f"view: movement {learning_view['movement'].shape}, phase {learning_view['phase'].shape}, "
        f"reward {learning_view['rewards'].shape}"
    )
    print(f"mean reward (bus, car): {learning_view['rewards'].mean(0).round(4).tolist()}")
    green_limits_differ = (learning_view["masks"] != logged_mask).any(1).sum()
    max_red_equal = (learning_view["masks_max_red"] == logged_mask).all()
    print(
        f"masks: green limits only differs from the logged mask at {green_limits_differ} decisions; "
        f"with maximum red equal: {max_red_equal}"
    )


if __name__ == "__main__":
    main()
