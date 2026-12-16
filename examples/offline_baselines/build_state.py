# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""State, action, feasible-action mask and two-objective reward of every decision of a site.

    uv run python build_state.py [--root <dataset directory>] <output dir> --sites atlanta/201 chicago/589 [--workers 4]

The state is the observation of the dataset's per-site RL policies (`iztsp.learning.policy.sc_observation`).
The reward is the logged two-objective reward (bus, car): normalized negative mean delay at the next
decision minus the shared tail penalty, clipped to [-600, 100]. Writes <output dir>/<city>__<id>.npz.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

RANGE = 250.0  # length of the observed region before the stop line (m)
T0, DT = 3600.0, 4.0  # time of decision 0 and time between decisions (s)
CHUNK = 20  # episodes read per table query
VEHICLE_COLUMNS = [
    "step",
    "mapped_lane",
    "link",
    "speed",
    "distance",
    "entry_time",
    "idle_co2",
    "schedule_dev",
    "eta_bus",
    "distance_bus",
]


def vehicle_arrays(vehicle_rows: pd.DataFrame, route_vehicles: pd.DataFrame, static: dict) -> dict:
    """Arrays of an episode's vehicle rows as `iztsp.learning.state.movement_state` and `rewards` read them.

    Args:
        vehicle_rows: the episode's vehicle rows (VEHICLE_COLUMNS, physical units).
        route_vehicles: the vehicles of the episode's (site, route).
        static: the intersection's static description.

    Returns:
        A dict of arrays, one entry per vehicle row (delay: time in the region beyond the free-flow time).
    """
    incoming = list(static["incoming_lanes"])
    # free-flow time of the region at the speed limit of the vehicle's mapped lane
    free_flow_time = np.array([RANGE / float(static["speed_limits"][lane_id]) for lane_id in incoming])[
        vehicle_rows.mapped_lane.to_numpy(np.int64)
    ]
    excess_time = T0 + DT * vehicle_rows.step.to_numpy() - vehicle_rows.entry_time.to_numpy() - free_flow_time
    vehicle_info = route_vehicles.set_index("vehicle").reindex(vehicle_rows.vehicle)
    return dict(
        step=vehicle_rows.step.to_numpy(np.int64),
        link=vehicle_rows.link.fillna(-1).to_numpy(np.int64),
        speed=vehicle_rows.speed.to_numpy(),
        distance=vehicle_rows.distance.to_numpy(),
        norm_delay=np.maximum(0.0, excess_time / (free_flow_time + 1e-6)),
        delay=np.maximum(0.0, excess_time),
        idle_co2=vehicle_rows.idle_co2.to_numpy(np.float64),
        is_bus=vehicle_info.is_bus.to_numpy(bool),
        vehicle_id=vehicle_rows.vehicle.to_numpy(),
        schedule_dev=vehicle_rows.schedule_dev.to_numpy(float),
        occupancy=vehicle_info.occupancy.to_numpy(float),
        eta_bus=vehicle_rows.eta_bus.to_numpy(float),
        distance_bus=vehicle_rows.distance_bus.to_numpy(float),
    )


def observation(static: dict, decision_rows: pd.DataFrame, vehicle_data: dict, max_green: float) -> np.ndarray:
    """Observation of the dataset's RL policies at every decision of an episode.

    Args:
        static: the intersection's static description.
        decision_rows: the episode's decision rows (physical units).
        vehicle_data: `vehicle_arrays` of the episode.
        max_green: the episode's maximum green (s).

    Returns:
        [decisions, state_dim] float array (`iztsp.learning.policy.sc_observation`).
    """
    from iztsp.learning import policy, state

    movement = state.movement_state(static, len(decision_rows), vehicle_data)
    # the decision columns state.phase_state reads, under the logger's names
    decision_data = dict(
        previous_phase=decision_rows.previous_phase.to_numpy(),
        time_in_phase_s=decision_rows.time_in_phase.to_numpy(),
        min_green_satisfied=decision_rows.min_green_satisfied.to_numpy(),
        max_green_remaining_s=decision_rows.max_green_remaining.to_numpy(),
        phase_last_seen_s=np.stack(decision_rows.phase_last_seen.to_numpy()),
    )
    return policy.sc_observation(
        static, movement, state.phase_state(static, decision_data, movement, max_green), max_green
    )


def tail_mean(group: np.ndarray, value: np.ndarray, size: int, alpha: float = 0.1) -> np.ndarray:
    """Mean of the largest `alpha` share (at least one value) of `value` within each group.

    Args:
        group: group index of every value (0 <= group < size).
        value: the values.
        size: number of groups.
        alpha: share of the largest values that are averaged.

    Returns:
        [size] array; 0 for groups without values.
    """
    # sort by group, largest value first, and rank the values within their group
    order = np.lexsort((-value, group))
    sorted_group, sorted_value = group[order], value[order]
    group_size = np.bincount(sorted_group, minlength=size)
    group_start = np.r_[0, np.cumsum(group_size)[:-1]]
    rank_in_group = np.arange(len(sorted_group)) - group_start[sorted_group]
    in_top = rank_in_group < np.maximum(np.ceil(alpha * group_size[sorted_group]), 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nan_to_num(
            np.bincount(sorted_group[in_top], sorted_value[in_top], size)
            / np.bincount(sorted_group[in_top], minlength=size)
        )


def rewards(episode, num_steps: int, vehicle_data: dict) -> np.ndarray:
    """Two-objective reward of every decision of one episode.

    Args:
        episode: the episode's row of episodes.parquet (normalization, penalty and last-decision values).
        num_steps: number of decisions.
        vehicle_data: `vehicle_arrays` of the episode.

    Returns:
        [num_steps, 2] array (bus, car).
    """
    step, delay, is_bus = vehicle_data["step"], vehicle_data["delay"], vehicle_data["is_bus"]
    # raw objectives per decision: negative mean delay of the buses / cars in the region
    raw_reward = np.zeros((num_steps, 2))
    for column, selected in ((0, is_bus), (1, ~is_bus)):
        with np.errstate(invalid="ignore", divide="ignore"):
            raw_reward[:, column] = -np.nan_to_num(
                np.bincount(step[selected], delay[selected], num_steps)
                / np.bincount(step[selected], minlength=num_steps)
            )
    tail = tail_mean(step[~is_bus], delay[~is_bus], num_steps)
    # the reward of a decision is measured at the next one; the last uses the logged values after the window
    raw_reward = np.vstack([raw_reward[1:], [episode.raw_last_bus, episode.raw_last_car]])
    tail = np.r_[tail[1:], episode.tail_last]
    norm_lo = np.array([episode.norm_lo_bus, episode.norm_lo_car])
    norm_hi = np.array([episode.norm_hi_bus, episode.norm_hi_car])
    penalty = episode.pen_coef * np.maximum(0.0, tail - episode.pen_threshold) / episode.pen_scale
    return np.clip((raw_reward - norm_lo) / (norm_hi - norm_lo) - penalty[:, None], -600.0, 100.0)


def mask_bits(mask_codes: np.ndarray, num_phases: int) -> np.ndarray:
    """Unpack action_mask bit fields (bit i: phase i feasible) to a [decisions, num_phases] boolean array."""
    return ((mask_codes.astype(np.int64)[:, None] >> np.arange(num_phases)) & 1).astype(bool)


def build_site(root: str, site: str, out: str) -> str:
    """Build and save the state file of one site.

    Args:
        root: dataset directory.
        site: intersection as city/id.
        out: output directory.

    Returns:
        Path of the written <city>__<id>.npz (arrays state, action, mask, reward_vector, episode, step, w_logged and
        a JSON `meta`).
    """
    from iztsp.dataset import Dataset

    dataset = Dataset(root)
    static = dataset.static(site)
    num_phases = len(static["green_phase_ids"])
    episodes = dataset.episodes(site=site).sort_values("episode").reset_index(drop=True)
    num_steps = int(episodes.decisions_rows.iloc[0])
    assert (episodes.decisions_rows == num_steps).all()
    route_vehicles = {
        route: rows
        for route, rows in pd.read_parquet(
            Path(root) / "route_vehicles.parquet", filters=[("site", "=", site)]
        ).groupby("route")
    }
    parts = {name: [] for name in ("state", "action", "mask", "reward_vector")}
    for chunk_start in range(0, len(episodes), CHUNK):
        chunk = episodes.iloc[chunk_start : chunk_start + CHUNK]
        chunk_decisions = dataset.table("decisions", chunk.episode.to_numpy())
        chunk_vehicles = dataset.table("vehicles", chunk.episode.to_numpy(), columns=VEHICLE_COLUMNS)
        episode: Any
        for episode in chunk.itertuples():
            decision_rows = chunk_decisions[chunk_decisions.episode == episode.episode]
            assert (decision_rows.step.to_numpy() == np.arange(num_steps)).all()
            vehicle_data = vehicle_arrays(
                chunk_vehicles[chunk_vehicles.episode == episode.episode], route_vehicles[episode.route], static
            )
            parts["state"].append(observation(static, decision_rows, vehicle_data, float(episode.max_green)))
            parts["action"].append(decision_rows.executed_action.to_numpy(np.int8))
            parts["mask"].append(mask_bits(decision_rows.action_mask.to_numpy(), num_phases))
            parts["reward_vector"].append(rewards(episode, num_steps, vehicle_data).astype(np.float32))
    arrays = {name: np.concatenate(pieces) for name, pieces in parts.items()}
    arrays["episode"] = np.repeat(episodes.episode.to_numpy(np.int32), num_steps)
    arrays["step"] = np.tile(np.arange(num_steps, dtype=np.int16), len(episodes))
    arrays["w_logged"] = np.repeat(episodes.w.to_numpy(np.float32), num_steps)
    meta = dict(
        site=site,
        steps=num_steps,
        phases=num_phases,
        state_dim=int(arrays["state"].shape[1]),
        episodes=episodes[["episode", "arm", "route", "w"]].to_dict("list"),
    )
    path = Path(out) / f"{site.replace('/', '__')}.npz"
    contents: dict[str, Any] = {"meta": np.array(json.dumps(meta))} | arrays
    np.savez(path, **contents)
    return str(path)


def main() -> None:
    """Build the state files of the given sites in parallel; prints each written path."""
    from iztsp.paths import dataset_root

    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)")
    parser.add_argument("out")
    parser.add_argument("--sites", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.root = dataset_root(args.root)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        # pool.map takes one iterable per argument: roots, sites, output directories
        for path in pool.map(build_site, *zip(*[(args.root, site, args.out) for site in args.sites], strict=True)):
            print(path, flush=True)


if __name__ == "__main__":
    main()
