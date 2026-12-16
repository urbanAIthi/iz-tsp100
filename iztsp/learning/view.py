# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Learning view: per-decision movement / phase state under the view's green limits (10 / 120 s), masks, actions,
two-objective rewards in the per-site reward units, written as memory-mappable arrays.

The traffic features are `state.movement_state`; the four timing features and the mask are re-expressed for a
controller with green limits of 10 / 120 s and 3 s of yellow (fixed time and rule-based TSP from the displayed program,
the phase-selecting controllers from their logged clocks); an episode whose logged action is infeasible under these
limits is left out.

Two masks are written. `action_masks` follows from the green limits alone. `action_masks_max_red` adds the 300 s
maximum-red rule of the RL policies, max pressure and the MP-TSP setpoints: at a decision with a choice, a phase that
has been red that long is the only feasible one. A controller that acts on `action_masks` has to apply the rule itself.

    uv run python -m iztsp.learning.view <output dir> [--root <dataset>] [--sites ...] [--workers N]

Array shapes: T decisions of an episode, M movements, P phases.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ..dataset.schema import DT, T0
from . import state
from .reward import objectives, rewards

# green limits and yellow time of the view's controller, and the simulation step (s)
MIN_GREEN, MAX_GREEN, YELLOW, STEP = 10.0, 120.0, 3.0, 0.5
MAX_RED = 300.0  # s, the maximum-red rule of action_masks_max_red
PROGRAM_ARMS = ("fixed_ts", "tsp")  # follow the static program (displayed-state clocks)
P = 6  # action width of the cache: phase arrays are padded to 6 phases


def basic_mask(num_phases, current_phase, in_transition, time_in_phase, green_time):
    """Feasible phases under the view's green limits (MIN_GREEN, MAX_GREEN, YELLOW).

    Args:
        num_phases: number of green phases.
        current_phase: index of the current (or upcoming, during a transition) green phase.
        in_transition: the signal shows a yellow / all-red transition.
        time_in_phase: seconds since the phase started, its preceding yellow included.
        green_time: seconds the phase has been green.

    Returns:
        [num_phases] bool: only the current phase during a transition or before minimum green; every other phase
        once maximum green is reached (if there is another); else every phase.
    """
    mask = np.zeros(num_phases, bool)
    if in_transition or time_in_phase < YELLOW + MIN_GREEN:
        mask[current_phase] = True
    elif green_time >= MAX_GREEN - 1e-9 and num_phases > 1:
        mask[:] = True
        mask[current_phase] = False
    else:
        mask[:] = True
    return mask


def max_red_mask(mask: np.ndarray, current_phase: int, red_seconds) -> np.ndarray:
    """Apply the maximum-red rule to a mask.

    With more than one feasible phase, a phase that has been red for MAX_RED or longer is the only feasible one (the
    longest red if several are due, the lowest index among equal ones).

    Args:
        mask: [phases] bool, feasible phases under the green limits.
        current_phase: index of the current phase (never due).
        red_seconds: [phases] seconds since each phase was last served (`phase_last_seen`).

    Returns:
        [phases] bool, `mask` itself if no phase is due.
    """
    if mask.sum() <= 1:
        return mask
    red_time = np.asarray(red_seconds, float).copy()
    red_time[current_phase] = -1.0
    due_phases = np.flatnonzero((red_time >= MAX_RED) & mask)
    if not due_phases.size:
        return mask
    forced = np.zeros_like(mask)
    forced[due_phases[np.argmax(red_time[due_phases])]] = True
    return forced


def program_state(net: Path, time_s: float):
    """State of the fixed-time program of the controlled signal TL at a time.

    Args:
        net: the SUMO network file.
        time_s: simulation time in seconds.

    Returns:
        (signal state shown, seconds it has been shown, signal state of the next program phase).
    """
    program = ET.parse(net).getroot().find("tlLogic[@id='TL']")
    assert program is not None, net
    phases = [(float(phase.attrib["duration"]), phase.attrib["state"]) for phase in program]
    # position within the cycle; the program starts one step before time 0
    position = (time_s - STEP) % sum(duration for duration, _ in phases)
    for i, (duration, signal_state) in enumerate(phases):
        if position < duration:
            return signal_state, position, phases[(i + 1) % len(phases)][1]
        position -= duration
    raise AssertionError


def align(decisions: pd.DataFrame, episode: dict, static: dict, net: Path):
    """Re-express the timing of every decision for the view's controller (green limits 10 / 120 s, 3 s yellow).

    Controllers that follow the static program (PROGRAM_ARMS) are timed from the displayed signal state: the first
    displayed state from the program's position at the start, later ones from the logged clock. Phase-selecting
    controllers keep their logged current phase and clock; after their first switch, the green time is the clock
    minus the logged yellow.

    Args:
        decisions: the episode's decision rows (physical units).
        episode: the episode's row of the episode index (arm, yellow).
        static: the intersection's static description (`Dataset.static`).
        net: the SUMO network file of the intersection (for the fixed-time program).

    Returns:
        (timing, masks): timing is a dict of [T] arrays: `selected` (the phase id active at the decision), `clock`
        (seconds since the phase started, yellow included), `sat` (minimum green satisfied) and `rem` (seconds of
        maximum green remaining); masks is [T, phases] bool (`basic_mask`).
    """
    green_states = static["phase_states"][: len(static["green_phase_ids"])]
    num_phases = len(green_states)
    follows_program = episode["arm"] in PROGRAM_ARMS
    clock_lag = float(episode["yellow"]) - STEP  # the logged clock counts the yellow before the green
    start_time = T0
    start_state, start_age, start_next_state = program_state(net, start_time)
    selected_out, clock_out, satisfied_out, remaining_out, masks = [], [], [], [], []
    showing_start_state, before_first_switch, previous_clock = True, True, None
    transition_flags = decisions[["is_yellow", "is_red", "is_red_yellow", "next_phase_is_red"]].to_numpy(bool)
    row: Any
    for i, row in enumerate(decisions.itertuples(index=False)):
        signal_state = row.signal_state
        is_yellow = "y" in signal_state.lower()
        clock = float(row.time_in_phase)
        in_transition = transition_flags[i].any()
        if follows_program:
            if signal_state != start_state:
                showing_start_state = False
            # how long the displayed state has been shown (4 s between decisions)
            age = start_age + DT * i if showing_start_state else clock
            if signal_state in green_states:
                current = green_states.index(signal_state)
                clock, green_time = age + YELLOW, age + STEP
            else:
                # a transition: the phase is the upcoming green
                assert is_yellow
                current = green_states.index(start_next_state) if i == 0 else int(row.current_phase)
                clock, green_time = age, 0.0
            in_transition = is_yellow
        else:
            current = int(row.current_phase)
            if previous_clock is not None and clock < previous_clock:
                before_first_switch = False
            # the initial phase starts without a yellow
            green_time = clock if before_first_switch else max(0.0, clock - clock_lag)
        previous_clock = float(row.time_in_phase)
        masks.append(basic_mask(num_phases, current, in_transition, clock, green_time))
        selected_out.append(current)
        clock_out.append(clock)
        satisfied_out.append(clock >= MIN_GREEN + YELLOW)
        remaining_out.append(max(0.0, MAX_GREEN - green_time))
    selected = np.asarray(selected_out) if follows_program else decisions.previous_phase.to_numpy()
    return dict(
        selected=selected,
        clock=np.asarray(clock_out),
        sat=np.asarray(satisfied_out),
        rem=np.asarray(remaining_out),
    ), np.stack(masks)


def episode_view(dataset, episode: dict, unit: dict, net: Path):
    """The learning view of one episode.

    Args:
        dataset: the `Dataset`.
        episode: the episode's row of the episode index, as a dict with its key in "episode".
        unit: the site's reward units (see `reward.rewards`).
        net: the SUMO network file of the intersection.

    Returns:
        None if a logged action is infeasible under the view's limits, else a dict: movement [T, M, 15] and phase
        [T, P, 7] features (timing re-expressed by `align`), masks and masks_max_red [T, P] bool, actions [T],
        rewards [T, 2] float32, switch_hold [T] int8 (1 switch, 0 hold, -1 no choice) and incidence [P, M].
    """
    static = dataset.static(episode["site"])
    decisions = dataset.table("decisions", episode["episode"])
    vehicles = dataset.table("vehicles", episode["episode"])
    route_vehicles = dataset.route_vehicles(episode["site"], episode["route"])
    num_steps = len(decisions)
    vehicle_data = state.vehicle_arrays(vehicles, route_vehicles, static)
    movement = state.movement_state(static, num_steps, vehicle_data)
    timing, masks = align(decisions, episode, static, net)
    actions = decisions.executed_action.to_numpy(np.int64)
    if not masks[np.arange(num_steps), actions].all():
        return None
    phase = state.phase_state(static, state.decision_arrays(decisions), movement, float(episode["max_green"]))
    # replace the logged timing features (0, 2, 3, 4) by the re-expressed ones of the active phase
    phase_ids = [int(p) for p in static["phase_ids"]]
    phase[:, :, [0, 2, 3, 4]] = 0.0
    active_index = np.array([phase_ids.index(int(phase_id)) for phase_id in timing["selected"]])
    phase[np.arange(num_steps), active_index, 0] = 1.0
    phase[np.arange(num_steps), active_index, 2] = timing["clock"] / MAX_GREEN
    phase[np.arange(num_steps), active_index, 3] = timing["sat"].astype(np.float32)
    phase[np.arange(num_steps), active_index, 4] = timing["rem"] / MAX_GREEN
    raw, reward_tail = objectives(vehicle_data, num_steps, episode)
    reward = rewards(episode, raw, reward_tail, unit)
    current = active_index
    red_seconds = decisions.phase_last_seen.to_list()
    masks_max_red = np.stack(
        [max_red_mask(mask, phase, seconds) for mask, phase, seconds in zip(masks, current, red_seconds)]
    )
    # decisions with a choice that includes holding the current phase: 1 if the controller switched, 0 if it held
    has_choice = masks[np.arange(num_steps), current] & (masks.sum(1) > 1)
    switch_hold = np.full(num_steps, -1, np.int8)
    switch_hold[has_choice] = (actions[has_choice] != current[has_choice]).astype(np.int8)
    return dict(
        movement=movement,
        phase=phase,
        masks=masks,
        masks_max_red=masks_max_red,
        actions=actions,
        rewards=reward,
        switch_hold=switch_hold,
        incidence=state.incidence(static),
    )


# ---------------------------------------------------------------- array writer
DYNAMIC = [0, 1, 2, 3, 4, 7, 8, 9, 10, 11]  # movement features stored per decision
STATIC = [5, 6]  # movement features constant over an episode, stored once per movement


def source_name(arm: str, w: float) -> str:
    """The view's source label of an episode (as in the released index), e.g. "baseline_tsp_wb0p5", "mp_tsp_wb0p5".

    Args:
        arm: controller arm of the episode.
        w: bus weight the controller acted for (used for the RL arms).
    """
    baseline_names = {
        "fixed_ts": "baseline_fixed_ts_wb0p5",
        "tsp": "baseline_tsp_wb0p5",
        "max_pressure": "baseline_max_pressure_wb0p5",
        "mp_tsp_orig": "baseline_mp_tsp_original",
    }
    if arm in baseline_names:
        return baseline_names[arm]
    if arm.startswith("mp_tsp_sp"):
        return "mp_tsp_wb" + arm.removeprefix("mp_tsp_sp")
    return f"{arm}_wb{w:.1f}".replace(".", "p")


_DATASETS = {}


def _dataset(root):
    """One Dataset per worker process."""
    from ..dataset.load import Dataset

    if root not in _DATASETS:
        _DATASETS[root] = Dataset(root)
    return _DATASETS[root]


def _feasible(job):
    """Worker: (root, episode key) -> (episode key, whether every logged action is feasible under the view's
    limits)."""
    root, episode_key = job
    dataset = _dataset(root)
    episode = dataset.index.set_index("episode").loc[episode_key].to_dict() | {"episode": episode_key}
    decisions = dataset.table("decisions", episode_key)
    _, masks = align(
        decisions,
        episode,
        dataset.static(episode["site"]),
        Path(root) / "networks" / f"{episode['site'].replace('/', '__')}.net.xml",
    )
    return episode_key, bool(masks[np.arange(len(decisions)), decisions.executed_action.to_numpy(np.int64)].all())


def _fill(job):
    """Worker: write the view of a chunk of episodes into the memory-mapped arrays created by `build`.

    Args:
        job: (root, out, rows, units): dataset directory, output directory, episode rows with their array offsets
            (step_offset, movement_offset, incidence_offset, static_offset), reward units per site.

    Returns:
        The number of episodes written.
    """
    root, out, rows, units = job
    dataset = _dataset(root)
    arrays = {
        name: np.load(Path(out) / f"{name}.npy", mmap_mode="r+")
        for name in (
            "movement_features",
            "movement_static",
            "movement_mask",
            "phase_features",
            "phase_mask",
            "action_masks",
            "action_masks_max_red",
            "actions",
            "rewards",
            "switch_hold",
            "phase_to_movement",
        )
    }
    for row in rows:
        episode = dataset.index.set_index("episode").loc[row["episode"]].to_dict() | {"episode": row["episode"]}
        view = episode_view(
            dataset,
            episode,
            units[episode["site"]],
            Path(root) / "networks" / f"{episode['site'].replace('/', '__')}.net.xml",
        )
        assert view is not None, row["episode"]  # only feasible episodes are in the view
        num_steps, num_movements, num_phases = (
            view["movement"].shape[0],
            view["movement"].shape[1],
            view["phase"].shape[1],
        )
        step_offset, movement_offset, incidence_offset, static_offset = (
            row["step_offset"],
            row["movement_offset"],
            row["incidence_offset"],
            row["static_offset"],
        )
        # movement arrays: one row per (decision, movement); phase arrays: one row per decision, padded to P phases
        arrays["movement_features"][movement_offset : movement_offset + num_steps * num_movements] = view["movement"][
            :, :, DYNAMIC
        ].reshape(num_steps * num_movements, -1)
        arrays["movement_static"][static_offset : static_offset + num_movements] = view["movement"][0][:, STATIC]
        arrays["movement_mask"][movement_offset : movement_offset + num_steps * num_movements] = True
        arrays["phase_features"][step_offset : step_offset + num_steps, :num_phases] = view["phase"]
        arrays["phase_mask"][step_offset : step_offset + num_steps, :num_phases] = True
        arrays["action_masks"][step_offset : step_offset + num_steps, :num_phases] = view["masks"]
        arrays["action_masks_max_red"][step_offset : step_offset + num_steps, :num_phases] = view["masks_max_red"]
        arrays["actions"][step_offset : step_offset + num_steps] = view["actions"]
        arrays["rewards"][step_offset : step_offset + num_steps] = view["rewards"]
        arrays["switch_hold"][step_offset : step_offset + num_steps] = view["switch_hold"]
        incidence = np.zeros((P, num_movements), np.float32)
        incidence[:num_phases] = view["incidence"]
        arrays["phase_to_movement"][incidence_offset : incidence_offset + P * num_movements] = incidence.reshape(-1)
    for array in arrays.values():
        array.flush()
    return len(rows)


def build(root: Path, out: Path, workers: int = 4, sites=None) -> pd.DataFrame:
    """Write the learning view of the training episodes (routes 6611-6630).

    The output directory gets memory-mappable .npy arrays (episodes concatenated; see `_fill`), episodes.parquet
    (the episode index with each episode's offsets into the arrays, split and source), cache_meta.json, and
    excluded_episodes.csv, the episodes left out because a logged action is infeasible under 10 / 120 s.

    Args:
        root: the dataset directory.
        out: the output directory.
        workers: worker processes.
        sites: intersections as "city/id" (default: all).

    Returns:
        The index of the episodes in the view.
    """
    from concurrent.futures import ProcessPoolExecutor

    from ..dataset.load import Dataset

    dataset = Dataset(root)
    index = dataset.index if sites is None else dataset.index[dataset.index.site.isin(sites)]
    with ProcessPoolExecutor(workers) as executor:
        feasible = dict(executor.map(_feasible, [(root, key) for key in index.episode], chunksize=64))
    episodes = index[index.episode.map(feasible)].copy()
    out.mkdir(parents=True, exist_ok=True)
    index[~index.episode.map(feasible)][["episode", "site", "arm", "route"]].to_csv(
        out / "excluded_episodes.csv", index=False
    )
    # offsets of every episode into the concatenated arrays
    movement_count = {site: len(dataset.static(site)["movement_ids"]) for site in episodes.site.unique()}
    episodes["movements"] = episodes.site.map(movement_count)
    episodes["length"] = 1800
    episodes["step_offset"] = np.r_[0, np.cumsum(episodes.length)[:-1]]
    episodes["movement_offset"] = np.r_[0, np.cumsum(episodes.length * episodes.movements)[:-1]]
    episodes["incidence_offset"] = np.r_[0, np.cumsum(P * episodes.movements)[:-1]]
    episodes["static_offset"] = np.r_[0, np.cumsum(episodes.movements)[:-1]]
    split = pd.read_parquet(Path(root) / "view_splits.parquet").set_index(["site", "route"]).split
    episodes["split"] = [split[(site, route)] for site, route in zip(episodes.site, episodes.route)]
    episodes["source"] = [source_name(arm, w) for arm, w in zip(episodes.arm, episodes.w)]
    total_steps, total_movement_rows = (
        int(episodes.length.sum()),
        int((episodes.length * episodes.movements).sum()),
    )
    shapes = {
        "movement_features": ((total_movement_rows, len(DYNAMIC)), np.float32),
        "movement_static": ((int(episodes.movements.sum()), len(STATIC)), np.float32),
        "movement_mask": ((total_movement_rows,), bool),
        "phase_features": ((total_steps, P, len(state.PHASE_FEATURES)), np.float32),
        "phase_mask": ((total_steps, P), bool),
        "action_masks": ((total_steps, P), bool),
        "action_masks_max_red": ((total_steps, P), bool),
        "actions": ((total_steps,), np.int8),
        "rewards": ((total_steps, 2), np.float32),
        "switch_hold": ((total_steps,), np.int8),
        "phase_to_movement": ((int((P * episodes.movements).sum()),), np.float32),
    }
    for name, (shape, dtype) in shapes.items():
        np.lib.format.open_memmap(out / f"{name}.npy", mode="w+", dtype=dtype, shape=shape).flush()
    site_table = pd.read_parquet(Path(root) / "sites.parquet").set_index("site")
    units = {
        site: {
            "scales": {
                "mean_delay_bus": [row.unit_lo_bus, row.unit_hi_bus],
                "mean_delay_nonbus": [row.unit_lo_car, row.unit_hi_car],
            },
            "guardrail": {"coefficient": row.unit_pen_coef, "scale": row.unit_pen_scale},
        }
        for site, row in site_table.iterrows()
    }
    records = episodes.to_dict("records")
    chunks = [records[i : i + 50] for i in range(0, len(records), 50)]
    with ProcessPoolExecutor(workers) as executor:
        list(executor.map(_fill, [(root, out, chunk, units) for chunk in chunks]))
    episodes.drop(
        columns=[
            column
            for column in episodes.columns
            if column.endswith(("_start", "_rows")) or column.startswith(("sumo_", "Bus_", "Car_", "Overall_"))
        ]
    ).to_parquet(out / "episodes.parquet", index=False)
    meta = {
        "movement_feature_names": state.MOVEMENT_FEATURES,
        "phase_feature_names": state.PHASE_FEATURES,
        "action_dim": P,
        "episodes": len(episodes),
        "steps": total_steps,
        "layout": {
            "name": "compact",
            "version": 1,
            "dynamic_movement_features": DYNAMIC,
            "static_movement_features": STATIC,
            "zero_movement_features": [12, 13, 14],
        },
        "green_limits_s": [MIN_GREEN, MAX_GREEN],
        "yellow_s": YELLOW,
    }
    (out / "cache_meta.json").write_text(json.dumps(meta, indent=1))
    return episodes


if __name__ == "__main__":
    import argparse

    from ..paths import dataset_root

    parser = argparse.ArgumentParser(description="Build the learning view.")
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument(
        "--root", type=Path, default=None, help="dataset directory (default: IZTSP_ROOT, data/iz_tsp100)"
    )
    parser.add_argument("--sites", nargs="+", default=None, help="intersections as city/id (default: all)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    print(len(build(dataset_root(args.root), args.out, args.workers, args.sites)), "episodes in the view")
