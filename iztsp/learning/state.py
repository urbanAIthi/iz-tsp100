# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Movement / phase state of every decision of an episode, computed from the tables (vectorized).

Same features and order as the state the simulation environment builds live: 15 per movement, 7 per candidate phase,
under the controller's own green limits. `vehicle_arrays` and `decision_arrays` turn an episode's table rows (physical
units, `Dataset.table`) into the inputs of `movement_state` and `phase_state`.

Array shapes: T decisions of the episode, M movements (`movement_ids`), P phases (`phase_ids`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..dataset.schema import DT, RANGE, T0

MOVEMENT_FEATURES = [
    "vehicle_density",
    "queue_density",
    "mean_delay_norm",
    "cvar_delay_norm",
    "idle_co2_norm",
    "lane_capacity_norm",
    "speed_limit_norm",
    "bus_density",
    "nearest_bus_distance_norm",
    "nearest_bus_eta_norm",
    "bus_schedule_deviation_norm",
    "bus_occupancy_norm",
    "bus_dwell_probability",
    "bus_dwell_mean_norm",
    "bus_dwell_std_norm",
]
PHASE_FEATURES = [
    "active_phase",
    "phase_last_seen_norm",
    "time_since_phase_start_norm",
    "minimum_green_satisfied",
    "maximum_green_remaining_norm",
    "served_vehicle_density",
    "served_bus_density",
]


def incidence(static: dict) -> np.ndarray:
    """Phase-to-movement incidence of an intersection.

    Args:
        static: the intersection's static description (`Dataset.static`).

    Returns:
        [phases, movements] float32 in `phase_ids` and `movement_ids` order, 1 where the phase serves the movement.
    """
    incidence_by_phase = static["phase_to_movement_incidence"]
    return np.stack(
        [np.asarray(incidence_by_phase[str(int(phase_id))], np.float32) for phase_id in static["phase_ids"]]
    )


def vehicle_arrays(vehicles: pd.DataFrame, route_vehicles: pd.DataFrame, static: dict) -> dict:
    """Arrays of an episode's vehicle rows as `movement_state` reads them, plus the in-region delay.

    Args:
        vehicles: the episode's vehicle rows (physical units).
        route_vehicles: the vehicles of the episode's (site, route) (`Dataset.route_vehicles`).
        static: the intersection's static description (`Dataset.static`).

    Returns:
        A dict of arrays, one entry per vehicle row: step, link (-1 = none), speed, distance, norm_delay and delay
        (time in the region beyond the free-flow time), idle_co2, is_bus, vehicle_id (vehicle number), schedule_dev,
        occupancy, eta_bus, distance_bus.
    """
    entry_time = vehicles.entry_time.to_numpy()
    incoming_lanes = list(static["incoming_lanes"])
    # free-flow time of the 250 m at the speed limit of the vehicle's mapped lane
    free_flow_time = np.array([RANGE / static["speed_limits"][incoming_lanes[i]] for i in vehicles.mapped_lane])
    time_s = T0 + DT * vehicles.step.to_numpy()
    excess_time = time_s - entry_time - free_flow_time
    vehicle_info = route_vehicles.set_index("vehicle").reindex(vehicles.vehicle)
    return dict(
        step=vehicles.step.to_numpy(),
        link=vehicles.link.fillna(-1).to_numpy(np.int64),
        speed=vehicles.speed.to_numpy(),
        distance=vehicles.distance.to_numpy(),
        norm_delay=np.maximum(0.0, excess_time / (free_flow_time + 1e-6)),
        delay=np.maximum(0.0, excess_time),
        idle_co2=vehicles.idle_co2.to_numpy(np.float64),
        is_bus=vehicle_info.is_bus.to_numpy(bool),
        vehicle_id=vehicles.vehicle.to_numpy(),
        schedule_dev=vehicles.schedule_dev.to_numpy(float),
        occupancy=vehicle_info.occupancy.to_numpy(float),
        eta_bus=vehicles.eta_bus.to_numpy(float),
        distance_bus=vehicles.distance_bus.to_numpy(float)
        if "distance_bus" in vehicles
        else np.full(len(vehicles), np.nan),
    )


def decision_arrays(decisions: pd.DataFrame) -> dict:
    """Arrays of an episode's decision rows (physical units) as `phase_state` reads them."""
    return dict(
        previous_phase=decisions.previous_phase.to_numpy(),
        time_in_phase_s=decisions.time_in_phase.to_numpy(),
        min_green_satisfied=decisions.min_green_satisfied.to_numpy(),
        max_green_remaining_s=decisions.max_green_remaining.to_numpy(),
        phase_last_seen_s=np.stack(decisions.phase_last_seen.to_numpy()),
    )


def movement_state(static: dict, steps: int, vehicles: dict) -> np.ndarray:
    """The 15 movement features (MOVEMENT_FEATURES) of every decision of an episode.

    A vehicle row counts for the movement of its next link of the controlled signal (rows without a link are
    ignored). Densities are per lane capacity; delays are the normalized delays, scaled by 30; the bus features are
    those of the bus nearest to the stop line; the dwell features (12-14) stay 0.

    Args:
        static: the intersection's static description (`Dataset.static`).
        steps: number of decisions of the episode.
        vehicles: arrays over the episode's vehicle rows (`vehicle_arrays`): step, link (-1 = none), speed,
            distance, norm_delay, idle_co2, is_bus, vehicle_id, schedule_dev, occupancy and optionally eta_bus and
            distance_bus (buses' stored values, NaN for cars).

    Returns:
        [steps, movements, 15] float32, movements in `movement_ids` order.
    """
    movement_ids = [str(x) for x in static["movement_ids"]]
    num_movements = len(movement_ids)
    # link number of the controlled signal -> index of its movement ("link-<n>"), -1 for links without a movement
    movement_of_link = np.full(256, -1, np.int64)
    for index, movement_id in enumerate(movement_ids):
        movement_of_link[int(movement_id.split("-")[1])] = index
    lane_capacity = max(float(static["max_vehicles_per_lane"]), 1e-6)
    state_range = max(float(static["state_range_m"]), 1e-6)
    features = np.zeros((steps, num_movements, len(MOVEMENT_FEATURES)), np.float32)
    movement_lane = static["movement_to_incoming_lane"]
    # lane_capacity_norm, speed_limit_norm: constant over the episode
    features[:, :, 5] = np.clip(
        [float(static["lane_lengths"].get(movement_lane[m], 0)) / state_range for m in movement_ids], 0, 1
    )
    features[:, :, 6] = np.clip(
        [float(static["speed_limits"].get(movement_lane[m], 0)) / 20.0 for m in movement_ids], 0, 1
    )
    link = vehicles["link"]
    movement = np.where(link >= 0, movement_of_link[np.where(link >= 0, link, 0)], -1)
    on_movement = movement >= 0
    step, movement = vehicles["step"][on_movement].astype(np.int64), movement[on_movement]
    # flat index of the (decision, movement) cell of every row; np.bincount over it sums per cell
    cell = step * num_movements + movement
    vehicle_count = np.bincount(cell, minlength=steps * num_movements).astype(np.float64)
    speed, distance, norm_delay = (
        vehicles["speed"][on_movement],
        vehicles["distance"][on_movement],
        vehicles["norm_delay"][on_movement],
    )
    is_bus = vehicles["is_bus"][on_movement]
    # vehicle_density, queue_density (speed < 1 m/s), mean_delay_norm
    features[:, :, 0] = (vehicle_count / lane_capacity).reshape(steps, num_movements)
    features[:, :, 1] = (np.bincount(cell, speed < 1.0, steps * num_movements) / lane_capacity).reshape(
        steps, num_movements
    )
    with np.errstate(invalid="ignore", divide="ignore"):
        features[:, :, 2] = (
            np.nan_to_num(np.bincount(cell, norm_delay, steps * num_movements) / vehicle_count) / 30.0
        ).reshape(steps, num_movements)
    # cvar_delay_norm: mean of the worst 10 % (at least one) normalized delays per cell. Sort the rows by cell, then
    # by delay descending, and rank them within their cell; the rows ranked below ceil(0.1 n) are the worst 10 %.
    by_cell_delay = np.lexsort((-norm_delay, cell))
    sorted_cell, sorted_delay = cell[by_cell_delay], norm_delay[by_cell_delay]
    cell_start = np.r_[0, np.flatnonzero(sorted_cell[1:] != sorted_cell[:-1]) + 1]
    rank_in_cell = np.arange(len(sorted_cell)) - np.repeat(cell_start, np.diff(np.r_[cell_start, len(sorted_cell)]))
    top_count = np.ceil(0.10 * vehicle_count[sorted_cell]).clip(min=1)
    in_top = rank_in_cell < top_count
    with np.errstate(invalid="ignore", divide="ignore"):
        features[:, :, 3] = (
            np.nan_to_num(
                np.bincount(sorted_cell[in_top], sorted_delay[in_top], steps * num_movements)
                / np.maximum(np.bincount(sorted_cell[in_top], minlength=steps * num_movements), 1)
            )
            / 30.0
        ).reshape(steps, num_movements)
    # idle_co2_norm, bus_density
    features[:, :, 4] = (np.bincount(cell, vehicles["idle_co2"][on_movement], steps * num_movements) / 1000.0).reshape(
        steps, num_movements
    )
    features[:, :, 7] = (np.bincount(cell, is_bus, steps * num_movements) / lane_capacity).reshape(steps, num_movements)
    if is_bus.any():
        # features of the bus nearest to the stop line per cell (ties: lowest vehicle number)
        bus_cell = cell[is_bus]
        distance_bus_fine = (
            vehicles["distance_bus"][on_movement][is_bus]
            if "distance_bus" in vehicles
            else np.full(int(is_bus.sum()), np.nan)
        )
        # the bus distance at full precision where stored
        bus_distance = np.where(np.isnan(distance_bus_fine), distance[is_bus], distance_bus_fine)
        bus_speed, bus_vehicle = speed[is_bus], vehicles["vehicle_id"][on_movement][is_bus]
        bus_eta = vehicles["eta_bus"][on_movement][is_bus] if "eta_bus" in vehicles else np.full(len(bus_speed), np.nan)
        order = np.lexsort((bus_vehicle, bus_distance, bus_cell))  # by cell, then distance, then vehicle
        bus_cell, bus_distance, bus_speed, bus_eta, bus_deviation, bus_occupancy = (
            bus_cell[order],
            bus_distance[order],
            bus_speed[order],
            bus_eta[order],
            vehicles["schedule_dev"][on_movement][is_bus][order],
            vehicles["occupancy"][on_movement][is_bus][order],
        )
        is_nearest = np.r_[True, bus_cell[1:] != bus_cell[:-1]]  # first bus of each cell
        bus_cell, bus_distance, bus_speed, bus_eta, bus_deviation, bus_occupancy = (
            bus_cell[is_nearest],
            bus_distance[is_nearest],
            bus_speed[is_nearest],
            bus_eta[is_nearest],
            bus_deviation[is_nearest],
            bus_occupancy[is_nearest],
        )
        bus_step, bus_movement = bus_cell // num_movements, bus_cell % num_movements
        # the stored bus ETA (float32) if given, else distance / speed (300 s when standing)
        with np.errstate(invalid="ignore", divide="ignore"):
            eta = np.where(
                ~np.isnan(bus_eta),
                bus_eta,
                np.where(np.abs(bus_speed) > 1e-9, bus_distance / np.abs(bus_speed), 300.0),
            )
        # nearest_bus_distance_norm, nearest_bus_eta_norm, bus_schedule_deviation_norm (-120 .. 600 s -> 0 .. 1),
        # bus_occupancy_norm
        features[bus_step, bus_movement, 8] = 1.0 - np.clip(bus_distance / state_range, 0, 1)
        features[bus_step, bus_movement, 9] = np.clip(eta / 300.0, 0, 1)
        features[bus_step, bus_movement, 10] = np.clip((np.nan_to_num(bus_deviation, nan=-120.0) + 120.0) / 720.0, 0, 1)
        features[bus_step, bus_movement, 11] = np.clip(np.nan_to_num(bus_occupancy) / 50.0, 0, 1)
    return features


def phase_state(static: dict, decisions: dict, movement: np.ndarray, max_green: float) -> np.ndarray:
    """The 7 phase features (PHASE_FEATURES) of every decision of an episode.

    The timing features (time since phase start, minimum green satisfied, maximum green remaining) are set for the
    active phase only, the phase the controller had at the decision (`previous_phase`).

    Args:
        static: the intersection's static description (`Dataset.static`).
        decisions: decision arrays (`decision_arrays`): previous_phase [T], time_in_phase_s [T],
            min_green_satisfied [T], max_green_remaining_s [T], phase_last_seen_s [T, phases].
        movement: [T, M, 15] movement state of the episode (`movement_state`).
        max_green: the controller's maximum green in seconds, which normalizes the timing features.

    Returns:
        [T, phases, 7] float32, phases in `phase_ids` order.
    """
    incidence_matrix = incidence(static)
    phase_ids = np.asarray([int(p) for p in static["phase_ids"]])
    num_steps, num_phases = len(decisions["previous_phase"]), len(phase_ids)
    green_scale = max(float(max_green), 1e-6)
    features = np.zeros((num_steps, num_phases, len(PHASE_FEATURES)), np.float32)
    is_active = phase_ids[None, :] == decisions["previous_phase"][:, None]
    features[:, :, 0] = is_active  # active_phase
    # phase_last_seen_norm: the time since the phase was last served, indexed by phase id (0 for an id beyond the
    # logged list), over 300 s
    last_seen = decisions["phase_last_seen_s"]
    features[:, :, 1] = (
        np.where(
            phase_ids[None, :] < last_seen.shape[1], last_seen[:, np.minimum(phase_ids, last_seen.shape[1] - 1)], 0.0
        )
        / 300.0
    )
    # time_since_phase_start_norm, minimum_green_satisfied, maximum_green_remaining_norm (active phase only)
    features[:, :, 2] = np.where(is_active, decisions["time_in_phase_s"][:, None] / green_scale, 0.0)
    features[:, :, 3] = np.where(is_active, decisions["min_green_satisfied"][:, None].astype(np.float32), 0.0)
    features[:, :, 4] = np.where(is_active, decisions["max_green_remaining_s"][:, None] / green_scale, 0.0)
    # served_vehicle_density, served_bus_density: mean density of the movements the phase serves
    movements_per_phase = np.maximum(incidence_matrix.sum(1), 1.0)
    features[:, :, 5] = movement[:, :, 0] @ incidence_matrix.T / movements_per_phase
    features[:, :, 6] = movement[:, :, 7] @ incidence_matrix.T / movements_per_phase
    return features
