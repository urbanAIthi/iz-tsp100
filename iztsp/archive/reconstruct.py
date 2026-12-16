# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Reconstruct the archive's three tables (schema 2.2.0, all 44 + 36 + 19 columns) from the new format and compare.

`reconstruct(...)` recomputes every dropped column by its formula; `compare(old, new)` returns, per column, the largest
deviation (0 = exact) and the number of null mismatches. Used by the converter on every episode, by
scripts/check_replay.py and by the tests.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..dataset.schema import DT, RANGE, SCALE, T0
from ..learning.reward import tail_cvar


def _cvar(delays: pd.Series, groups: pd.Series, index) -> pd.Series:
    """Mean of the worst 10 % (at least one) of the delays in each group, the CVaR at level 0.1.

    Args:
        delays: delay of every row.
        groups: group (decision) of every row.
        index: the groups to report.

    Returns:
        The CVaR per group of `index`; 0.0 for a group without rows.
    """
    return (
        delays.groupby(groups)
        .apply(lambda group_delays: tail_cvar(group_delays.to_numpy()))
        .reindex(index, fill_value=0.0)
    )


def reconstruct(
    episode: dict,
    decisions: pd.DataFrame,
    vehicles: pd.DataFrame,
    crossings: pd.DataFrame,
    route_vehicles: pd.DataFrame,
    static: dict,
    lanes: pd.DataFrame,
    exceptions: pd.DataFrame | None = None,
):
    """Rebuild the logger's three tables of an episode, in the archive's format, from the released tables.

    Every column the release drops is recomputed here by its formula (see `columns.DERIVED`).

    Args:
        episode: the episode's row of the episode index, as a dict.
        decisions, vehicles, crossings: the episode's rows of the three tables in physical units (`Dataset.table`).
        route_vehicles: the vehicles of the episode's (site, route) (`Dataset.route_vehicles`).
        static: the intersection's static description (`Dataset.static`).
        lanes: the site's rows of lanes.parquet (lane, lane_id, offset and optionally mapped_lane).
        exceptions: the episode's rows of crossing_exceptions.parquet: crossing records whose logged is_bus /
            vehicle_type deviate from the rule.

    Returns:
        (steps, vehicles, vehicle_events) as the logger wrote them: one row per decision, per vehicle row (sorted by
        step, then vehicle) and per crossing (sorted by vehicle).
    """
    speed_limit = static["speed_limits"]  # lane id -> m/s
    incoming_lanes = list(static["incoming_lanes"])
    lane_id_by_number = lanes.drop_duplicates("lane").set_index("lane").lane_id
    episode_id = episode.get("episode_id") or f"episode-{int(episode['episode_in_folder']):06d}"
    green_phase_states = static["phase_states"][: len(static["green_phase_ids"])]
    # ---- vehicles (archive order: by decision, then vehicle_id = vehicle number)
    vehicles = vehicles.sort_values(["step", "vehicle"]).reset_index(drop=True)
    crossings = crossings.sort_values("vehicle").reset_index(drop=True)
    archive_vehicles = pd.DataFrame(
        {"episode_id": episode_id, "step_idx": vehicles.step.astype("int64"), "time_s": T0 + DT * vehicles.step}
    )
    archive_vehicles["snapshot_order"] = archive_vehicles.groupby("step_idx").cumcount().astype("int64")
    vehicle_info = route_vehicles.set_index("vehicle").loc[vehicles.vehicle.to_numpy()]  # one row per vehicle row
    archive_vehicles["vehicle_id"] = vehicle_info.vehicle_id.to_numpy()
    archive_vehicles["vehicle_type"] = "vType_" + archive_vehicles.vehicle_id
    archive_vehicles["is_bus"] = vehicle_info.is_bus.to_numpy()
    archive_vehicles["lane_id"] = lane_id_by_number.loc[vehicles.lane.to_numpy()].to_numpy()
    archive_vehicles["mapped_lane_id"] = np.asarray(incoming_lanes, dtype=object)[vehicles.mapped_lane.to_numpy()]
    archive_vehicles["edge_id"] = archive_vehicles.lane_id.str.rsplit("_", n=1).str[0]
    archive_vehicles["route_id"] = "!" + archive_vehicles.vehicle_id
    # position on lane = offset - distance; the offset is per lane, or per (lane, mapped lane) where it depends on
    # the mapped lane (mapped_lane -1 in lanes.parquet means: any)
    has_mapped_lane_column = "mapped_lane" in lanes
    offset_any_mapped = (lanes[lanes.mapped_lane < 0] if has_mapped_lane_column else lanes).set_index("lane").offset
    offset_per_mapped = (
        lanes[lanes.mapped_lane >= 0].set_index(["lane", "mapped_lane"]).offset
        if has_mapped_lane_column
        else pd.Series(dtype=float)
    )
    lane_and_mapped = pd.MultiIndex.from_arrays([vehicles.lane.to_numpy(), vehicles.mapped_lane.to_numpy()])
    offset = pd.Series(offset_per_mapped.reindex(lane_and_mapped).to_numpy()).fillna(
        pd.Series(offset_any_mapped.reindex(vehicles.lane.to_numpy()).to_numpy())
    )
    archive_vehicles["position_on_lane_m"] = offset.to_numpy() - vehicles.distance.to_numpy()
    archive_vehicles["distance_to_stopline_m"] = vehicles.distance.to_numpy()
    archive_vehicles["speed_mps"] = vehicles.speed.to_numpy()
    archive_vehicles["acceleration_mps2"] = vehicles.accel.to_numpy()
    archive_vehicles["waiting_time_s"] = vehicles.waiting.to_numpy()
    archive_vehicles["accumulated_waiting_time_s"] = vehicles.acc_waiting.to_numpy()
    archive_vehicles["time_loss_s"] = vehicles.time_loss.to_numpy()
    # the row's own entry (a vehicle can re-enter the region)
    archive_vehicles["state_entry_time_s"] = vehicles.entry_time.to_numpy()
    # delay = time in the region beyond the free-flow time of the 250 m at the mapped lane's speed limit
    free_flow_time = archive_vehicles.mapped_lane_id.map({lane: RANGE / speed_limit[lane] for lane in incoming_lanes})
    excess_time = archive_vehicles.time_s - archive_vehicles.state_entry_time_s - free_flow_time
    archive_vehicles["accumulated_delay_s"] = np.maximum(0.0, excess_time)
    archive_vehicles["normalized_delay"] = np.maximum(0.0, excess_time / (free_flow_time + 1e-6))
    abs_speed = archive_vehicles.speed_mps.abs()
    # cars: distance / speed from the quantized values (null when standing)
    eta_from_quantized = np.where(
        abs_speed > 1e-9, archive_vehicles.distance_to_stopline_m / abs_speed.where(abs_speed > 1e-9, 1.0), np.nan
    )
    # buses: the stored value (float32)
    archive_vehicles["eta_to_stopline_s"] = np.where(
        archive_vehicles.is_bus, vehicles.eta_bus.astype("float64").to_numpy(), eta_from_quantized
    )
    archive_vehicles["queue_flag"] = archive_vehicles.speed_mps < 1.0
    lane_to_approach = static["lane_to_approach_mapping"]
    archive_vehicles["approach_id"] = archive_vehicles.mapped_lane_id.map(
        {lane: None if lane_to_approach.get(lane) is None else str(lane_to_approach[lane]) for lane in incoming_lanes}
    )
    link = vehicles.link.astype("float64")
    has_link = ~np.isnan(link.to_numpy())
    link_index = np.where(has_link, link.to_numpy(), 0).astype(np.int64)
    archive_vehicles["movement_id"] = np.where(
        has_link, pd.Series(link_index).map(lambda k: f"link-{k}").to_numpy(), np.array(None)
    )
    archive_vehicles["occupancy"] = vehicle_info.occupancy.to_numpy().astype("float64")
    archive_vehicles["schedule_deviation_s"] = vehicles.schedule_dev.to_numpy()
    archive_vehicles["bus_route_id"] = np.where(
        archive_vehicles.is_bus, vehicle_info.bus_line.astype(object).to_numpy(), np.array(None)
    )
    # which green phases give green to the vehicle's link: is_green[phase, link] from the phase state strings
    num_links = max(len(phase_state) for phase_state in green_phase_states)
    is_green = np.array(
        [
            [number < len(phase_state) and phase_state[number].lower() == "g" for number in range(num_links)]
            for phase_state in green_phase_states
        ]
    )  # [phases, links]
    served = (
        is_green[:, np.minimum(link_index, num_links - 1)].T & has_link[:, None] & (link_index < num_links)[:, None]
    )
    current_phase = decisions.set_index("step").current_phase.loc[vehicles.step.to_numpy()].to_numpy()
    valid_phase = (current_phase >= 0) & (current_phase < len(green_phase_states))
    archive_vehicles["served_by_current_phase"] = (
        valid_phase & served[np.arange(len(link_index)), np.where(valid_phase, current_phase, 0)]
    )
    archive_vehicles["served_by_candidate_phases"] = list(served)
    archive_vehicles["tls_link_index"] = link
    # no bus stops are simulated: the stop columns are constants for buses and null for cars
    is_bus = archive_vehicles.is_bus.to_numpy()
    archive_vehicles["at_bus_stop"] = np.where(is_bus, False, np.array(None))
    for column in ("dwell_time_p0", "dwell_time_mean_s", "dwell_time_std_s"):
        archive_vehicles[column] = np.where(is_bus, 0.0, np.nan)
    archive_vehicles["idle_co2_emission"] = vehicles.idle_co2.astype("float64").to_numpy()
    # ---- crossings
    crossing_info = route_vehicles.set_index("vehicle").loc[crossings.vehicle.to_numpy()]
    archive_events = pd.DataFrame({"episode_id": episode_id, "vehicle_id": crossing_info.vehicle_id.to_numpy()})
    last_vehicle_row = archive_vehicles.groupby("vehicle_id")[["time_s", "distance_to_stopline_m", "step_idx"]].last()
    has_vehicle_rows = archive_events.vehicle_id.isin(last_vehicle_row.index)
    archive_events["vehicle_type"] = np.where(has_vehicle_rows, "vType_" + archive_events.vehicle_id, "")
    # logger: False for a vehicle without vehicle rows
    archive_events["is_bus"] = np.where(has_vehicle_rows, crossing_info.is_bus.to_numpy(), False)
    if exceptions is not None and len(exceptions):  # logged values that deviate from this rule (crossing_exceptions)
        exception_rows = exceptions.set_index("vehicle")
        is_exception = crossings.vehicle.isin(exception_rows.index).to_numpy()
        exception_vehicles = crossings.vehicle[is_exception].to_numpy()
        archive_events.loc[is_exception, "is_bus"] = exception_rows.is_bus.reindex(exception_vehicles).to_numpy(bool)
        archive_events.loc[is_exception, "vehicle_type"] = np.where(
            exception_rows.vehicle_type_empty.reindex(exception_vehicles).to_numpy(bool),
            "",
            "vType_" + archive_events.vehicle_id[is_exception],
        )
    archive_events["completed"] = (crossings.censor_reason == 0).to_numpy()
    archive_events["status"] = np.where(archive_events.completed, "completed", "censored")
    archive_events["censored"] = ~archive_events.completed
    censor_text = crossings.censor_reason.map({0: None, 1: "episode_end", 2: "teleported", 3: "teleported"})
    archive_events["censor_reason"] = censor_text.to_numpy()
    archive_events["state_entry_time_s"] = crossings.entry_time.to_numpy()
    archive_events["intersection_exit_time_s"] = crossings.exit_time.to_numpy()
    archive_events["completed_crossing_time_s"] = (
        archive_events.intersection_exit_time_s - archive_events.state_entry_time_s
    )
    archive_events["entry_lane_id"] = lane_id_by_number.loc[crossings.entry_lane.to_numpy()].to_numpy()
    archive_events["free_flow_time_s"] = archive_events.entry_lane_id.map(
        {lane: RANGE / speed_limit[lane] for lane in set(archive_events.entry_lane_id)}
    )
    archive_events["delay_at_exit_s"] = np.maximum(
        0.0, archive_events.completed_crossing_time_s - archive_events.free_flow_time_s
    )
    archive_events["time_loss_at_exit_s"] = crossings.time_loss_exit.to_numpy()
    has_time_loss = archive_events.time_loss_at_exit_s.notna()
    # codes 1 (episode end) and 3 (teleported, logged as censored) are "censored"
    archive_events["time_loss_status"] = np.where(
        archive_events.completed & has_time_loss,
        "observed_at_exit",
        np.where(crossings.censor_reason.isin([1, 3]).to_numpy(), "censored", "unavailable"),
    )
    archive_events["exit_step_idx"] = crossings.exit_step.astype("float64").to_numpy()
    archive_events["last_observed_time_s"] = crossings.last_seen_time.to_numpy()
    archive_events["last_distance_to_stopline_m"] = crossings.last_distance.to_numpy()
    # ---- decisions
    archive_steps = pd.DataFrame(
        {"episode_id": episode_id, "step_idx": decisions.step.astype("int64"), "time_s": T0 + DT * decisions.step}
    )
    for archive_column, column in (
        ("current_phase", "current_phase"),
        ("previous_phase", "previous_phase"),
        ("time_since_phase_start_s", "time_in_phase"),
        ("min_green_satisfied", "min_green_satisfied"),
        ("max_green_remaining_s", "max_green_remaining"),
    ):
        archive_steps[archive_column] = decisions[column].to_numpy()
    archive_steps["requested_action"] = decisions.requested_action.astype("float64").to_numpy()
    archive_steps["executed_action"] = decisions.executed_action.astype("int64").to_numpy()
    archive_steps["executed_action_type"] = decisions.action_type.astype(str).to_numpy()
    archive_steps["is_switch"] = archive_steps.executed_action != archive_steps.current_phase
    archive_steps["transition_inserted"] = decisions.transition_inserted.to_numpy()
    num_phases = len(green_phase_states)
    # the stored mask is a bit field: bit i set = green phase i feasible
    archive_steps["action_mask"] = [
        [bool(mask_bits >> phase & 1) for phase in range(num_phases)] for mask_bits in decisions.action_mask
    ]
    archive_steps["num_feasible_actions"] = archive_steps.action_mask.map(sum)
    archive_steps["invalid_requested_action"] = decisions.invalid_requested.to_numpy()
    # ---- rewards: the reward of decision t is computed from the vehicles at decision t + 1; the last decision's
    # inputs (the state after the window) are stored in the episode index
    step_index = archive_steps.step_idx
    bus_rows = archive_vehicles[archive_vehicles.is_bus]
    car_rows = archive_vehicles[~archive_vehicles.is_bus]
    mean_bus_delay = bus_rows.groupby("step_idx").accumulated_delay_s.mean().reindex(step_index)
    mean_car_delay = car_rows.groupby("step_idx").accumulated_delay_s.mean().reindex(step_index)
    raw_reward = np.stack([-mean_bus_delay.fillna(0).to_numpy(), -mean_car_delay.fillna(0).to_numpy()], 1)
    raw_reward = np.vstack([raw_reward[1:], [episode["raw_last_bus"], episode["raw_last_car"]]])
    instant_tail = _cvar(car_rows.accumulated_delay_s, car_rows.step_idx, step_index).to_numpy()
    reward_tail = np.r_[instant_tail[1:], episode["tail_last"]]
    norm_lo, norm_hi = (
        np.array([episode["norm_lo_bus"], episode["norm_lo_car"]]),
        np.array([episode["norm_hi_bus"], episode["norm_hi_car"]]),
    )
    normalized = (raw_reward - norm_lo) / (norm_hi - norm_lo)
    # shared tail penalty on the car delays, subtracted from both objectives
    penalty = episode["pen_coef"] * np.maximum(0.0, reward_tail - episode["pen_threshold"]) / episode["pen_scale"]
    penalized = normalized - penalty[:, None]
    vector_reward = np.clip(penalized, -600, 100)
    w = float(episode["w"])
    preference = np.array([w, 1 - w])
    reward_weights = [float(episode["reward_weight_bus"]), float(episode["reward_weight_car"])]
    archive_steps["scalar_reward"] = vector_reward.sum(1)
    archive_steps["vector_reward"] = list(vector_reward)
    archive_steps["reward_weights"] = [reward_weights] * len(archive_steps)
    archive_steps["behavior_preference"] = [list(preference)] * len(archive_steps)
    archive_steps["objective_reward_weights"] = [reward_weights] * len(archive_steps)
    archive_steps["raw_objective_reward"] = list(raw_reward)
    archive_steps["normalized_objective_reward"] = list(normalized)
    archive_steps["shared_penalty"] = penalty
    archive_steps["penalized_objective_reward"] = list(penalized)
    archive_steps["weighted_reward_before_clip"] = list(penalized)
    archive_steps["behavior_scalar_reward"] = penalized @ preference
    archive_steps["num_vehicles_detected"] = (
        archive_vehicles.groupby("step_idx").size().reindex(step_index, fill_value=0).to_numpy()
    )
    archive_steps["num_buses_detected"] = (
        bus_rows.groupby("step_idx").size().reindex(step_index, fill_value=0).to_numpy()
    )
    archive_steps["phase_last_seen_s"] = list(decisions.phase_last_seen)
    archive_steps["signal_state"] = decisions.signal_state.astype(str).to_numpy()
    for column in ("is_yellow", "is_red", "is_red_yellow", "next_phase_is_red"):
        archive_steps[column] = decisions[column].to_numpy()
    archive_steps["wbus"] = w
    archive_steps["vector_reward_bus"] = vector_reward[:, 0]
    archive_steps["vector_reward_all"] = np.nan
    archive_steps["vector_reward_nonbus"] = vector_reward[:, 1]
    archive_steps["instant_bus_delay"] = (
        bus_rows.groupby("step_idx").accumulated_delay_s.sum().reindex(step_index, fill_value=0).to_numpy()
    )
    archive_steps["instant_nonbus_delay"] = (
        car_rows.groupby("step_idx").accumulated_delay_s.sum().reindex(step_index, fill_value=0).to_numpy()
    )
    archive_steps["instant_all_delay"] = (
        archive_vehicles.groupby("step_idx").accumulated_delay_s.sum().reindex(step_index, fill_value=0).to_numpy()
    )
    archive_steps["instant_tail_delay_cvar"] = instant_tail
    archive_steps["reward_tail_delay_cvar"] = reward_tail
    return archive_steps, archive_vehicles, archive_events


def _as_floats(values):
    """`values` as a float array, or None if they are not all numeric."""
    try:
        return pd.to_numeric(pd.Series(values), errors="raise").to_numpy(float)
    except (ValueError, TypeError):
        return None


def compare(old: pd.DataFrame, new: pd.DataFrame, table: str) -> list[dict]:
    """Compare two versions of a table column by column (rows matched by position).

    Args:
        old: the reference table (e.g. the logger's).
        new: the table to check, with at least the columns of `old`, same number of rows.
        table: table name, copied into the result.

    Returns:
        One dict per column of `old`: `max_dev`, the largest absolute difference (numeric and list columns; lists are
        flattened, inf if their total lengths differ; NaN for other columns); `null_mismatch`, rows that are null in
        exactly one table; `mismatches`, rows whose text differs (non-numeric columns).
    """
    out = []
    assert len(old) == len(new), (table, len(old), len(new))
    for column in old.columns:
        old_values, new_values = old[column].reset_index(drop=True), new[column].reset_index(drop=True)
        if len(old_values) and isinstance(old_values.iloc[0], (list, np.ndarray)):
            old_flat = np.concatenate([np.asarray(x, float) for x in old_values]) if len(old_values) else np.array([])
            new_flat = np.concatenate([np.asarray(x, float) for x in new_values]) if len(new_values) else np.array([])
            same_length = len(old_flat) == len(new_flat)
            deviation = (
                float(np.max(np.abs(old_flat - new_flat)))
                if same_length and len(old_flat)
                else (0.0 if same_length else np.inf)
            )
            out.append(dict(table=table, column=column, max_dev=deviation, null_mismatch=0, mismatches=0))
            continue
        old_null, new_null = pd.isna(old_values).to_numpy(), pd.isna(new_values).to_numpy()
        old_numeric, new_numeric = _as_floats(old_values), _as_floats(new_values)
        if old_numeric is not None and new_numeric is not None:
            both_present = ~old_null & ~new_null
            deviation = (
                float(np.max(np.abs(old_numeric[both_present] - new_numeric[both_present])))
                if both_present.any()
                else 0.0
            )
            out.append(
                dict(
                    table=table,
                    column=column,
                    max_dev=deviation,
                    null_mismatch=int((old_null != new_null).sum()),
                    mismatches=0,
                )
            )
        else:
            mismatches = int(((old_values.astype(str) != new_values.astype(str)) & ~(old_null & new_null)).sum())
            out.append(
                dict(
                    table=table,
                    column=column,
                    max_dev=np.nan,
                    null_mismatch=int((old_null != new_null).sum()),
                    mismatches=mismatches,
                )
            )
    return out


# Allowed deviation per archive column (anything not listed must be exact).
TOLERANCE = {
    "time_since_phase_start_s": SCALE["time_in_phase"] / 2,
    "max_green_remaining_s": SCALE["max_green_remaining"] / 2,
    "phase_last_seen_s": SCALE["phase_last_seen"] / 2,
    "distance_to_stopline_m": SCALE["distance"] / 2 + 1e-9,
    "position_on_lane_m": SCALE["distance"] / 2 + 1e-6,
    "speed_mps": SCALE["speed"] + 1e-9,
    "behavior_preference": 1e-15,
    "acceleration_mps2": SCALE["accel"] / 2 + 1e-9,
    "time_loss_s": SCALE["time_loss"] / 2 + 1e-9,
    "schedule_deviation_s": SCALE["schedule_dev"] / 2 + 1e-9,
    "time_loss_at_exit_s": SCALE["time_loss_exit"] / 2 + 1e-9,
    "last_distance_to_stopline_m": SCALE["last_distance"] / 2 + 1e-9,
    "idle_co2_emission": 1e-6,
    "occupancy": 1e-6,
    # derived from the decision's vehicles: float summation order
    "accumulated_delay_s": 1e-9,
    "normalized_delay": 1e-9,
    "instant_bus_delay": 1e-8,
    "instant_nonbus_delay": 1e-8,
    "instant_all_delay": 1e-8,
    "instant_tail_delay_cvar": 1e-9,
    "reward_tail_delay_cvar": 1e-9,
    "raw_objective_reward": 1e-9,
    "normalized_objective_reward": 1e-8,
    "shared_penalty": 1e-9,
    "penalized_objective_reward": 1e-8,
    "weighted_reward_before_clip": 1e-8,
    "vector_reward": 1e-8,
    "scalar_reward": 1e-8,
    "behavior_scalar_reward": 1e-8,
    "vector_reward_bus": 1e-8,
    "vector_reward_nonbus": 1e-8,
    # quotient of two quantized values (see LAYOUT.md); reported, bounded by the speed resolution
    "eta_to_stopline_s": np.inf,
}
