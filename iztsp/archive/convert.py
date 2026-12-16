# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Convert the logger's output (one folder per site / arm / route, three Parquet files per episode) to IZ-TSP100.

Deterministic: sites, arms, routes and episodes in sorted order; vehicles of a (site, route) numbered by sorted
vehicle_id. Every episode is read back, rebuilt with `reconstruct.reconstruct` and compared with its source with
`reconstruct.compare` before it is written.

Usage: uv run python -m iztsp.archive.convert <archive trajectories dir> <networks dir> <out root> <work dir>
[--sites <site key> ...] [--workers N]

`finalize` and `copy_scenarios` then assemble the dataset-wide tables from the per-site results.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from ..dataset.schema import CROSSINGS, DECISIONS, DELTA, DIFF, SCALE, VEHICLES

ROUTES = range(6611, 6631)
CENSOR = [
    "",
    "episode_end",
    "teleported",
]  # stored code: 0 completed, 1 episode_end, 2 teleported, 3 teleported with logged time-loss status "censored"


def fixed(values, name, floor=False, dtype: Any = np.int64):
    """Quantize physical values to the stored integers of a column (value / SCALE[name]).

    Args:
        values: physical values (array-like, may contain NaN).
        name: column name; selects the step SCALE[name].
        floor: round down instead of to the nearest integer (with a small tolerance for float error).
        dtype: integer dtype of the result.

    Returns:
        Integer array; NaN becomes 0 (callers pass a null mask to `arr`).
    """
    scaled = np.asarray(values, float) / SCALE[name]
    scaled = np.floor(scaled + 1e-9) if floor else np.rint(scaled)
    return np.nan_to_num(scaled).astype(dtype)


def null_mask(values):
    """Boolean array, True where `values` is missing (None or NaN)."""
    return pd.isna(pd.Series(values)).to_numpy()


def arr(values, arrow_type, mask=None):
    """`pa.array` with an explicit Arrow type and an optional null mask."""
    return pa.array(values, type=arrow_type, mask=mask)


def read_episode(episode_dir: Path):
    """Read one episode folder of the logger.

    Args:
        episode_dir: the folder `<site>/<arm>/route<route>/episodes/episode-*`.

    Returns:
        (metadata dict, steps, vehicles, vehicle_events): the metadata JSON and the three logged tables.
    """
    return (
        json.loads((episode_dir / "metadata.json").read_text()),
        pd.read_parquet(episode_dir / "steps.parquet"),
        pd.read_parquet(episode_dir / "vehicles.parquet"),
        pd.read_parquet(episode_dir / "vehicle_events.parquet"),
    )


def decisions_table(steps: pd.DataFrame, episode_key: int) -> pa.Table:
    """Build the stored decisions table of one episode.

    Args:
        steps: the logger's steps table (one row per decision).
        episode_key: the episode's key in the dataset.

    Returns:
        Arrow table with the DECISIONS schema.
    """
    # action mask as a bit field: bit i set if phase i may be chosen
    mask_bits = np.array(
        [int(sum(1 << bit for bit, allowed in enumerate(step_mask) if allowed)) for step_mask in steps.action_mask],
        np.uint8,
    )
    requested = steps.requested_action
    return pa.table(
        {
            "episode": arr(np.full(len(steps), episode_key, np.int32), pa.int32()),
            "step": arr(steps.step_idx.to_numpy(np.int16), pa.int16()),
            "current_phase": arr(steps.current_phase.to_numpy(np.int8), pa.int8()),
            "previous_phase": arr(steps.previous_phase.to_numpy(np.int8), pa.int8()),
            "time_in_phase": arr(fixed(steps.time_since_phase_start_s, "time_in_phase", dtype=np.uint16), pa.uint16()),
            "max_green_remaining": arr(
                fixed(steps.max_green_remaining_s, "max_green_remaining", dtype=np.uint16), pa.uint16()
            ),
            "min_green_satisfied": arr(steps.min_green_satisfied.to_numpy(bool), pa.bool_()),
            "requested_action": arr(
                np.nan_to_num(requested.to_numpy(float), nan=-1).astype(np.int8), pa.int8(), null_mask(requested)
            ),
            "executed_action": arr(steps.executed_action.to_numpy(np.int8), pa.int8()),
            "action_type": pa.array(steps.executed_action_type.astype(str).tolist())
            .dictionary_encode()
            .cast(pa.dictionary(pa.int8(), pa.string())),
            "transition_inserted": arr(steps.transition_inserted.to_numpy(bool), pa.bool_()),
            "invalid_requested": arr(steps.invalid_requested_action.to_numpy(bool), pa.bool_()),
            "action_mask": arr(mask_bits, pa.uint8()),
            "phase_last_seen": pa.array(
                [fixed(seconds, "phase_last_seen", dtype=np.uint16).tolist() for seconds in steps.phase_last_seen_s],
                pa.list_(pa.uint16()),
            ),
            "signal_state": pa.array(steps.signal_state.astype(str).tolist())
            .dictionary_encode()
            .cast(pa.dictionary(pa.int16(), pa.string())),
            "is_yellow": arr(steps.is_yellow.to_numpy(bool), pa.bool_()),
            "is_red": arr(steps.is_red.to_numpy(bool), pa.bool_()),
            "is_red_yellow": arr(steps.is_red_yellow.to_numpy(bool), pa.bool_()),
            "next_phase_is_red": arr(steps.next_phase_is_red.to_numpy(bool), pa.bool_()),
        },
        schema=DECISIONS,
    )


def vehicles_table(
    vehicles: pd.DataFrame, episode_key: int, vehicle_numbers: dict, lane_index: dict, incoming: list
) -> pa.Table:
    """Build the stored vehicles table of one episode (one row per vehicle and decision step).

    Rows are sorted by (vehicle, step); the DIFF columns are stored as differences to the vehicle's previous row
    (`dataset.load.integrate` undoes this).

    Args:
        vehicles: the logger's vehicles table.
        episode_key: the episode's key in the dataset.
        vehicle_numbers: vehicle_id -> vehicle number within the (site, route).
        lane_index: lane id -> lane number (index in `lane_table`).
        incoming: the incoming lane ids of the intersection; a mapped lane is stored as its index here.

    Returns:
        Arrow table with the VEHICLES schema.
    """
    incoming_index = {lane_id: number for number, lane_id in enumerate(incoming)}
    speed = vehicles.speed_mps.to_numpy()
    rows = (
        pd.DataFrame(
            {
                "vehicle": vehicles.vehicle_id.map(vehicle_numbers).to_numpy(np.int64),
                "step": vehicles.step_idx.to_numpy(np.int64),
                "lane": vehicles.lane_id.map(lane_index).to_numpy(np.int64),
                "mapped_lane": vehicles.mapped_lane_id.map(incoming_index).to_numpy(np.int64),
                "link": np.nan_to_num(vehicles.tls_link_index.to_numpy(float), nan=-1).astype(np.int64),
                "distance": fixed(vehicles.distance_to_stopline_m, "distance"),
                # speed is rounded down, but a moving vehicle keeps at least 1 so that it is not stored as stopped
                "speed": np.where(
                    speed > 0, np.maximum(fixed(speed, "speed", floor=True), 1), fixed(speed, "speed", floor=True)
                ),
                "accel": fixed(vehicles.acceleration_mps2, "accel"),
                "waiting": fixed(vehicles.waiting_time_s, "waiting"),
                "acc_waiting": fixed(vehicles.accumulated_waiting_time_s, "acc_waiting"),
                "time_loss": fixed(vehicles.time_loss_s, "time_loss"),
                "entry_time": fixed(vehicles.state_entry_time_s, "entry_time"),
                "schedule_dev": vehicles.schedule_deviation_s.to_numpy(float),
                "idle_co2": vehicles.idle_co2_emission.to_numpy(np.float32),
                "eta_bus": vehicles.eta_to_stopline_s.where(vehicles.is_bus).to_numpy(float),
                "distance_bus": vehicles.distance_to_stopline_m.where(vehicles.is_bus).to_numpy(float),
            }
        )
        .sort_values(["vehicle", "step"], kind="stable")
        .reset_index(drop=True)
    )
    is_first_row = np.r_[True, rows.vehicle.to_numpy()[1:] != rows.vehicle.to_numpy()[:-1]]
    columns = {
        "episode": arr(np.full(len(rows), episode_key, np.int32), pa.int32()),
        "vehicle": arr(rows.vehicle.to_numpy(np.uint16), pa.uint16()),
    }
    for field in VEHICLES:
        if field.name in DIFF:
            # first row of a vehicle: the value itself; later rows: the change to the previous row
            values = rows[field.name].to_numpy(np.int64)
            deltas = np.where(is_first_row, values, values - np.r_[0, values[:-1]])
            dtype_range = np.iinfo(field.type.to_pandas_dtype())
            assert deltas.min() >= dtype_range.min and deltas.max() <= dtype_range.max, (
                field.name,
                deltas.min(),
                deltas.max(),
            )
            columns[field.name] = arr(deltas.astype(field.type.to_pandas_dtype()), field.type)
    schedule_dev = rows.schedule_dev
    columns["schedule_dev"] = arr(
        fixed(schedule_dev, "schedule_dev", dtype=np.int32), pa.int32(), null_mask(schedule_dev)
    )
    columns["idle_co2"] = arr(rows.idle_co2.to_numpy(np.float32), pa.float32())
    columns["eta_bus"] = arr(rows.eta_bus.to_numpy(np.float32), pa.float32(), null_mask(rows.eta_bus))
    columns["distance_bus"] = arr(rows.distance_bus.to_numpy(np.float32), pa.float32(), null_mask(rows.distance_bus))
    return pa.table(columns, schema=VEHICLES)


def crossings_table(events: pd.DataFrame, episode_key: int, vehicle_numbers: dict, lane_index: dict) -> pa.Table:
    """Build the stored crossings table of one episode (one row per vehicle that entered the region).

    Args:
        events: the logger's vehicle_events table.
        episode_key: the episode's key in the dataset.
        vehicle_numbers: vehicle_id -> vehicle number within the (site, route).
        lane_index: lane id -> lane number (index in `lane_table`).

    Returns:
        Arrow table with the CROSSINGS schema, sorted by vehicle.
    """

    def optional(source_column, name, dtype):
        """Quantized column `name` from `events[source_column]`, null where the source is missing."""
        values = events[source_column]
        return arr(fixed(values, name, dtype=dtype), pa.from_numpy_dtype(dtype), null_mask(values))

    reason = events.censor_reason.fillna("").astype(str)
    assert set(reason) <= set(CENSOR), set(reason)
    assert ((reason == "") == events.completed).all()
    table = pa.table(
        {
            "episode": arr(np.full(len(events), episode_key, np.int32), pa.int32()),
            "vehicle": arr(events.vehicle_id.map(vehicle_numbers).to_numpy(np.uint16), pa.uint16()),
            "censor_reason": arr(
                np.where(
                    (reason == "teleported") & (events.time_loss_status == "censored"), 3, reason.map(CENSOR.index)
                ).astype(np.int8),
                pa.int8(),
            ),
            "entry_time": optional("state_entry_time_s", "entry_time", np.uint16),
            "exit_time": optional("intersection_exit_time_s", "exit_time", np.uint16),
            "entry_lane": arr(events.entry_lane_id.map(lane_index).to_numpy(np.int16), pa.int16()),
            "time_loss_exit": optional("time_loss_at_exit_s", "time_loss_exit", np.uint32),
            "exit_step": arr(
                np.nan_to_num(events.exit_step_idx.to_numpy(float), nan=-1).astype(np.int16),
                pa.int16(),
                null_mask(events.exit_step_idx),
            ),
            "last_seen_time": optional("last_observed_time_s", "last_seen_time", np.uint16),
            "last_distance": optional("last_distance_to_stopline_m", "last_distance", np.uint16),
        },
        schema=CROSSINGS,
    )
    return table.sort_by("vehicle")


def statistics(path: Path) -> dict:
    """Read SUMO's statistics output.

    Args:
        path: the statistics.xml of a route folder.

    Returns:
        {"sumo_<element>_<attribute>": value} for every numeric attribute.
    """
    values = {}
    for element in ET.parse(path).getroot():
        for attribute, text in element.attrib.items():
            try:
                values[f"sumo_{element.tag}_{attribute}"] = float(text)
            except ValueError:
                pass
    return values


# rows.csv: the counters the tables cannot reproduce (network-wide SUMO / environment counts of the 2 h window)
COUNTERS = [
    "vehicles_loaded",
    "vehicles_discarded",
    "vehicles_arrived",
    "vehicles_pending_end",
    "vehicles_running_end",
    "teleported_vehicles",
    "teleported_vehicles_collision",
    "teleported_vehicles_stuck",
    "teleports_collision",
    "teleports_stuck",
    "teleported_crossed",
    "collisions",
]
# Parquet writer options: all tables; the vehicles tables add dictionary and delta encodings
WRITE: dict[str, Any] = dict(compression="zstd", compression_level=9)
WRITE_VEHICLES: dict[str, Any] = dict(
    WRITE,
    use_dictionary=["schedule_dev", "idle_co2", "eta_bus"],
    column_encoding={column: "DELTA_BINARY_PACKED" for column in DELTA},
)


def folder_episodes(site_dir: Path):
    """List the route folders of a site and their episodes.

    Args:
        site_dir: the site's folder in the archive (one subfolder per arm).

    Returns:
        [(arm, route, route folder, [episode folders])], arms and episodes in sorted order.
    """
    folders = []
    for arm in sorted(path.name for path in site_dir.iterdir() if path.is_dir()):
        for route in ROUTES:
            folder = site_dir / arm / f"route{route}"
            folders.append((arm, route, folder, sorted((folder / "episodes").glob("episode-*"))))
    return folders


def episode_row(meta: dict, steps: pd.DataFrame, summary_row: pd.Series, stats: dict | None) -> dict:
    """Collect the per-episode values of episodes.parquet that come from the logger's metadata and summaries.

    Args:
        meta: the episode's metadata.json.
        steps: the episode's steps table (for the reward weights and the last raw reward / tail delay).
        summary_row: the episode's row of the folder's rows.csv (for COUNTERS).
        stats: SUMO statistics (`statistics`) if they describe this episode, else None.

    Returns:
        Dict of column name -> value.
    """
    reward_config = meta["reward_config"]
    objective_names = reward_config["names"]
    scales = reward_config["scales"]
    guardrail = reward_config["shared_penalties"]["nonbus_tail_guardrail"]
    feasibility = meta["feasibility_config"]
    raw_reward = np.asarray(steps.raw_objective_reward.iloc[-1], float)
    reward_weights = np.asarray(steps.reward_weights.iloc[0], float)
    row = dict(
        w=float(meta["preference_weight"]),
        controller=meta["controller_name"],
        timing_seed=int(meta["timing_seed"]),
        sumo_seed=int(meta["sumo_seed"]),
        scenario_seed=int(meta["scenario_seed"]),
        seed=int(meta["seed"]),
        policy_training_seed=meta["policy_training_seed"],
        checkpoint_identity=meta["checkpoint_identity"],
        checkpoint_step=meta["checkpoint_step"],
        collection_mode=meta["collection_mode"],
        source_revision=str(meta["source_revision"])[:8],
        sumo_version=str(meta["sumo_version"]),
        net_sha256=meta["net_file_hash"],
        route_sha256=meta["route_file_hash"],
        static_id=meta["static_metadata_id"],
        min_green=float(feasibility["min_green_s"]),
        max_green=float(feasibility["max_green_s"]),
        yellow=float(feasibility["yellow_duration_s"]),
        all_red=float(feasibility["all_red_duration_s"]),
        normalization_id=reward_config.get("normalization_id"),
        norm_lo_bus=float(scales[objective_names[0]][0]),
        norm_hi_bus=float(scales[objective_names[0]][1]),
        norm_lo_car=float(scales[objective_names[1]][0]),
        norm_hi_car=float(scales[objective_names[1]][1]),
        pen_coef=float(guardrail["coefficient"]),
        pen_threshold=float(guardrail["threshold"]),
        pen_scale=float(guardrail["scale"]),
        pen_alpha=float(guardrail["alpha"]),
        reward_weight_bus=float(reward_weights[0]),
        reward_weight_car=float(reward_weights[1]),
        raw_last_bus=float(raw_reward[0]),
        raw_last_car=float(raw_reward[1]),
        tail_last=float(steps.reward_tail_delay_cvar.iloc[-1]),
    )
    assert objective_names == ["mean_delay_bus", "mean_delay_nonbus"] and list(reward_config["clip"]) == [-600, 100], (
        objective_names,
        reward_config["clip"],
    )
    for counter in COUNTERS:
        row[counter] = (
            float(summary_row[counter]) if counter in summary_row and pd.notna(summary_row[counter]) else np.nan
        )
    for name, value in (stats or {}).items():
        row[name] = value
    return row


# Rows per row group (at least): whole episodes are buffered and written together as one row group, so no episode
# spans two row groups; the loader reads row ranges either way.
ROW_GROUP = 1 << 20


def flush(writer, tables: list) -> int:
    """Write the buffered tables as one row group and empty the buffer.

    Args:
        writer: the open `pq.ParquetWriter`.
        tables: buffered Arrow tables (emptied in place).

    Returns:
        Number of rows written.
    """
    if not tables:
        return 0
    table = pa.concat_tables(tables)
    writer.write_table(table, row_group_size=len(table))
    tables.clear()
    return len(table)


# columns of crossing_exceptions.parquet: crossing records whose logged bus flag / vehicle type deviate from the rule
EXC_COLUMNS = ["episode", "vehicle", "is_bus", "vehicle_type_empty"]


def lane_offsets(offsets: dict, lanes: list[str], site_key: str) -> pd.DataFrame:
    """Position offset (distance + position on lane) per lane; per (lane, mapped lane) where it depends on the mapped
    lane (an upstream lane that leads to incoming lanes of different length). mapped_lane = -1: any.

    Args:
        offsets: (lane number, mapped lane number) -> observed values of distance to stop line + position on lane.
        lanes: lane ids of the network (`lane_table`); the index is the lane number.
        site_key: the site's folder name (`city__id`).

    Returns:
        The site's rows of lanes.parquet: site, lane, lane_id, mapped_lane, offset (NaN for a lane no vehicle row
        names).
    """
    rows = []
    for lane in range(len(lanes)):
        per_mapped = {
            mapped_lane: positions for (lane_number, mapped_lane), positions in offsets.items() if lane_number == lane
        }
        if not per_mapped:  # a lane no vehicle row names (it can still be an entry lane)
            rows.append((lane, -1, np.nan))
            continue
        all_positions = [position for positions in per_mapped.values() for position in positions]
        if max(all_positions) - min(all_positions) < 1e-6:  # one offset for every mapped lane
            rows.append((lane, -1, float(np.mean(all_positions))))
        else:
            for mapped_lane, positions in sorted(per_mapped.items()):
                assert max(positions) - min(positions) < 1e-6, (site_key, lanes[lane], mapped_lane)
                rows.append((lane, mapped_lane, float(np.mean(positions))))
    table = pd.DataFrame(rows, columns=["lane", "mapped_lane", "offset"])
    table.insert(0, "site", site_key.replace("__", "/"))
    table.insert(2, "lane_id", [lanes[number] for number in table.lane])
    return table.astype({"lane": "int16", "mapped_lane": "int8"})


def lane_table(net: Path) -> list[str]:
    """Sorted ids of all lanes of a SUMO network; a lane's index in this list is its lane number in the tables."""
    return sorted(lane.attrib["id"] for lane in ET.parse(net).getroot().iter("lane"))


def convert_site(traj: Path, out: Path, site_key: str, site_index: int, net: Path, check: bool = True):
    """Convert all episodes of one site: write its decisions / vehicles / crossings files and return the rest.

    Episode keys are site_index * 580 + the episode's position in the site (20 routes x 29 episodes).

    Args:
        traj: the archive's trajectories folder (one folder per site).
        out: the dataset root; writes `<table>/<site_key>.parquet` there.
        site_key: the site's folder name (`city__id`).
        site_index: the site's position among all sites (sorted).
        net: the site's SUMO network.
        check: rebuild every episode from the stored tables and compare it with the logged one.

    Returns:
        Dict with the site's episodes rows, lanes rows, route_vehicles rows, static metadata, comparison mismatches
        (`compare`), route-folder configs, the largest spread of a lane's offset (`offset_spread`) and the crossing
        exceptions.
    """
    from ..dataset.load import integrate, physical
    from .reconstruct import compare, reconstruct

    site_dir = traj / site_key
    folders = folder_episodes(site_dir)
    lanes = lane_table(net)
    lane_index = {lane_id: number for number, lane_id in enumerate(lanes)}
    offsets: dict[tuple[int, int], list[float]] = {}  # (lane, mapped lane) -> distance + position
    # pass 1: vehicles of each route (from the crossing tables, which list every vehicle that entered the region)
    route_tables, vehicle_numbers = [], {}
    for route in ROUTES:
        is_bus_by_id = {}
        for arm, folder_route, folder, episode_dirs in folders:
            if folder_route != route:
                continue
            for episode_dir in episode_dirs:
                events = pd.read_parquet(episode_dir / "vehicle_events.parquet", columns=["vehicle_id", "is_bus"])
                # the logger writes False for a bus without vehicle rows
                for vehicle_id, is_bus in zip(events.vehicle_id, events.is_bus):
                    is_bus_by_id[vehicle_id] = is_bus_by_id.get(vehicle_id, False) or bool(is_bus)
        vehicle_ids = sorted(is_bus_by_id)
        vehicle_numbers[route] = {vehicle_id: number for number, vehicle_id in enumerate(vehicle_ids)}
        assert len(vehicle_ids) < 65535
        route_tables.append(
            pd.DataFrame(
                {
                    "route": route,
                    "vehicle": np.arange(len(vehicle_ids)),
                    "vehicle_id": vehicle_ids,
                    "is_bus": [is_bus_by_id[vehicle_id] for vehicle_id in vehicle_ids],
                    "occupancy": np.nan,
                    "bus_line": None,
                }
            )
        )
    # route -> route_vehicles of the route, indexed by vehicle_id (occupancy / bus_line filled in pass 2)
    route_vehicles = {int(table.route.iloc[0]): table.set_index("vehicle_id") for table in route_tables}
    # pass 2: the episodes; table name -> open writer / buffered tables / rows already written
    writers, buffers, rows_written, exceptions = {}, {}, {}, []
    episode_rows, compare_rows, site_static, configs = [], [], None, []
    episode_in_site = 0
    for arm, route, folder, episode_dirs in folders:
        static = json.loads(next((folder / "static").glob("*.json")).read_text())
        green_limits = {
            name: static.pop(name) for name in ("min_green_s", "max_green_s")
        }  # controller limits: per episode
        if site_static is None:
            site_static = static
        assert static == site_static, (folder, "static differs within site")
        incoming = list(static["incoming_lanes"])
        summary = pd.read_csv(folder / "rows.csv")
        assert len(summary) == len(episode_dirs), folder
        stats = statistics(folder / "statistics.xml")
        config_text = (folder / "resolved_experiment_config.yaml").read_text()
        configs.append(dict(arm=arm, route=route, text=config_text))
        for episode_in_folder, episode_dir in enumerate(episode_dirs):
            meta, steps, vehicles, events = read_episode(episode_dir)
            episode_key = site_index * 580 + episode_in_site
            # vehicle attributes that live in route_vehicles: must agree with the other episodes of the route
            for name, column in (("occupancy", "occupancy"), ("bus_line", "bus_route_id")):
                episode_values = vehicles.groupby("vehicle_id")[column].first()
                table = route_vehicles[route]
                current = table.loc[episode_values.index, name]
                new = episode_values.astype(object) if name == "bus_line" else episode_values.astype(float)
                consistent = current.isna() | (current.astype(str) == new.astype(str))
                assert consistent.all(), (episode_dir, name)
                table.loc[episode_values.index, name] = new
            # the vehicles of each step must be logged in vehicle_id order
            snapshot_order = vehicles.sort_values(["step_idx", "vehicle_id"]).groupby("step_idx").snapshot_order
            assert all((order.to_numpy() == np.arange(len(order))).all() for _, order in snapshot_order), (
                episode_dir,
                "snapshot_order is not the vehicle_id order",
            )
            # collect distance to stop line + position on lane per (lane, mapped lane) for `lane_offsets`
            incoming_index = {lane_id: number for number, lane_id in enumerate(incoming)}
            lane_pair: Any
            for lane_pair, position_range in (
                (vehicles.distance_to_stopline_m + vehicles.position_on_lane_m)
                .groupby([vehicles.lane_id.map(lane_index), vehicles.mapped_lane_id.map(incoming_index)])
                .agg(["min", "max"])
                .iterrows()
            ):
                offsets.setdefault((int(lane_pair[0]), int(lane_pair[1])), []).extend(
                    [position_range["min"], position_range["max"]]
                )
            # crossing records whose logged class / type deviate from the rule (logger artefacts)
            observed_ids = set(vehicles.vehicle_id)
            rule_bus = np.where(
                events.vehicle_id.isin(observed_ids),
                events.vehicle_id.map(route_vehicles[route].is_bus).fillna(False).astype(bool),
                False,
            )
            rule_type = np.where(events.vehicle_id.isin(observed_ids), "vType_" + events.vehicle_id, "")
            deviates = (events.is_bus.to_numpy(bool) != rule_bus) | (events.vehicle_type.to_numpy(str) != rule_type)
            for row_index in np.flatnonzero(deviates):
                exceptions.append(
                    dict(
                        episode=episode_key,
                        vehicle=vehicle_numbers[route][events.vehicle_id.iloc[row_index]],
                        is_bus=bool(events.is_bus.iloc[row_index]),
                        vehicle_type_empty=events.vehicle_type.iloc[row_index] == "",
                    )
                )
            tables = {
                "decisions": decisions_table(steps, episode_key),
                "vehicles": vehicles_table(vehicles, episode_key, vehicle_numbers[route], lane_index, incoming),
                "crossings": crossings_table(events, episode_key, vehicle_numbers[route], lane_index),
            }
            # statistics.xml is overwritten by every run of the folder: it describes the last one
            is_last = episode_in_folder == len(episode_dirs) - 1
            row: dict[str, Any] = dict(
                episode=episode_key,
                site=site_key.replace("__", "/"),
                arm=arm,
                route=route,
                episode_in_folder=episode_in_folder,
                episode_id=meta["episode_id"],
                **episode_row(meta, steps, summary.iloc[episode_in_folder], stats if is_last else None),
            )
            logged_weights = (
                json.loads(summary.iloc[episode_in_folder]["weights"])
                if "weights" in summary.columns and isinstance(summary.iloc[episode_in_folder]["weights"], str)
                else [row["w"]]
            )
            assert (row["min_green"], row["max_green"]) == (green_limits["min_green_s"], green_limits["max_green_s"]), (
                episode_dir,
                green_limits,
            )
            assert (
                row["timing_seed"] == route + 1000
                and int(meta["route_seed"]) == route
                and abs(row["w"] - float(logged_weights[0])) < 1e-9
            ), (episode_dir, logged_weights, row["w"])
            if check:
                # read the new tables back as the loader does, rebuild the logged tables and compare
                lanes_df = lane_offsets(offsets, lanes, site_key)
                route_vehicle_table = route_vehicles[route].reset_index().rename(columns={"index": "vehicle_id"})
                route_vehicle_table["vehicle"] = np.arange(len(route_vehicle_table))
                stored = {
                    table_name: physical(
                        integrate(arrow_table.to_pandas()) if table_name == "vehicles" else arrow_table.to_pandas()
                    )
                    for table_name, arrow_table in tables.items()
                }
                episode_exceptions = pd.DataFrame(
                    [exception for exception in exceptions if exception["episode"] == episode_key], columns=EXC_COLUMNS
                )
                rebuilt_steps, rebuilt_vehicles, rebuilt_events = reconstruct(
                    row,
                    stored["decisions"],
                    stored["vehicles"],
                    stored["crossings"],
                    route_vehicle_table,
                    site_static,
                    lanes_df,
                    episode_exceptions,
                )
                sorted_vehicles = vehicles.sort_values(["step_idx", "vehicle_id"]).reset_index(drop=True)
                sorted_events = events.sort_values("vehicle_id").reset_index(drop=True)
                for name, logged, rebuilt in (
                    ("steps", steps, rebuilt_steps),
                    ("vehicles", sorted_vehicles, rebuilt_vehicles),
                    ("vehicle_events", sorted_events, rebuilt_events),
                ):
                    for mismatch in compare(logged, rebuilt[logged.columns], name):
                        mismatch.update(episode=episode_key)
                        compare_rows.append(mismatch)
            # append the episode's tables; write a row group once a table has ROW_GROUP rows buffered
            for table_name, arrow_table in tables.items():
                if table_name not in writers:
                    (out / table_name).mkdir(parents=True, exist_ok=True)
                    writers[table_name] = pq.ParquetWriter(
                        out / table_name / f"{site_key}.parquet",
                        arrow_table.schema,
                        **(WRITE_VEHICLES if table_name == "vehicles" else WRITE),
                    )
                    buffers[table_name], rows_written[table_name] = [], 0
                row[f"{table_name}_start"], row[f"{table_name}_rows"] = (
                    rows_written[table_name] + sum(len(buffered) for buffered in buffers[table_name]),
                    len(arrow_table),
                )
                buffers[table_name].append(arrow_table)
                if sum(len(buffered) for buffered in buffers[table_name]) >= ROW_GROUP:
                    rows_written[table_name] += flush(writers[table_name], buffers[table_name])
            episode_rows.append(row)
            episode_in_site += 1
    for table_name, writer in writers.items():
        rows_written[table_name] += flush(writer, buffers[table_name])
        writer.close()
    assert episode_in_site == 29 * len(ROUTES), (site_key, episode_in_site)  # 15 RL + 14 classical episodes per route
    offset_spread = {lane_pair: max(positions) - min(positions) for lane_pair, positions in offsets.items()}
    lanes_df = lane_offsets(offsets, lanes, site_key)
    route_vehicle_rows = pd.concat(
        [table.reset_index().assign(site=site_key.replace("__", "/")) for table in route_vehicles.values()],
        ignore_index=True,
    )
    return dict(
        episodes=pd.DataFrame(episode_rows),
        lanes=lanes_df,
        route_vehicles=route_vehicle_rows,
        static=site_static,
        compare=pd.DataFrame(compare_rows),
        configs=configs,
        offset_spread=max(offset_spread.values()),
        exceptions=pd.DataFrame(exceptions, columns=EXC_COLUMNS),
    )


def _site_job(job):
    """Convert one site in a worker process and save its results to the work folder.

    Args:
        job: (traj, out, work, site_key, site_index, net) as for `convert_site`; `work` receives the per-site
            results and a `<site_key>.done` marker (or `<site_key>.failed` with the traceback).

    Returns:
        (site_key, status): status "ok", "skip" (already done) or "FAILED".
    """
    traj, out, work, site_key, site_index, net = job
    done_marker = work / f"{site_key}.done"
    if done_marker.exists():
        return site_key, "skip"
    try:
        result = convert_site(traj, out, site_key, site_index, net)
    except Exception:  # noqa: BLE001 - recorded per site, the other sites go on
        import traceback

        (work / f"{site_key}.failed").write_text(traceback.format_exc())
        return site_key, "FAILED"
    result["episodes"].to_parquet(work / f"{site_key}.episodes.parquet", index=False)
    result["lanes"].to_parquet(work / f"{site_key}.lanes.parquet", index=False)
    result["route_vehicles"].to_parquet(work / f"{site_key}.route_vehicles.parquet", index=False)
    result["compare"].to_parquet(work / f"{site_key}.compare.parquet", index=False)
    result["exceptions"].to_parquet(work / f"{site_key}.exceptions.parquet", index=False)
    (work / f"{site_key}.configs.json").write_text(json.dumps(result["configs"]))
    (out / "static").mkdir(parents=True, exist_ok=True)
    (out / "static" / f"{site_key}.json").write_text(json.dumps(result["static"], indent=1, sort_keys=True) + "\n")
    done_marker.write_text(json.dumps(dict(offset_spread=result["offset_spread"], episodes=len(result["episodes"]))))
    return site_key, "ok"


def main(argv=None):
    """Convert the sites in parallel (see the module docstring); prints one status line per site."""
    import argparse
    from concurrent.futures import ProcessPoolExecutor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="archive trajectories/ (one folder per site)")
    parser.add_argument("networks", type=Path, help="folder with <site>/net.net.xml")
    parser.add_argument("out", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--sites", nargs="*")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    all_sites = sorted(path.name for path in args.archive.iterdir() if path.is_dir())
    assert len(all_sites) == 100, len(all_sites)
    sites = args.sites or all_sites
    args.work.mkdir(parents=True, exist_ok=True)
    jobs = [
        (
            args.archive,
            args.out,
            args.work,
            site_key,
            all_sites.index(site_key),
            args.networks / site_key / "net.net.xml",
        )
        for site_key in sites
    ]
    with ProcessPoolExecutor(args.workers) as executor:
        for site_key, status in executor.map(_site_job, jobs):
            print(site_key, status, flush=True)


def config_template(text: str, site_key: str, route: int) -> str:
    """The run configuration of a route folder with every site / route / unit / host-specific value replaced by a
    placeholder, so that all folders of one arm share one template ({site}, {site_key}, {site_flat}, {route},
    {timing}, {norm_bus}, {norm_car}, {pen_scale}, {checkpoint}, {path}).

    Args:
        text: the folder's resolved_experiment_config.yaml.
        site_key: the site's folder name (`city__id`).
        route: the folder's route seed.

    Returns:
        The config overrides as indented JSON with placeholders.
    """
    import re

    import yaml

    overrides = yaml.load(text, Loader=yaml.CSafeLoader)["config_overrides_input"]

    def walk(value, dotted_key="") -> Any:
        """Copy of `value` with the unit, checkpoint and absolute-path values replaced by placeholders."""
        if isinstance(value, dict):
            return {name: walk(child, f"{dotted_key}.{name}" if dotted_key else name) for name, child in value.items()}
        if isinstance(value, list):
            return [walk(child, dotted_key) for child in value]
        if dotted_key.endswith("reward_scales.mean_delay_bus"):
            return "{norm_bus}"
        if dotted_key.endswith("reward_scales.mean_delay_nonbus"):
            return "{norm_car}"
        if dotted_key.endswith("nonbus_tail_guardrail.scale"):
            return "{pen_scale}"
        if dotted_key == "model_path":
            return "{checkpoint}"
        if isinstance(value, str) and any(part.startswith("/") for part in value.split()):
            return "{path}"
        return value

    overrides = walk(overrides)
    for section in ("reward_scales",):
        if isinstance(overrides.get(section), dict):
            overrides[section] = {
                objective: ("{norm_bus}" if "bus" in objective and "nonbus" not in objective else "{norm_car}")
                for objective in overrides[section]
            }
    template = json.dumps(overrides, sort_keys=True, indent=1)
    city, intersection_id = site_key.split("__")
    template = (
        template.replace(site_key, "{site_key}")
        .replace(f"{city}/{intersection_id}", "{site}")
        .replace(f"{city}_{intersection_id}", "{site_flat}")
    )
    # route seeds as whole numbers only (the timing seed is route + 1000)
    template = re.sub(rf"(?<!\d){route + 1000}(?!\d)", "{timing}", template)
    template = re.sub(rf"(?<!\d){route}(?!\d)", "{route}", template)
    return template


# rows.csv columns not copied to episodes.parquet (seeds and per-run bookkeeping)
ROWS_DROP = {
    "_route_seed",
    "_seed",
    "_seed_run_id",
    "_timing_seed",
    "route_seed",
    "seed",
    "timing_seed",
    "n_eval_episodes",
    "setpoint_idx",
}


def summaries(traj: Path, keys: list[str]) -> pd.DataFrame:
    """The environment's per-episode summary (rows.csv): every numeric column except seeds; one row per episode.

    Args:
        traj: the archive's trajectories folder.
        keys: site keys (`city__id`).

    Returns:
        DataFrame with the summary columns plus site, arm, route, episode_in_folder.
    """
    tables = []
    for site_key in keys:
        for arm, route, folder, episode_dirs in folder_episodes(traj / site_key):
            summary = pd.read_csv(folder / "rows.csv")
            summary = summary[
                [
                    column
                    for column in summary.columns
                    if pd.api.types.is_numeric_dtype(summary[column])
                    and column not in ROWS_DROP
                    and column not in COUNTERS
                ]
            ]
            tables.append(
                summary.assign(
                    site=site_key.replace("__", "/"), arm=arm, route=route, episode_in_folder=np.arange(len(summary))
                )
            )
    return pd.concat(tables, ignore_index=True)


def finalize(out: Path, work: Path, site_list: Path, units: Path, view_index: Path, traj: Path):
    """Global tables from the per-site results: episodes, route_vehicles, lanes, sites, splits, configs/.

    Args:
        out: the dataset root.
        work: the work folder with the per-site results of `main`.
        site_list: CSV of the sites (columns site, status, ...).
        units: JSON with the reward units of each site (scales and guardrail).
        view_index: CSV of the view's episodes with their split (site, route_seed, split).
        traj: the archive's trajectories folder (for the rows.csv summaries).

    Returns:
        Dict with the number of episodes, the number of route_vehicles rows and {config name: number of folders}.
    """
    site_keys = sorted(path.name.removesuffix(".done") for path in work.glob("*.done"))
    episodes = pd.concat(
        [pd.read_parquet(work / f"{site_key}.episodes.parquet") for site_key in site_keys]
    ).sort_values("episode")
    # add the rows.csv summary columns that episodes.parquet does not have yet and that vary between episodes
    summary = summaries(traj, site_keys)
    summary = summary.drop(
        columns=[
            column
            for column in summary.columns
            if column in episodes.columns and column not in ("site", "arm", "route", "episode_in_folder")
        ]
        + [
            column
            for column in ("model_path", "weights", "fallback_controller", "fallback_metrics")
            if column in summary.columns
        ]
    )
    constant_columns = [
        column
        for column in summary.columns
        if column not in ("site", "arm", "route", "episode_in_folder") and summary[column].nunique(dropna=False) <= 1
    ]
    episodes = episodes.merge(
        summary.drop(columns=constant_columns),
        on=["site", "arm", "route", "episode_in_folder"],
        how="left",
        validate="one_to_one",
    )
    episodes = episodes.drop(
        columns=[
            column
            for column in episodes.columns
            if column.startswith(("sumo_performance_", "sumo_persons_", "sumo_personTeleports_"))
        ]
    )
    episodes.to_parquet(out / "episodes.parquet", index=False, compression="zstd")
    route_vehicles = pd.concat([pd.read_parquet(work / f"{site_key}.route_vehicles.parquet") for site_key in site_keys])
    route_vehicles = route_vehicles[
        ["site", "route", "vehicle", "vehicle_id", "is_bus", "occupancy", "bus_line"]
    ].sort_values(["site", "route", "vehicle"])
    route_vehicles["occupancy"] = route_vehicles.occupancy.astype("float32")
    route_vehicles.to_parquet(out / "route_vehicles.parquet", index=False, compression="zstd", compression_level=9)
    pd.concat([pd.read_parquet(work / f"{site_key}.lanes.parquet") for site_key in site_keys]).to_parquet(
        out / "lanes.parquet", index=False, compression="zstd"
    )
    exceptions = [
        pd.read_parquet(path)
        for path in (work / f"{site_key}.exceptions.parquet" for site_key in site_keys)
        if path.exists()
    ]
    exceptions = (
        pd.concat(exceptions).sort_values(["episode", "vehicle"]) if exceptions else pd.DataFrame(columns=EXC_COLUMNS)
    )
    exceptions.astype({"episode": "int32", "vehicle": "uint16"}).to_parquet(
        out / "crossing_exceptions.parquet", index=False
    )
    # sites.parquet: the site list plus each site's reward units
    sites = pd.read_csv(site_list, comment="#")
    units_by_site = json.loads(units.read_text())
    sites["site_key"] = sites.site.str.replace("/", "__")
    for column, unit_value in (
        ("unit_lo_bus", lambda site_units: site_units["scales"]["mean_delay_bus"][0]),
        ("unit_hi_bus", lambda site_units: site_units["scales"]["mean_delay_bus"][1]),
        ("unit_lo_car", lambda site_units: site_units["scales"]["mean_delay_nonbus"][0]),
        ("unit_hi_car", lambda site_units: site_units["scales"]["mean_delay_nonbus"][1]),
        ("unit_pen_coef", lambda site_units: site_units["guardrail"]["coefficient"]),
        ("unit_pen_threshold", lambda site_units: site_units["guardrail"]["threshold"]),
        ("unit_pen_scale", lambda site_units: site_units["guardrail"]["scale"]),
        ("unit_pen_alpha", lambda site_units: site_units["guardrail"]["alpha"]),
    ):
        sites[column] = [float(unit_value(units_by_site[site])) for site in sites.site]
    sites.drop(columns=["status", "site_key"]).to_parquet(out / "sites.parquet", index=False)
    view_episodes = pd.read_csv(view_index)
    splits = (
        view_episodes.groupby(["site", "route_seed"])
        .split.first()
        .reset_index()
        .rename(columns={"route_seed": "route"})
    )
    splits.to_parquet(out / "view_splits.parquet", index=False)
    # configs/: route folders with the same config template share one file; per arm, the most common template is
    # named after the arm, the others <arm>__2, <arm>__3, ...
    templates = {}  # arm -> {template text -> [route folders]}
    for site_key in site_keys:
        for config in json.loads((work / f"{site_key}.configs.json").read_text()):
            templates.setdefault(config["arm"], {}).setdefault(
                config_template(config["text"], site_key, config["route"]), []
            ).append(f"{site_key}/{config['arm']}/route{config['route']}")
    (out / "configs").mkdir(exist_ok=True)
    report, config_of_folder = {}, {}
    for arm, variants in sorted(templates.items()):
        for rank, (text, folders) in enumerate(sorted(variants.items(), key=lambda variant: -len(variant[1]))):
            name = arm if rank == 0 else f"{arm}__{rank + 1}"
            (out / "configs" / f"{name}.json").write_text(text + "\n")
            report[name] = len(folders)
            for folder in folders:
                config_of_folder[folder] = name
    episodes["config"] = [
        config_of_folder[f"{site.replace('/', '__')}/{arm}/route{route}"]
        for site, arm, route in zip(episodes.site, episodes.arm, episodes.route)
    ]
    episodes.to_parquet(out / "episodes.parquet", index=False, compression="zstd")
    return dict(episodes=len(episodes), route_vehicles=len(route_vehicles), configs=report)


def copy_scenarios(out: Path, scen: Path):
    """Networks (one per site) and the all-IZ scenario tables, byte copies.

    Args:
        out: the dataset root.
        scen: the scenario folder (networks/<site>/net.net.xml, audit/, simulated_loss/, selection/, splits/).
    """
    import shutil

    (out / "networks").mkdir(parents=True, exist_ok=True)
    for site_dir in sorted((scen / "networks").iterdir()):
        shutil.copyfile(site_dir / "net.net.xml", out / "networks" / f"{site_dir.name}.net.xml")
    for subfolder in ("audit", "simulated_loss", "selection"):
        shutil.copytree(scen / subfolder, out / "scenarios" / subfolder, dirs_exist_ok=True)
    shutil.copyfile(scen / "splits" / "splits.csv", out / "scenarios" / "splits.csv")


if __name__ == "__main__":
    main()
