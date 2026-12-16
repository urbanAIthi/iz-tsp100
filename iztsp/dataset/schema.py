# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The IZ-TSP100 format: decision times, the vehicle region, tables, column types and fixed-point scales (the one
definition the converter, the loader and the learning code use)."""

import pyarrow as pa

# Decision d of an episode is at T0 + DT * d (s); the vehicles table covers the vehicles up to RANGE (m) before the stop
# line of the controlled signal.
T0, DT = 3600.0, 4.0
RANGE = 250.0

# Fixed-point columns: stored integer = round(value / scale) (floor for speed, which keeps speed < 1 m/s exact).
SCALE = {
    "time_in_phase": 0.5,
    "max_green_remaining": 0.5,
    "phase_last_seen": 0.5,
    "distance": 0.1,
    "speed": 0.001,
    "accel": 0.01,
    "waiting": 0.5,
    "acc_waiting": 0.5,
    "time_loss": 0.1,
    "schedule_dev": 0.001,
    "entry_time": 0.5,
    "exit_time": 0.5,
    "time_loss_exit": 0.01,
    "last_seen_time": 0.5,
    "last_distance": 0.01,
}
# Integer columns that can be missing -> the code stored for "missing" (the loader reads them as Int16 with <NA>).
NULL_INT = {"requested_action": -1, "link": -1}

DECISIONS = pa.schema(
    [
        ("episode", pa.int32()),
        ("step", pa.int16()),
        ("current_phase", pa.int8()),
        ("previous_phase", pa.int8()),
        ("time_in_phase", pa.uint16()),
        ("max_green_remaining", pa.uint16()),
        ("min_green_satisfied", pa.bool_()),
        ("requested_action", pa.int8()),
        ("executed_action", pa.int8()),
        ("action_type", pa.dictionary(pa.int8(), pa.string())),
        ("transition_inserted", pa.bool_()),
        ("invalid_requested", pa.bool_()),
        ("action_mask", pa.uint8()),
        ("phase_last_seen", pa.list_(pa.uint16())),
        ("signal_state", pa.dictionary(pa.int16(), pa.string())),
        ("is_yellow", pa.bool_()),
        ("is_red", pa.bool_()),
        ("is_red_yellow", pa.bool_()),
        ("next_phase_is_red", pa.bool_()),
    ]
)

# Vehicle rows are ordered by (episode, vehicle, step). The columns in DIFF hold the difference to the vehicle's
# previous row (its first row holds the value itself); `load.integrate` integrates them.
VEHICLES = pa.schema(
    [
        ("episode", pa.int32()),
        ("vehicle", pa.uint16()),
        ("step", pa.int16()),
        ("lane", pa.int16()),
        ("mapped_lane", pa.int8()),
        ("link", pa.int8()),
        ("distance", pa.int16()),
        ("speed", pa.int16()),
        ("accel", pa.int16()),
        ("waiting", pa.int16()),
        ("acc_waiting", pa.int32()),
        ("time_loss", pa.int32()),
        ("entry_time", pa.int16()),
        ("schedule_dev", pa.int32()),
        ("idle_co2", pa.float32()),
        ("eta_bus", pa.float32()),
        ("distance_bus", pa.float32()),
    ]
)
DIFF = [
    "step",
    "lane",
    "mapped_lane",
    "link",
    "distance",
    "speed",
    "accel",
    "waiting",
    "acc_waiting",
    "time_loss",
    "entry_time",
]

CROSSINGS = pa.schema(
    [
        ("episode", pa.int32()),
        ("vehicle", pa.uint16()),
        ("censor_reason", pa.int8()),
        ("entry_time", pa.uint16()),
        ("exit_time", pa.uint16()),
        ("entry_lane", pa.int16()),
        ("time_loss_exit", pa.uint32()),
        ("exit_step", pa.int16()),
        ("last_seen_time", pa.uint16()),
        ("last_distance", pa.uint16()),
    ]
)

# Parquet encodings: vehicle rows are ordered by (episode, vehicle, step), so kinematics change little between rows
DELTA = ["episode", "vehicle"]  # monotone: Parquet DELTA_BINARY_PACKED
