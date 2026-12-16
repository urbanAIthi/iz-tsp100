# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Meaning, unit and resolution of every column of the release tables (used to write LAYOUT.md)."""

# table -> column -> (unit, resolution / storage, meaning)
COLUMNS = {
    "decisions": {
        "episode": ("-", "int32", "episode key (episodes.episode)"),
        "step": ("-", "int16", "decision index 0-1799; time = 3600 + 4·step s"),
        "current_phase": ("-", "int8", "active green phase (index into static green phases)"),
        "previous_phase": ("-", "int8", "previous green phase"),
        "time_in_phase": ("s", "0.5 s (lossless)", "time since the active phase started (controller clock)"),
        "max_green_remaining": ("s", "0.5 s (lossless)", "time until the controller's maximum green"),
        "min_green_satisfied": ("-", "bool", "minimum green reached (controller's limits)"),
        "requested_action": (
            "-",
            "int8, null",
            "phase requested by an RL policy; equal to executed for fixed time / rule TSP; null for the max-pressure family",
        ),
        "executed_action": ("-", "int8", "green phase chosen at the decision"),
        "action_type": ("-", "dictionary", "logger's action type (hold, switch, controller_hold, ...)"),
        "transition_inserted": ("-", "bool", "the switch inserted a yellow / all-red transition"),
        "invalid_requested": ("-", "bool", "requested action outside the mask"),
        "action_mask": (
            "-",
            "uint8 bit field",
            "bit i set = green phase i feasible under the controller's green limits",
        ),
        "phase_last_seen": ("s", "list of 0.5 s (lossless)", "time since each green phase was last served"),
        "signal_state": ("-", "dictionary", "SUMO state string of the controlled signal"),
        "is_yellow": ("-", "bool", "signal shows yellow"),
        "is_red": ("-", "bool", "all-red stage"),
        "is_red_yellow": ("-", "bool", "red-yellow stage"),
        "next_phase_is_red": ("-", "bool", "next program stage is all-red"),
    },
    "vehicles": {
        "episode": ("-", "int32", "episode key"),
        "vehicle": ("-", "uint16", "vehicle number within (site, route) = route_vehicles.vehicle (vehicle_id order)"),
        "step": ("-", "int16, per-vehicle difference", "decision index (rows sorted by vehicle, then step)"),
        "lane": ("-", "int16, per-vehicle difference", "SUMO lane (lanes.lane of the site)"),
        "mapped_lane": (
            "-",
            "int8, per-vehicle difference",
            "incoming lane of the controlled signal the vehicle is mapped to (index into static incoming_lanes)",
        ),
        "link": (
            "-",
            "int8, per-vehicle difference, -1 = none",
            "next link of the controlled signal (movement link-<link>)",
        ),
        "distance": ("m", "0.1 m, per-vehicle difference", "distance to the stop line (0-250)"),
        "speed": ("m/s", "0.001 m/s floor (positive speeds >= 0.001), per-vehicle difference", "speed"),
        "accel": ("m/s²", "0.01, per-vehicle difference", "acceleration"),
        "waiting": ("s", "0.5 s (lossless), per-vehicle difference", "SUMO waiting time"),
        "acc_waiting": ("s", "0.5 s (lossless), per-vehicle difference", "SUMO accumulated waiting time"),
        "time_loss": ("s", "0.1 s, per-vehicle difference", "SUMO time loss of the trip so far"),
        "entry_time": (
            "s",
            "0.5 s (lossless), per-vehicle difference",
            "entry into the 250 m region (a vehicle can re-enter)",
        ),
        "schedule_dev": ("s", "0.001 s (lossless), null for cars", "bus timetable deviation"),
        "idle_co2": ("IZ model", "float32", "idle CO2 estimate of IntersectionZoo's emission model"),
        "eta_bus": (
            "s",
            "float32, null for cars and standing buses",
            "bus distance / speed (the nearest-bus ETA feature)",
        ),
        "distance_bus": (
            "m",
            "float32, null for cars",
            "bus distance to the stop line at full precision (nearest-bus selection and distance feature)",
        ),
    },
    "crossings": {
        "episode": ("-", "int32", "episode key"),
        "vehicle": ("-", "uint16", "vehicle number (route_vehicles)"),
        "censor_reason": (
            "-",
            "int8",
            "0 completed, 1 episode_end, 2 teleported, 3 teleported (logged time-loss status 'censored')",
        ),
        "entry_time": ("s", "0.5 s (lossless)", "entry into the 250 m region"),
        "exit_time": ("s", "0.5 s (lossless), null if censored", "exit from the intersection"),
        "entry_lane": ("-", "int16", "lane at entry (lanes.lane)"),
        "time_loss_exit": ("s", "0.01 s, null if unavailable", "SUMO time loss at exit"),
        "exit_step": ("-", "int16, null", "decision index at exit"),
        "last_seen_time": ("s", "0.5 s (lossless), null", "last time the vehicle was seen in the region"),
        "last_distance": ("m", "0.01 m, null", "last observed distance to the stop line"),
    },
}

DERIVED = {
    "vehicles": [
        ("time_s", "3600 + 4·step"),
        ("accumulated_delay_s", "max(0, time − entry_time − 250 / v_max(mapped lane))  (v_max: static speed_limits)"),
        ("normalized_delay", "max(0, (time − entry_time − ff) / (ff + 1e-6)), ff = 250 / v_max(mapped lane)"),
        ("eta_to_stopline_s", "buses: eta_bus; cars: distance / speed (null at speed 0)"),
        ("queue_flag", "speed < 1 m/s"),
        (
            "position_on_lane_m",
            "lanes.offset(lane[, mapped lane]) − distance (the offset depends on the mapped lane for 23 lanes at 8 sites)",
        ),
        ("edge_id", "lane id without its last '_<k>'"),
        ("movement_id", "'link-<link>'"),
        ("approach_id", "static lane_to_approach_mapping[mapped lane]"),
        (
            "served_by_candidate_phases / served_by_current_phase",
            "static phase_states[p][link] is 'g' or 'G' (current: p = decisions.current_phase)",
        ),
        ("snapshot_order", "rank of the vehicle number within the decision"),
        ("vehicle_id, is_bus, occupancy, bus_route_id", "route_vehicles"),
        ("vehicle_type, route_id", "'vType_' + vehicle_id, '!' + vehicle_id"),
        (
            "at_bus_stop, dwell_time_p0/mean/std",
            "constant: False / 0 for buses, null for cars (no stops are simulated)",
        ),
    ],
    "decisions": [
        ("time_s, episode_id", "3600 + 4·step; episodes.episode_id (also in the vehicle and crossing tables)"),
        (
            "raw_objective_reward(t)",
            "−[mean accumulated delay of buses, of cars] at decision t+1 (0 if none); last decision: episodes.raw_last_bus/car",
        ),
        ("normalized_objective_reward", "(raw − norm_lo) / (norm_hi − norm_lo)  (episodes.norm_*)"),
        (
            "reward_tail_delay_cvar(t) / instant_tail_delay_cvar(t)",
            "mean of the worst ceil(10 %) car delays at decision t+1 / t; last: episodes.tail_last",
        ),
        ("shared_penalty", "pen_coef · max(0, reward_tail − pen_threshold) / pen_scale"),
        ("penalized_objective_reward = weighted_reward_before_clip", "normalized − shared_penalty"),
        ("vector_reward", "clip(penalized, −600, 100); vector_reward_bus/nonbus its entries, vector_reward_all null"),
        ("scalar_reward, behavior_scalar_reward", "sum(vector_reward); [w, 1−w] · penalized"),
        (
            "reward_weights = objective_reward_weights, behavior_preference, wbus",
            "episodes.reward_weight_*, [w, 1−w], w",
        ),
        ("num_vehicles_detected, num_buses_detected", "vehicle rows of the decision (all, buses)"),
        ("instant_bus/nonbus/all_delay", "sum of accumulated delay of the decision's buses / cars / all"),
        ("is_switch, num_feasible_actions", "executed ≠ current; popcount(action_mask)"),
    ],
    "crossings": [
        ("completed, status, censored", "censor_reason == 0"),
        ("censor_reason (text)", "codes 1 → episode_end, 2 and 3 → teleported"),
        ("completed_crossing_time_s", "exit_time − entry_time"),
        ("free_flow_time_s", "250 / v_max(entry lane)"),
        ("delay_at_exit_s", "max(0, crossing time − free flow time)"),
        (
            "time_loss_status",
            "observed_at_exit if completed and time_loss_exit present; censored for codes 1 and 3; else unavailable",
        ),
        (
            "vehicle_id, vehicle_type, is_bus",
            "route_vehicles; vehicle_type '' and is_bus False for a vehicle without vehicle rows (logger)",
        ),
    ],
}

EPISODES = {
    "episode": "episode key 0-57,999 (site index · 580 + position within the site)",
    "site, arm, route, episode_in_folder": "intersection 'city/id', controller arm, route seed, position of the episode in its run (RL: weight order)",
    "episode_id": "the logger's episode identifier (episode-<n>; at dallas/61 and dallas/710 not equal to the position, after the de-duplication of re-run collection jobs)",
    "w": "bus weight the controller acted for (0.5 for classical controllers)",
    "controller": "controller name of the logger",
    "timing_seed": "bus timing seed = route + 1000",
    "sumo_seed, scenario_seed, seed": "SUMO seed, scenario (timing) seed and logger episode seed",
    "policy_training_seed, checkpoint_identity, checkpoint_step": "RL policy: training seed, SHA-256 identity and step (250,000) of the checkpoint; null for classical",
    "collection_mode": "deterministic (greedy) for every arm",
    "source_revision, sumo_version": "logger revision (17c4675b, or b4f9d9cb for fixed time, rule TSP and original MP-TSP at 92 sites) and SUMO version",
    "net_sha256, route_sha256, static_id": "SHA-256 of the network and route files of the run; static file identity",
    "min_green, max_green, yellow, all_red": "the controller's green limits and transition times as logged (s)",
    "normalization_id, norm_lo_bus, norm_hi_bus, norm_lo_car, norm_hi_car": "reward normalization of the run: range [m, M] of the raw objectives (s)",
    "pen_coef, pen_threshold, pen_scale, pen_alpha": "shared tail penalty: κ, 120 s threshold, scale s, CVaR level",
    "reward_weight_bus, reward_weight_car": "objective weights of the logged reward",
    "raw_last_bus, raw_last_car, tail_last": "inputs of the last decision's reward (state after the window, not logged elsewhere)",
    "decisions_start/rows, vehicles_start/rows, crossings_start/rows": "row range of the episode in its site file of each table",
    "config": "name of the configuration template in configs/",
    "vehicles_loaded ... collisions": "SUMO / environment counters of the 2 h window (vehicle accounting)",
    "sumo_vehicles_*, sumo_teleports_*, sumo_safety_*": "SUMO statistic-output of the run; set only for the last episode of a run (the file was overwritten by every run)",
    "other columns (Car_delay, Bus_delay, ..., completed_trips, open_in_range_end, phase_change_count, standstill_*, tsp_*, ...)": "the environment's per-episode summary (rows.csv): its own aggregates, kept because they are not always equal to what the tables give; standstill_* for classical arms only",
}

OTHER_TABLES = {
    "sites.parquet": "one row per intersection: site, city, phases, phase_group, fold (0-4), origin (release = first draw, new = added in step 3, draw20261028 = replacement in step 4), draw_rank, class, and the per-site reward units of the learning view (unit_lo/hi_bus/car, unit_pen_coef/threshold/scale/alpha)",
    "route_vehicles.parquet": "one row per vehicle of a (site, route): vehicle number (= order of vehicle_id), vehicle_id, is_bus, occupancy (float32, persons), bus_line (null for cars)",
    "lanes.parquet": "per site lane: lane number, lane_id, mapped_lane (-1 = any; else the offset holds for that mapped lane only), offset (m; position on lane = offset − distance; null for lanes no vehicle row names)",
    "view_splits.parquet": "train / validation split of every (site, route) of the released learning view",
    "crossing_exceptions.parquet": "545 crossing records whose logged is_bus / vehicle_type deviate from the rule (teleported vehicles without vehicle rows): episode, vehicle, logged is_bus, logged vehicle_type empty",
}
