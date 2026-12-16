# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The two-objective reward (bus, car) of every decision, computed from the tables.

The reward of decision t is computed from the vehicles in the region at decision t + 1: the raw objectives are the
negative mean delays of the buses and of the cars, normalized with a range [lo, hi] and reduced by a penalty on the tail
(CVaR) of the car delays shared by both objectives. `objectives` gives the raw objectives and the tail, `rewards` the
reward in a site's reward units (the learning view), `tail_cvar` the tail of one decision.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-8  # keeps the normalization finite when lo == hi


def tail_cvar(delays: np.ndarray) -> float:
    """CVaR at level 0.1 of the delays of one decision: the mean of the largest ceil(10 %) of them (at least one).

    Args:
        delays: delays of the decision's vehicles (s), at least one.

    Returns:
        The CVaR in s.
    """
    sorted_delays = np.sort(delays)[::-1]
    return float(sorted_delays[: max(1, int(np.ceil(0.1 * len(sorted_delays))))].mean())


def objectives(vehicle_data: dict, num_steps: int, episode: dict):
    """Raw objectives and car-delay tail of the reward of every decision.

    The reward of decision t is computed from the vehicles at decision t + 1; for the last decision the values stored
    in the episode index (state after the window) are used.

    Args:
        vehicle_data: vehicle arrays of the episode (`state.vehicle_arrays`).
        num_steps: number of decisions.
        episode: the episode's row of the episode index (raw_last_bus, raw_last_car, tail_last).

    Returns:
        (raw, tail): raw [num_steps, 2] = -mean delay of buses / cars at t + 1 (0 without vehicles);
        tail [num_steps] = CVaR at 0.1 (mean of the worst ceil(10 %)) of the car delays at t + 1.
    """
    step, delay, is_bus = vehicle_data["step"], vehicle_data["delay"], vehicle_data["is_bus"]
    raw = np.zeros((num_steps, 2))
    for objective, selected in ((0, is_bus), (1, ~is_bus)):
        count = np.bincount(step[selected], minlength=num_steps)
        total = np.bincount(step[selected], delay[selected], minlength=num_steps)
        with np.errstate(invalid="ignore", divide="ignore"):
            raw[:, objective] = -np.nan_to_num(total / count)
    is_car = ~is_bus
    tail = np.zeros(num_steps)
    for step_number, group_delays in pd.Series(delay[is_car]).groupby(step[is_car]):
        tail[step_number] = tail_cvar(group_delays.to_numpy())
    raw = np.vstack([raw[1:], [episode["raw_last_bus"], episode["raw_last_car"]]])
    return raw, np.r_[tail[1:], episode["tail_last"]]


def rewards(episode: dict, raw: np.ndarray, reward_tail: np.ndarray, unit: dict) -> np.ndarray:
    """Penalized two-objective reward in the site's reward units (a renormalization of the logged reward).

    Args:
        episode: the episode's row of the episode index (the logged penalty parameters).
        raw: [T, 2] raw objectives (bus, car), see `objectives`.
        reward_tail: [T] car-delay tail (CVaR) of the reward, see `objectives`.
        unit: the site's reward units: {"scales": {"mean_delay_bus": [lo, hi], "mean_delay_nonbus": [lo, hi]},
            "guardrail": {"coefficient": ..., "scale": ...}}.

    Returns:
        [T, 2] float32: (raw - lo) / (hi - lo) minus the tail penalty in the site's units.
    """
    logged_penalty = (
        episode["pen_coef"] * np.maximum(0.0, reward_tail - episode["pen_threshold"]) / episode["pen_scale"]
    )
    tail_excess = (
        logged_penalty * episode["pen_scale"] / episode["pen_coef"]
    )  # the tail above the threshold, back from it
    unit_lo = np.array([unit["scales"]["mean_delay_bus"][0], unit["scales"]["mean_delay_nonbus"][0]])
    unit_hi = np.array([unit["scales"]["mean_delay_bus"][1], unit["scales"]["mean_delay_nonbus"][1]])
    guardrail = unit["guardrail"]
    normalized = (raw - unit_lo) / (unit_hi - unit_lo + EPS)
    return (normalized - (guardrail["coefficient"] * tail_excess / guardrail["scale"])[:, None]).astype(np.float32)
