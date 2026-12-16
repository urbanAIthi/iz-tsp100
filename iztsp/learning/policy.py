# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The per-site RL policies (checkpoints/): observation, network and action selection, with numpy only.

Each policy is a preference-conditioned envelope Q-network (morl-baselines QNet): input = flat observation of the
intersection + the weight vector [w_bus, w_car]; four Linear layers of 256 units with ReLU and a Linear output of
phases x 2 objectives; the action is the feasible phase with the largest w . Q(s, a). The observation is the
movement state with queue and pressure features (`TransferableMovementSCObservation` of the simulation
environment): per movement the 15 features of `state.movement_state` + log1p of the vehicles and
queued vehicles on its incoming lane, a movement mask, per phase the 7 features of `state.phase_state` (timing under
the policy's own limits, max green 120 s) with the timing cleaned (time in phase / 120, maximum-green remaining 0,
last seen clipped at 1) + pressure margin (signed log1p) + log1p of the served queued and served vehicles, a phase
mask, and the phase-to-movement incidence, flattened in this order.

    from iztsp.learning.policy import Policy
    pi = Policy.load("checkpoints/atlanta__140__seed5611.npz")
    a = pi.act(observation, w=0.5, mask=feasible)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..dataset.schema import RANGE
from . import state

# vehicles that fit on a lane of the 250 m state region (7.5 m each): turns the movement densities back into counts
CAPACITY = RANGE / 7.5


def _slog1p(x):
    """Signed log1p, sign(x) * log(1 + |x|), elementwise."""
    return np.sign(x) * np.log1p(np.abs(x))


def lane_groups(static: dict) -> np.ndarray:
    """Group the movements of an intersection by their incoming lane.

    Args:
        static: the intersection's static description (`Dataset.static`).

    Returns:
        [movements] int array: for every movement (in `movement_ids` order) the index of its incoming lane, numbered
        in order of first appearance; movements that share a lane share the index.
    """
    movement_lanes = [str(static["movement_to_incoming_lane"][str(m)]) for m in static["movement_ids"]]
    lane_index = {lane: i for i, lane in enumerate(dict.fromkeys(movement_lanes))}
    return np.asarray([lane_index[lane] for lane in movement_lanes])


def sc_observation(static: dict, movement: np.ndarray, phase: np.ndarray, max_green: float = 120.0) -> np.ndarray:
    """Flat observations of the released RL policies for every decision of an episode.

    The layout is described in the module docstring: per movement the 15 state features + log1p of the vehicles and
    of the queued vehicles on its incoming lane; a movement mask (ones); per phase the 7 state features with cleaned
    timing + pressure margin + log1p of the served queued and served vehicles; a phase mask (ones); the
    phase-to-movement incidence.

    Args:
        static: the intersection's static description (`Dataset.static`).
        movement: [T, M, 15] movement state (`state.movement_state`).
        phase: [T, P, 7] phase state (`state.phase_state`), computed with the same `max_green`.
        max_green: the controller's maximum green in seconds; the time in phase is re-expressed relative to 120 s.

    Returns:
        [T, M * 17 + M + P * 10 + P + P * M] float32 observations.
    """
    incidence = state.incidence(static)  # [P, M], 1 where the phase serves the movement
    num_steps, num_movements, num_phases = movement.shape[0], movement.shape[1], phase.shape[1]
    lane_group = lane_groups(static)
    same_lane = (lane_group[:, None] == lane_group[None, :]).astype(np.float32)  # [M, M]
    # densities back to counts per movement
    vehicle_count = np.rint(movement[..., 0] * CAPACITY)
    queue_count = np.rint(movement[..., 1] * CAPACITY)
    # counts on each movement's incoming lane (summed over the movements that share the lane)
    lane_queue, lane_vehicles = queue_count @ same_lane.T, vehicle_count @ same_lane.T
    pressure = lane_queue @ incidence.T  # [T, P] queued vehicles on the lanes of the movements a phase serves
    # margin of each phase over the best other phase (for the best phase: over the second best)
    sorted_pressure = np.sort(pressure, axis=-1)
    highest, second_highest = (
        sorted_pressure[:, -1:],
        (sorted_pressure[:, -2:-1] if num_phases > 1 else sorted_pressure[:, -1:]),
    )
    best_other = np.where(pressure >= highest, second_highest, highest)
    pressure_margin = _slog1p(pressure - best_other)
    served_queue, served_vehicles = queue_count @ incidence.T, vehicle_count @ incidence.T
    # timing features as the policies saw them: time in phase / 120 s, no maximum-green remaining, last seen <= 1
    phase_features = phase.astype(np.float32).copy()
    phase_features[..., 2] *= max_green / 120.0
    phase_features[..., 4] = 0.0
    phase_features[..., 1] = np.minimum(phase_features[..., 1], 1.0)
    phase_features = np.concatenate(
        [
            phase_features,
            pressure_margin[..., None],
            np.log1p(served_queue)[..., None],
            np.log1p(served_vehicles)[..., None],
        ],
        -1,
    )
    movement_features = np.concatenate(
        [movement, np.log1p(lane_vehicles)[..., None], np.log1p(lane_queue)[..., None]], -1
    )
    parts = [
        movement_features.reshape(num_steps, -1),
        np.ones((num_steps, num_movements)),  # movement mask
        phase_features.reshape(num_steps, -1),
        np.ones((num_steps, num_phases)),  # phase mask
        np.broadcast_to(incidence.reshape(1, -1), (num_steps, num_phases * num_movements)),
    ]
    return np.concatenate(parts, axis=1).astype(np.float32)


class Policy:
    """A released per-site policy: an MLP Q-network with one Q value per (phase, objective).

    Attributes:
        layers: [(weight [out, in], bias [out])] of the Linear layers, in order; ReLU between them.
        phases: number of green phases (actions).
        meta: the policy file's metadata (site, seed, training step, source checkpoint, ...).
    """

    def __init__(self, layers: list[tuple[np.ndarray, np.ndarray]], phases: int, meta: dict):
        self.layers, self.phases, self.meta = layers, phases, meta

    @classmethod
    def load(cls, path: str | Path) -> Policy:
        """Load a policy file (checkpoints/<city>__<id>__seed<seed>.npz, written by `strip`)."""
        archive = np.load(path)
        meta = json.loads(str(archive["meta"]))
        layers = [(archive[f"w{i}"], archive[f"b{i}"]) for i in range(meta["layers"])]
        return cls(layers, meta["phases"], meta)

    def q(self, obs: np.ndarray, w: float) -> np.ndarray:
        """Q values of every phase and objective.

        Args:
            obs: [T, obs] observations (`sc_observation`).
            w: bus weight; the network input is the observation followed by [w, 1 - w].

        Returns:
            [T, phases, 2] Q values for the objectives (bus, car).
        """
        preference = np.broadcast_to(np.array([w, 1 - w], np.float32), (len(obs), 2))
        activation = np.concatenate([obs, preference], 1).astype(np.float32)
        for i, (weight, bias) in enumerate(self.layers):
            activation = activation @ weight.T + bias
            if i < len(self.layers) - 1:
                activation = np.maximum(activation, 0.0)
        return activation.reshape(len(obs), self.phases, 2)

    def scores(self, obs: np.ndarray, w: float) -> np.ndarray:
        """[T, phases] scalarized values [w, 1 - w] . Q(s, a) for observations [T, obs] at bus weight w."""
        return np.einsum("r,tar->ta", np.array([w, 1 - w], np.float32), self.q(obs, w))

    def act(self, obs: np.ndarray, w: float, mask: np.ndarray) -> np.ndarray:
        """Greedy actions.

        Args:
            obs: [T, obs] observations (`sc_observation`).
            w: bus weight.
            mask: [T, phases] bool, the feasible phases of each decision.

        Returns:
            [T] the feasible phase with the largest score (`scores`) at every decision.
        """
        return np.where(mask, self.scores(obs, w), -np.inf).argmax(1)
