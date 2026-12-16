# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Controller of a trained model and its offline check against the logged decisions.

In closed loop, a simulator adapter passes at every decision the observation of the dataset's RL
policies (the same vector as `iztsp.learning.policy.sc_observation`) and the feasible green phases:

    # w is used by conditioned models only
    action = Controller("model.pt").act(observation, mask, w=0.5)

Offline check (agreement with the logged actions by controller):

    uv run python evaluate.py <model .pt> <state file .npz> [--w 0.5]
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from train import mlp


class Controller:
    """A trained model (train.py) as a signal controller.

    Attributes:
        info: the training metadata stored with the model (state_dim, phases, conditioned, ...).
        conditioned: whether the model takes the preference [w, 1 - w] as extra input.
        net: the Q-network / policy network.
        device: torch device of the network.
    """

    def __init__(self, path: str, device: str = "cpu"):
        """Load a model saved by train.py.

        Args:
            path: the model file (.pt).
            device: torch device to run on.
        """
        checkpoint = torch.load(path, map_location=device, weights_only=False)
        self.info = checkpoint["info"]
        self.conditioned = bool(self.info.get("conditioned"))
        self.net = mlp(self.info["state_dim"] + (2 if self.conditioned else 0), self.info["phases"]).to(device)
        self.net.load_state_dict(checkpoint["state_dict"])
        self.net.eval()
        self.device = device

    @torch.no_grad()
    def scores(self, states: np.ndarray, w: float = 0.5) -> np.ndarray:
        """Score of every phase for a batch of states.

        Args:
            states: [N, state_dim] observations (any shape that flattens to that).
            w: bus weight; used by conditioned models only.

        Returns:
            [N, phases] scores (Q-values or logits); higher is better.
        """
        inputs = np.asarray(states, np.float32).reshape(len(states), -1)
        assert inputs.shape[1] == self.info["state_dim"], (inputs.shape, self.info["state_dim"])
        if self.conditioned:
            inputs = np.concatenate([inputs, np.broadcast_to(np.array([w, 1.0 - w], np.float32), (len(inputs), 2))], 1)
        return self.net(torch.as_tensor(inputs, device=self.device)).cpu().numpy()

    def act(self, observation: np.ndarray, mask, w: float = 0.5) -> int:
        """Best feasible phase for one observation.

        Args:
            observation: the observation of one decision.
            mask: feasible phases (booleans; entries beyond the model's phases are ignored).
            w: bus weight; used by conditioned models only.

        Returns:
            The chosen green phase index.
        """
        phase_scores = self.scores(np.asarray(observation)[None], w)[0]
        return int(np.where(np.asarray(mask, bool)[: len(phase_scores)], phase_scores, -np.inf).argmax())


def main() -> None:
    """Print the model's agreement with the logged actions (overall and per controller arm) as JSON."""
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("states")
    parser.add_argument("--w", type=float, default=0.5)
    args = parser.parse_args()
    controller = Controller(args.model)
    state_file = np.load(args.states)
    meta = json.loads(str(state_file["meta"]))
    arm_of_episode = dict(zip(meta["episodes"]["episode"], meta["episodes"]["arm"], strict=True))
    # score the states in batches of 65,536
    scores = np.concatenate(
        [
            controller.scores(state_file["state"][start : start + 65536], args.w)
            for start in range(0, len(state_file["state"]), 65536)
        ]
    )
    agrees = np.where(state_file["mask"], scores, -np.inf).argmax(1) == state_file["action"]
    arm = np.array([arm_of_episode[episode] for episode in state_file["episode"]])
    by_arm = {arm_name: round(float(agrees[arm == arm_name].mean()), 4) for arm_name in sorted(set(arm))}
    print(json.dumps(dict(model=args.model, w=args.w, agreement=round(float(agrees.mean()), 4), by_arm=by_arm)))


if __name__ == "__main__":
    main()
