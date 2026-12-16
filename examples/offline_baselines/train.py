# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Offline training of one model per intersection: behaviour cloning (bc), double DQN (dqn) and
discrete CQL (cql).

    uv run python train.py <state file .npz> <output .pt> --learner cql --subset all --seed 0
                           [--alpha 1.0] [--w 0.5] [--conditioned] [--exclude-routes 6629 6630]
                           [--device cuda]

Subsets: all episodes, rl (episodes of the RL policies), classical (all other controllers). The
reward is the two-objective reward scalarized at bus weight w. With --conditioned the network gets
[w, 1 - w] as extra inputs: dqn and cql draw w for every sampled transition from WEIGHTS and
scalarize its reward with it; bc gets the weight the logged controller acted for (0.5 for the
classical controllers).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

RL_PREFIX = "morl"  # arms of the per-site RL policies start with this
HIDDEN = 256  # units per hidden layer
LR = 3e-4  # Adam learning rate
BATCH = 256
UPDATES = 50_000
GAMMA = 0.975  # discount per decision
TARGET_EVERY = 1_000  # updates between copies of the network to the target network
LOG_EVERY = 1_000  # updates per entry of the training history
WEIGHTS = (0.4, 0.5, 0.6, 0.7, 0.8)  # bus weights conditioned dqn / cql draw from


def mlp(inputs: int, outputs: int) -> nn.Module:
    """The network of all learners: MLP with two hidden layers of HIDDEN units and ReLU."""
    return nn.Sequential(
        nn.Linear(inputs, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, HIDDEN),
        nn.ReLU(),
        nn.Linear(HIDDEN, outputs),
    )


def select(meta: dict, subset: str, exclude_routes: list[int]) -> np.ndarray:
    """Episodes of the training subset.

    Args:
        meta: the state file's metadata (build_state.py).
        subset: "all", "rl" (episodes of the RL policies) or "classical" (all other controllers).
        exclude_routes: routes to leave out.

    Returns:
        The selected episode keys.
    """
    episodes = meta["episodes"]
    keep = []
    for episode, arm, route in zip(episodes["episode"], episodes["arm"], episodes["route"], strict=True):
        is_rl = arm.startswith(RL_PREFIX)
        if route in exclude_routes or (subset == "rl" and not is_rl) or (subset == "classical" and is_rl):
            continue
        keep.append(episode)
    return np.asarray(keep)


def transitions(state_file, meta: dict, episodes: np.ndarray, device: str) -> dict:
    """Load the decisions of the selected episodes onto the device.

    Args:
        state_file: the loaded state file (np.load of build_state.py's output).
        meta: its metadata.
        episodes: episode keys to load.
        device: torch device.

    Returns:
        Dict of tensors over the loaded decisions (episode by episode, in step order): state, action, reward (bus,
        car), w_logged, mask; plus the indices to sample from: `td` (decisions with a next decision in the episode)
        and `all`.
    """
    num_steps = meta["steps"]
    rows = np.flatnonzero(np.isin(state_file["episode"], episodes))
    assert len(rows) == len(episodes) * num_steps
    state = torch.as_tensor(state_file["state"][rows], device=device)
    mask = torch.as_tensor(state_file["mask"][rows], device=device)
    first_rows = rows.reshape(-1, num_steps)[:, 0]
    assert (state_file["step"][first_rows] == 0).all()
    transition_index = np.arange(len(rows)).reshape(-1, num_steps)  # [episode, step] -> index in the tensors
    return dict(
        state=state,
        action=torch.as_tensor(state_file["action"][rows].astype(np.int64), device=device),
        reward=torch.as_tensor(state_file["reward_vector"][rows], device=device),
        w_logged=torch.as_tensor(state_file["w_logged"][rows], device=device),
        mask=mask,
        td=torch.as_tensor(transition_index[:, :-1].ravel(), device=device),
        all=torch.as_tensor(transition_index.ravel(), device=device),
    )


def masked(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """`scores` with the infeasible phases set to -1e9."""
    return scores.masked_fill(~mask, -1e9)


def with_weight(states: torch.Tensor, w: torch.Tensor | None) -> torch.Tensor:
    """Network input: the states, with [w, 1 - w] appended for a conditioned model (w not None)."""
    return states if w is None else torch.cat([states, w[:, None], 1.0 - w[:, None]], 1)


def train(
    state_file,
    meta: dict,
    learner: str,
    subset: str,
    seed: int,
    alpha: float,
    exclude_routes: list[int],
    device: str,
    w: float = 0.5,
    conditioned: bool = False,
):
    """Train one model on the decisions of one site.

    Args:
        state_file: the loaded state file (build_state.py).
        meta: its metadata.
        learner: "bc", "dqn" or "cql".
        subset: training episodes ("all", "rl" or "classical").
        seed: random seed.
        alpha: weight of the CQL term (cql only).
        exclude_routes: routes to leave out.
        device: torch device.
        w: bus weight that scalarizes the reward (unconditioned dqn / cql).
        conditioned: train a preference-conditioned model.

    Returns:
        (network, info, history): the trained network, the training settings and the mean losses every LOG_EVERY
        updates.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    episodes = select(meta, subset, exclude_routes)
    data = transitions(state_file, meta, episodes, device)
    input_dim = meta["state_dim"] + (2 if conditioned else 0)
    net = mlp(input_dim, meta["phases"]).to(device)
    target_net = mlp(input_dim, meta["phases"]).to(device)
    weight_choices = torch.tensor(WEIGHTS, device=device)
    target_net.load_state_dict(net.state_dict())
    optimizer = torch.optim.Adam(net.parameters(), lr=LR)
    # bc learns from every decision, dqn / cql only from decisions with a next decision
    candidates = data["all"] if learner == "bc" else data["td"]
    generator = torch.Generator(device=device).manual_seed(seed)
    history, start_time, running_sums = [], time.time(), {}
    for update in range(1, UPDATES + 1):
        batch = candidates[torch.randint(len(candidates), (BATCH,), device=device, generator=generator)]
        states, actions, masks = data["state"][batch], data["action"][batch], data["mask"][batch]
        # weight input of a conditioned model: the logged controller's weight (bc) or a drawn one (dqn / cql)
        if not conditioned:
            batch_w = None
        elif learner == "bc":
            batch_w = data["w_logged"][batch]
        else:
            batch_w = weight_choices[torch.randint(len(weight_choices), (BATCH,), device=device, generator=generator)]
        reward_w = torch.full((BATCH,), w, device=device) if batch_w is None else batch_w
        logits = net(with_weight(states, batch_w))
        if learner == "bc":
            loss = F.cross_entropy(masked(logits, masks), actions)
            metrics = dict(loss=loss)
        else:
            next_batch = batch + 1
            with torch.no_grad():
                # double DQN target: next action chosen by the network, valued by the target network
                next_masks = data["mask"][next_batch]
                next_inputs = with_weight(data["state"][next_batch], batch_w)
                best_next = masked(net(next_inputs), next_masks).argmax(1, keepdim=True)
                reward = reward_w * data["reward"][batch, 0] + (1.0 - reward_w) * data["reward"][batch, 1]
                td_target = reward + GAMMA * target_net(next_inputs).gather(1, best_next).squeeze(1)
            q_logged = logits.gather(1, actions[:, None]).squeeze(1)
            td_loss = F.smooth_l1_loss(q_logged, td_target)
            metrics = dict(td=td_loss, q=q_logged.mean().detach())
            loss = td_loss
            if learner == "cql":
                # CQL: push down the soft maximum over the feasible actions relative to the logged action
                cql_gap = (torch.logsumexp(masked(logits, masks), 1) - q_logged).mean()
                loss = td_loss + alpha * cql_gap
                metrics["gap"] = cql_gap.detach()
            metrics["loss"] = loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if learner != "bc" and update % TARGET_EVERY == 0:
            target_net.load_state_dict(net.state_dict())
        for name, value in metrics.items():
            running_sums[name] = running_sums.get(name, 0.0) + value.detach()
        if update % LOG_EVERY == 0:
            means = {name: round(float(total) / LOG_EVERY, 6) for name, total in running_sums.items()}
            history.append(dict(update=update, seconds=round(time.time() - start_time, 1), **means))
            running_sums = {}
    info = dict(
        site=meta["site"],
        learner=learner,
        subset=subset,
        seed=seed,
        alpha=alpha if learner == "cql" else None,
        exclude_routes=exclude_routes,
        episodes=int(len(episodes)),
        transitions=int(len(candidates)),
        state_dim=meta["state_dim"],
        phases=meta["phases"],
        w=None if conditioned else w,
        conditioned=conditioned,
        weights=list(WEIGHTS) if conditioned else None,
        hidden=HIDDEN,
        lr=LR,
        batch=BATCH,
        updates=UPDATES,
        gamma=GAMMA,
        target_every=TARGET_EVERY,
        seconds=round(time.time() - start_time, 1),
    )
    return net, info, history


def main() -> None:
    """Train one model and save it with its settings and training history; prints a JSON summary line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("states")
    parser.add_argument("out")
    parser.add_argument("--learner", choices=["bc", "dqn", "cql"], required=True)
    parser.add_argument("--subset", choices=["all", "rl", "classical"], required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--w", type=float, default=0.5)
    parser.add_argument("--conditioned", action="store_true")
    parser.add_argument("--exclude-routes", type=int, nargs="*", default=[])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    state_file = np.load(args.states)
    meta = json.loads(str(state_file["meta"]))
    net, info, history = train(
        state_file,
        meta,
        args.learner,
        args.subset,
        args.seed,
        args.alpha,
        args.exclude_routes,
        args.device,
        args.w,
        args.conditioned,
    )
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(state_dict={name: tensor.cpu() for name, tensor in net.state_dict().items()}, info=info, history=history),
        args.out,
    )
    print(
        json.dumps(
            dict(out=args.out, **{key: info[key] for key in ("site", "learner", "subset", "seed", "seconds")}),
            default=str,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
