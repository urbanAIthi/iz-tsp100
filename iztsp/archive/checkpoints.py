# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""The released policy files (checkpoints/) made from the training checkpoints of the per-site RL policies."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def strip(checkpoint: Path, out: Path, site: str, seed: int) -> str:
    """Convert an original training checkpoint (torch) to a policy file (numpy) that holds only the Q-network.

    Args:
        checkpoint: the torch checkpoint with `q_net_state_dict` and `training_state`.
        out: the .npz file to write (arrays w<i>, b<i> and a JSON `meta`).
        site: intersection as "city/id", stored in the metadata.
        seed: policy training seed, stored in the metadata.

    Returns:
        The SHA-256 of the original checkpoint file.
    """
    import hashlib

    import torch

    checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint_data["q_net_state_dict"]
    # the Linear layers' parameter prefixes (e.g. "net.0", "net.2"), in layer order
    layer_names = sorted({key.rsplit(".", 1)[0] for key in state_dict}, key=lambda name: int(name.split(".")[1]))
    arrays = {}
    for i, layer_name in enumerate(layer_names):
        arrays[f"w{i}"] = state_dict[f"{layer_name}.weight"].numpy()
        arrays[f"b{i}"] = state_dict[f"{layer_name}.bias"].numpy()
    phases = arrays[f"w{len(layer_names) - 1}"].shape[0] // 2  # the output layer has phases x 2 objectives
    checkpoint_sha256 = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    meta = dict(
        site=site,
        seed=seed,
        layers=len(layer_names),
        phases=phases,
        input=int(arrays["w0"].shape[1]),
        activation="relu",
        weights=["w_bus", "w_car"],
        step=int(checkpoint_data["training_state"]["global_step"]),
        source=f"{Path(checkpoint).name}:sha256:{checkpoint_sha256}",
    )
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)
    return checkpoint_sha256
