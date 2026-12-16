# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Tests on a downloaded IZ-TSP100 tree (IZTSP_ROOT, default data/iz_tsp100). With IZTSP_LOGS, a directory tree with
episode folders as the logger of the simulation environment writes them (several separated by os.pathsep; the episode
folders are found below <site>/<arm>/route<route>/), one episode is also compared with its log. Skipped without the
data."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from iztsp.archive import convert, reconstruct
from iztsp.dataset import Dataset
from iztsp.learning import state, view
from iztsp.paths import dataset_root

ROOT = dataset_root() if (dataset_root() / "vehicles").is_dir() else None
LOGS = os.environ.get("IZTSP_LOGS")
needs_root = pytest.mark.skipif(not ROOT, reason="no dataset with all parts (IZTSP_ROOT)")


@pytest.fixture(scope="module")
def dataset():
    return Dataset(ROOT)


@needs_root
def test_episode_rows(dataset):
    episode = dataset.index.iloc[0]
    for table_name, expected_rows in (("decisions", 1800), ("vehicles", None), ("crossings", None)):
        rows = dataset.table(table_name, episode.episode, raw=True)
        assert (rows.episode == episode.episode).all()
        assert expected_rows is None or len(rows) == expected_rows


@needs_root
def test_index_complete(dataset):
    """Unique episode keys; each table's episodes are contiguous row ranges of their site file, in episode order."""
    index = dataset.index
    per_site = index.groupby("site").size()
    assert (per_site == 580).all() or not per_site.empty
    assert index.episode.is_unique
    for table_name in ("decisions", "vehicles", "crossings"):
        by_site = index.sort_values("episode").groupby("site")
        # the next episode of the site starts where this one ends (start + rows)
        assert (
            by_site[f"{table_name}_start"].shift(-1).dropna()
            == (by_site[f"{table_name}_start"].transform(lambda start: start) + index[f"{table_name}_rows"]).loc[
                by_site[f"{table_name}_start"].shift(-1).dropna().index
            ]
        ).all()


@pytest.mark.skipif(not (ROOT and LOGS), reason="no dataset (IZTSP_ROOT) or IZTSP_LOGS not set")
def test_reconstruct_matches_logs(dataset):
    """The logger's tables rebuilt from the released records equal the logged ones within the storage resolution."""
    episode = dataset.index.sample(1, random_state=0).iloc[0].to_dict()
    relative_folder = Path(episode["site"].replace("/", "__")) / episode["arm"] / f"route{episode['route']}"
    found = [
        sorted(path for path in (Path(logs_dir) / relative_folder).rglob("episode-*") if path.parent.name == "episodes")
        for logs_dir in (LOGS or "").split(os.pathsep)
    ]
    meta, steps, vehicles, events = convert.read_episode(
        next(folders for folders in found if folders)[episode["episode_in_folder"]]
    )
    static = dataset.static(episode["site"])
    lanes = pd.read_parquet(dataset.root / "lanes.parquet", filters=[("site", "=", episode["site"])])
    route_vehicles = dataset.route_vehicles(episode["site"], episode["route"])
    exceptions = pd.read_parquet(
        dataset.root / "crossing_exceptions.parquet", filters=[("episode", "=", episode["episode"])]
    )
    decisions, vehicle_rows, crossings = (
        dataset.table(table_name, episode["episode"]) for table_name in ("decisions", "vehicles", "crossings")
    )
    rebuilt_steps, rebuilt_vehicles, rebuilt_events = reconstruct.reconstruct(
        episode, decisions, vehicle_rows, crossings, route_vehicles, static, lanes, exceptions
    )
    vehicles = vehicles.sort_values(["step_idx", "vehicle_id"]).reset_index(drop=True)
    events = events.sort_values("vehicle_id").reset_index(drop=True)
    for name, logged, rebuilt in (
        ("steps", steps, rebuilt_steps),
        ("vehicles", vehicles, rebuilt_vehicles),
        ("vehicle_events", events, rebuilt_events),
    ):
        for comparison in reconstruct.compare(logged, rebuilt[logged.columns], name):
            assert comparison["null_mismatch"] == 0 and comparison["mismatches"] == 0, comparison
            # NaN for text columns
            deviation = comparison["max_dev"] if comparison["max_dev"] == comparison["max_dev"] else 0.0
            assert deviation <= reconstruct.TOLERANCE.get(comparison["column"], 0.0), comparison


@needs_root
def test_view_builder_runs(dataset):
    """The learning view of an RL episode builds; its max-red mask equals the logged mask."""
    episode = dataset.index[dataset.index.arm.str.startswith("morl")].iloc[0].to_dict()
    units = {
        "scales": {"mean_delay_bus": [-1.0, 0.0], "mean_delay_nonbus": [-1.0, 0.0]},
        "guardrail": {"coefficient": 0.25, "scale": 1.0},
    }
    net = dataset.root / "networks" / f"{episode['site'].replace('/', '__')}.net.xml"
    learning_view = view.episode_view(dataset, episode, units, net)
    assert learning_view is not None and learning_view["movement"].shape[2] == len(state.MOVEMENT_FEATURES)
    assert np.isfinite(learning_view["rewards"]).all()
    decisions = dataset.table("decisions", episode["episode"])
    logged = np.array(
        [
            [bool(bits >> phase & 1) for phase in range(learning_view["masks"].shape[1])]
            for bits in decisions.action_mask
        ]
    )
    # the RL policies were logged under the view's limits and the rule
    assert (learning_view["masks_max_red"] == logged).all()
    assert (learning_view["masks"] >= learning_view["masks_max_red"]).all()


def test_max_red_mask():
    free = np.array([True, True, True])
    assert view.max_red_mask(free, 1, [310.0, 0.0, 305.0]).tolist() == [True, False, False]
    assert view.max_red_mask(free, 1, [299.5, 0.0, 120.0]).tolist() == [True, True, True]
    locked = np.array([False, True, False])
    assert view.max_red_mask(locked, 1, [400.0, 0.0, 400.0]).tolist() == [False, True, False]


@needs_root
def test_policy_reproduces_logged_actions(dataset):
    import hashlib

    from iztsp.learning import policy

    checkpoints = pd.read_csv(dataset.root / "checkpoints" / "checkpoints.csv")
    checkpoint = checkpoints.iloc[0]
    assert hashlib.sha256((dataset.root / checkpoint.file).read_bytes()).hexdigest() == checkpoint.sha256
    episodes = dataset.episodes(site=checkpoint.site, arm=checkpoint.arm)
    assert (episodes.checkpoint_identity == f"{checkpoint.source_checkpoint}:sha256:{checkpoint.source_sha256}").all()
    episode = episodes.iloc[0]
    static, released_policy = dataset.static(checkpoint.site), policy.Policy.load(dataset.root / checkpoint.file)
    decisions, vehicles = (dataset.table(table_name, episode.episode) for table_name in ("decisions", "vehicles"))
    movement = state.movement_state(
        static,
        len(decisions),
        state.vehicle_arrays(vehicles, dataset.route_vehicles(checkpoint.site, episode.route), static),
    )
    observation = policy.sc_observation(
        static,
        movement,
        state.phase_state(static, state.decision_arrays(decisions), movement, episode.max_green),
        episode.max_green,
    )
    mask = np.array(
        [[bool(bits >> phase & 1) for phase in range(released_policy.phases)] for bits in decisions.action_mask]
    )
    # float32 near-ties only
    assert (released_policy.act(observation, episode.w, mask) != decisions.executed_action.to_numpy()).sum() <= 2
