"""Capacity of TL and demand_version 4."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import sumolib

from intersection_zoo.env.config import IntersectionZooEnvConfig
from intersection_zoo.env.task_context import PathTaskContext
from intersection_zoo.sumo_adapter import capacity
from intersection_zoo.sumo_adapter.generate_files import (
    demand_plan,
    generate_temp_sumo_files,
    pathtask_route_inflows,
)

DATASET = Path(__file__).resolve().parents[1] / "dataset" / "salt-lake-city"


def _task(site: str, **kwargs) -> PathTaskContext:
    """Task of a salt-lake-city intersection with the dataset's settings (kwargs: overrides)."""
    return PathTaskContext(
        dir=DATASET / site,
        single_approach=False,
        penetration_rate=0,
        temperature_humidity="25_50",  # type: ignore[arg-type]
        electric_or_regular="REGULAR",  # type: ignore[arg-type]
        **kwargs,
    )


def _total(routes: dict) -> float:
    """Total vehicles per hour of routes {route id: (edges, lanes, flow per lane)}."""
    return sum(flow * len(lanes) for _edges, lanes, flow in routes.values())


def test_min_green_shares_solves_a_small_covering_problem() -> None:
    # two phases; lane 1 needs 0.3 in phase 0, lane 2 0.2 in phase 1, lane 3 0.4 in either
    served = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    total, shares = capacity.min_green_shares(served, np.array([0.3, 0.2, 0.4]))
    assert total == pytest.approx(0.5)
    assert (served @ shares >= np.array([0.3, 0.2, 0.4]) - 1e-12).all()
    total, shares = capacity.min_green_shares(served, np.array([0.3, 0.2, 0.7]))
    assert total == pytest.approx(0.7)
    with pytest.raises(ValueError, match="no green phase"):
        capacity.min_green_shares(np.array([[0.0, 0.0]]), np.array([0.1]))


def test_version_4_is_the_default_and_caps_each_lane_lower() -> None:
    assert _task("114").demand_version == 4
    routes_v3 = pathtask_route_inflows(_task("114", demand_version=3))
    routes_v4 = pathtask_route_inflows(_task("114", demand_version=4))
    assert set(routes_v3) == set(routes_v4)
    # approach B's line is above both caps: 900 veh/h per lane in v3, 669 in v4
    per_lane = {
        version: sum(flow for route_id, (_e, _l, flow) in routes.items() if route_id[0] == "B")
        for version, routes in ((3, routes_v3), (4, routes_v4))
    }
    assert per_lane[3] <= 900 and per_lane[4] <= capacity.LANE_CAP + 1e-9


def test_an_overloaded_site_is_scaled_to_the_target_saturation() -> None:
    task = _task("0")
    plan = demand_plan(task)
    assert plan.x > capacity.TARGET_X and plan.scale == pytest.approx(capacity.TARGET_X / plan.x)
    unscaled = _total(pathtask_route_inflows(task._replace(demand_version=3)))  # same cap below 669
    assert _total(pathtask_route_inflows(task)) < unscaled
    # every movement keeps its share: one factor per site
    routes_v4 = pathtask_route_inflows(task)
    plan_flows = {route_id: flow for route_id, (_e, _l, flow) in routes_v4.items()}
    expected = {
        route_id: flow * plan.scale
        for route_id, (_e, _l, flow) in capacity_free_routes(task).items()
    }
    assert plan_flows == pytest.approx(expected)


def capacity_free_routes(task: PathTaskContext) -> dict:
    """The task's routes before version 4's demand factor."""
    from intersection_zoo.sumo_adapter.generate_files import _pathtask_routes

    return _pathtask_routes(task)


def test_a_site_under_the_target_keeps_its_demand_and_gets_a_retimed_program(
    tmp_path: Path,
) -> None:
    task = _task("114")
    plan = demand_plan(task)
    assert plan.x < capacity.TARGET_X and plan.scale == 1.0
    net = sumolib.net.readNet(str(task.base_net_file()), withPrograms=True)
    phases = list(net.getTLS("TL").getPrograms().values())[0].getPhases()
    assert len(plan.durations) == len(phases)
    for phase_index, phase in enumerate(phases):
        if phase_index not in plan.green_index:  # yellow and all-red unchanged
            assert plan.durations[phase_index] == phase.duration
    assert sum(plan.durations) == pytest.approx(plan.cycle, abs=0.5)
    env_config = IntersectionZooEnvConfig(
        working_dir=tmp_path,
        task_context=task,
        visualize_sumo=False,
        simulation_duration=600,
        sim_step_duration=1.0,
    )
    generate_temp_sumo_files(env_config, "", 1, task)
    written = sumolib.net.readNet(str(tmp_path / "sumo/net.net.xml"), withPrograms=True)
    written_phases = list(written.getTLS("TL").getPrograms().values())[0].getPhases()
    assert [phase.duration for phase in written_phases] == plan.durations
    assert all(float(duration).is_integer() for duration in plan.durations)
    assert [phase.state for phase in written_phases] == [phase.state for phase in phases]


def test_version_3_scenarios_keep_the_dataset_program(tmp_path: Path) -> None:
    task = _task("114", demand_version=3)
    env_config = IntersectionZooEnvConfig(
        working_dir=tmp_path,
        task_context=task,
        visualize_sumo=False,
        simulation_duration=600,
        sim_step_duration=1.0,
    )
    generate_temp_sumo_files(env_config, "", 1, task)
    assert (tmp_path / "sumo/net.net.xml").read_bytes() == task.base_net_file().read_bytes()
