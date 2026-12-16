"""Route demand from inflows.txt.

salt-lake-city/114 has an outgoing-only leg A before its approaches B, C and D. inflows.txt
holds one line per leg (A to D): the road AADT divided by the leg's incoming plus outgoing lanes.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from intersection_zoo.env.task_context import PathTaskContext
from intersection_zoo.sumo_adapter.generate_files import (
    get_turns,
    get_turns_geometric,
    pathtask_route_inflows,
)

SITE = Path(__file__).resolve().parents[1] / "dataset" / "salt-lake-city" / "114"
INFLOWS = [26557.0, 2571.333333, 15296.5, 1317.4]  # legs A, B, C, D
PEAK = 0.084


def _task(directory: Path = SITE, **kwargs) -> PathTaskContext:
    """Task of an intersection folder with the dataset's settings (kwargs: overrides)."""
    return PathTaskContext(
        dir=directory,
        single_approach=False,
        penetration_rate=0,
        temperature_humidity="25_50",  # type: ignore[arg-type]
        electric_or_regular="REGULAR",  # type: ignore[arg-type]
        **kwargs,
    )


def _per_lane(routes: dict, approach: str) -> float:
    """Vehicles per hour on each lane of an approach (sum over its routes' per-lane flows)."""
    return sum(
        flow for route_id, (_edges, _lanes, flow) in routes.items() if route_id.startswith(approach)
    )


def _shares(routes: dict, approach: str) -> dict[str, float]:
    """Share of each destination in an approach's demand, rounded to 6 digits."""
    total = _per_lane(routes, approach)
    shares: dict[str, float] = {}
    for route_id, (_edges, _lanes, flow) in routes.items():
        if route_id.startswith(approach):
            destination = route_id.split("_")[1]
            shares[destination] = shares.get(destination, 0.0) + flow / total
    return {destination: round(share, 6) for destination, share in sorted(shares.items())}


def test_the_dataset_file_has_one_line_per_leg() -> None:
    values = [float(value) for value in (SITE / "inflows.txt").read_text().split()]
    assert values == pytest.approx(INFLOWS)


def test_version_2_gives_each_approach_its_own_inflow() -> None:
    routes = pathtask_route_inflows(_task(demand_version=2))
    assert {route_id[0] for route_id in routes} == {"B", "C", "D"}
    for approach, aadt in zip("BCD", INFLOWS[1:], strict=True):
        assert _per_lane(routes, approach) == pytest.approx(min(aadt * PEAK, 900))
    # one stream per lane without the left-only lane, as before
    assert routes["BB_D"][1] == [0, 1]


def test_version_1_keeps_the_published_shift_and_4_is_the_default() -> None:
    routes = pathtask_route_inflows(_task(demand_version=1))
    # B takes A's line (capped), C takes B's, D takes C's
    assert _per_lane(routes, "B") == pytest.approx(900)
    assert _per_lane(routes, "C") == pytest.approx(INFLOWS[1] * PEAK)
    assert _per_lane(routes, "D") == pytest.approx(900)
    default = PathTaskContext(
        dir=SITE,
        single_approach=False,
        penetration_rate=0,
        temperature_humidity="25_50",  # type: ignore[arg-type]
        electric_or_regular="REGULAR",  # type: ignore[arg-type]
    )
    assert default.demand_version == 4  # corrected, geometric turns, capacity-scaled


def test_version_2_orders_turns_over_all_legs() -> None:
    routes = pathtask_route_inflows(_task(demand_version=2))
    # From B: A is to the right, D straight on, C to the left (net geometry)
    assert _shares(routes, "B") == {"A": 0.1, "C": 0.1, "D": 0.8}
    # From C (two destinations, one shared lane): B right, A straight on; the generator's
    # two-destination rule gives the first (rightmost) one 1 - left share when both have as
    # many lanes
    assert _shares(routes, "C") == {"A": 0.1, "B": 0.9}


def test_get_turns_ties_do_not_depend_on_set_order() -> None:
    # With 3 approaches instead of 4 legs, A and D tie for B (the published generator's count)
    connections = {0: ["A"], 1: ["D"], 2: ["D", "C"]}
    assert list(get_turns(connections, 3, "B", 0.1, 0.1)) == ["A", "D", "C"]
    assert list(get_turns(dict(reversed(connections.items())), 3, "B", 0.1, 0.1)) == ["A", "D", "C"]


def test_routes_do_not_depend_on_the_hash_seed() -> None:
    code = (
        "import json, sys; from pathlib import Path\n"
        "from intersection_zoo.env.task_context import PathTaskContext\n"
        "from intersection_zoo.sumo_adapter.generate_files import pathtask_route_inflows\n"
        "out = {}\n"
        "for v in (1, 2, 3):\n"
        "    t = PathTaskContext(dir=Path(sys.argv[1]), single_approach=False,\n"
        "                        penetration_rate=0, temperature_humidity='25_50',\n"
        "                        electric_or_regular='REGULAR', demand_version=v)\n"
        "    out[v] = list(pathtask_route_inflows(t).items())\n"
        "print(json.dumps(out))\n"
    )
    outputs = set()
    for seed in ("0", "1", "2", "3"):
        env = dict(os.environ, PYTHONHASHSEED=seed)
        result = subprocess.run(
            [sys.executable, "-c", code, str(SITE)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        outputs.add(result.stdout)
    assert len(outputs) == 1
    assert json.loads(outputs.pop())["1"][0][0].startswith("B")


def test_version_2_rejects_an_inflows_file_without_a_line_per_leg(tmp_path: Path) -> None:
    site = tmp_path / "site"
    site.mkdir()
    shutil.copy(SITE / "net.net.xml", site / "net.net.xml")
    (site / "inflows.txt").write_text("\n".join(str(inflow) for inflow in INFLOWS[1:]) + "\n")
    with pytest.raises(ValueError, match="3 lines for 4 legs"):
        pathtask_route_inflows(_task(site, demand_version=2))
    with pytest.raises(ValueError, match="Unknown demand_version"):
        pathtask_route_inflows(_task(demand_version=5))


def test_list_tasks_keeps_the_demand_version() -> None:
    tasks = _task(demand_version=2).list_tasks()
    assert {task.demand_version for task in tasks} == {2}  # type: ignore[union-attr]


class _Node:
    """Stand-in for a sumolib node: only its coordinates."""

    def __init__(self, xy):
        self._xy = xy

    def getCoord(self):  # noqa: N802 - sumolib's name
        return self._xy


class _Net:
    """Junction TL at the origin, the approach A coming from the south."""

    def __init__(self, **legs):
        self.nodes = {"TL": (0.0, 0.0), "A": (0.0, -100.0), **legs}

    def getNode(self, name):  # noqa: N802 - sumolib's name
        return _Node(self.nodes[name])


def _at(angle_deg: float) -> tuple[float, float]:
    """A leg reached by turning angle_deg from northbound (positive = left)."""
    heading = math.radians(90 + angle_deg)
    return (100 * math.cos(heading), 100 * math.sin(heading))


def test_version_3_sends_the_main_flow_straight_on() -> None:
    routes_v2 = pathtask_route_inflows(_task(demand_version=2))
    routes_v3 = pathtask_route_inflows(_task(demand_version=3))
    # C has one shared lane to B (right) and A (straight on): 90 % now go straight on
    assert _shares(routes_v3, "C") == {"A": 0.9, "B": 0.1}
    # B's right / straight / left split and every approach's total are unchanged
    assert _shares(routes_v3, "B") == _shares(routes_v2, "B")
    for approach in "BCD":
        assert _per_lane(routes_v3, approach) == pytest.approx(_per_lane(routes_v2, approach))


def test_geometric_turns_without_a_straight_destination_follow_the_lanes() -> None:
    net = _Net(B=_at(-90), C=_at(90))  # the stem of a T
    assert get_turns_geometric({0: ["B", "C"]}, "A", net, 3, 0.1, 0.1) == {"B": 0.5, "C": 0.5}
    shares = get_turns_geometric({0: ["B"], 1: ["B", "C"]}, "A", net, 3, 0.1, 0.1)
    assert shares == pytest.approx({"B": 2 / 3, "C": 1 / 3})


def test_geometric_turns_pick_one_straight_destination() -> None:
    # skewed: both within the cone; the one closer to straight on is straight, the other right
    net = _Net(B=_at(-40), C=_at(30))
    assert get_turns_geometric({0: ["B", "C"]}, "A", net, 3, 0.1, 0.1) == pytest.approx(
        {"B": 0.1, "C": 0.9}
    )
    # outside the cone: no straight destination
    wide = _Net(B=_at(-80), C=_at(60))
    assert get_turns_geometric({0: ["B", "C"]}, "A", wide, 3, 0.1, 0.1) == {"B": 0.5, "C": 0.5}


def test_a_u_turn_shares_the_left_side() -> None:
    net = _Net(B=_at(0), C=_at(90))
    shares = get_turns_geometric({0: ["B"], 1: ["C", "A"]}, "A", net, 3, 0.1, 0.1)
    assert shares == pytest.approx({"B": 0.9, "C": 0.05, "A": 0.05})


def test_one_or_many_destinations_keep_get_turns() -> None:
    net = _Net(B=_at(-90), C=_at(-20), D=_at(20), E=_at(90))
    many = {0: ["B", "C"], 1: ["D", "E"]}
    assert get_turns_geometric(many, "A", net, 5, 0.1, 0.1) == get_turns(many, 5, "A", 0.1, 0.1)
    assert get_turns_geometric({0: ["C"]}, "A", net, 5, 0.1, 0.1) == {"C": 1}


def test_of_two_about_equally_straight_destinations_the_wider_one_is_straight() -> None:
    # dallas/1204 approach A: exits at +-36 degrees, 2 and 3 lane connections, a right turn at -108
    net = _Net(C=_at(36), D=_at(-36), E=_at(-108))
    connections = {0: ["E", "D"], 1: ["D"], 2: ["D", "C"], 3: ["C"]}
    assert get_turns_geometric(connections, "A", net, 5, 0.1, 0.1) == pytest.approx(
        {"C": 0.1, "D": 0.8, "E": 0.1}
    )
