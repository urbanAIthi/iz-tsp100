# MIT License

# Copyright (c) 2024 Vindula Jayawardana, Baptiste Freydt, Ao Qu, Cameron Hickert, Zhongxia Yan, Cathy Wu

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import random
import re
import shutil
from pathlib import Path
from string import ascii_uppercase as ALPHABET
from typing import Dict, List, Tuple, Union, cast
from xml.etree import ElementTree
from xml.etree.ElementTree import Element

import numpy as np
import sumolib
from ..env.config import IntersectionZooEnvConfig
from ..env.task_context import NetGenTaskContext, PathTaskContext, TaskContext
from .capacity import LANE_CAP, SignalPlan, retimed_net, signal_plan, turn_angle
from .utils import get_directions, get_lane_counts, get_splited_edges
from .vehicle_mix import RL_VEHICLE, VehicleTypeParamsSampler

SECONDS_PER_HOUR = 3600


def generate_temp_sumo_files(
    config: IntersectionZooEnvConfig, prefix: str, seed: int, task_context: TaskContext
) -> None:
    """
    Generates sumo net and routes according to the given config.
    """
    np.random.seed(seed)
    random.seed(seed)
    (config.working_dir / "sumo").mkdir(exist_ok=True)

    net_output_file = config.working_dir / f"sumo/net{prefix}.net.xml"

    if isinstance(task_context, NetGenTaskContext):
        _create_routes_from_netgentask(
            task_context,
            config,
            prefix
        )

        _modify_net(
            task_context.base_net_file().absolute(),
            cast(int, task_context.base_id),
            cast(float, task_context.lane_length),
            cast(float, task_context.speed_limit),
            cast(float, task_context.green_phase),
            cast(float, task_context.red_phase),
            cast(float, task_context.offset),
            net_output_file,
        )

    elif isinstance(task_context, PathTaskContext):
        _create_routes_from_pathtask(
            task_context,
            config,
            prefix
        )

        if task_context.demand_version >= 4:
            # version 4: TL's fixed-time program re-timed for the scaled demand
            plan = demand_plan(task_context)
            net_text = task_context.base_net_file().read_text()
            net_output_file.write_text(retimed_net(net_text, plan.durations))
        else:
            shutil.copy(str(task_context.base_net_file()), str(net_output_file))
    else:
        raise ValueError("Task context not recognized")


def _modify_net(
    file: Path,
    base_id: int,
    lane_length: float,
    speed_limit: float,
    green_phase: float,
    red_phase: float,
    offset: float,
    output_path: Path,
) -> None:
    net_raw = (
        open(file, "r")
        .read()
        .replace("13.89", str(speed_limit))
        .replace("<green_phase_duration>", str(green_phase))
        .replace("<red_phase_duration>", str(red_phase))
        .replace("<side_red_phase_duration>", str(red_phase + 6))
        .replace(
            "<offset>",
            str(
                offset
                * (6 + green_phase + red_phase + (30 if base_id // 10 == 4 else 0))
            ),
        )
    )

    text = re.split(r"\[.{6,7}\]", net_raw)
    numbers = [
        str(
            float(token[1:-1])
            + (1 if float(token[1:-1]) > 0 else -1) * (lane_length - 250)
        )
        for token in re.findall(r"\[.{6,7}\]", net_raw)
    ]

    net_raw = (
        "".join(token for tokens in zip(text, numbers) for token in tokens) + text[-1]
    )

    open(output_path, "w").write(net_raw)


def _create_routes_from_pathtask(
    task: PathTaskContext, config: IntersectionZooEnvConfig, prefix: str
) -> None:
    gen_routes(
        cast(float, task.penetration_rate),
        RL_VEHICLE,
        pathtask_route_inflows(task),
        deterministic=False,
        config=config,
        prefix=prefix
    )


def pathtask_route_inflows(
    task: PathTaskContext,
) -> dict[str, tuple[str, list[int], float]]:
    """
    Routes of a PathTaskContext:
    {route id: (edges, depart lanes, vehicles per hour on each of those lanes)}.
    Version 4 scales every route by the site's demand factor (demand_plan).

    Args:
        task: the intersection's task context.

    Returns:
        {route id: (edges, depart lanes, vehicles per hour per lane)}.
    """
    routes = _pathtask_routes(task)
    if task.demand_version >= 4:
        scale = demand_plan(task).scale
        if scale < 1.0:
            routes = {
                route_id: (edges, lanes, flow * scale)
                for route_id, (edges, lanes, flow) in routes.items()
            }
    return routes


_PLANS: dict[tuple, SignalPlan] = {}


def demand_plan(task: PathTaskContext) -> SignalPlan:
    """
    Capacity plan of TL for the unscaled demand of a version-4 task: degree of saturation, demand
    factor to the target and the re-timed fixed-time program (capacity.signal_plan). Cached.

    Args:
        task: the intersection's task context.

    Returns:
        The SignalPlan of the task's network and demand.
    """
    cache_key = (
        str(task.base_net_file().resolve()),
        task.demand_version,
        float(cast(float, task.aadt_conversion_factor)),
        task.single_approach,
    )
    if cache_key not in _PLANS:
        # vehicles per hour of every (approach, exit); route ids are <approach><depart>_<exit>
        # and the flow is per depart lane
        flows: dict[tuple[str, str], float] = {}
        for route_id, (_edges, lanes, flow) in _pathtask_routes(task).items():
            movement = (route_id[0], route_id.split("_")[1])
            flows[movement] = flows.get(movement, 0.0) + flow * len(lanes)
        net = sumolib.net.readNet(str(task.base_net_file()), withPrograms=True)
        _PLANS[cache_key] = signal_plan(net, flows)
    return _PLANS[cache_key]


def _pathtask_routes(task: PathTaskContext) -> dict[str, tuple[str, list[int], float]]:
    """Routes before version 4's demand factor.

    Args:
        task: the intersection's task context.

    Returns:
        {route id "<approach><depart A/B>_<exit>": (edges, depart lanes, vehicles per hour on each
        of those lanes)}.
    """
    splited_edges = get_splited_edges(task.base_net_file())

    directions = get_directions(task.base_net_file())
    num_lanes_with_leftonly = get_lane_counts(
        [approach + "2TL" for approach in directions], task.base_net_file(), True
    )
    num_lanes_without_leftonly = get_lane_counts(
        [approach + "2TL" for approach in directions], task.base_net_file(), False
    )
    approaches = [
        a
        for a in directions
        if a + "2TL" in num_lanes_with_leftonly
        and num_lanes_with_leftonly[a + "2TL"] != 0
    ]
    # We cap the inflows per lane: 900 veh/h (1,800 x 50 % green) up to version 3; version 4
    # uses the simulator's saturation flow (capacity.LANE_CAP = 1,338 x 50 % green)
    lane_cap = 900.0 if task.demand_version < 4 else LANE_CAP
    inflows = [
        min(
            float(inflow) * cast(float, task.aadt_conversion_factor), lane_cap
        )
        for inflow in (task.base_net_file().parent / "inflows.txt")
        .open("r")
        .readlines()
    ]
    if task.demand_version == 1:
        # Original generator: inflows zipped with the approaches only, turns ordered over them
        approach_inflows = dict(zip(approaches, inflows, strict=False))
        num_edges = len(approaches)
    elif task.demand_version in (2, 3, 4):
        # inflows.txt holds one line per leg, outgoing-only legs included
        if len(inflows) != len(directions):
            raise ValueError(
                f"{task.base_net_file().parent / 'inflows.txt'} has {len(inflows)} lines "
                f"for {len(directions)} legs {directions}"
            )
        approach_inflows = dict(zip(directions, inflows, strict=True))
        num_edges = len(directions)
    else:
        raise ValueError(f"Unknown demand_version {task.demand_version}")

    sumolib_net = sumolib.net.readNet(str(task.base_net_file()))
    connections = {
        approach: {
            lane: [
                connection.getTo().getToNode().getID()
                for connection in sumolib_net.getLane(
                    f'{approach}2TL{"_intern" if f"{approach}2TL" in splited_edges else ""}_{lane}'
                ).getOutgoing()
            ]
            for lane in range(num_lanes_with_leftonly[approach + "2TL"])
        }
        for approach in approaches
    }

    route_inflows = {
        f"{approach}{depart}_{destination}": (
            (
                f"{approach}{depart}2{approach} {approach}2TL TL2{destination}"
                if f"{approach}2TL" not in splited_edges
                else f"{approach}{depart}2{approach} {approach}2TL {approach}2TL_intern TL2{destination}"
            ),
            list(range(num_lanes_without_leftonly[approach + "2TL"])),
            approach_inflows[approach] * destination_prop * depart_prop,
        )
        for approach in approaches
        if approach in approach_inflows
        for destination, destination_prop in (
            get_turns_geometric(
                connections[approach], approach, sumolib_net, num_edges, 0.1, 0.1
            )
            if task.demand_version >= 3
            else get_turns(connections[approach], num_edges, approach, 0.1, 0.1)
        ).items()
        for depart, depart_prop in {"A": 0.1, "B": 0.9}.items()
        if (
            task.single_approach is False
            or (task.single_approach is True and approach == "A")
            or approach == task.single_approach
        )
    }
    return route_inflows


def _create_routes_from_netgentask(
    task: NetGenTaskContext, config: IntersectionZooEnvConfig, prefix: str
) -> None:
    """
    Changes the flows in a new copy of the route file.
    """
    if task.num_phases == 1:
        route_inflows = {
            name: details
            for origin in "ABCD"
            for name, details in {
                f"{origin}B_{_dest(origin, 0)}": (
                    f"{origin}B2{origin} {origin}2TL TL2{_dest(origin, 0)}",
                    list(range(task.num_lanes)),
                    cast(float, task.inflow) * 0.9,
                ),
                f"{origin}A_{_dest(origin, 0)}": (
                    f"{origin}A2{origin} {origin}2TL TL2{_dest(origin, 0)}",
                    list(range(task.num_lanes)),
                    cast(float, task.inflow) * 0.1,
                ),
            }.items()
        }
    else:
        route_inflows = {
            f"{origin}{depart}_{_dest(origin, destination)}": (
                f"{origin}{depart}2{origin} {origin}2TL TL2{_dest(origin, destination)}",
                list(range(task.num_lanes)),
                cast(float, task.inflow)
                * destination_prop
                * depart_prop
                * (2 if task.num_phases == 1 else 1),
            )
            for origin in "ABCD"
            for destination, destination_prop in {-1: 0.1, 0: 0.8, 1: 0.1}.items()
            for depart, depart_prop in {"A": 0.1, "B": 0.9}.items()
        }

    if task.single_approach is not False:
        route_inflows = {
            k: v
            for k, v in route_inflows.items()
            if (task.single_approach is True and k.startswith("A"))
            or (isinstance(task.single_approach, str) and k.startswith("A"))
        }

    gen_routes(
        cast(float, task.penetration_rate),
        RL_VEHICLE,
        route_inflows,
        deterministic=False,
        config=config,
        prefix=prefix
    )


def gen_routes(
    penetration_rate: float,
    rl_veh_params: Dict[str, str],
    routes_inflows: Dict[str, Tuple[str, List[int], float]],
    config: IntersectionZooEnvConfig,
    prefix: str,
    deterministic: bool = False
) -> None:
    routes = Element("routes")
    trips: List[Element] = []

    params_sampler = VehicleTypeParamsSampler()
    vehicle_mix = params_sampler.get_vehicle_mix()

    assert (
        abs(
            sum(
                vehicle_type_proportion
                for _, vehicle_type_proportion in vehicle_mix.items()
            )
            - 1
        )
        < 0.001
    )

    routes.append(
        Element("vType", attrib={"id": "rl", "color": "1,0,0", **rl_veh_params})
    )
    offset = 0.0

    for route_id, (route_edges, lanes, inflow) in routes_inflows.items():
        for lane in lanes:
            time = (
                0
                if deterministic
                else np.random.exponential(1 / inflow) * SECONDS_PER_HOUR
            )

            i = 0
            while time < config.simulation_duration or i < 1:
                vehicle_type = random.choices(
                    list(vehicle_mix.keys()), list(vehicle_mix.values()), k=1
                )[0]

                if deterministic:
                    time_interval = (1 / inflow) * SECONDS_PER_HOUR
                    driver = (
                        "rl"
                        if (penetration_rate * i + offset) % 1 < penetration_rate
                        else "human"
                    )
                else:
                    # exponential intervals with 1/lambda expected val -> poisson process with rate of lambda
                    # inflow is per hour
                    time_interval = np.random.exponential(1 / inflow) * SECONDS_PER_HOUR
                    driver = random.choices(
                        ["rl", "human"], [penetration_rate, 1 - penetration_rate], k=1
                    )[0]

                # veh type name varies for RL but has no influence on veh type params !!!
                trip_id = f"{driver}_{vehicle_type}_{route_id}_{lane}_{i}"

                if driver == "human":
                    v_type_id = f"vType_{trip_id}"
                    routes.append(
                        Element(
                            "vType",
                            attrib={
                                "id": v_type_id,
                                "color": "1,1,0",
                                **params_sampler.sample_idm_params(vehicle_type),
                            },
                        )
                    )
                else:
                    v_type_id = "rl"

                route_elem = Element(
                    "route", attrib={"id": trip_id, "edges": route_edges}
                )
                vehicle = Element(
                    "vehicle",
                    attrib={
                        "id": trip_id,
                        "type": v_type_id,
                        "depart": str(time),
                        "departLane": str(lane),
                        # must be lower than the speed limit !
                        "departSpeed": "5",
                    },
                )
                vehicle.append(route_elem)
                trips.append(vehicle)

                time += time_interval
                i += 1

        offset += 1 / len(routes_inflows)

    trips.sort(key=lambda e: float(e.attrib["depart"]))

    # make sure that at least 1 rl vehicle spawns
    trips[0].attrib["depart"] = str(config.warmup_steps * config.sim_step_duration + 10)
    trips[0].attrib['id'] = trips[0].attrib['id'].replace('human', 'rl')
    trips.sort(key=lambda e: float(e.attrib["depart"]))

    routes.extend(trips)

    ElementTree.ElementTree(routes).write(config.working_dir / f"sumo/routes{prefix}.rou.xml",)


def get_turns(
    connections: Dict[int, List[str]],
    num_edges: int,
    incoming_edge: str,
    right_ratio: float,
    left_ratio: float,
):
    """
    Returns left, straight and right names and inflow ratio for the given edge index and connections
    @param connections: dict with format {lane origin: edges destination,} ex: {0: ['A'], 1:['A','B']}
    @param num_edges: number of edges in the intersection (including one way edges)
    @param incoming_edge: edge considered
    @param right_ratio: proportion of vehicles turning right
    @param left_ratio: proportion of vehicles turning left
    """
    # sorted from right to left; ties (only possible with num_edges below the number of legs)
    # keep the name order, not the hash-seed dependent set order
    destinations = sorted(
        {
            destination
            for destinations in connections.values()
            for destination in destinations
        }
    )
    destinations.sort(
        key=lambda x: (ALPHABET.index(x) - ALPHABET.index(incoming_edge)) % num_edges,
        reverse=True,
    )

    assert 0 < len(destinations)

    if len(destinations) == 1:
        return {destinations[0]: 1}
    if len(destinations) == 3:
        return {
            destinations[0]: right_ratio,
            destinations[1]: 1 - left_ratio - right_ratio,
            destinations[2]: left_ratio,
        }
    counts = {
        destination: [
            destination
            for destinations in connections.values()
            for destination in destinations
        ].count(destination)
        for destination in destinations
    }

    if len(destinations) == 2:
        straight = max(counts, key=lambda k: counts[k])
        other = min(counts, key=lambda k: counts[k])

        if counts[straight] == counts[other] or destinations.index(straight) == 0:
            return {destinations[0]: 1 - left_ratio, destinations[1]: left_ratio}
        else:
            return {destinations[0]: right_ratio, destinations[1]: 1 - right_ratio}
    else:
        # Too many, we just give traffic proportionally to the number of lanes
        return {d: counts[d] / sum(counts.values()) for d in destinations}


def get_turns_geometric(
    connections: dict[int, list[str]],
    incoming_edge: str,
    net,
    num_edges: int,
    right_ratio: float,
    left_ratio: float,
    straight_cone: float = 50.0,
    straight_tie: float = 15.0,
) -> dict[str, float]:
    """
    Turning shares from the net geometry (demand_version 3) where get_turns assumes positions,
    i.e. for two or three destinations. The straight destination is the one closest to 0 degrees
    if it is within straight_cone; of several within straight_tie degrees of the closest, the one
    with the most lane connections. The others are right or left of it (a U-turn is left). With a
    straight destination, the right and the left side get right_ratio and left_ratio as in
    get_turns and straight the rest; without one, shares follow the lane connections (get_turns'
    own rule for many destinations). Several destinations on one side split its share by lane
    connections. One or more than three destinations: get_turns unchanged.

    Args:
        connections: {incoming lane index: destination legs of its connections}.
        incoming_edge: the approach leg.
        net: sumolib network (node positions).
        num_edges: number of legs of the intersection (get_turns' order).
        right_ratio: share of the right side.
        left_ratio: share of the left side.
        straight_cone: largest |turn angle| in degrees of a straight destination.
        straight_tie: degrees within which destinations count as equally straight.

    Returns:
        {destination leg: share of the approach's demand}.
    """
    targets = [destination for destinations in connections.values() for destination in destinations]
    # get_turns' order (right to left over num_edges legs), so that where both rules agree the
    # routes, and with them every random draw of the generator, stay identical to version 2
    destinations = sorted(
        sorted(set(targets)),
        key=lambda leg: (ALPHABET.index(leg) - ALPHABET.index(incoming_edge)) % num_edges,
        reverse=True,
    )
    if len(destinations) not in (2, 3):
        return get_turns(connections, num_edges, incoming_edge, right_ratio, left_ratio)
    counts = {destination: targets.count(destination) for destination in destinations}
    angles = {
        destination: 180.0
        if destination == incoming_edge
        else turn_angle(net, incoming_edge, destination)
        for destination in destinations
    }
    closest = min(abs(angles[destination]) for destination in destinations)
    if closest > straight_cone:
        return {
            destination: counts[destination] / sum(counts.values()) for destination in destinations
        }
    # destinations about as straight as the closest one: the one with more lane connections
    contenders = [
        destination
        for destination in destinations
        if abs(angles[destination]) <= closest + straight_tie
    ]
    straight = min(
        contenders,
        key=lambda destination: (-counts[destination], abs(angles[destination]), destination),
    )
    kinds = {
        destination: "straight"
        if destination == straight
        else "right"
        if angles[destination] < angles[straight]
        else "left"
        for destination in destinations
    }
    share = {"right": right_ratio, "left": left_ratio, "straight": 1}
    # the same arithmetic as get_turns (1 - left - right), so equal shares are equal floats
    for side, ratio in (("left", left_ratio), ("right", right_ratio)):
        if side in kinds.values():
            share["straight"] -= ratio
    # lane connections per kind: a side's share is split over its destinations by them
    kind_connections = {
        kind: sum(counts[destination] for destination in destinations if kinds[destination] == kind)
        for kind in share
    }
    return {
        destination: share[kinds[destination]]
        if kind_connections[kinds[destination]] == counts[destination]
        else (
            share[kinds[destination]] * counts[destination] / kind_connections[kinds[destination]]
        )
        for destination in destinations
    }


def _dest(origin, direction) -> str:
    return "ABCD"[("ABCD".index(origin) + 2 + direction) % 4]
