# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Static audit of IntersectionZoo intersections: demand, turning rule, capacity plan and signal programs.

Writes three tables that correspond to `scenarios/audit/` of the dataset:

    static.csv    per intersection: legs, approaches, lanes, signals, demand with the corrected generator (version 2)
                  and with the geometric turning rule (3), the demand the rule moves, the capacity plan of version 4
                  (degree of saturation x, demand factor), and the released and re-timed program
    turns.csv     per approach: exits, their kinds from the geometry, and the released against the geometric shares
    lane_cap.csv  per intersection: demand before and after the per-lane cap of version 4

    uv run python scripts/static_audit.py out_dir --sites atlanta/140 dallas/107
    uv run python scripts/static_audit.py out_dir --sites-file sites.csv --iz-dataset <dir> --workers 16
"""

from __future__ import annotations

import argparse
import csv
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import sumolib
from intersection_zoo.env.task_context import PathTaskContext
from intersection_zoo.sumo_adapter import generate_files
from intersection_zoo.sumo_adapter.capacity import movement_kind

from iztsp import paths


def task(iz_dataset: Path, site: str, demand_version: int) -> PathTaskContext:
    """IntersectionZoo task of one intersection with the dataset's settings (no RL vehicles, regular engines).

    Args:
        iz_dataset: IntersectionZoo dataset directory.
        site: intersection as city/id.
        demand_version: generator version (see `PathTaskContext.demand_version`).

    Returns:
        The task context.
    """
    return PathTaskContext(
        dir=iz_dataset / site,
        single_approach=False,
        penetration_rate=0,
        temperature_humidity="25_50",
        electric_or_regular="REGULAR",
        demand_version=demand_version,
    )


def movement_flows(iz_dataset: Path, site: str, demand_version: int) -> dict[tuple[str, str], float]:
    """Vehicles per hour of every (approach, exit) before the demand factor of version 4.

    Args:
        iz_dataset: IntersectionZoo dataset directory.
        site: intersection as city/id.
        demand_version: generator version.

    Returns:
        {(approach leg, exit leg): vehicles per hour}.
    """
    flows: dict[tuple[str, str], float] = {}
    # route ids are <approach><depart>_<exit>; the flow is per depart lane
    for route_id, (_edges, lanes, flow) in generate_files._pathtask_routes(
        task(iz_dataset, site, demand_version)
    ).items():
        movement = (route_id[0], route_id.split("_")[1])
        flows[movement] = flows.get(movement, 0.0) + flow * len(lanes)
    return flows


def static_row(iz_dataset: Path, site: str) -> dict:
    """The static.csv row of one intersection (see the module docstring).

    Args:
        iz_dataset: IntersectionZoo dataset directory.
        site: intersection as city/id.

    Returns:
        Dict of column -> value.
    """
    corrected, geometric = movement_flows(iz_dataset, site, 2), movement_flows(iz_dataset, site, 3)
    total = sum(geometric.values())
    movements = set(corrected) | set(geometric)
    # demand the geometric turning rule moves to other exits, and the approaches where it changes anything
    moved = 0.5 * sum(abs(geometric.get(movement, 0.0) - corrected.get(movement, 0.0)) for movement in movements)
    changed = {
        movement[0] for movement in movements if abs(geometric.get(movement, 0.0) - corrected.get(movement, 0.0)) > 1e-6
    }
    conditioned_task = task(iz_dataset, site, 4)
    net_file = conditioned_task.base_net_file()
    net_text = net_file.read_text()
    legs = generate_files.get_directions(net_file)
    lane_counts = generate_files.get_lane_counts([leg + "2TL" for leg in legs], net_file, True)
    plan = generate_files.demand_plan(conditioned_task)
    # phase durations of the released program of the controlled signal "TL"
    tl_start = net_text.index('<tlLogic id="TL"')
    durations = [
        float(duration)
        for duration in re.findall(
            r'<phase duration="([0-9.]+)"', net_text[tl_start : net_text.index("</tlLogic>", tl_start)]
        )
    ]
    released = [durations[phase_index] for phase_index in plan.green_index]  # green phases only
    retimed = [plan.durations[phase_index] for phase_index in plan.green_index]
    return dict(
        site=site,
        legs=len(legs),
        approaches=sum(1 for leg in legs if lane_counts.get(leg + "2TL", 0)),
        incoming_lanes=sum(lane_counts.values()),
        signals=len(re.findall(r"<tlLogic ", net_text)),
        demand_v2=sum(corrected.values()),
        demand_v3=total,
        turn_rule_approaches=len(changed),
        turn_rule_moved_share=moved / total if total > 0 else 0.0,
        x=plan.x,
        scale=plan.scale,
        phases=len(released),
        cycle_released=sum(durations),
        cycle_retimed=plan.cycle,
        green_min_released=min(released),
        green_max_released=max(released),
        green_min_retimed=min(retimed),
        green_max_retimed=max(retimed),
        # how much of the cycle the re-timing moves between the green phases
        green_share_shift=0.5
        * sum(
            abs(released_green / sum(durations) - retimed_green / plan.cycle)
            for released_green, retimed_green in zip(released, retimed, strict=True)
        ),
        greens_released=";".join(f"{green:g}" for green in released),
        greens_retimed=";".join(f"{green:g}" for green in retimed),
    )


def turn_rows(iz_dataset: Path, site: str) -> list[dict]:
    """The turns.csv rows of one intersection: released against geometric turning shares per approach.

    Args:
        iz_dataset: IntersectionZoo dataset directory.
        site: intersection as city/id.

    Returns:
        One dict per approach with at least one lane connection.
    """
    net_file = iz_dataset / site / "net.net.xml"
    split_edges = generate_files.get_splited_edges(net_file)
    legs = generate_files.get_directions(net_file)
    lane_counts = generate_files.get_lane_counts([leg + "2TL" for leg in legs], net_file, True)
    net = sumolib.net.readNet(str(net_file))
    rows = []
    for approach in (leg for leg in legs if lane_counts.get(leg + "2TL", 0)):
        edge = f"{approach}2TL" + ("_intern" if f"{approach}2TL" in split_edges else "")
        # lane -> exit legs of its connections
        connections = {
            lane: [connection.getTo().getToNode().getID() for connection in net.getLane(f"{edge}_{lane}").getOutgoing()]
            for lane in range(lane_counts[approach + "2TL"])
        }
        lane_exits = [exit_leg for destinations in connections.values() for exit_leg in destinations]
        if not lane_exits:
            continue
        released = generate_files.get_turns(connections, len(legs), approach, 0.1, 0.1)
        geometric = generate_files.get_turns_geometric(connections, approach, net, len(legs), 0.1, 0.1)
        kinds = {exit_leg: movement_kind(net, approach, exit_leg) for exit_leg in set(lane_exits)}
        connections_per_exit = sorted(lane_exits.count(exit_leg) for exit_leg in set(lane_exits))
        main_exit = max(released, key=lambda exit_leg: released[exit_leg])
        rows.append(
            dict(
                site=site,
                approach=approach,
                exits=len(set(lane_exits)),
                # two exits reached by equally many lane connections
                tie=len(connections_per_exit) == 2 and connections_per_exit[0] == connections_per_exit[1],
                kinds="+".join(sorted(kinds.values())),
                released_main_kind=kinds[main_exit],
                released_main_share=released[main_exit],
                diff=max(
                    abs(released.get(exit_leg, 0) - geometric.get(exit_leg, 0))
                    for exit_leg in set(released) | set(geometric)
                ),
                lanes=lane_counts[approach + "2TL"],
            )
        )
    return rows


def lane_cap_row(iz_dataset: Path, site: str) -> dict:
    """The lane_cap.csv row of one intersection: demand of version 3 and of version 4 (per-lane cap, no factor)."""
    return dict(
        site=site,
        flow_v3=sum(movement_flows(iz_dataset, site, 3).values()),
        flow_v4_capped=sum(movement_flows(iz_dataset, site, 4).values()),
    )


def audit(job: tuple[Path, str]) -> tuple[dict, list[dict], dict]:
    """All audit rows of one intersection.

    Args:
        job: (IntersectionZoo dataset directory, site as city/id).

    Returns:
        (static.csv row, turns.csv rows, lane_cap.csv row).
    """
    iz_dataset, site = job
    return static_row(iz_dataset, site), turn_rows(iz_dataset, site), lane_cap_row(iz_dataset, site)


def main() -> None:
    """Audit the selected intersections in parallel and write the three tables."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--sites", nargs="+", default=[], help="intersections as city/id")
    parser.add_argument("--sites-file", type=Path, help="CSV with a column 'site'")
    parser.add_argument("--iz-dataset", type=Path, default=None, help="IntersectionZoo dataset directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sites = list(args.sites)
    if args.sites_file:
        with open(args.sites_file, newline="") as sites_csv:
            sites += [row["site"] for row in csv.DictReader(sites_csv)]
    iz_dataset = args.iz_dataset or paths.iz_dataset()
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(audit, [(iz_dataset, site) for site in sites], chunksize=20))
    args.out.mkdir(parents=True, exist_ok=True)
    static = pd.DataFrame([result[0] for result in results])
    static.to_csv(args.out / "static.csv", index=False)
    pd.DataFrame([row for result in results for row in result[1]]).to_csv(args.out / "turns.csv", index=False)
    lane_cap = pd.DataFrame([result[2] for result in results]).merge(static[["site", "scale"]], on="site")
    lane_cap.to_csv(args.out / "lane_cap.csv", index=False)


if __name__ == "__main__":
    main()
