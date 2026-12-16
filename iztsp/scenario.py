# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Regenerate the SUMO network and route file (cars and the four timetabled bus routes) of an intersection and route
with the corrected IntersectionZoo generator, exactly as the episodes were generated.

Needs the `intersection_zoo` package of this repository (`uv sync --extra scenario`). The inputs of the 100
intersections (network and count file) are in `IntersectionZoo/dataset`; the files of all other IntersectionZoo
intersections come from the IntersectionZoo project. The settings are those of every episode of the dataset: demand
version 4, 0.5 s step, 1 h run-up + 2 h, four bus routes with headways of 300-900 s and deviations of -120 to
+600 s; scenario seed = bus route seed = route, bus timing seed = route + 1000.

    uv run python -m iztsp.scenario atlanta/140 6611 out/

For the routes of the dataset (6611-6630 at the 100 intersections) the SHA-256 of both files is compared with the
value every episode recorded (`scenario_hashes.csv`, the same as `net_sha256` and `route_sha256` of
`episodes.parquet`).
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

from . import paths
from .dataset.verify import sha256

HASHES = Path(__file__).with_name("scenario_hashes.csv")  # recorded hashes per (site, route)

SETTINGS = {
    "demand_version": 4,
    "step_length": 0.5,
    "run_up_time": 3600,
    "duration": 10800,
    "timetable": {
        "line_prefix": "tt",
        "maintain_total_vehicles": True,
        "suppress_original_buses": True,
        "allow_route_reuse": True,
        "route_count": 4,
        "headway_min_seconds": 300.0,
        "headway_max_seconds": 900.0,
        "deviation_min_seconds": -120.0,
        "deviation_max_seconds": 600.0,
        "route_duration_min_seconds": 10800,
        "route_duration_max_seconds": 36000,
        "depart_lane": "0",
        "depart_speed": "5",
        "log_path": None,
    },
    "attributes": {
        "occupancy_zero_prob": 0.3,
        "occupancy_lognormal_mean": 2.0,
        "occupancy_lognormal_sigma": 0.5,
        "occupancy_max": 50,
        "schedule_deviation_mean": 0.0,
        "schedule_deviation_std": 5.0,
    },
}


def generate(
    iz_dataset: Path,
    out: Path,
    site: str,
    route: int,
    demand_version: int = SETTINGS["demand_version"],
    step_length: float = SETTINGS["step_length"],
) -> tuple[Path, Path]:
    """Generate the SUMO network and route file of one intersection and route.

    Args:
        iz_dataset: directory of IntersectionZoo networks (`<city>/<id>/net.net.xml` and `inflows.txt`).
        out: output directory; the files are written to `<out>/sumo/`.
        site: intersection as "city/id".
        route: route seed; also the scenario seed and the bus route seed (bus timing seed: route + 1000).
        demand_version: demand generator version of IntersectionZoo (4 for the dataset).
        step_length: simulation step in seconds the generator is configured with.

    Returns:
        Paths of the network and the route file.
    """
    from intersection_zoo.env.config import IntersectionZooEnvConfig
    from intersection_zoo.env.task_context import PathTaskContext
    from intersection_zoo.scenario_generation_wrapper import (
        BusTimetableConfig,
        ScenarioGenerationWrapperWithBusTimetable,
        VehicleAttributeConfig,
    )
    from intersection_zoo.sumo_adapter import generate_files

    city, intersection_id = site.split("/")
    out.mkdir(parents=True, exist_ok=True)
    task = PathTaskContext(
        dir=Path(iz_dataset) / city / intersection_id,
        single_approach=False,
        penetration_rate=0,
        temperature_humidity="25_50",
        electric_or_regular="REGULAR",
        demand_version=demand_version,
    )
    env_config = IntersectionZooEnvConfig(
        working_dir=out,
        task_context=task,
        visualize_sumo=False,
        simulation_duration=SETTINGS["duration"] + SETTINGS["run_up_time"],
        sim_step_duration=step_length,
    )
    bus_config = BusTimetableConfig(
        **SETTINGS["timetable"], bus_seed=route, bus_route_seed=route, bus_timing_seed=route + 1000
    )
    # cars from the corrected IntersectionZoo generator (its own buses suppressed); the timetabled buses then replace
    # as many randomly drawn cars, so the number of vehicles stays the same
    ScenarioGenerationWrapperWithBusTimetable(generate_files).generate(
        config=env_config,
        attribute_config=VehicleAttributeConfig(**SETTINGS["attributes"]),
        prefix="",
        seed=route,
        task_context=task,
        bus_config=bus_config,
    )
    return out / "sumo" / "net.net.xml", out / "sumo" / "routes.rou.xml"


def recorded_hashes(site: str, route: int) -> tuple[str, str] | None:
    """(network, route file) SHA-256 recorded by the episodes of a (site, route) of the dataset, else None."""
    with open(HASHES, newline="") as file:
        for row in csv.DictReader(file):
            if row["site"] == site and int(row["route"]) == route:
                return row["net_sha256"], row["route_sha256"]
    return None


def main(argv: list[str] | None = None) -> int:
    """Command line: regenerate one scenario and compare it with the recorded hashes.

    Returns:
        The exit code: 1 if the files differ from the recorded hashes, else 0 (also when none are recorded).
    """
    parser = argparse.ArgumentParser(description="Regenerate the scenario files of one intersection and route.")
    parser.add_argument("site", help="intersection as city/id, e.g. atlanta/140")
    parser.add_argument("route", type=int, help="route seed, e.g. 6611")
    parser.add_argument("out", type=Path, help="output directory (files are written to <out>/sumo)")
    parser.add_argument("--iz-dataset", type=Path, default=None, help="IntersectionZoo dataset directory")
    args = parser.parse_args(argv)
    net, routes = generate(args.iz_dataset or paths.iz_dataset(), args.out, args.site, args.route)
    generated = sha256(net), sha256(routes)
    print(f"{net}  {generated[0]}\n{routes}  {generated[1]}")
    recorded = recorded_hashes(args.site, args.route)
    if recorded is None:
        return 0
    print("recorded hashes:", "equal" if generated == recorded else "DIFFERENT")
    return 0 if generated == recorded else 1


if __name__ == "__main__":
    sys.exit(main())
