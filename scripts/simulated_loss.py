# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Simulated loss of scheduled demand of IntersectionZoo intersections under the generator settings.

For every intersection and setting the scenario is generated (cars and four bus routes, as for the dataset) and
simulated with plain SUMO under the fixed-time programs of the network: 0.5 s step, teleport after 650 s, insertion
abandoned after 100 s, 1 h run-up and a 2 h window. Vehicles scheduled in the window are counted as never
inserted, completed or still in the network at the end.

Settings:
    R   released generator (demand version 1)
    E2  count pairing and exit order corrected (2)
    C   corrected generator with the geometric turning rule (3)
    D   corrected generator with conditioned demand on the released signal program
    T   as D with the re-timed fixed-time program (4, the dataset's setting)

    uv run python scripts/simulated_loss.py out.csv --sites atlanta/140 dallas/107 --settings R T
    uv run python scripts/simulated_loss.py out.csv --sites-file sites.csv --iz-dataset <dir> --workers 16

The rows correspond to `scenarios/simulated_loss/alliz_site.csv.gz` of the dataset (demand seed 7701).
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

from iztsp import paths, scenario

SETTINGS = {"R": 1, "E2": 2, "C": 3, "D": 4, "T": 4}  # setting -> demand_version of the generator
RUN_UP, END = 3600, 10800  # the window: vehicles scheduled to depart in [RUN_UP, END) s are counted
BUS_PREFIX = "_42."  # part of the vehicle id of every bus ("human_42.<fuel>...")
FIELDS = [
    "site", "setting", "seed", "all_scheduled", "never_share", "unserved_share", "car_loss_mean", "bus_loss_mean",
    "depart_delay_mean", "teleports", "teleports_per_1000",
]  # fmt: skip


def generate(iz_dataset: Path, out_dir: Path, site: str, setting: str, seed: int) -> tuple[Path, Path]:
    """Scenario files of one intersection under a generator setting.

    Args:
        iz_dataset: IntersectionZoo dataset directory.
        out_dir: folder for the generated files.
        site: intersection as city/id.
        setting: key of SETTINGS; "D" replaces the generated network with the released one (its signal program).
        seed: demand seed.

    Returns:
        (network file, route file).
    """
    # the generator was configured with a 1 s step for these runs, which shifts its first placeholder vehicle
    net_file, route_file = scenario.generate(
        iz_dataset, out_dir, site, seed, demand_version=SETTINGS[setting], step_length=1.0
    )
    if setting == "D":
        city, intersection_id = site.split("/")
        shutil.copy(iz_dataset / city / intersection_id / "net.net.xml", net_file)
    return net_file, route_file


def simulate(net_file: Path, route_file: Path, work_dir: Path) -> dict:
    """Run SUMO on the scenario and account for every vehicle scheduled in the window.

    Args:
        net_file: the network.
        route_file: the routes (all scheduled vehicles).
        work_dir: folder for SUMO's tripinfo and statistics output.

    Returns:
        The result columns of FIELDS except site, setting and seed (shares of scheduled vehicles, mean time loss of
        completed trips per class, mean depart delay of inserted vehicles, teleports).
    """
    tripinfo_file, statistics_file = work_dir / "tripinfo.xml", work_dir / "statistics.xml"
    subprocess.run(
        [
            "sumo", "-n", str(net_file), "-r", str(route_file), "--begin", "0", "--end", str(END),
            "--step-length", "0.5", "--time-to-teleport", "650", "--max-depart-delay", "100", "--seed", "42",
            "--no-step-log", "--no-warnings", "--tripinfo-output", str(tripinfo_file),
            "--tripinfo-output.write-unfinished", "true", "--statistic-output", str(statistics_file),
        ],
        check=True,
        capture_output=True,
    )  # fmt: skip
    # vehicle id -> (arrival, time loss, depart delay) of every inserted vehicle; arrival is negative if unfinished
    trip_by_id = {}
    for _, element in ElementTree.iterparse(tripinfo_file):
        if element.tag == "tripinfo":
            trip_by_id[element.get("id")] = (
                float(element.attrib["arrival"]),
                float(element.attrib["timeLoss"]),
                float(element.attrib["departDelay"]),
            )
            element.clear()
    teleports = ElementTree.parse(statistics_file).getroot().find("teleports")
    totals = {kind: dict(scheduled=0, entered=0, completed=0, loss=0.0, depart_delay=0.0) for kind in ("car", "bus")}
    for vehicle in ElementTree.parse(route_file).getroot().iter("vehicle"):
        if not RUN_UP <= float(vehicle.attrib["depart"]) < END:
            continue
        vehicle_id = vehicle.attrib["id"]
        class_totals = totals["bus" if BUS_PREFIX in vehicle_id else "car"]
        class_totals["scheduled"] += 1
        if vehicle_id in trip_by_id:
            arrival, loss, depart_delay = trip_by_id[vehicle_id]
            class_totals["entered"] += 1
            class_totals["depart_delay"] += depart_delay
            if arrival >= 0:
                class_totals["completed"] += 1
                class_totals["loss"] += loss
    car, bus = totals["car"], totals["bus"]
    scheduled = car["scheduled"] + bus["scheduled"]
    entered = car["entered"] + bus["entered"]
    completed = car["completed"] + bus["completed"]
    num_teleports = int(teleports.get("total", 0)) if teleports is not None else 0

    def ratio(numerator: float, denominator: float) -> float:
        """numerator / denominator, NaN if the denominator is 0."""
        return numerator / denominator if denominator else float("nan")

    return dict(
        all_scheduled=scheduled,
        never_share=ratio(scheduled - entered, scheduled),
        unserved_share=ratio(scheduled - completed, scheduled),
        car_loss_mean=ratio(car["loss"], car["completed"]),
        bus_loss_mean=ratio(bus["loss"], bus["completed"]),
        depart_delay_mean=ratio(car["depart_delay"] + bus["depart_delay"], entered),
        teleports=num_teleports,
        teleports_per_1000=ratio(1000 * num_teleports, scheduled),
    )


def run(job: tuple[Path, str, str, int]) -> dict:
    """Generate and simulate one (intersection, setting, seed) in a temporary folder.

    Args:
        job: (IntersectionZoo dataset directory, site as city/id, setting, demand seed).

    Returns:
        One output row (the columns of FIELDS).
    """
    iz_dataset, site, setting, seed = job
    row = dict(site=site, setting=setting, seed=seed)
    with tempfile.TemporaryDirectory() as tmp_dir:
        net_file, route_file = generate(iz_dataset, Path(tmp_dir), site, setting, seed)
        row.update(simulate(net_file, route_file, Path(tmp_dir)))
    return row


def main() -> None:
    """Run all (seed, site, setting) jobs in parallel and write the rows as they finish (in job order)."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("out", type=Path, help="output CSV")
    parser.add_argument("--sites", nargs="+", default=[], help="intersections as city/id")
    parser.add_argument("--sites-file", type=Path, help="CSV with a column 'site'")
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=list(SETTINGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7701])
    parser.add_argument("--iz-dataset", type=Path, default=None, help="IntersectionZoo dataset directory")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    sites = list(args.sites)
    if args.sites_file:
        with open(args.sites_file, newline="") as sites_csv:
            sites += [row["site"] for row in csv.DictReader(sites_csv)]
    iz_dataset = args.iz_dataset or paths.iz_dataset()
    jobs = [(iz_dataset, site, setting, seed) for seed in args.seeds for site in sites for setting in args.settings]
    with ProcessPoolExecutor(args.workers) as pool, open(args.out, "w", newline="") as out_file:
        writer = csv.DictWriter(out_file, fieldnames=FIELDS)
        writer.writeheader()
        for row in pool.map(run, jobs):
            writer.writerow(row)
            out_file.flush()


if __name__ == "__main__":
    main()
