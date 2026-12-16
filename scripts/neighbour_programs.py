# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Signal programs of the neighbour signals in the IntersectionZoo networks.

Counts the signals other than the controlled one ("TL"), their distinct programs and the share of the most common
program, and, per city, how many neighbour programs equal the program of another intersection's controlled signal
when that program is unique in the city.

    uv run python scripts/neighbour_programs.py out_dir --iz-dataset <dir>
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from xml.etree import ElementTree

import pandas as pd

from iztsp import paths

Program = tuple[tuple[str, str], ...]  # a signal program: (duration, state) of each phase


def programs(net_file: Path) -> tuple[Program | None, list[Program]]:
    """Read the signal programs of a network.

    Args:
        net_file: a SUMO network.

    Returns:
        (program of the controlled signal "TL" or None, programs of the other signals).
    """
    controlled, others = None, []
    for _, element in ElementTree.iterparse(net_file):
        if element.tag == "tlLogic":
            program = tuple((phase.attrib["duration"], phase.attrib["state"]) for phase in element.findall("phase"))
            if element.get("id") == "TL":
                controlled = program
            else:
                others.append(program)
        if element.tag in ("tlLogic", "edge"):
            element.clear()  # free parsed elements, the networks are large
    return controlled, others


def main() -> None:
    """Write neighbour_programs.csv (all networks) and program_fingerprint.csv (one row per city)."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("out", type=Path, help="output directory")
    parser.add_argument("--iz-dataset", type=Path, default=None, help="IntersectionZoo dataset directory")
    args = parser.parse_args()
    iz_dataset = args.iz_dataset or paths.iz_dataset()
    usage: Counter[Program] = Counter()  # program -> number of neighbour signals running it, over all networks
    networks, by_city = 0, []
    for city_dir in sorted(path for path in iz_dataset.iterdir() if path.is_dir()):
        controlled, neighbours = {}, defaultdict(list)  # intersection -> controlled program / neighbour programs
        for folder in sorted(city_dir.iterdir()):
            if not (folder / "net.net.xml").exists():
                continue
            networks += 1
            own_program, other_programs = programs(folder / "net.net.xml")
            controlled[folder.name] = own_program
            neighbours[folder.name] = other_programs
            usage.update(other_programs)
        ctrl_program_count = Counter(controlled.values())
        # controlled programs that occur at one intersection of the city only -> that intersection
        unique_ctrl = {program: site for site, program in controlled.items() if ctrl_program_count[program] == 1}
        by_city.append(
            dict(
                city=city_dir.name,
                sites=len(controlled),
                unique_ctrl_programs=len(unique_ctrl),
                distinct_ctrl_programs=len(ctrl_program_count),
                neighbour_signals=sum(len(site_programs) for site_programs in neighbours.values()),
                # neighbour signals that run the unique controlled program of another intersection
                neighbour_matches_unique_ctrl=sum(
                    1
                    for site, site_programs in neighbours.items()
                    for program in site_programs
                    if program in unique_ctrl and unique_ctrl[program] != site
                ),
            )
        )
    signals = sum(usage.values())
    most_common = usage.most_common(1)[0]
    summary = dict(
        nets=networks,
        neighbour_signals=signals,
        distinct_programs=len(usage),
        top_program_share=most_common[1] / signals,
        top_program=str(most_common[0]),
        top10_share=sum(uses for _, uses in usage.most_common(10)) / signals,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([summary]).to_csv(args.out / "neighbour_programs.csv", index=False)
    pd.DataFrame(by_city).to_csv(args.out / "program_fingerprint.csv", index=False)


if __name__ == "__main__":
    main()
