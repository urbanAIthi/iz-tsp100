# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""IZ-TSP100: the dataset of traffic-signal control with bus priority at 100 IntersectionZoo intersections.

- `dataset`: download and verify the release and load its tables (`iztsp.dataset.Dataset`).
- `learning`: the controller's state, the learning view with its reward, and the released policies.
- `scenario`: regenerate the SUMO network and route file of an episode.
- `archive`: the simulation logger's format: how the release was built from it and how replays are checked against it.
- `paths`: where the dataset and the IntersectionZoo networks are.
"""

__version__ = "1.0.0"
