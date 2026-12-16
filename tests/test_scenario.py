# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Scenario regeneration against the hashes the episodes recorded (needs the intersection_zoo package)."""

import pytest

from iztsp import paths, scenario
from iztsp.dataset.verify import sha256

pytest.importorskip("intersection_zoo")


@pytest.mark.parametrize(("site", "route"), [("salt-lake-city/78", 6611), ("atlanta/140", 6630)])
def test_regenerated_files_match_recorded_hashes(tmp_path, site, route):
    net_file, route_file = scenario.generate(paths.iz_dataset(), tmp_path, site, route)
    assert (sha256(net_file), sha256(route_file)) == scenario.recorded_hashes(site, route)


def test_routes_outside_the_dataset_have_no_recorded_hash():
    assert scenario.recorded_hashes("atlanta/140", 9301) is None
