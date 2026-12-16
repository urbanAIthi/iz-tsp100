# SPDX-FileCopyrightText: 2026 Philip-Roman Adam
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Load IZ-TSP100: episodes by site / arm / route / weight, tables with columns on request, physical units.

    from iztsp.dataset import Dataset
    ds = Dataset()                                              # IZTSP_ROOT, default data/iz_tsp100
    eps = ds.episodes(site="atlanta/1", arm="mp_tsp_sp0p5")     # pandas DataFrame, one row per episode
    d = ds.table("decisions", eps.episode.iloc[0])               # reads only the row group(s) holding the episode
    v = ds.table("vehicles", eps.episode.iloc[:3], columns=["step", "vehicle", "speed"])

Integer fixed-point columns are returned in physical units (float64) unless `raw=True`.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..paths import dataset_root
from .schema import DIFF, NULL_INT, SCALE


class Dataset:
    """A downloaded IZ-TSP100 tree: the episode index, the site table and lazy access to the per-site tables.

    Attributes:
        root: the dataset directory.
        index: episodes.parquet, one row per episode (key column `episode`).
        sites: sites.parquet, one row per intersection.
    """

    def __init__(self, root: str | Path | None = None):
        """Open the dataset in `root` (default: IZTSP_ROOT, else data/iz_tsp100); raises FileNotFoundError if there
        is no episodes.parquet."""
        self.root = dataset_root(root)
        if not (self.root / "episodes.parquet").is_file():
            raise FileNotFoundError(
                f"no IZ-TSP100 dataset in {self.root}: download it with `uv run python -m iztsp.dataset.download` "
                "or set IZTSP_ROOT (environment or .env)"
            )
        self.index = pd.read_parquet(self.root / "episodes.parquet")
        self.sites = pd.read_parquet(self.root / "sites.parquet")
        self._files: dict = {}  # (table, site) -> open pq.ParquetFile

    def episodes(self, site=None, arm=None, route=None, w=None) -> pd.DataFrame:
        """Select rows of the episode index.

        Args:
            site: intersection(s) as "city/id".
            arm: controller arm(s), e.g. "mp_tsp_sp0p5".
            route: route seed(s), 6611-6630.
            w: bus weight(s) the controller acted for.
            Each filter is a single value or a list / tuple / set of values; None does not filter.

        Returns:
            The matching rows of `index`, in index order.
        """
        selected = self.index
        for column, value in (("site", site), ("arm", arm), ("route", route), ("w", w)):
            if value is not None:
                selected = selected[selected[column].isin(value if isinstance(value, (list, tuple, set)) else [value])]
        return selected

    def _file(self, table: str, site: str) -> pq.ParquetFile:
        """The Parquet file of one table and site (`<table>/<city>__<id>.parquet`), opened once and cached."""
        key = (table, site)
        if key not in self._files:
            self._files[key] = pq.ParquetFile(self.root / table / f"{site.replace('/', '__')}.parquet")
        return self._files[key]

    def table(self, name: str, episodes, columns=None, raw: bool = False) -> pd.DataFrame:
        """Rows of one table for the given episodes.

        Every episode is a contiguous row range (`<name>_start`, `<name>_rows` in the index) of its site's file. Per
        site, only the row groups that hold these ranges are read, once.

        Args:
            name: "decisions", "vehicles" or "crossings".
            episodes: one episode key or an array of keys.
            columns: columns to read (None: all). For vehicles, `episode` and `vehicle` are always read because the
                per-vehicle differences are integrated over them.
            raw: keep the stored fixed-point integers instead of converting to physical units.

        Returns:
            The rows of the episodes in the given order (an empty frame if they have none). Vehicle rows hold values,
            not differences; unless `raw`, fixed-point columns are in physical units (see `physical`).
        """
        episode_keys = np.atleast_1d(episodes)
        row_ranges = self.index.set_index("episode").loc[episode_keys, ["site", f"{name}_start", f"{name}_rows"]]
        read_columns = (
            None
            if columns is None
            else list(dict.fromkeys((["episode", "vehicle"] if name == "vehicles" else []) + list(columns)))
        )
        slices = []
        for site, site_ranges in row_ranges.groupby("site", sort=False):
            parquet_file = self._file(name, str(site))
            # row range [group_starts[k], group_ends[k]) of every row group k of the file
            group_ends = np.cumsum(
                [parquet_file.metadata.row_group(i).num_rows for i in range(parquet_file.metadata.num_row_groups)]
            )
            group_starts = group_ends - np.diff(np.r_[0, group_ends])
            first_rows, row_counts = site_ranges[f"{name}_start"].to_numpy(), site_ranges[f"{name}_rows"].to_numpy()
            # the row groups that overlap any of the episodes' row ranges
            needed_groups = sorted(
                {
                    int(group)
                    for first_row, row_count in zip(first_rows, row_counts)
                    if row_count
                    for group in np.flatnonzero((group_starts < first_row + row_count) & (group_ends > first_row))
                }
            )
            if not needed_groups:
                continue
            read_table = parquet_file.read_row_groups(needed_groups, columns=read_columns)
            # position of each needed row group within read_table
            read_offsets = np.r_[0, np.cumsum([parquet_file.metadata.row_group(k).num_rows for k in needed_groups])][
                :-1
            ]
            offset_in_read = dict(zip(needed_groups, read_offsets))
            for first_row, row_count in zip(first_rows, row_counts):
                if row_count:
                    # the row group the episode starts in (an episode's rows are contiguous in read_table)
                    group = int(np.flatnonzero((group_starts <= first_row) & (group_ends > first_row))[0])
                    slices.append(
                        read_table.slice(int(offset_in_read[group] + first_row - group_starts[group]), int(row_count))
                    )
        if not slices:
            return pd.DataFrame()
        import pyarrow as pa

        result = pa.concat_tables(slices).to_pandas()
        if name == "vehicles":
            result = integrate(result)
        return result if raw else physical(result)

    def static(self, site: str) -> dict:
        """The static description of an intersection (static/<city>__<id>.json): lanes, phases, movements, limits."""
        return json.loads((self.root / "static" / f"{site.replace('/', '__')}.json").read_text())

    def route_vehicles(self, site: str, route: int) -> pd.DataFrame:
        """The vehicles of one (site, route) from route_vehicles.parquet: number, id, is_bus, occupancy, bus line."""
        arrow_table = pq.read_table(
            self.root / "route_vehicles.parquet", filters=[("site", "=", site), ("route", "=", route)]
        )
        return arrow_table.to_pandas()


def integrate(vehicle_rows: pd.DataFrame) -> pd.DataFrame:
    """Turn the stored per-vehicle differences back into values.

    In the stored vehicle table, the columns of schema.DIFF hold the difference to the vehicle's previous row (its
    first row holds the value itself); this takes the cumulative sum within each vehicle.

    Args:
        vehicle_rows: vehicle rows of whole episodes, ordered by (episode, vehicle, step); modified in place.

    Returns:
        The same frame with the DIFF columns as values and `link` -1 (no link) as NaN.
    """
    is_first_row = np.r_[
        True,
        (vehicle_rows.vehicle.to_numpy()[1:] != vehicle_rows.vehicle.to_numpy()[:-1])
        | (vehicle_rows.episode.to_numpy()[1:] != vehicle_rows.episode.to_numpy()[:-1]),
    ]
    vehicle_run = np.cumsum(is_first_row) - 1  # index of the vehicle (run of rows) each row belongs to
    for column in DIFF:
        if column in vehicle_rows:
            cumulative = np.cumsum(vehicle_rows[column].to_numpy(np.int64))
            # cumulative sum before each vehicle's first row, subtracted to restart the sum per vehicle
            before_first = np.r_[0, cumulative][np.flatnonzero(is_first_row)]
            vehicle_rows[column] = cumulative - before_first[vehicle_run]
    if "link" in vehicle_rows:
        vehicle_rows["link"] = vehicle_rows["link"].where(vehicle_rows["link"] >= 0)
    return vehicle_rows


def physical(frame: pd.DataFrame) -> pd.DataFrame:
    """Convert stored fixed-point columns to physical units, in place.

    Args:
        frame: rows of a table as stored (any subset of columns).

    Returns:
        The same frame: the columns of schema.SCALE as float64 (integer x scale; nulls stay NaN, `phase_last_seen`
        lists become float arrays) and the nullable integer codes of schema.NULL_INT (requested_action, link) as
        pandas Int16 with <NA> where missing.
    """
    for column in frame.columns:
        if column in SCALE:
            if column == "phase_last_seen":
                frame[column] = frame[column].map(lambda values, scale=SCALE[column]: np.asarray(values, float) * scale)
            else:
                frame[column] = frame[column].astype("float64") * SCALE[column]
        elif column in NULL_INT:
            frame[column] = frame[column].astype("Int16")
    return frame
