# Dataset directory

`uv run python -m iztsp.dataset.download` puts the dataset into `data/iz_tsp100/` here. To keep it elsewhere, for example on
another drive, set `IZTSP_ROOT` in `.env` (see `.env.example`) or in the environment, or pass `--root` to the commands.

To place it by hand, download the deposit from Zenodo and unpack each `iz_tsp100-1.0.0-<part>.tar` in `data/` (the
archives hold the `iz_tsp100/` prefix), then copy the deposit's other files (`README.md`, `LAYOUT.md`,
`CHECKSUMS.sha256`, ...) into `data/iz_tsp100/`. The result must be:

```
data/iz_tsp100/
  README.md  LAYOUT.md  CHANGELOG.md  LICENSE  NOTICE  VERSION  CHECKSUMS.sha256
  episodes.parquet  sites.parquet  route_vehicles.parquet  lanes.parquet  view_splits.parquet
  crossing_exceptions.parquet
  static/<city>__<id>.json                 100 files
  networks/<city>__<id>.net.xml            100 files
  configs/<arm>.json                        20 files
  scenarios/splits.csv
  scenarios/audit/                           4 files
  scenarios/selection/                       5 files
  scenarios/simulated_loss/                  5 files
  decisions/<city>__<id>.parquet           100 files
  vehicles/<city>__<id>.parquet            100 files
  crossings/<city>__<id>.parquet           100 files
  checkpoints/<city>__<id>__seed<seed>.npz 300 files
  checkpoints/checkpoints.csv
```

`<city>__<id>` is the intersection, e.g. `atlanta__140` for `atlanta/140`.

| part (archive) | content |
|---|---|
| index-scenarios | the six `.parquet` files at the top, `static/`, `networks/`, `configs/`, `scenarios/` |
| decisions | `decisions/` |
| vehicles | `vehicles/` |
| crossings | `crossings/` |
| checkpoints | `checkpoints/` |

Parts that are not needed can be left out. The index part is always needed; the vehicle and crossing tables are
needed for everything computed from them (rewards, delays, states, the learning view) and `checkpoints/` for the
released policies. Check the files with `uv run python -m iztsp.dataset.verify` (all parts) or
`uv run python -m iztsp.dataset.verify --present` (only the files that are there).
