# IZ-TSP100

Code for the IZ-TSP100 dataset: 58,000 simulated episodes of traffic-signal control with bus priority at 100
[IntersectionZoo](https://github.com/mit-wu-lab/IntersectionZoo) intersections, and corrected demand for all
IntersectionZoo intersections.

- `IntersectionZoo/`: IntersectionZoo with our corrections to its demand generator (`IntersectionZoo/CHANGES.md`)
  and the network and count files of the 100 intersections.
- `iztsp/`: the dataset's code. `dataset/` downloads, verifies and loads the release; `learning/` computes the
  controller's state, the reward and the learning view and runs the released policies; `scenario.py` regenerates
  scenarios; `archive/` holds the conversion from the simulator's logs and the check of replays against the records.
- `scripts/`: the checks and scenario studies of the dataset paper.
- `examples/offline_baselines/`: behaviour cloning, DQN and CQL trained on the dataset, the usage example of the paper.

The data are on Zenodo ([10.5281/zenodo.25012857](https://doi.org/10.5281/zenodo.25012857)) and described in the
dataset paper (arXiv: [10.48550/arXiv.XXXX.XXXXX](https://doi.org/10.48550/arXiv.XXXX.XXXXX)); `LAYOUT.md` in the deposit documents every table and column. Episodes are simulated with [morl-tsp](https://github.com/urbanAIthi/morl-tsp) at the
revision locked in `uv.lock`.

## Install

With [uv](https://docs.astral.sh/uv/) and Python 3.12 or later:

```bash
uv sync                                   # iztsp
uv sync --extra scenario                  # + corrected IntersectionZoo generator and SUMO, for scenarios
uv sync --extra scenario --group replay   # + morl-tsp, to replay episodes (Python 3.12 or 3.13)
uv sync --group examples                  # + torch, for examples/
```

`uv sync` installs exactly what it is given, so name every extra and group needed (`--all-extras --all-groups` for
all). The commands below use `uv run`; in the activated `.venv`, leave it out.

## Data

```bash
uv run python -m iztsp.dataset.download                               # all parts, 27.7 GB
uv run python -m iztsp.dataset.download --parts decisions checkpoints # 0.7 GB: index, decisions and policies
```

The dataset goes to `data/iz_tsp100/`. To keep it elsewhere, copy `.env.example` to `.env` and set `IZTSP_ROOT`, or
pass `--root` to any command. The download checks every archive and file against the deposit's checksums and
continues an interrupted download when run again; `uv run python -m iztsp.dataset.verify` checks the tree later.

## Use

```python
from iztsp.dataset import Dataset

ds = Dataset()  # IZTSP_ROOT, default data/iz_tsp100
episodes = ds.episodes(site="atlanta/140", arm="mp_tsp_sp0p5")
decisions = ds.table("decisions", episodes.episode)
```

```bash
uv run python -m iztsp.learning.view view/ --workers 8 # learning view
uv run python -m iztsp.scenario atlanta/140 6611 out/   # SUMO network and route file, checked against the recorded hashes
```

The view holds two masks: `action_masks` from the green limits of 10 / 120 s, and `action_masks_max_red` with the
300 s maximum-red rule under which the RL policies were logged.

`uv run python examples/quickstart.py` takes one episode from the three tables to the observation, the reward and
the two masks, and checks the released policy against the logged actions.

`iztsp.learning.policy` runs the released policies on states built from the tables (`scripts/check_policies.py` shows how).

## Reproduce the dataset paper

The scripts are in `scripts/`; `uv run python scripts/<script> --help` lists the options of each.

### Scenario studies

Studies of the IntersectionZoo intersections; they do not use the released records.

| Script | Result | Needs |
|---|---|---|
| `static_audit.py` | demand, turning rule, capacity plan and programs per intersection (see `scenarios/audit/` of the dataset) | IntersectionZoo networks |
| `simulated_loss.py` | loss of scheduled demand under the generator settings (see `scenarios/simulated_loss/` of the dataset) | IntersectionZoo networks, SUMO |
| `neighbour_programs.py` | programs of the neighbour signals | IntersectionZoo networks |

The networks of the 100 intersections are included. For the others, download the IntersectionZoo networks (link in
`IntersectionZoo/README.md`) and set `INTERSECTION_ZOO_DATA_PATH` in `.env` or pass `--iz-dataset`.

### Checks of the release

Checks that the released records are consistent and can be reproduced.

| Script | Result | Needs |
|---|---|---|
| `check_scenarios.py` | regenerated scenarios against the recorded hashes | |
| `check_records.py` | integrity and coverage of the records | data |
| `check_policies.py` | released policies against the logged actions | data |
| `check_replay.py` | episodes replayed with morl-tsp against the records | data, `--group replay` |

To replay episodes, point `SUMO_HOME` at the SUMO installed in the environment, then compare:

```bash
export SUMO_HOME=$(uv run python -c "import sumo, os; print(os.path.dirname(sumo.__file__))")
uv run python -m IZ_TSP100.src.replay data/iz_tsp100 replays/ --site atlanta/140 --arm mp_tsp_sp0p5 --route 6611
uv run python scripts/check_replay.py replays/ replay.csv
```

## Tests

```bash
uv run pytest                   # the tests on the data run when the dataset is downloaded
uv run pytest IntersectionZoo/tests
```

## Licence and citation

AGPL-3.0-or-later (`LICENSE`). IntersectionZoo is MIT-licensed (`IntersectionZoo/LICENSE`); the data are CC BY 4.0.
Third-party notices: `NOTICE`. Please cite the dataset (`CITATION.cff`), the dataset paper and
IntersectionZoo:

```bibtex
@misc{adam2026iztsp100,
  title         = {{IZ-TSP100}: An Offline Dataset for Traffic Signal Control with Bus Priority at 100
                   {IntersectionZoo} Intersections},
  author        = {Adam, Philip-Roman and Horn, Alexander and Gowda, Manas and Schmidtner, Stefanie},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.XXXX.XXXXX}
}

@misc{adam2026iztsp100data,
  title     = {{IZ-TSP100}: An Offline Dataset for Traffic Signal Control with Bus Priority at 100
               {IntersectionZoo} Intersections},
  author    = {Adam, Philip-Roman and Horn, Alexander and Gowda, Manas and Schmidtner, Stefanie},
  publisher = {Zenodo},
  version   = {1.0.0},
  year      = {2026},
  doi       = {10.5281/zenodo.25012857}
}
```
