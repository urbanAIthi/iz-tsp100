# Changes to IntersectionZoo in this repository

This directory is [IntersectionZoo](https://github.com/mit-wu-lab/IntersectionZoo) at revision `912d102` with the
changes below. The upstream history is part of this repository's history. IntersectionZoo is MIT-licensed
(`LICENSE`, and the notice at the top of its source files); the changes are released under AGPL-3.0-or-later like
the rest of this repository.

## Layout
- `code/` is now the installable package `intersection_zoo/`, and `code/sumo/` is
  `intersection_zoo/sumo_adapter/`, so that it no longer shadows the `sumo` package of the SUMO wheels. Imports
  were changed accordingly. `pip install -e IntersectionZoo` installs it (`pyproject.toml`).
- Resource files are located relative to the package (`intersection_zoo/config.py`, overridable with
  `INTERSECTION_ZOO_ROOT_PATH`) instead of the working directory.
- The eco-driving environment and its training scripts (`env/environment.py`, `env/rllib_callback.py`,
  `*_training.py`, `policy_evaluation.py`, `env_demo.py`) are carried along with the new imports only. They are
  not used or tested here; for eco-driving experiments use upstream.

## Demand generation (`sumo_adapter/generate_files.py`, `env/task_context.py`)
`PathTaskContext.demand_version` selects how routes are built from `inflows.txt`:

| version | behaviour |
|---|---|
| 1 | the upstream generator |
| 2 | inflows assigned by leg (upstream shifts them after a leg without incoming lanes) and turns ordered over all legs |
| 3 | as 2, with turning shares from the network geometry for approaches with two or three destinations |
| 4 (default) | as 3, with the per-lane cap at the simulated saturation flow, demand scaled per intersection to a degree of saturation of 0.9, and the fixed-time program of the controlled signal re-timed for that demand (`sumo_adapter/capacity.py`) |

All versions order destinations deterministically, so the generated routes no longer depend on the Python hash
seed.

pandas is limited to versions before 3.1: from 3.1 on, `read_csv` parses some values of the IDM parameter files
(`resources/idm_params`) to the neighbouring double, which changes the generated route files.

Two regular expressions in `sumo_adapter/generate_files.py` are raw strings (Python warned about their escapes), and
`temperature_humidity` and `electric_or_regular` of the task contexts are annotated as strings, which they are.

## Bus timetables (`scenario_generation_wrapper/`)
`ScenarioGenerationWrapperWithBusTimetable` post-processes a generated route file: it draws bus lines among the
routes that cross the controlled signal and inserts buses with headways, schedule deviations and occupancies from
seeded generators (`BusTimetableConfig`). `ScenarioGenerationWrapper` rescales the vehicle mix of a route file.

## Other
- `IntersectionZooEnvConfig.moves_emissions_models_conditions` defaults to `ELECTRIC`.
- The emission surrogate runs in inference mode.
- Type annotations and `tests/`.
