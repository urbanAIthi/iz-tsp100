# Offline baselines on IZ-TSP100

Three standard offline learners, one model per intersection: behaviour cloning (`bc`), double DQN without correction
(`dqn`) and discrete CQL (`cql`, Kumar et al. 2020). Network: MLP 2 x 256, ReLU. Adam 3e-4, batch 256, 50,000 updates,
discount 0.975, target network copied every 1,000 updates. No tuning beyond the CQL alpha.

State: the observation of the dataset's per-site RL policies, `iztsp.learning.policy.sc_observation` (built from the
movement and phase state of the logged decisions; the released policies fed it reproduce their logged actions).
Action: the next green phase; the logged feasible-action mask is applied in the targets and at decision time.
Reward: the logged two-objective reward (bus, car), scalarized at bus weight w (default 0.5).

    uv sync --group examples                 # in the repository root
    uv run python build_state.py states --sites atlanta/201 chicago/589
    uv run python train.py states/atlanta__201.npz models/atlanta__201/cql_all_s0.pt --learner cql --subset all --seed 0 --alpha 0.1
    uv run python evaluate.py models/atlanta__201/cql_all_s0.pt states/atlanta__201.npz   # agreement with the logged actions

Subsets: `all` episodes, `rl` (the per-site RL policies) or `classical` (all other controllers).
`--exclude-routes` leaves out routes, e.g. to choose alpha on training routes the model did not see.
`--conditioned` trains one preference-conditioned model (input: state + [w, 1 - w]): `dqn` and `cql` draw w per
sampled transition from {0.4, ..., 0.8}; `bc` gets the weight the logged controller acted for (0.5 for classical).

Closed-loop evaluation: at every 4 s decision a simulator adapter passes the same observation and the feasible
phases, `evaluate.Controller(model).act(observation, mask, w)`, with the dataset's simulation settings (`configs/`).
