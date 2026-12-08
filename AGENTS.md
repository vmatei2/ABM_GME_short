# Working on this repository

Agent-based model of the January 2021 GameStop short squeeze: retail traders on a Barabási–Albert network with
bounded-confidence opinion dynamics, influencers, and short-selling hedge funds. Started as a 2022 Edinburgh MSc
thesis, reworked in 2023 for a paper. These conventions apply to people and coding agents alike.

## Setup and checks

- Python 3.15 through [uv](https://docs.astral.sh/uv/) ≥ 0.13; dependencies are locked in `uv.lock`.
- `uv sync` to install, `uv run pytest -q` to test. Run the tests before every push; CI runs the same command.
- `uv add <pkg>` to add a dependency (updates `pyproject.toml` and `uv.lock` together); CI installs with
  `uv sync --locked`, so a stale lock fails the build.

## Git workflow

- Never commit to `master` directly. Branch off an up-to-date `master` with a prefixed name: `feat/…`, `fix/…`,
  `build/…`, `test/…`, `docs/…`, `ci/…`.
- Small, logical commits with conventional prefixes (`feat:`, `fix:`, `build:`, `test:`, `docs:`, `ci:`). The subject
  says what changed; the body says why.
- One pull request per coherent change, with a description of what changed, why, and how it was tested.
- Merge only when the `tests` workflow is green, using a merge commit and deleting the branch:
  `gh pr merge <n> --merge --delete-branch`. `git log --first-parent master` then reads as one entry per PR.
- Keep `thesis-2022` (the code as submitted with the thesis) and the `delta_hedging` branch as they are.

## Model changes

- Behavioural rules and constants live in `classes/SimulationConfig.py`, not as literals in the agent classes. A new
  behaviour goes behind a new config field whose default keeps the current dynamics, validated in `__post_init__`.
  TOML has no null, so `"none"` stands for `None` in config files.
- `tests/test_golden_master.py` pins two seeded runs of the default config. If it fails, the default dynamics changed:
  either move the change behind a config field, or, if the new default is intended, regenerate the fixtures in the
  same PR and say why in the PR description and in `docs/model_changes_2023.md`.
- Every random draw goes through the run's `numpy.random.Generator` (passed as `rng`). Never use the `random` module
  or the global `np.random` state; a seeded run must be reproducible from its config and seed.
- Record model changes, and where they came from, in `docs/model_changes_2023.md` (or a newer file of the same kind).

## Results

- Runs and sweeps write to `results/` (git-ignored) with their config, seeds, git commit and package versions.
  Results quoted in docs or a paper must come from a clean tree, with the command that produced them.
- Stochastic outcomes need many seeds: report shares with confidence intervals, and medians or quantiles for
  bimodal quantities such as the peak price; never a single run.

## Public repository

The repository is public. Do not commit names of collaborators, quotations from private correspondence, emails,
credentials or personal data. Refer to past discussions by date (e.g. "May 2023").
