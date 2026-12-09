# GameStop and the Social-Media Trader: an agent-based model of the short squeeze

Code for the 2022 University of Edinburgh MSc thesis
[*GameStop and the Social-Media Trader: An Agent-Based Model of the Short Squeeze*](https://project-archive.inf.ed.ac.uk/msc/20225626/msc_proj.pdf).

Retail traders sit on a Barabási–Albert network and carry a "commitment" in [0, 1] that spreads through a
modified Deffuant bounded-confidence model; the highest-degree nodes are fixed influencers. Hedge funds start
short and use a prospect-theory rule to keep shorting or close out. The price moves with normalised excess demand.

## Versions of the model

| What | Where |
| --- | --- |
| Code as submitted with the thesis (Aug 2022) | tag [`thesis-2022`](../../tree/thesis-2022) |
| Market-maker / delta-hedging extension (thesis appendix) | branch `delta_hedging` |
| Current model (2023 rework of the opinion and hedge-fund rules) | `master` |

`master` no longer reproduces the thesis figures: the opinion update, hedge-fund decision rule, post-halt demand and
most default parameters changed in 2023. Use the `thesis-2022` tag to inspect the original code.
[docs/model_changes_2023.md](docs/model_changes_2023.md) lists every change, why it was made, the config field that
controls it, and the rerun of the 2023 analysis.

## Setup

Requires [uv](https://docs.astral.sh/uv/) ≥ 0.13, which installs the pinned Python (3.15, see `.python-version`) by itself.
Dependencies are pinned in `uv.lock`.

```bash
uv sync                 # create .venv with the locked dependencies
uv run pytest           # run the tests
```

GME prices come from `data/gme_daily_2020-11-01_2021-03-31.csv`, bundled so that runs do not depend on the
network. To regenerate it: `uv run --extra data python scripts/fetch_gme_prices.py`.

Optional, not installed by `uv sync`:

- [graph-tool](https://graph-tool.skewed.de/) (conda-forge only) for the curved-edge network plots
  (`visualise_network(..., use_graph_tool=True)`).
- The Kaggle WallStreetBets posts/comments dataset under `kaggleData/`, used only by `helpers/extract_reddit_data.py`
  for the empirical analysis.

## Running the model

```bash
uv run python scripts/run_simulation.py --config configs/master.toml --seed 0              # one run
uv run python scripts/run_simulation.py --config configs/master.toml --seed 0 --n-runs 50  # a batch
uv run python scripts/run_simulation.py --config configs/smoke.toml --plots                # quick run with figures
uv run python scripts/run_simulation.py --config configs/master.toml --seed 0 --set miu=0.3 --set n_influencers=10
```

Each call writes a folder under `results/` (git-ignored) holding:

- `config.toml`: every parameter, including the seed
- `metadata.json`: per-run seeds, git commit and whether the tree was dirty, Python and package versions, timings
- `run_NNN/timeseries.csv`: one row per day: price, average commitment, volume, retail and institutional demand,
  options bought and YOLO traders (agents that have bought options), hedge funds still short and closed, the
  funds' prospect-theory margin and share wanting to close, and whether trading was halted
- `run_NNN/plots/`, when `--plots` is given

### Scenarios and sweeps

`configs/scenarios/` holds the 2023 scenarios (no influencers, one hub, one median-degree node, 5 hubs, 5 peripheral,
15 and 16 hubs, and variants of the opinion and commitment-decay rules). `scripts/sweep.py` runs configs over seeds
and parameter grids in parallel and writes `runs.csv` (one row per run: max and final price, halts, whether every
hedge fund closed, ...), `metadata.json` and figures:

```bash
uv run python scripts/sweep.py --scenarios configs/scenarios/*.toml --seed 2023 --seeds 20
uv run python scripts/sweep.py --config configs/master.toml --seeds 20 \
    --grid 'n_influencers=[6, 10, 14, 18, 22]' --grid 'initial_commitment=[[0.3, 0.4], [0.4, 0.5]]'
```

Cells share seeds (replicate *r* of every cell uses the same random stream), so differences between cells come from
the parameters rather than from noise.

### The ledger market

`market_model = "ledger"` replaces the 2023 price rule with a market where agents hold shares and cash, hedge funds
have margin accounts and buy shares back to close, and the price moves with net order flow. In it, removing the short
positions removes the squeeze, and funds buying back provide most of the rally. Details and results:
[docs/ledger_market.md](docs/ledger_market.md); configs: `configs/ledger/` and `configs/ablations/`.
`scripts/export_story_data.py` builds an illustrated explainer of the results.

### The crowd

Options for a more realistic crowd (own all-in thresholds, news and attention shocks, a halt after a price jump) and
baselines for the network (random influencers, a random graph, no network). With them the network's hubs, not the
number of influencers, decide whether a squeeze starts. Details and results: [docs/crowd.md](docs/crowd.md); configs:
`configs/crowd/`. `scripts/export_crowd_story.py` builds part two of the explainer.

### Reproducibility

- Every random draw goes through one `numpy.random.Generator` per run, created from the seed and shared by agents,
  market and network. Nothing uses the global `random` / `np.random` state.
- Run *k* of a batch uses child *k* of `SeedSequence(seed)` (`classes.SimulationConfig.run_seed_sequence`), so it
  doesn't depend on the batch size, and runs are independent streams.
- `network_seed = 2` keeps the Barabási–Albert graph used in every run so far; `"none"` draws it from the run seed.
- Same config + seed + commit + `uv.lock` ⇒ identical output on the same platform (`tests/test_reproducibility.py`).
  Across CPU architectures, averages can differ in the last floating-point bit (numpy's SIMD summation). Rerun any result
  with `--config results/<run>/config.toml`.
- Parameters live in `configs/*.toml` (fields of `classes.SimulationConfig`), including the behavioural rules and
  thresholds; the defaults reproduce `master` before they became configurable (`tests/test_golden_master.py`).

In Python: `start_simulation(SimulationConfig.from_toml("configs/master.toml"), seed=0, miu=0.3)`.

## Layout

- `classes/SimulationClass.py` – the simulation loop, `build_simulation` / `start_simulation`, and the older experiment
  drivers (sensitivity analysis, batches of runs)
- `classes/SimulationConfig.py` – run parameters and seeding
- `configs/` – parameter files and `configs/scenarios/`; `scripts/run_simulation.py` – command-line runner;
  `scripts/sweep.py` – parallel seeded sweeps
- `helpers/paper_figures.py` – scenario overview, phase-transition and phase-diagram figures
- `docs/model_changes_2023.md` – thesis → 2023 model changes and results
- `docs/research_review.md` – independent review (Dec 2026); `docs/roadmap.md` – what is being done about it
- `docs/ledger_market.md` – the ledger market and its results; `docs/crowd.md` – the crowd options and their results
- `docs/story/` – the explainer pages (`template.html`, `crowd.html`, shared `common.css` / `common.js`)
- `classes/RegularRedditTrader.py`, `classes/InfluentialRedditTrader.py`, `classes/RedditTrader.py` – retail agents
- `classes/InstitutionalInvestor.py` – hedge funds (prospect-theory decision rule)
- `classes/MarketEnvironment.py` – price formation and participation
- `classes/LedgerMarket.py` – positions, cash, margin calls and flow-driven prices (`market_model = "ledger"`)
- `classes/SensitivityAnalysis.py`, `classes/ParameterEstimation.py` – analysis of experiment output
- `helpers/` – data loading, network, calculation, plotting and stylised-facts helpers
- `tests/` – unit tests and an end-to-end smoke test
