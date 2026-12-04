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

## Setup

Requires [uv](https://docs.astral.sh/uv/). Dependencies are pinned in `uv.lock`.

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

## Layout

- `classes/SimulationClass.py` – the simulation loop and the experiment drivers (sensitivity analysis, batches of runs)
- `classes/RegularRedditTrader.py`, `classes/InfluentialRedditTrader.py`, `classes/RedditTrader.py` – retail agents
- `classes/InstitutionalInvestor.py` – hedge funds (prospect-theory decision rule)
- `classes/MarketEnvironment.py` – price formation and participation
- `classes/SensitivityAnalysis.py`, `classes/ParameterEstimation.py` – analysis of experiment output
- `helpers/` – data loading, network, calculation, plotting and stylised-facts helpers
- `tests/` – unit tests and an end-to-end smoke test
