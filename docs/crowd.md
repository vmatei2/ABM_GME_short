# A more realistic crowd (roadmap step 2b)

Step 1 ([ledger_market.md](ledger_market.md)) made the squeeze a real short squeeze, but left a crowd that moved as
one. Whether a run squeezed was all or nothing, the number of influencers needed was set by an unmeasured fade rate
(`commitment_decay`), and once the crowd passed the all-in threshold nearly every trader went all in. This step adds
config options for a more realistic crowd and baselines that test whether the network matters. Every option defaults
to the 2023 behaviour (`tests/test_golden_master.py` is unchanged). Code: `classes/SimulationClass.py`,
`classes/RegularRedditTrader.py`; tests: `tests/test_crowd.py`; configs: `configs/crowd/`.

## What changes

| Option | Default | What it does |
|---|---|---|
| `all_in_threshold_spread` | 0 | each trader's own all-in (YOLO) threshold is `option_commitment_threshold + U[0, spread]`, a threshold model of collective behaviour (Granovetter, 1978) |
| `news_shocks` | none | scheduled attention shocks `[[day, size], ...]`, day 0 = 7 Dec 2020: every trader's commitment moves `size` of the way to 1 |
| `attention_shock_rate`, `attention_shock_size` | 0 | on each day, with this probability, an unscheduled shock of exponential size with this mean |
| `network_model` | `barabasi_albert` | `erdos_renyi`: a random graph with the same number of edges and no hubs; `mean_field`: no network, every trader sees the crowd's average (refreshed daily) and talks to a random other trader |
| `influencer_placement` | `central` | adds `random`: influencers at random nodes |
| `halt_trigger`, `halt_price_jump` | `volume` | `price_jump`: halt when the day's log price rise reaches `halt_price_jump` (0.5, a 65% jump) instead of when 93% of traders trade |
| `hf_gap_units` | `price` | `return`: the funds' prospect-theory gains and losses relative to the price, so the rule does not depend on the price unit |

The thresholds and the unscheduled shocks draw from the run's generator only when they are switched on, so default
runs keep their random stream.

**Why the halt trigger.** With the new crowd, the 2023 halt fired earlier the more influencers there were: an excited
crowd trades a lot, the 93% volume rule halts trading and resets most traders' commitment before the funds' margin
calls start. More influencers then gave *fewer* squeezes (below). The broker restrictions of 28 January 2021 came after
the price had exploded, driven by clearing-house collateral demands, so a halt after a price jump is closer to what
happened. The crowd reference adds three days of buying restrictions after it (`buy_restriction_days`, step 1).

**The funds' rule in returns.** In dollars, the rule's decision changes with the price unit because its exponents
differ (alpha = 2 on gains, beta = 1 on part of the losses): a fund decides differently at $2 and at 200 cents
(`tests/test_crowd.py`). In returns it does not, but with the 2023 parameters the funds then decide to buy back on
the second day of a run. The rule needs re-estimated parameters, not a change of units, so the crowd reference keeps
dollar gaps; step 3 revisits it.

## The crowd reference

`configs/crowd/reference.toml`: the ledger market with 10 hub influencers, thresholds spread over [0.6, 0.9], news
shocks of 0.05, 0.05 and 0.1 on 11, 22 and 26 January 2021 (days 35, 46, 50: GameStop's new board members, a 51% jump
on heavy options buying, Elon Musk's "Gamestonk!!" tweet), unscheduled shocks on 5% of days with mean size 0.03, and
the price-jump halt with three days of buying restrictions. These values were set by hand, not fitted.

## Results

Seed 2023, 20 seeds per setting. A squeeze is a peak at least five times the initial price.

```bash
uv run python scripts/sweep.py --scenarios configs/crowd/*.toml --seed 2023 --seeds 20 --out results/crowd_scenarios
uv run python scripts/sweep.py --config configs/crowd/reference.toml --seed 2023 --seeds 20 --no-figures \
    --grid 'n_influencers=[0, 2, 4, 6, 8, 10, 12, 14, 16, 20]' \
    --grid 'news_shocks=[[], [[35, 0.025], [46, 0.025], [50, 0.05]], [[35, 0.05], [46, 0.05], [50, 0.1]], [[35, 0.075], [46, 0.075], [50, 0.15]], [[35, 0.1], [46, 0.1], [50, 0.2]]]' \
    --out results/crowd_phase
uv run python scripts/sweep.py --config configs/crowd/volume_halt.toml --seed 2023 --seeds 20 --no-figures \
    --grid 'n_influencers=[0, 2, 4, 6, 8, 10, 12, 14, 16, 20]' --out results/crowd_volume_halt
uv run python scripts/sweep.py --config configs/crowd/random_influencers.toml --seed 2023 --seeds 20 --no-figures \
    --grid 'n_influencers=[10, 25, 50, 100, 200, 400]' --out results/crowd_random_placement
```

**Scenarios** (one change from the reference each):

| Scenario | P(squeeze) | Median peak | Median peak day | All in (median) | Buy-back share |
|---|---|---|---|---|---|
| reference (10 hubs) | 1.00 | 164 | 52 (28 Jan) | 0.15 | 0.86 |
| no influencers | 0.05 | 22.8 | 53.5 | 0.00 | 0.12 |
| 5 hubs | 0.50 | 89.5 | 52 | 0.14 | 0.49 |
| 20 hubs | 1.00 | 186 | 49 | 0.26 | 0.83 |
| no scheduled news | 0.40 | 22.4 | 94.5 | 0.27 | 0.08 |
| no unscheduled shocks | 0.40 | 22.5 | 52 | 0.28 | 0.08 |
| one threshold for everyone | 1.00 | 167 | 48 | 0.17 | 0.86 |
| 2023 halt (93% volume) | 0.80 | 146 | 53 | 0.12 | 0.92 |
| influencers at random nodes | 0.05 | 22.8 | 54 | 0.00 | 0.12 |
| random network (no hubs) | 0.00 | 23.0 | 53 | 0.00 | 0.11 |
| no network (mean field) | 0.00 | 22.8 | 53.5 | 0.00 | 0.11 |
| no short positions | 0.00 | 24.6 | 51 | 0.43 | 0 |

- **The hubs matter.** The same 10 influencers at random nodes, a random graph without hubs, or no network at all give
  no squeeze. It takes about 200 randomly placed influencers to squeeze in most runs (P = 0.05, 0.05, 0.00, 0.20,
  0.60, 1.00 for 10, 25, 50, 100, 200, 400).
- **Influencers and news substitute for each other, and the boundary is now smooth.** P(squeeze) by hub influencers
  (columns) and news strength relative to the reference (rows):

  | news | 0 | 2 | 4 | 6 | 8 | 10 | 12 | 14 | 16 | 20 |
  |---|---|---|---|---|---|---|---|---|---|---|
  | 2.0× | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 1.5× | 0.25 | 0.85 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 1.0× | 0.05 | 0.10 | 0.25 | 0.60 | 0.90 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
  | 0.5× | 0.00 | 0.10 | 0.00 | 0.20 | 0.40 | 0.35 | 0.65 | 0.90 | 1.00 | 1.00 |
  | none | 0.00 | 0.05 | 0.00 | 0.15 | 0.25 | 0.40 | 0.55 | 0.70 | 1.00 | 1.00 |

  Without news the squeezes that happen come late (median peak day 107.5, late March); with the reference news they
  land on day 52, 28 January (GameStop's highest close was on 27 January). The timing is by construction: the news
  days are the real ones.
- **Luck decides in between.** With 5 hubs, 10 of 20 runs squeeze. The outcome is still bimodal: a run either reaches
  the margin-call cascade or stays near its starting price.
- **The 2023 halt rule reversed the effect of influencers.** With the volume halt, P(squeeze) by hub influencers is
  0.05, 0.05, 0.15, 0.50, 0.55, 0.80, 0.65, 0.30, 0.10, 0.15 (0 to 20); with the price-jump halt it rises to 1.
- **Shorts are still necessary.** Without short positions there is no squeeze, even though 43% of the crowd goes all in.
- **Fewer traders go all in, mostly because of the halt.** The median share is 15%, against two thirds in step 1. The
  threshold spread changes when traders go all in more than how many do (17% with one threshold): the count stops at
  the halt that follows the price jump, before most of the crowd joins.

## Limits

- News sizes, threshold spread, shock rate and fade rate are set by hand. Step 3 fits them to WallStreetBets activity,
  short interest and volume.
- Unscheduled shocks only push commitment up, so they add belief on average as well as noise: removing them lowers
  P(squeeze) from 1.00 to 0.40.
- The network is one Barabási–Albert graph (`network_seed = 2`); `network_seed = "none"` draws one per run.
- The funds' rule still compares dollar gaps in the reference (see above).

**Explainer.** `scripts/export_crowd_story.py` builds part two of the illustrated explainer
(`docs/story/crowd.html`, written to `results/crowd_story/index.html`).
