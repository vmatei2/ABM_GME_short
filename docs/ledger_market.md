# The ledger market (step 1 of the roadmap)

`market_model = "ledger"` replaces the 2023 price rule with a market in which every agent holds shares and cash.
The default stays `"legacy"`, so every earlier result is reproduced unchanged (`tests/test_golden_master.py`).
Code: `classes/LedgerMarket.py`; configs: `configs/ledger/` and `configs/ablations/ledger_*.toml`.

## Why

In the 2023 model each agent's demand is a score that is counted again every day, and the price moves by the
average score of the day's traders. A hedge fund that closes its short sets its score to zero: it stops pushing
the price down, but never buys shares back. The review ([research_review.md](research_review.md)) called this the
most serious problem, and the step-0 ablations ([roadmap.md](roadmap.md)) confirmed it. With no short positions at
all, the 2023 model squeezes in every run, more often than with them. The hedge funds could only hold the price
down, so the "short squeeze" was a retail buying bubble.

## What changes

**Units.** Everything is counted in shares of the float (`float_shares`), so results do not depend on the unit:
multiplying `float_shares` by 7 gives the same prices (`tests/test_ledger_market.py`).

**Retail traders** start with cash (`retail_capacity`: enough to buy 1.0 float at the initial price, shared
equally) and no shares. On a day they trade, they pick a target share of their wealth (cash plus shares at today's
price) to hold in the stock and close `retail_adjustment` (25%) of the gap to it, so positions build up over days.
The rules follow the 2023 decision rule:

| Agent | Target share of wealth |
|---|---|
| commitment above 0.5 | their commitment, buying only: they never sell ("diamond hands") |
| YOLO trader (commitment > 0.6 and network average > 0.55) | `yolo_fraction` (all in), at once, buying only |
| chartist or fundamentalist below 0.5 | their commitment if they expect a rise, nothing if they expect a fall |
| after a trading halt | no new YOLO traders; committed agents hold, the rest follow their strategy |
| influencer | all in, once the network average reaches 0.65 |

Buying is limited by cash, and retail traders cannot short.

**Hedge funds** start short `short_interest` (1.0 float, roughly GME's short interest in December 2020), split
equally. Each fund also has its own equity, drawn log-uniformly between 1 and 8 times the value of its short
(`hf_equity_ratio`), so some funds are fragile and a few have deep pockets. Each day half the funds are sampled,
as in 2023, and apply the 2023 prospect-theory rule:

- *keep shorting*: sell short another 20% of their position, but only if their equity stays above
  `initial_margin` (0.5, Reg T's 150%) of the short's value and the total short stays below `borrow_limit` (1.2
  float: there are only so many shares to borrow);
- *close*: buy back the whole short, if the price is above `hf_close_min_price` (unchanged from 2023).

After the day's trading every fund is marked to market. A fund whose equity falls below `maintenance_margin`
(0.3) of its short's value gets a margin call and must buy back its whole short at the next day's trading.
`margin_calls = false` switches this off.

**Price.** A market maker takes the other side of the day's net order flow `F` (buying minus selling, in shares).
That day the log price moves by `F / (market_depth × float_shares)`; with `market_depth = 0.5`, net buying of half
the float raises the price by a factor e. Part of each move is permanent (`impact_permanent = 0.3`) and the rest
fades with a half-life of `impact_half_life = 5` days, as in the propagator models of market impact (Bouchaud et
al., 2004). The log price on day t is therefore a weighted sum of all past flows:

    log(P_t / P_0) = Σ_s (F_s / depth) × G(t - s),   G(0) = 1,   G(k) = 0.3 + 0.7 × 0.5^(k / 5)

Trades settle at the geometric mean of the day's opening and closing prices.

**Where a rally comes from.** Because the log price is a sum of flows, it splits exactly into three parts: retail
buying, hedge-fund short selling (negative) and hedge-fund buying back. The timeseries has them per day
(`impact_retail`, `impact_short_selling`, `impact_buying_back`) and `summary()` has them at the peak
(`retail_push`, `shorting_push`, `cover_push`, and `cover_share_of_rally`, the share of the upward push that came
from buying back).

**What stays.** The network, opinion dynamics, influencers, participation rule, trading halt and the funds'
prospect-theory rule are unchanged, so the comparison with the 2023 model isolates the market.

## Calibration

The parameters were set by hand, not fitted, so that three things from the 2023 discussions hold and the price
scale is plausible:

1. with no influencers the hedge funds win (no squeeze, the price ends near where it started);
2. a handful of influencers is not enough;
3. 15 hub influencers can trigger a squeeze to a few hundred dollars (GME's close peaked at $347).

The main choices are `retail_capacity` (1.0) and `hf_equity_ratio` (1 to 8). With half the retail cash, 15 hub
influencers no longer trigger a squeeze (peak about 20 in 4 of 4 runs). With funds as thin as 0.5 times their
short, 5 hub influencers are enough (3 of 4 runs), which breaks requirement 2.
Step 3 of the roadmap replaces this hand calibration with estimation from data.

## Results

Seed 2023, 20 seeds per setting (10 per cell for the phase diagram). A *squeeze* is a peak at least five times the
initial price (about $82); the 2023 `squeeze_triggered` flag (price above 250) is too high for the ledger market.

```bash
uv run python scripts/sweep.py --scenarios configs/ablations/*.toml --seed 2023 --seeds 20 --out results/ablations_both
uv run python scripts/sweep.py --scenarios configs/ledger/*.toml --seed 2023 --seeds 20 --out results/ledger_scenarios
uv run python scripts/sweep.py --config configs/ledger/reference.toml --seed 2023 --seeds 10 --no-figures \
    --grid 'n_influencers=[6, 8, 10, 12, 14, 16, 18, 20, 22, 24]' \
    --grid 'initial_commitment=[[0.1, 0.2], [0.1, 0.3], [0.2, 0.3], [0.2, 0.4], [0.3, 0.4], [0.3, 0.5], [0.4, 0.5], [0.4, 0.6], [0.5, 0.6], [0.5, 0.7]]' \
    --out results/ledger_phase
```

**The step-1 test passes.** The same ablations as in step 0 (16 hub influencers, commitment U[0.4, 0.5]):

| Variant | 2023 model: P(squeeze) | Ledger: P(squeeze) | Ledger: median peak | Ledger: buy-back share |
|---|---|---|---|---|
| reference | 0.55 | 1.00 | 182 | 0.84 |
| no option buying | 0.00 | 0.00 | 21.6 | 0.06 |
| no short positions | 1.00 | 0.00 | 25.9 | 0 |
| no trading halt | 0.55 | 1.00 | 182 | 0.84 |

Without short positions the ledger market never squeezes: retail buying alone lifts the price to about 26. With
them, funds buying back provide 84% of the upward push at the peak (median). The crowd going all in is still
necessary: without it retail buying never reaches the first margin calls. The halt now comes after the peak, so it
no longer sets its height.

**Scenarios** (15 hub influencers, commitment U[0.3, 0.6], unless named):

| Scenario | P(squeeze) | Median peak | Buy-back share | Funds margin-called |
|---|---|---|---|---|
| no influencers | 0.00 | 16.8 | 0 | 0 |
| one hub | 0.00 | 17.0 | 0 | 0 |
| five hubs | 0.00 | 20.2 | 0.01 | 3 |
| reference | 1.00 | 189 | 0.83 | 1,101 |
| no margin calls | 1.00 | 125 | 0.80 | 0 |
| no YOLO traders | 0.00 | 21.4 | 0.04 | 13 |
| no halt | 1.00 | 189 | 0.83 | 1,101 |
| buying blocked 3 days after a halt | 1.00 | 189 | 0.83 | 1,101 |
| permanent impact | 1.00 | 274 | 0.75 | 1,185 |
| no short positions | 0.00 | 26.0 | 0 | 0 |

**Phase diagram.** Over the grid (the grid of [model_changes_2023.md](model_changes_2023.md): n_influencers 6 to 24, commitment midpoints 0.15 to 0.60), the ledger market
squeezes in 79% of runs against 37% for the 2023 model, and its boundary is sharp: nearly every cell is 0 or 1. Once
the crowd's average commitment reaches the all-in threshold, the margin-call cascade follows in every run.

**What this leaves open.** At these settings the outcome barely depends on the seed (the interquartile range of the
reference peak is 186 to 190), and the boundary is set by the opinion dynamics, not the market. How many influencers
are needed depends mainly on `commitment_decay`: in single runs without a halt, the network average first passes the
all-in threshold of 0.55 with 10 hubs at 0.995 (the 2023 value), 3 hubs at 0.998 and 3 hubs with no decay. And once
it passes, nearly every trader goes all in unless the halt stops them. A more realistic crowd (attention shocks,
heterogeneous thresholds, rates fitted to WallStreetBets activity) is the next weak point; see the roadmap.

**Explainer.** `scripts/export_story_data.py` turns these outputs into an illustrated page for readers new to the
case and to agent-based models (`docs/story/template.html`, written to `results/story/index.html`).

## Limits

- The funds' prospect-theory rule still compares price gaps in dollars, so it is not unit-free (review, problem 3).
- One market maker with a fixed depth: no limit order book, no spread, depth does not dry up during the squeeze.
- No options: YOLO traders buy shares. Step 2 adds calls and a hedging dealer.
- No borrow fees, and a margin call always closes the whole position on the next day.
- The trading halt is still the 2023 volume rule. The `buy_restriction_days` switch blocks retail buying for a few
  days after it, like the broker restrictions of 28 January 2021.
