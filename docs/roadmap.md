# Research roadmap

Where the project goes after the [independent research review](research_review.md) of December 2026. Each step is
one or more pull requests; each teaches a quant skill and ends with a result that can be shown.

| Step | What | Status |
|---|---|---|
| 0 | Quick wins: keep the review, ablations as configs, small bug fixes | done |
| 1 | Make it a real short squeeze: positions, cash, margin calls, flow-driven prices | done ([ledger_market.md](ledger_market.md)) |
| 2 | Gamma squeeze: real calls, Black–Scholes Greeks, a delta-hedging dealer | next |
| 2b | A better crowd: own all-in thresholds, news and attention shocks, network baselines, a price-jump halt | done ([crowd.md](crowd.md)) |
| 3 | Ground it in data: short interest, options open interest, WallStreetBets activity; simulated moments, then simulation-based inference; out-of-sample events | planned |
| 4 | Robustness for publication: no-network and random-placement baselines, several graphs, global sensitivity analysis | planned |
| 5 | Extras: vectorised simulation, interactive explorer | planned |

## Step 0: is the 2023 model a short squeeze?

The ablations in `configs/ablations/` take the reference cell of the phase diagram (16 hub influencers, initial
commitment U[0.4, 0.5]) and switch one mechanism off at a time. 20 seeds each, seed 2023:

```bash
uv run python scripts/sweep.py --scenarios configs/ablations/*.toml --seed 2023 --seeds 20
```

| Variant | P(max price > 250) | Median max price | Median final price |
|---|---|---|---|
| reference | 0.55 | 504 | 292 |
| no option buying | 0.00 | 16 | 0.02 |
| no short positions | 1.00 | 662 | 462 |
| no trading halt | 0.55 | 5,607 | 5,607 |

- Option buying is necessary: without it there is never a squeeze.
- The hedge funds hold the price down. With no short positions the price passes 250 in every run. In this model a
  fund that closes its short stops selling but never buys shares back, so the funds cannot drive a squeeze.
- The trading halt sets the height of the peak: without it the median peak is about eleven times higher.

So the 2023 model produces a retail buying bubble that the hedge funds resist, not a short squeeze. Step 1 changes
the market so that closing a short is a purchase.

## Step 0: fixes

- `calculate_rmse` returned the mean absolute error (it took the root before the mean); `calculate_mae` keeps the
  old quantity.
- The stylised-fact helpers labelled price changes over the new price as log returns, used squared returns for the
  "absolute returns" autocorrelation, and drew the Gaussian comparison from 50 unseeded random numbers.
- `summary()` counted funds still short from the last row of `hf_involved`, which is recorded before that day's
  decisions; it now uses the end state (`hf_open_at_end`). None of the 2023 results in
  [model_changes_2023.md](model_changes_2023.md) change.
- `summary()` adds `price_multiple` (max price over the initial price) and states that `squeeze_triggered` is a
  price event only.

## Step 1: is it a short squeeze now?

Yes. In the ledger market ([ledger_market.md](ledger_market.md)) the same ablations give: reference P(squeeze) 1.00,
no option buying 0.00, no short positions 0.00 (peak about 26), no trading halt 1.00, where a squeeze is a peak of
five times the initial price. Removing the shorts now removes the squeeze, and funds buying back provide 84% of the
upward push at the peak.

It also exposed the next weak point. The ledger market's boundary is sharp and set by the opinion dynamics: how many
influencers are needed depends mainly on `commitment_decay`, a 2023 value never measured, and once the crowd passes
the all-in threshold nearly every trader goes all in. Step 2b makes the crowd more realistic before the model is
fitted to data in step 3.

## Step 2b: what does it take for a crowd to squeeze?

Done ([crowd.md](crowd.md)). With own all-in thresholds, news shocks on the real catalyst dates and a halt after a
price jump, P(squeeze) now rises smoothly with the number of influencers, and news and influencers substitute for each
other. The network's hubs are what matters: the same influencers at random nodes, a random graph or no network give
no squeeze, and it takes about 200 random influencers to match 10 hubs. The 2023 volume halt made more influencers
give fewer squeezes; the price-jump halt removes that. Fitting the fade rate, news sizes and thresholds (and the
funds' rule, whose unit-free version needs new parameters) moves to step 3.
