# From the 2022 thesis to the 2023 paper model

The thesis code is tagged `thesis-2022` (commit 9dbac33, August 2022). Between January and June 2023 the model was
reworked with co-authors for submission to the *Journal of Economic Interaction and Coordination*. This page records
each change, why it was made, and where it lives now. Every behavioural constant is a field of
`classes.SimulationConfig`; the defaults reproduce `master` exactly (`tests/test_golden_master.py`).

Where the 2023 notes and the committed code disagree, the code is taken as the record: it was committed during or
after the discussions and produced the figures that were circulated.

## Changes, in order

| When | Change | Why | Config field (default) |
|---|---|---|---|
| Jan 2023 | Opinion update back to Deffuant-style averaging: the agent moves towards its neighbourhood average and pulls the chosen neighbour towards itself, so commitment can fall. The thesis rule `avg + μ·|own − avg|` could only push an agent above its neighbourhood average. | Feedback on the thesis | `opinion_rule = "deffuant"` (`"dissertation"` restores the thesis rule) |
| Jan 2023 | Agent parameters are no longer sampled: one confidence threshold for everyone (thesis: U[0.1, 0.3] per agent), fixed retail fundamental price (thesis: U[10, 50]) | Sampling judged unnecessary; could move to appendix robustness checks | `confidence_threshold = 0.3`, `retail_fundamental_price = 10` |
| Feb 2023 | The confidence check became one-sided: only a neighbour that is ≥ threshold *more* committed blocks the interaction (before: `|gap| ≥ threshold`) | Not discussed; came in with "updates for presentation" (a0acdb6) | `confidence_rule = "one_sided"` (`"symmetric"` is standard bounded confidence) |
| Feb 2023 | Option buying: own commitment > 0.6 and network average > 0.55 (thesis: 0.624) | Retuning after the opinion-rule change | `option_commitment_threshold`, `option_network_threshold` |
| Mar 2023 | Influencer number and position explored: 1/3/5/10/100 as hubs or as leaves; 1 hub looked "critical" | Understand when the squeeze triggers | `n_influencers`, `influencer_placement` (`central`, `median`, `peripheral`) |
| Mar 2023 | 120 → 160 simulated days | 3 hub influencers needed more time to trigger the halt | `time_steps = 160` |
| Mar 2023 | Gamma (confidence threshold) found to matter little: with this many interactions there are always enough encounters below the threshold | Simplify the model | `confidence_threshold` |
| Apr 2023 | Hedge funds rework: much smaller initial short, and each "keep shorting" decision adds 20% of the current short (thesis: −1); funds that close cannot reopen | Funds had almost no market impact after day 1; with no influencers they should win and drive the price to 0 | `hf_initial_demand = -1`, `hf_short_multiplier = 0.2` |
| Apr 2023 | Spontaneous loss of belief: each update has a 0.1% chance of resetting commitment to 0.2 | With no influencers commitment should fall | `reset_probability = 0` (was 0.001), `reset_value = 0.2` |
| May 2023 | Replaced by multiplicative decay: updated commitment × 0.995 | The resets made the commitment plots spiky; decay gives an exponential decline. Both were to be kept as options | `commitment_decay = 0.995` |
| May 2023 | Influencers 5 → 15 | Needed to trigger the squeeze once decay was added | `n_influencers = 15` |
| May 2023 | After a halt, commitment at or below 0.65 resets to exactly 0.2 (thesis: U[0.12, 0.2]) | One parameter fewer, same results | `halt_commitment_reset = (0.2, 0.2)` |
| May 2023 | Funds may only close above a minimum price | Prospect-theory values `x**α` shrink for x < 1, so funds closed when the price neared their fundamental value of ~1, while it was still falling. The notes say "above the start price"; the code uses 10 | `hf_close_min_price = 10` |
| May 2023 | Prospect-theory p(gain) 0.8 → 0.9; hedge-fund fundamental value 1 → 0.1 | Committed with the closing fix (0adee1c) | `hf_p_gain = 0.9`, `fundamental_price_inst_inv = 0.1` |
| May 2023 | Weekend market closure removed; chartist window 15 → 5 | Prices and commitment on the same daily clock | `chartist_window = 5` |
| May–Jun 2023 | 16 influencers identified as a tipping point; phase transition over number of influencers × initial commitment (one run per cell) | Show the transition between "Reddit wins" and "hedge funds win" | `scripts/sweep.py` reruns it with many seeds per cell |
| Jul 2023 | Agents that buy options regardless of the market are named **YOLO traders**, a third type beside fundamentalists and chartists | Paper narrative | `yolo_traders` column |

Values the 2023 notes report differently from the code (the code is right about what was run): hedge-fund initial
demand (notes: −500 in the thesis and −50 after; code: −200 and −1), hedge-fund fundamental value (notes: 1; code: 0.1
since May 2023), volume threshold for the June sweeps (notes: 0.97; code: 0.93 throughout).

## Requests from the 2023 discussion and where they are

| Request | Status |
|---|---|
| Reference model with no influencers | `configs/scenarios/no_influencers.toml` |
| A single influencer with intermediate degree | `configs/scenarios/one_median.toml` |
| Plot average commitment with price | `helpers/paper_figures.scenario_overview`, panel (a) |
| Plot V(gain) − V(loss) over time: when does the squeeze trigger? | panel (d), column `hf_prospect_margin` |
| Plot volume with price | panel (b) |
| Keep both commitment-decline mechanisms | `reset_probability`, `commitment_decay`; `configs/scenarios/fifteen_central_reset.toml` |
| Same time axis everywhere | all figures use simulation day |
| Phase transition vs initial commitment (16 influencers) and vs influencers (commitment 0.45) | `scripts/sweep.py` figures `transition_vs_*` |
| More statistics on the phase transition | 20 seeds per cell, with confidence intervals |
| With no influencers hedge funds must win; one influencer should not trigger the squeeze alone | see results below |

## Reproducing the 2023 analysis

```bash
# the scenarios, 20 seeds each
uv run python scripts/sweep.py --scenarios configs/scenarios/*.toml --seed 2023 --seeds 20 --out results/scenarios_2023

# the June 2023 phase transition, 20 seeds per cell
uv run python scripts/sweep.py --config configs/master.toml --seed 2023 --seeds 20 \
    --grid 'n_influencers=[6, 8, 10, 12, 14, 16, 18, 20, 22, 24]' \
    --grid 'initial_commitment=[[0.1, 0.2], [0.1, 0.3], [0.2, 0.3], [0.2, 0.4], [0.3, 0.4], [0.3, 0.5], [0.4, 0.5], [0.4, 0.6], [0.5, 0.6], [0.5, 0.7]]' \
    --out results/phase_transition_2023
```

"Squeeze" follows the 2023 analysis: maximum price above 250 (`squeeze_triggered`). The alternative
`hf_all_closed` (every fund closed its short) is reported too.

## Results (seed 2023, 20 runs per cell, commit of this document)

### Scenarios

| Scenario | P(squeeze) | P(all funds closed) | Median max price | Median final price | Median first halt (day) |
|---|---|---|---|---|---|
| no influencers | 0.00 | 0.00 | 16.0 | 0.01 | none |
| 1 hub | 0.00 | 0.00 | 16.3 | 0.03 | none |
| 1 median-degree node | 0.00 | 0.00 | 16.3 | 0.04 | none |
| 5 hubs | 0.00 | 0.00 | 16.0 | 0.03 | none |
| 5 peripheral | 0.00 | 0.00 | 16.0 | 0.02 | none |
| 15 hubs (baseline = master) | 0.35 | 0.35 | 24.6 | 0.04 | 74 |
| 16 hubs | 0.25 | 0.25 | 17.0 | 0.02 | 70 |
| 15 hubs, symmetric confidence | 0.35 | 0.35 | 24.6 | 0.04 | 74 |
| 15 hubs, random resets instead of decay | 0.95 | 1.00 | 310 | 185 | 49 |
| 5 hubs, thesis opinion rule | 0.20 | 1.00 | 233 | 175 | 21 |

- The two requirements from the 2023 discussion hold: with no influencers, or a single one anywhere in the
  network, hedge funds win in every run (price → 0, no fund closes).
- The baseline is bimodal. In 35% of runs funds close and the price peaks around 530–630, in the rest it goes to ~0.
  A trading halt occurs on day ~74 in every baseline run, squeeze or not: volume is driven by commitment, not price.
- 16 hubs squeeze no more often than 15 (25% vs 35%, not distinguishable with 20 runs): the tipping point is a band.
- The one-sided confidence check changes nothing here. It only differs from the symmetric check when a neighbour is
  ≥ 0.3 *less* committed, which does not happen before a halt with initial commitment in [0.3, 0.6].
- The choice of commitment-decline mechanism matters more than any parameter: random resets instead of decay take
  the squeeze rate from 35% to 95%.
- Under the thesis opinion rule every fund closes, but the price rarely passes 250, so the two squeeze definitions
  disagree.

### Phase transition (number of influencers × initial commitment)

Share of runs with a squeeze (max price > 250); rows are the midpoints of the initial-commitment intervals:

| commitment \ influencers | 6 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 22 | 24 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.60 | 1 | 1 | 1 | 1 | 1 | 0.95 | 0.85 | 0.75 | 0.20 | 0.05 |
| 0.55 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 |
| 0.50 | 0 | 0 | 0 | 0.80 | 1 | 1 | 1 | 1 | 1 | 1 |
| 0.45 | 0 | 0 | 0 | 0.10 | 0.40 | 0.55 | 0.55 | 1 | 1 | 1 |
| 0.40 | 0 | 0 | 0 | 0 | 0 | 0.20 | 0.25 | 0.60 | 0.60 | 0.85 |
| 0.35 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.45 | 0.30 | 0.65 |
| 0.30 | 0 | 0 | 0 | 0 | 0 | 0 | 0.10 | 0.05 | 0.25 | 0.55 |
| 0.25 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.20 |
| 0.20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.20 | 0.25 |
| 0.15 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.10 |

- The June 2023 finding holds with statistics: at commitment 0.45 the squeeze probability rises from 0 (≤ 10
  influencers) through 0.4–0.55 (14–18) to 1 (≥ 20). At 16 influencers it rises from 0 (≤ 0.35) to 1 (≥ 0.5).
- Most cells are deterministic (0 or 1); randomness only matters along the boundary.
- Starting at 0.6 (interval [0.5, 0.7]) many agents buy options from day 1, and with many influencers the volume
  halt fires before the price passes 250, although every fund still closes. More influencers then means a *lower*
  "squeeze" rate under the price definition, as noted in June 2023. Squeeze definitions need care.
- Rows are interval midpoints, and the intervals have different widths (0.1 or 0.2), so rows are not a clean
  one-dimensional scan of mean commitment.
