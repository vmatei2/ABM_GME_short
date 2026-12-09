"""Export the data behind the crowd explainer (part 2, roadmap step 2b) and build the page.

    uv run python scripts/export_crowd_story.py --scenarios results/crowd_scenarios/runs.csv \\
        --phase results/crowd_phase/runs.csv --volume-halt results/crowd_volume_halt/runs.csv \\
        --random-placement results/crowd_random_placement/runs.csv --out results/crowd_story/story_data.json

Writes story_data.json and index.html (docs/story/crowd.html with the shared code and the data inlined) to the
--out folder. Every run here is seeded (replicate r of seed 2023, as in the sweeps), so the page is reproducible.
"""

import argparse
import json
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from classes.SimulationConfig import SimulationConfig  # noqa: E402
from helpers.story_data import SQUEEZE_MULTIPLE, real_gme, run, series, summarise, wilson  # noqa: E402
from helpers.story_page import render  # noqa: E402

CROWD = REPO_ROOT / "configs" / "crowd"
RUN_COLUMNS = ["price", "average_commitment", "yolo_traders", "attention_shock", "halted", "short_interest",
               "retail_holdings", "impact_retail", "impact_short_selling", "impact_buying_back"]
CATALYSTS = [  # the scheduled news shocks of configs/crowd/reference.toml, day 0 = 7 Dec 2020
    {"day": 35, "date": "2021-01-11", "text": "New board members announced"},
    {"day": 46, "date": "2021-01-22", "text": "Shares jump 51% on heavy options buying"},
    {"day": 50, "date": "2021-01-26", "text": "Musk tweets “Gamestonk!!”"},
]


def price_path(task):
    """Worker: the price path of one seeded run (for the spaghetti chart)."""
    logging.disable(logging.INFO)
    config, replicate = task
    simulation = run(config, replicate)
    return [round(float(p), 3) for p in simulation.timeseries()["price"]]


def by_influencers(runs):
    """Share of squeezes (with a 95% interval) and median peak against the number of influencers."""
    rows = []
    for n, group in runs.groupby("n_influencers"):
        k = int((group.price_multiple >= SQUEEZE_MULTIPLE).sum())
        rows.append({"n": int(n), "p": round(k / len(group), 3), "ci": wilson(k, len(group)),
                     "median_peak": round(float(group.max_price.median()), 1)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("scenarios", "phase", "volume-halt", "random-placement"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "crowd_story" / "story_data.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    reference = SimulationConfig.from_toml(CROWD / "reference.toml")
    five_hubs = SimulationConfig.from_toml(CROWD / "five_hubs.toml")
    same_threshold = SimulationConfig.from_toml(CROWD / "same_threshold.toml")
    reference_run = run(reference, 0)
    with ProcessPoolExecutor() as pool:
        five_hub_paths = list(pool.map(price_path, [(five_hubs, r) for r in range(20)]))

    phase = pd.read_csv(args.phase)
    phase["squeezed"] = phase.price_multiple >= SQUEEZE_MULTIPLE
    table = phase.pivot_table(index="news_shocks", columns="n_influencers", values="squeezed", aggfunc="mean")
    peak_day = phase[phase.squeezed].groupby("news_shocks").day_of_max_price.median()
    news_level = float(sum(size for _, size in reference.news_shocks))
    price_jump = phase[phase.news_shocks.round(6) == round(news_level, 6)]

    data = {
        "squeeze_multiple": SQUEEZE_MULTIPLE,
        "initial_price": reference.initial_price,
        "gme": real_gme(),
        "catalysts": CATALYSTS,
        "reference": {"n_influencers": reference.n_influencers, "news": [list(s) for s in reference.news_shocks],
                      "spread": reference.all_in_threshold_spread, "threshold": reference.option_commitment_threshold,
                      "network_threshold": reference.option_network_threshold,
                      "shock_rate": reference.attention_shock_rate, "shock_size": reference.attention_shock_size,
                      "halt_price_jump": reference.halt_price_jump,
                      "restriction_days": reference.buy_restriction_days},
        "reference_run": {**series(reference_run, RUN_COLUMNS),
                          "n_regular": int(reference.n_agents - reference.n_influencers),
                          "summary": {k: (round(v, 3) if isinstance(v, float) else v)
                                      for k, v in reference_run.summary().items()}},
        "same_threshold_run": series(run(same_threshold, 0), ["yolo_traders", "average_commitment"]),
        "five_hubs_paths": five_hub_paths,
        "scenarios": summarise(pd.read_csv(args.scenarios), "scenario"),
        "phase": {"x": [int(c) for c in table.columns], "y": [round(float(r), 4) for r in table.index],
                  "value": [[round(float(v), 3) for v in row] for row in table.values],
                  "seeds": int(phase.groupby(["n_influencers", "news_shocks"]).size().min()),
                  "peak_day": {f"{k:.4f}": float(v) for k, v in peak_day.items()}, "reference_news": news_level},
        "halt_rules": {"volume": by_influencers(pd.read_csv(args.volume_halt)),
                       "price_jump": by_influencers(price_jump)},
        "random_placement": by_influencers(pd.read_csv(args.random_placement)),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    html = args.out.with_name("index.html")
    html.write_text(render("crowd.html", data))
    print(f"wrote {html}")


if __name__ == "__main__":
    main()
