"""Export the data behind the results explainer from sweep outputs and a few seeded runs, and build the page.

    uv run python scripts/export_story_data.py \\
        --legacy-phase results/phase_transition_2023/runs.csv --ledger-phase results/ledger_phase/runs.csv \\
        --ablations results/ablations_both/runs.csv --ledger-scenarios results/ledger_scenarios/runs.csv \\
        --out results/story/story_data.json

Writes story_data.json and index.html (docs/story/template.html with the data inlined) to the --out folder.
Every run here is seeded (replicate r of seed 2023, as in the sweeps), so the file is reproducible.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from classes.SimulationClass import build_simulation  # noqa: E402
from classes.SimulationConfig import SimulationConfig, make_rng, run_seed_sequence  # noqa: E402
from helpers.data import GME_DAILY_CSV, GME_SPLIT_FACTOR  # noqa: E402

SEED = 2023
SQUEEZE_MULTIPLE = 5.0  # a squeeze: the price reaches at least five times its starting level


def wilson(k, n, z=1.96):
    if n == 0:
        return [0.0, 1.0]
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def run(config, replicate=0):
    _, simulation = build_simulation(config, make_rng(run_seed_sequence(SEED, replicate)))
    simulation.run_simulation(halt_trading=config.halt_trading)
    return simulation


def series(simulation, columns, digits=4):
    ts = simulation.timeseries()
    return {column: [None if pd.isna(v) else round(float(v), digits) for v in ts[column]] for column in columns}


def real_gme():
    daily = pd.read_csv(GME_DAILY_CSV, parse_dates=["Date"])
    window = daily[(daily.Date >= "2020-12-01") & (daily.Date <= "2021-02-26")]
    return {"date": [d.strftime("%Y-%m-%d") for d in window.Date],
            "close": [round(c * GME_SPLIT_FACTOR, 2) for c in window.Close],
            "volume_m": [round(v / GME_SPLIT_FACTOR / 1e6, 1) for v in window.Volume]}


def network_demo():
    """A small network, to show commitment spreading from hub influencers (same rules, 300 agents)."""
    config = SimulationConfig(n_agents=300, n_influencers=6, n_institutional_investors=60, time_steps=60,
                              initial_commitment=(0.3, 0.6), halt_trading=False)
    simulation = run(config)
    graph = nx.barabasi_albert_graph(n=config.n_agents, m=config.m, seed=config.network_seed)
    positions = nx.spring_layout(graph, seed=7, iterations=200)
    ids = list(simulation.social_media_agents.keys())  # same order as the stored commitments
    frames = simulation.history["_all_commitments_each_round"][::4]
    influencers = list(range(config.n_influencers))  # agents are stored by degree rank; hubs come first
    index = {agent_id: i for i, agent_id in enumerate(ids)}
    return {
        "x": [round(float(positions[a][0]), 3) for a in ids],
        "y": [round(float(positions[a][1]), 3) for a in ids],
        "edges": [[index[u], index[v]] for u, v in graph.edges()],
        "influencers": influencers,
        "days": list(range(0, config.time_steps, 4)),
        "commitment": [[int(round(c * 100)) for c in frame] for frame in frames],
    }


def decay_table():
    """Does the crowd reach the all-in threshold? Highest average commitment for influencer count x fade rate
    (one run each, no trading halt; the opinion dynamics are the same in both market models)."""
    rows = []
    for decay in (0.995, 0.998, 1.0):
        for n in (1, 3, 5, 10, 15):
            simulation = run(SimulationConfig(n_influencers=n, commitment_decay=decay, halt_trading=False))
            summary = simulation.summary()
            rows.append({"n_influencers": n, "decay": decay, "max_average_commitment": round(summary["max_average_commitment"], 3),
                         "all_in": summary["yolo_traders"] > 0})
    return rows


def grid(runs, outcome):
    table = runs.pivot_table(index="initial_commitment", columns="n_influencers", values=outcome, aggfunc="mean")
    return {"influencers": [int(c) for c in table.columns], "commitment": [float(r) for r in table.index],
            "value": [[round(float(v), 3) for v in row] for row in table.values]}


def summarise(runs, by):
    rows = []
    for name, group in runs.groupby(by, sort=False):
        k = int((group.price_multiple >= SQUEEZE_MULTIPLE).sum())
        row = {"name": name, "runs": len(group), "squeezes": k, "p": round(k / len(group), 3),
               "ci": wilson(k, len(group)), "median_peak": round(float(group.max_price.median()), 1),
               "peak_q": [round(float(q), 1) for q in group.max_price.quantile([0.25, 0.75])],
               "median_final": round(float(group.final_price.median()), 2)}
        if "cover_share_of_rally" in group and group.cover_share_of_rally.notna().any():
            row["median_cover_share"] = round(float(group.cover_share_of_rally.median()), 3)
            row["median_margin_called"] = int(group.funds_margin_called.median())
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("legacy-phase", "ledger-phase", "ablations", "ledger-scenarios"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "results" / "story" / "story_data.json")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    legacy_cols = ["price", "average_commitment", "hf_involved", "yolo_traders", "halted"]
    ledger_cols = legacy_cols + ["short_interest", "retail_holdings", "retail_flow", "short_sales",
                                 "voluntary_covers", "forced_covers", "impact_retail", "impact_short_selling",
                                 "impact_buying_back", "margin_calls"]
    legacy_ref = SimulationConfig.from_toml(REPO_ROOT / "configs" / "master.toml")
    ledger_ref = SimulationConfig.from_toml(REPO_ROOT / "configs" / "ledger" / "reference.toml")
    legacy_runs = {f"r{r}": series(run(legacy_ref, r), legacy_cols) for r in (0, 3)}  # one squeeze, one not
    ledger_run = run(ledger_ref, 0)

    ablations = pd.read_csv(args.ablations)
    ablations["model"] = np.where(ablations.scenario.str.startswith("ledger_"), "ledger", "legacy")
    ablations["variant"] = ablations.scenario.str.replace("ledger_", "", regex=False)
    data = {
        "squeeze_multiple": SQUEEZE_MULTIPLE,
        "initial_price": legacy_ref.initial_price,
        "gme": real_gme(),
        "network": network_demo(),
        "legacy_runs": legacy_runs,
        "ledger_run": {**series(ledger_run, ledger_cols), "summary": {k: (round(v, 3) if isinstance(v, float) else v)
                                                                    for k, v in ledger_run.summary().items()}},
        "ablations": {model: summarise(group, "variant") for model, group in ablations.groupby("model")},
        "ledger_scenarios": summarise(pd.read_csv(args.ledger_scenarios), "scenario"),
        "phase": {},
        "decay_table": decay_table(),
    }
    for name, path in (("legacy", args.legacy_phase), ("ledger", args.ledger_phase)):
        runs = pd.read_csv(path)
        runs["squeeze"] = runs.price_multiple >= SQUEEZE_MULTIPLE
        data["phase"][name] = {**grid(runs, "squeeze"), "seeds": int(runs.groupby(["n_influencers", "initial_commitment"]).size().min())}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, separators=(",", ":"))
    args.out.write_text(text)
    print(f"wrote {args.out} ({args.out.stat().st_size / 1024:.0f} KB)")
    # the explainer page: docs/story/template.html with the data inlined
    page = (REPO_ROOT / "docs" / "story" / "template.html").read_text().replace("/*DATA*/", text.replace("</", "<\\/"))
    html = args.out.with_name("index.html")
    html.write_text(page)
    print(f"wrote {html}")


if __name__ == "__main__":
    main()
