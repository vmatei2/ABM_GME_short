"""Export the data behind the results explainer from sweep outputs and a few seeded runs, and build the page.

    uv run python scripts/export_story_data.py \\
        --legacy-phase results/phase_transition_2023/runs.csv --ledger-phase results/ledger_phase/runs.csv \\
        --ablations results/ablations_both/runs.csv --ledger-scenarios results/ledger_scenarios/runs.csv \\
        --out results/story/story_data.json

Writes story_data.json and index.html (docs/story/template.html with the shared code and the data inlined) to the --out folder.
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

from classes.SimulationConfig import SimulationConfig  # noqa: E402
from helpers.story_data import SQUEEZE_MULTIPLE, grid, real_gme, run, series, summarise  # noqa: E402
from helpers.story_page import render  # noqa: E402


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
    html = args.out.with_name("index.html")
    html.write_text(render("template.html", data))
    print(f"wrote {html}")


if __name__ == "__main__":
    main()
