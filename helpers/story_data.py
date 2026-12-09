"""Data helpers shared by the explainer exports (scripts/export_story_data.py, scripts/export_crowd_story.py)."""

import numpy as np
import pandas as pd

from classes.SimulationClass import build_simulation
from classes.SimulationConfig import make_rng, run_seed_sequence
from helpers.data import GME_DAILY_CSV, GME_SPLIT_FACTOR

SEED = 2023  # the sweeps' seed: replicate r here is replicate r there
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
        if "all_in_share" in group:
            row["median_all_in"] = round(float(group.all_in_share.median()), 3)
            row["median_peak_day"] = float(group.day_of_max_price.median())
        if "cover_share_of_rally" in group and group.cover_share_of_rally.notna().any():
            row["median_cover_share"] = round(float(group.cover_share_of_rally.median()), 3)
            row["median_margin_called"] = int(group.funds_margin_called.median())
        rows.append(row)
    return rows
