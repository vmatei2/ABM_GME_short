"""End-to-end smoke test: a small simulation runs to completion with the bundled data."""

import datetime

import numpy as np

from classes.MarketEnvironment import MarketEnvironment
from classes.SimulationClass import SimulationClass
from helpers.data import load_gme_closes


def test_small_simulation_runs_end_to_end():
    price_history = load_gme_closes("2020-11-15", "2020-12-08")
    assert price_history[-1] == 16.35  # pre-split close on 2020-12-07, the thesis starting price

    market = MarketEnvironment(initial_price=16.35, name="smoke", price_history=price_history,
                               start_date=datetime.datetime(2020, 12, 7))
    simulation = SimulationClass(time_steps=10, N_agents=200, N_institutional_investors=20, m=4,
                                 market_environment=market, miu=0.5, commitment_scaler=1.5, volume_threshold=0.93,
                                 fundamental_price_inst_inv=0.1, lambda_parameter=1.75, n_influencers=3,
                                 commitment=(0.3, 0.6), d_parameter=0.6)
    prices, average_commitment, hf_decisions = simulation.run_simulation(halt_trading=True, plot=False)

    assert len(prices) == 10
    assert len(average_commitment) == 10
    assert np.all(np.isfinite(prices))
    assert len(hf_decisions) == 10
