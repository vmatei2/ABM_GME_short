"""The ledger market conserves shares and cash, prices from order flow, and its switches do what they say."""

import math
from pathlib import Path

import numpy as np
import pytest

from classes.SimulationClass import start_simulation
from classes.SimulationConfig import SimulationConfig

REPO_ROOT = Path(__file__).resolve().parent.parent
LEDGER = SimulationConfig.from_toml(REPO_ROOT / "configs" / "smoke.toml")
LEDGER = SimulationConfig(**{**LEDGER.__dict__, "market_model": "ledger", "n_agents": 1000, "n_influencers": 10,
                             "n_institutional_investors": 100, "time_steps": 80})


def run(seed=1, **overrides):
    _, _, simulation, _, _ = start_simulation(LEDGER, seed=seed, **overrides)
    return simulation


@pytest.fixture(scope="module")
def reference():
    return run()


def test_shares_are_conserved(reference):
    ledger = reference.ledger
    retail = sum(agent.shares for agent in reference.social_media_agents.values())
    funds = sum(fund.shares for fund in reference.institutional_investors.values())
    start = -LEDGER.short_interest * LEDGER.float_shares  # funds start short, retail with no shares
    # whatever retail and funds bought on net came from the market maker
    assert retail + funds - start == pytest.approx(-ledger.market_maker_inventory, abs=1e-6)


def test_cash_is_conserved(reference):
    retail_cash = sum(agent.cash for agent in reference.social_media_agents.values())
    fund_cash = sum(fund.cash for fund in reference.institutional_investors.values())
    # cash only moves between agents and the market maker
    assert retail_cash + fund_cash + reference.ledger.market_maker_cash == pytest.approx(reference.ledger.cash_at_start,
                                                                                           rel=1e-9)


def test_price_is_the_sum_of_decaying_flow_impacts(reference):
    prices = reference.timeseries()["price"]
    for day in range(len(prices)):
        log_rise = math.log(prices.iloc[day] / LEDGER.initial_price)
        assert log_rise == pytest.approx(sum(reference.ledger.decompose(day)), abs=1e-9)


def test_results_do_not_depend_on_the_share_unit(reference):
    scaled = run(float_shares=LEDGER.float_shares * 7)
    np.testing.assert_allclose(scaled.timeseries()["price"], reference.timeseries()["price"], rtol=1e-9)


def test_no_short_positions_means_funds_never_trade():
    simulation = run(short_interest=0.0, borrow_limit=0.0)
    ts = simulation.timeseries()
    assert (ts[["short_sales", "voluntary_covers", "forced_covers", "short_interest"]].abs() < 1e-12).all().all()


def test_without_margin_calls_no_fund_is_forced_out():
    simulation = run(margin_calls=False)
    assert simulation.timeseries()["forced_covers"].eq(0).all()
    assert simulation.summary()["funds_margin_called"] == 0


def test_thin_capital_triggers_margin_calls_that_buy_back():
    simulation = run(hf_equity_ratio=(0.31, 0.32), n_influencers=30, initial_commitment=(0.5, 0.6))
    ts = simulation.timeseries()
    assert ts["margin_calls"].sum() > 0
    assert ts["forced_covers"].sum() > 0
    # a call made at one close is executed at the next day's open
    first_call = int(ts.index[ts["margin_calls"] > 0][0])
    assert ts["forced_covers"].iloc[first_call + 1] > 0


def test_buy_restriction_blocks_retail_buying_after_a_halt():
    simulation = run(buy_restriction_days=3, n_influencers=30, initial_commitment=(0.5, 0.6), time_steps=120)
    ts = simulation.timeseries()
    halts = ts.index[ts["halted"]]
    assert len(halts), "this setting should trigger a halt"
    after = ts["retail_flow"].iloc[halts[0] + 1:halts[0] + 4]
    assert (after <= 1e-12).all()


def test_ledger_summary_decomposes_the_rally(reference):
    summary = reference.summary()
    parts = summary["retail_push"] + summary["shorting_push"] + summary["cover_push"]
    assert parts == pytest.approx(summary["log_rise_to_peak"], abs=1e-9)
    assert 0 <= summary["cover_share_of_rally"] <= 1


def test_ledger_scenarios_load():
    for path in (REPO_ROOT / "configs" / "ledger").glob("*.toml"):
        assert SimulationConfig.from_toml(path).market_model == "ledger"


def test_unknown_market_model_is_rejected():
    with pytest.raises(ValueError):
        SimulationConfig(market_model="limit_order_book")
