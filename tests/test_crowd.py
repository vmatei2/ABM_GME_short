"""The crowd options of roadmap step 2b (docs/crowd.md) do what they say, and stay off by default."""

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from classes.InfluentialRedditTrader import InfluentialRedditUser
from classes.InstitutionalInvestor import InstitutionalInvestor
from classes.RegularRedditTrader import RegularRedditTrader
from classes.SimulationClass import SimulationClass, build_simulation, start_simulation
from classes.SimulationConfig import SimulationConfig, make_rng

REPO_ROOT = Path(__file__).resolve().parent.parent
SMALL = SimulationConfig(n_agents=1000, n_influencers=10, n_institutional_investors=100, time_steps=60,
                         market_model="ledger")


def build(**overrides):
    _, simulation = build_simulation(SimulationConfig(**{**SMALL.__dict__, **overrides}), make_rng(7))
    return simulation


def regular(simulation):
    return [a for a in simulation.social_media_agents.values() if isinstance(a, RegularRedditTrader)]


def test_defaults_keep_one_all_in_threshold():
    assert {a.all_in_threshold for a in regular(build())} == {SMALL.option_commitment_threshold}


def test_threshold_spread_gives_each_trader_their_own_threshold():
    thresholds = np.array([a.all_in_threshold for a in regular(build(all_in_threshold_spread=0.3))])
    base = SMALL.option_commitment_threshold
    assert thresholds.min() >= base and thresholds.max() <= base + 0.3
    assert len(np.unique(thresholds)) == len(thresholds)


def test_random_placement_does_not_pick_the_hubs():
    ranks = SimulationClass.influencer_ranks(1000, 10, "random", np.random.default_rng(0))
    assert len(ranks) == 10 and ranks != set(range(10))


def test_random_network_has_as_many_edges_but_no_hubs():
    ba, er = build(), build(network_model="erdos_renyi")
    degrees = {name: [len(a.neighbours_ids) for a in sim.social_media_agents.values()]
               for name, sim in (("ba", ba), ("er", er))}
    assert sum(degrees["ba"]) == sum(degrees["er"])
    assert max(degrees["er"]) < max(degrees["ba"]) / 3


def test_mean_field_traders_follow_the_crowd_average():
    simulation = build(network_model="mean_field")
    assert all(not a.neighbours_ids for a in simulation.social_media_agents.values())
    traders = regular(simulation)
    for trader in traders:
        trader.commitment = 0.3  # partners close enough that the confidence bound never blocks the update
    agent = traders[0]
    agent.commitment = 0.2
    agent.update_commitment(simulation.social_media_agents, miu=0.5, field=0.6,
                            population=[t.id for t in traders])
    # the agent moves half way to the crowd's average, whoever its partner is ...
    assert agent.commitment == pytest.approx((0.2 + 0.5 * (0.6 - 0.2)) * SMALL.commitment_decay)
    simulation.run_simulation(halt_trading=True)  # ... and a whole run works without a network
    assert len(simulation.timeseries()) == SMALL.time_steps


def test_news_moves_every_trader_part_of_the_way_to_full_commitment():
    simulation = build(news_shocks=[[3, 0.25]])
    before = {a.id: a.commitment for a in regular(simulation)}
    assert simulation.attention_shock(2) == 0.0
    assert simulation.attention_shock(3) == 0.25
    for agent in regular(simulation):
        assert agent.commitment == pytest.approx(before[agent.id] + 0.25 * (1 - before[agent.id]))
    assert all(a.commitment == 1 for a in simulation.social_media_agents.values()
               if isinstance(a, InfluentialRedditUser))


def test_random_attention_shocks_are_recorded():
    simulation = build(attention_shock_rate=1.0, attention_shock_size=0.01)
    simulation.run_simulation(halt_trading=True)
    shocks = simulation.timeseries()["attention_shock"]
    assert (shocks > 0).all()
    assert simulation.summary()["n_attention_shocks"] == SMALL.time_steps


def test_price_jump_halt_fires_only_after_a_jump():
    _, _, simulation, _, _ = start_simulation(SMALL, seed=1, halt_trigger="price_jump", halt_price_jump=0.3,
                                              n_influencers=30, initial_commitment=(0.5, 0.6), time_steps=120)
    ts = simulation.timeseries()
    jumps = np.log(ts["price"] / ts["price"].shift(1, fill_value=SMALL.initial_price))
    assert ts["halted"].any()
    assert (jumps[ts["halted"]] >= 0.3 - 1e-12).all()
    assert not ts["halted"][jumps < 0.3 - 1e-12].any()


def test_return_gaps_make_the_fund_rule_independent_of_the_price_unit():
    """Measuring every price in cents must not change a fund's decision (it does with dollar gaps)."""
    params = SimulationConfig(hf_gap_units="return")
    history = [10.0, 11.0, 13.0, 12.5, 15.0, 16.0, 18.0, 17.0, 20.0, 24.0]
    for price in (2.0, 5.0, 24.0, 80.0, 300.0):
        decisions = []
        for scale in (0.01, 1.0, 100.0):
            fund = InstitutionalInvestor(0, demand=-1.0, fundamental_price=0.1 * scale, lambda_parameter=1.75,
                                         rng=np.random.default_rng(3), params=params)
            decisions.append(fund.utility_function(price * scale, [h * scale for h in history]))
        assert len(set(decisions)) == 1


def test_dollar_gaps_depend_on_the_price_unit():
    """Why hf_gap_units exists: the 2023 rule decides differently at $2 and at 200 cents."""
    history = [10.0, 11.0, 13.0, 12.5, 15.0, 16.0, 18.0, 17.0, 20.0, 24.0]
    decisions = {InstitutionalInvestor(0, demand=-1.0, fundamental_price=0.1 * scale, lambda_parameter=1.75,
                                       rng=np.random.default_rng(3), params=SimulationConfig())
                 .utility_function(2.0 * scale, [h * scale for h in history]) for scale in (0.01, 1.0)}
    assert len(decisions) == 2


def test_crowd_scenarios_load():
    for path in (REPO_ROOT / "configs" / "crowd").glob("*.toml"):
        assert SimulationConfig.from_toml(path).market_model == "ledger"


@pytest.mark.parametrize("bad", [{"network_model": "small_world"}, {"halt_trigger": "news"},
                                 {"hf_gap_units": "euros"}, {"all_in_threshold_spread": -0.1},
                                 {"attention_shock_rate": 1.5}, {"news_shocks": [[10, 2.0]]}])
def test_bad_crowd_options_are_rejected(bad):
    with pytest.raises(ValueError):
        SimulationConfig(**bad)


def test_erdos_renyi_matches_networkx():
    simulation = build(network_model="erdos_renyi")
    graph = nx.gnm_random_graph(SMALL.n_agents, SMALL.m * (SMALL.n_agents - SMALL.m), seed=SMALL.network_seed)
    assert {a.id: sorted(a.neighbours_ids) for a in simulation.social_media_agents.values()} == \
        {node: sorted(graph.neighbors(node)) for node in graph.nodes}


def test_sweep_labels_news_shocks_by_their_total_size():
    import importlib.util
    spec = importlib.util.spec_from_file_location("sweep", REPO_ROOT / "scripts" / "sweep.py")
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    assert sweep._label_value([]) == 0.0
    assert sweep._label_value([[35, 0.05], [50, 0.1]]) == pytest.approx(0.15)
    assert sweep._label_value([0.3, 0.6]) == pytest.approx(0.45)
