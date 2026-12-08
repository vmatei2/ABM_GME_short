"""The model options introduced for the 2023 scenarios behave as described."""

from pathlib import Path

import networkx as nx
import pandas as pd
import pytest

from classes.InfluentialRedditTrader import InfluentialRedditUser
from classes.SimulationClass import SimulationClass, start_simulation
from classes.SimulationConfig import SimulationConfig
from helpers.network_helpers import get_sorted_degree_values
from scripts.sweep import main as run_sweep

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE = SimulationConfig.from_toml(REPO_ROOT / "configs" / "smoke.toml")


def run(**overrides):
    _, _, simulation, _, _ = start_simulation(SMOKE, seed=1, **overrides)
    return simulation


@pytest.mark.parametrize("path", sorted((REPO_ROOT / "configs" / "scenarios").glob("*.toml")), ids=lambda p: p.stem)
def test_scenario_configs_load(path):
    SimulationConfig.from_toml(path)


def test_invalid_rule_is_rejected():
    with pytest.raises(ValueError, match="opinion_rule"):
        SimulationConfig(opinion_rule="voter")


@pytest.mark.parametrize("placement", ["central", "median", "peripheral"])
def test_influencer_placement_picks_nodes_by_degree_rank(placement):
    simulation = run(n_influencers=3, influencer_placement=placement)
    graph = nx.barabasi_albert_graph(SMOKE.n_agents, SMOKE.m, seed=SMOKE.network_seed)
    degrees = dict(graph.degree)
    influencer_degrees = sorted(degrees[i] for i, agent in simulation.social_media_agents.items()
                                if isinstance(agent, InfluentialRedditUser))
    ranked = [degree for _, degree in get_sorted_degree_values(graph)]
    assert len(influencer_degrees) == 3
    if placement == "central":
        assert influencer_degrees == sorted(ranked[:3])
    elif placement == "peripheral":
        assert influencer_degrees == sorted(ranked[-3:])
    else:
        assert min(ranked[-3:]) <= min(influencer_degrees) and max(influencer_degrees) <= max(ranked[:3])


def test_influencer_ranks_are_clipped_to_the_network():
    assert SimulationClass.influencer_ranks(5, 10, "peripheral") == set(range(5))


def test_no_influencers_and_no_decay_keeps_commitment_bounded():
    simulation = run(n_influencers=0)
    assert not any(isinstance(a, InfluentialRedditUser) for a in simulation.social_media_agents.values())
    assert simulation.timeseries()["average_commitment"].iloc[-1] < SMOKE.initial_commitment[1]


def test_rule_switches_change_the_dynamics():
    baseline = run().timeseries()
    for overrides in ({"opinion_rule": "dissertation"}, {"reset_probability": 0.01}, {"commitment_decay": 1.0},
                      {"share_chartists": 0.8}):
        assert not run(**overrides).timeseries().equals(baseline), overrides


def test_symmetric_confidence_only_differs_when_a_neighbour_is_far_less_committed():
    # With initial commitment in [0.3, 0.6] and influencers at 1, no neighbour is 0.3 below an agent before a halt,
    # so the one-sided and symmetric checks coincide; a wide initial spread separates them.
    assert run(confidence_rule="symmetric", halt_trading=False).timeseries().equals(run(halt_trading=False).timeseries())
    wide = {"initial_commitment": (0.0, 1.0)}
    assert not run(confidence_rule="symmetric", **wide).timeseries().equals(run(**wide).timeseries())


def test_reset_probability_one_sends_every_updated_agent_to_reset_value():
    simulation = run(n_influencers=0, reset_probability=1.0, reset_value=0.123, halt_trading=False)
    values = pd.Series([a.commitment for a in simulation.social_media_agents.values()])
    assert (values == 0.123).mean() > 0.9  # everyone picked at least once over 30 x n/2 updates


def test_options_are_counted_and_summary_is_consistent():
    simulation = run(n_influencers=20, initial_commitment=(0.5, 0.7))
    ts, summary = simulation.timeseries(), simulation.summary()
    assert ts["options_bought"].sum() == summary["yolo_traders"] > 0
    assert summary["max_price"] == ts["price"].max()
    assert summary["n_halts"] == int(ts["halted"].sum())


def test_sweep_writes_one_row_per_run_and_is_reproducible(tmp_path):
    args = ["--config", str(REPO_ROOT / "configs" / "smoke.toml"), "--seeds", "2", "--workers", "2", "--no-figures",
            "--grid", "n_influencers=[0, 10]", "--grid", "initial_commitment=[[0.2, 0.3], [0.3, 0.6]]"]
    first = pd.read_csv(run_sweep(args + ["--out", str(tmp_path / "a")]) / "runs.csv")
    second = pd.read_csv(run_sweep(args + ["--out", str(tmp_path / "b")]) / "runs.csv")
    assert len(first) == 2 * 2 * 2
    assert set(first["initial_commitment"]) == {0.25, 0.45}
    pd.testing.assert_frame_equal(first.drop(columns="elapsed_seconds"), second.drop(columns="elapsed_seconds"))


def test_ablation_configs_load():
    from pathlib import Path
    paths = sorted((Path(__file__).resolve().parent.parent / "configs" / "ablations").glob("*.toml"))
    stems = {"reference", "no_options", "zero_shorts", "no_halt"}
    assert {p.stem for p in paths} == stems | {f"ledger_{stem}" for stem in stems}
    for path in paths:
        assert SimulationConfig.from_toml(path).n_influencers == 16


def test_summary_counts_funds_open_at_the_end():
    _, _, simulation, _, _ = start_simulation(SMOKE, seed=1)
    summary = simulation.summary()
    open_funds = sum(fund.still_involed for fund in simulation.institutional_investors.values())
    assert summary["hf_open_at_end"] == open_funds
    assert summary["hf_all_closed"] == (open_funds == 0)
    assert summary["price_multiple"] == pytest.approx(summary["max_price"] / SMOKE.initial_price)
