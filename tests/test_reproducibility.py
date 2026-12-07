"""A run is fully determined by its config and seed."""

import json
import tomllib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from classes.SimulationClass import start_simulation
from classes.SimulationConfig import SimulationConfig, run_seed_sequence
from scripts.run_simulation import main as run_cli

REPO_ROOT = Path(__file__).resolve().parent.parent
SMOKE = SimulationConfig.from_toml(REPO_ROOT / "configs" / "smoke.toml")


def run(seed, **overrides):
    _, _, simulation, _, _ = start_simulation(SMOKE, seed=seed, **overrides)
    return simulation.timeseries()


def test_same_seed_gives_identical_runs():
    pd.testing.assert_frame_equal(run(7), run(7))


def test_different_seeds_give_different_runs():
    assert not run(7).equals(run(8))


def test_seed_does_not_leak_into_global_random_state():
    np.random.seed(0)
    before = np.random.random()
    np.random.seed(0)
    run(7)
    assert np.random.random() == before


def test_network_seed_none_draws_the_graph_from_the_run_seed():
    pd.testing.assert_frame_equal(run(7, network_seed=None), run(7, network_seed=None))
    assert not run(7, network_seed=None).equals(run(7))


def test_master_config_file_matches_code_defaults():
    assert SimulationConfig.from_toml(REPO_ROOT / "configs" / "master.toml") == SimulationConfig()


@pytest.mark.parametrize("config", [SimulationConfig(), SimulationConfig(seed=3, network_seed=None, confidence_rule="symmetric", halt_commitment_reset=(0.12, 0.2))])
def test_config_round_trips_through_toml(tmp_path, config):
    path = tmp_path / "config.toml"
    path.write_text(config.to_toml())
    assert SimulationConfig.from_toml(path) == config


def test_unknown_config_keys_are_rejected(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text("mu = 0.3\n")
    with pytest.raises(ValueError, match="unknown config keys"):
        SimulationConfig.from_toml(path)


def test_cli_records_everything_needed_to_rerun(tmp_path):
    out = run_cli(["--config", str(REPO_ROOT / "configs" / "smoke.toml"), "--seed", "11", "--n-runs", "2",
                   "--set", "miu=0.4", "--out", str(tmp_path / "a")])
    config = tomllib.loads((out / "config.toml").read_text())
    assert config["seed"] == 11 and config["miu"] == 0.4
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["git"]["commit"] and len(meta["runs"]) == 2
    assert meta["packages"]["numpy"] == np.__version__

    # rerunning from the written config reproduces every run, and run 1 equals run 1 of a different-sized batch
    again = run_cli(["--config", str(out / "config.toml"), "--n-runs", "3", "--out", str(tmp_path / "b")])
    for index in range(2):
        pd.testing.assert_frame_equal(pd.read_csv(out / f"run_{index:03d}" / "timeseries.csv"),
                                      pd.read_csv(again / f"run_{index:03d}" / "timeseries.csv"))

    # and matches the library entry point given the same per-run seed
    _, _, simulation, _, _ = start_simulation(SimulationConfig.from_toml(out / "config.toml"),
                                              seed=run_seed_sequence(11, 1))
    expected = simulation.timeseries().reset_index()
    pd.testing.assert_frame_equal(pd.read_csv(out / "run_001" / "timeseries.csv"), expected, check_dtype=False)
