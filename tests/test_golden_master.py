"""The default config must reproduce master's behaviour exactly.

The fixtures were recorded from master at 815e43d (before the behavioural constants moved into SimulationConfig)
with the seeds below. Any change to the default dynamics shows up here; intended changes belong in a config.
"""

from pathlib import Path

import pandas as pd
import pytest

from classes.SimulationClass import start_simulation
from classes.SimulationConfig import SimulationConfig

FIXTURES = Path(__file__).resolve().parent / "fixtures"
REPO_ROOT = FIXTURES.parent.parent

CASES = {
    "smoke_seed12345": (SimulationConfig.from_toml(REPO_ROOT / "configs" / "smoke.toml"), 12345),
    "mid_seed3": (SimulationConfig(n_agents=2000, n_institutional_investors=400, n_influencers=15, time_steps=160), 3),
}


@pytest.mark.parametrize("name", CASES)
def test_default_config_reproduces_master(name):
    config, seed = CASES[name]
    _, _, simulation, _, _ = start_simulation(config, seed=seed)
    expected = pd.read_csv(FIXTURES / f"golden_{name}.csv", index_col="day")
    actual = simulation.timeseries()[expected.columns]
    # options_bought was always 0 on master because make_decision never returned 1; it is a counter only
    # rtol 1e-12, not exact: numpy's SIMD summation differs in the last bit between Apple ARM and x86 (average
    # commitment is a mean over all agents); any real change to the dynamics is many orders of magnitude larger
    pd.testing.assert_frame_equal(actual.drop(columns="options_bought"), expected.drop(columns="options_bought"),
                                  check_exact=False, rtol=1e-12, atol=0, check_dtype=False)


def test_mid_fixture_covers_a_halt_and_option_buying():
    config, seed = CASES["mid_seed3"]
    _, _, simulation, _, _ = start_simulation(config, seed=seed)
    summary = simulation.summary()
    assert summary["n_halts"] >= 1
    assert summary["yolo_traders"] > 0
    assert simulation.timeseries()["options_bought"].sum() == summary["yolo_traders"]
