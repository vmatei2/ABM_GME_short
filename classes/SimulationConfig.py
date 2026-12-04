"""Parameters of one simulation run, loadable from and writable to TOML (see configs/)."""

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class SimulationConfig:
    """Top-level model parameters. Defaults are the values on master since the 2023 rework.

    Behavioural constants that are still hard-coded in the agent classes (option-buying thresholds, the 0.995
    commitment decay, prospect-theory probabilities, the 0.65 halt reset, ...) are not part of this config;
    they are pinned by the git commit recorded with each run.
    """

    # population and network
    n_agents: int = 10_000  # retail traders on the Barabasi-Albert network
    m: int = 4  # edges attached from each new node in the BA graph
    n_influencers: int = 15  # highest-degree nodes made fixed, fully committed influencers
    n_institutional_investors: int = 2_000
    network_seed: int | None = 2  # 2 reproduces the graph used in every run so far; None draws it from the run seed

    # opinion dynamics
    time_steps: int = 160  # simulated trading days
    miu: float = 0.5  # Deffuant convergence parameter
    # Bounded-confidence threshold. Currently any non-null value sets every agent's d to 0.3 and null sets it to 0
    # (see RegularRedditTrader.__init__); the number itself is not used.
    d_parameter: float | None = 0.6
    initial_commitment: tuple[float, float] = (0.3, 0.6)  # regular agents start at U[low, high]

    # market
    commitment_scaler: float = 1.5
    volume_threshold: float = 0.93  # share of agents trading in one day that triggers a halt
    halt_trading: bool = True
    fundamental_price_inst_inv: float = 0.1  # hedge funds' fundamental value of GME
    lambda_parameter: float = 1.75  # prospect-theory loss aversion
    initial_price: float = 16.35  # pre-split GME close on 2020-12-07
    start_date: str = "2020-12-07"
    price_history_start: str = "2020-11-15"  # real closes seeding the chartists' price history, [start, end)
    price_history_end: str = "2020-12-08"

    # randomness
    seed: int | None = None  # None means unseeded (not reproducible)

    def __post_init__(self):
        # TOML has no tuples; accept a two-element list
        object.__setattr__(self, "initial_commitment", tuple(self.initial_commitment))

    @classmethod
    def from_toml(cls, path: str | Path) -> "SimulationConfig":
        with open(path, "rb") as f:
            data = tomllib.load(f)
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"unknown config keys in {path}: {sorted(unknown)}")
        # TOML has no null: the string "none" stands for None (e.g. network_seed = "none")
        return cls(**{key: None if value == "none" else value for key, value in data.items()})

    def to_toml(self) -> str:
        lines = [f"{key} = {_toml_value(value)}" for key, value in asdict(self).items()]
        return "\n".join(lines) + "\n"


def _toml_value(value) -> str:
    if value is None:
        return '"none"'
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    raise TypeError(f"cannot write {value!r} to TOML")


def make_rng(seed) -> np.random.Generator:
    """The run's single source of randomness. seed may be an int, a SeedSequence or None (unseeded)."""
    return np.random.default_rng(seed)


def run_seed_sequence(seed: int, run_index: int) -> np.random.SeedSequence:
    """Seed for run `run_index` of a batch started from `seed`: child `run_index` of SeedSequence(seed).

    Independent of the batch size, so run k of a 10-run batch equals run k of a 100-run batch.
    """
    return np.random.SeedSequence(seed, spawn_key=(run_index,))
