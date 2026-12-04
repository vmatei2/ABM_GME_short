"""Parameters of one simulation run, loadable from and writable to TOML (see configs/)."""

import tomllib
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np


OPINION_RULES = ("deffuant", "dissertation")
CONFIDENCE_RULES = ("one_sided", "symmetric")
INFLUENCER_PLACEMENTS = ("central", "median", "peripheral")


@dataclass(frozen=True)
class SimulationConfig:
    """Every model parameter of one run. Defaults reproduce master as of mid-2023 (the model developed
    for the paper); docs/model_changes_2023.md explains where each value comes from.
    """

    # population and network
    n_agents: int = 10_000  # retail traders on the Barabasi-Albert network
    m: int = 4  # edges attached from each new node in the BA graph
    n_influencers: int = 15  # fixed, fully committed agents
    influencer_placement: str = "central"  # highest-degree nodes; "median" or "peripheral" (lowest degree)
    n_institutional_investors: int = 2_000
    network_seed: int | None = 2  # 2 reproduces the graph used in every run so far; None draws it from the run seed
    share_chartists: float = 0.5  # regular agents that are chartists (the rest are fundamentalists)

    # opinion dynamics
    time_steps: int = 160  # simulated trading days
    miu: float = 0.5  # Deffuant convergence parameter
    # "deffuant": move towards the neighbourhood average and pull the chosen neighbour (2023 model).
    # "dissertation": the 2022 thesis rule, avg + miu*|own - avg|, chosen neighbour unchanged.
    opinion_rule: str = "deffuant"
    confidence_threshold: float = 0.3  # gamma / d: no interaction when the opinion gap reaches it
    # "one_sided" (master since Feb 2023): only a neighbour that is >= threshold MORE committed blocks the
    # interaction. "symmetric": the standard bounded-confidence |gap| >= threshold (thesis, Jan 2023).
    confidence_rule: str = "one_sided"
    commitment_decay: float = 0.995  # updated commitment is multiplied by this (May 2023), 1 disables
    reset_probability: float = 0.0  # chance per update that commitment drops to reset_value (Apr 2023, off since)
    reset_value: float = 0.2
    initial_commitment: tuple[float, float] = (0.3, 0.6)  # regular agents start at U[low, high]

    # retail trading
    buy_threshold: float = 0.5  # above this commitment agents buy without analysis
    option_commitment_threshold: float = 0.6  # "YOLO traders": own commitment above this ...
    option_network_threshold: float = 0.55  # ... and network average above this -> buy options
    option_multiplier: float = 100.0  # demand = multiplier * commitment when buying options
    influencer_buy_threshold: float = 0.65  # influencers add demand when network commitment reaches this
    chartist_window: int = 5  # moving-average window of chartists
    retail_fundamental_price: float = 10.0  # fundamentalists' value of GME

    # market
    commitment_scaler: float = 1.5
    participation_scaler: float = 1.5  # P(trade today) = avg commitment * scaler + noise
    participation_noise: float = 0.012
    price_impact: float = 1.09  # tau in price += tau * normalised excess demand
    volume_threshold: float = 0.93  # share of agents trading in one day that triggers a halt
    halt_trading: bool = True
    halt_commitment_threshold: float = 0.65  # at a halt, agents at or below this commitment ...
    halt_commitment_reset: tuple[float, float] = (0.2, 0.2)  # ... are reset to U[low, high] (thesis: 0.12-0.2)
    initial_price: float = 16.35  # pre-split GME close on 2020-12-07
    start_date: str = "2020-12-07"
    price_history_start: str = "2020-11-15"  # real closes seeding the chartists' price history, [start, end)
    price_history_end: str = "2020-12-08"

    # hedge funds
    fundamental_price_inst_inv: float = 0.1  # hedge funds' fundamental value of GME
    lambda_parameter: float = 1.75  # prospect-theory loss aversion
    hf_p_gain: float = 0.9  # prospect-theory probability of the gain outcome (p_loss = 1 - p_gain)
    hf_initial_demand: float = -1.0
    hf_short_multiplier: float = 0.2  # each "keep shorting" decision adds this share of |demand| to the short
    hf_close_min_price: float = 10.0  # funds only close above this price (stops exits near fundamental value)

    # randomness
    seed: int | None = None  # None means unseeded (not reproducible)

    def __post_init__(self):
        # TOML has no tuples; accept two-element lists
        for name in ("initial_commitment", "halt_commitment_reset"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        for name, allowed in (("opinion_rule", OPINION_RULES), ("confidence_rule", CONFIDENCE_RULES),
                              ("influencer_placement", INFLUENCER_PLACEMENTS)):
            if getattr(self, name) not in allowed:
                raise ValueError(f"{name} must be one of {allowed}, got {getattr(self, name)!r}")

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
