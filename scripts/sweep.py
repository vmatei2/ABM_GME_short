"""Run a config over a parameter grid and many seeds in parallel; one row per run in runs.csv.

    # phase transition of June 2023, 20 seeds per cell
    uv run python scripts/sweep.py --config configs/master.toml --seed 2023 --seeds 20 \\
        --grid 'n_influencers=[6, 8, 10, 12, 14, 16, 18, 20, 22, 24]' \\
        --grid 'initial_commitment=[[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.3, 0.5], [0.3, 0.6], [0.4, 0.6]]'

    # each scenario file, 20 seeds
    uv run python scripts/sweep.py --scenarios configs/scenarios/*.toml --seed 2023 --seeds 20

Output folder (default results/sweep_<UTC timestamp>/): runs.csv, metadata.json, figures/ (an overview figure for
the first seed of each grid cell or scenario, and phase-transition figures when the grid has n_influencers or
initial_commitment).

Seeding uses common random numbers: replicate r of every cell draws from child r of SeedSequence(seed). Cells then
differ only through their parameters, which makes comparisons between cells much less noisy. Any row can be rerun
with start_simulation(config, seed=run_seed_sequence(seed, replicate)).
"""

import argparse
import itertools
import json
import logging
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import pandas as pd  # noqa: E402

from classes.SimulationConfig import SimulationConfig, run_seed_sequence  # noqa: E402
from scripts.run_simulation import git_state, package_versions  # noqa: E402

logger = logging.getLogger("sweep")


def parse_grid(text: str) -> tuple[str, list]:
    key, sep, values = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected key=[v1, v2, ...], got {text!r}")
    parsed = tomllib.loads(f"v = {values.strip()}")["v"]
    if not isinstance(parsed, list):
        raise argparse.ArgumentTypeError(f"grid values must be a TOML array, got {values!r}")
    return key.strip(), parsed


def _run_one(task):
    """Worker: one simulation. Returns the row for runs.csv and, if asked, the timeseries."""
    from classes.SimulationClass import build_simulation
    from classes.SimulationConfig import make_rng

    config, seed, replicate, labels, keep_timeseries = task
    tic = time.perf_counter()
    _, simulation = build_simulation(config, make_rng(run_seed_sequence(seed, replicate)))
    simulation.run_simulation(halt_trading=config.halt_trading)
    row = {**labels, "replicate": replicate, **simulation.summary(),
           "elapsed_seconds": round(time.perf_counter() - tic, 2)}
    return row, (simulation.timeseries() if keep_timeseries else None)


def _label_value(value):
    """Grid values as table cells, so they can be plotted and grouped: intervals become their midpoint, lists of
    [day, size] pairs (news_shocks) their total size, and an empty list 0."""
    if isinstance(value, (list, tuple)):
        if not value:
            return 0.0
        if all(isinstance(v, (list, tuple)) for v in value):
            return round(sum(v[-1] for v in value), 6)
        return round(sum(value) / len(value), 6)
    return value


def build_tasks(args):
    tasks = []
    if args.scenarios:
        for path in args.scenarios:
            config = SimulationConfig.from_toml(path)
            for replicate in range(args.seeds):
                tasks.append((config, args.seed, replicate, {"scenario": Path(path).stem}, replicate == 0))
        return tasks
    base = SimulationConfig.from_toml(args.config)
    keys = [key for key, _ in args.grid]
    for values in itertools.product(*[values for _, values in args.grid]) if args.grid else [()]:
        config = replace(base, **dict(zip(keys, values)))
        labels = {key: _label_value(value) for key, value in zip(keys, values)}
        labels.update({f"{key}_raw": json.dumps(value) for key, value in zip(keys, values)
                       if isinstance(value, (list, tuple))})
        for replicate in range(args.seeds):
            tasks.append((config, args.seed, replicate, labels, replicate == 0))
    return tasks


def save_figures(runs: pd.DataFrame, overviews: dict, out: Path, args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from helpers.paper_figures import ledger_overview, phase_diagram, phase_transition, scenario_overview

    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    for name, ts in overviews.items():
        fig = (ledger_overview if "short_interest" in ts else scenario_overview)(ts, title=name)
        fig.savefig(figures / f"overview_{name}.png", dpi=120)
        plt.close(fig)

    grid_keys = {key for key, _ in args.grid or []}
    if {"n_influencers", "initial_commitment"} <= grid_keys:
        fig = phase_diagram(runs, x="n_influencers", y="initial_commitment",
                            xlabel="number of influencers", ylabel="mean initial commitment")
        fig.savefig(figures / "phase_diagram_squeeze.png", dpi=120)
        plt.close(fig)
        fig = phase_diagram(runs, x="n_influencers", y="initial_commitment", outcome="hf_all_closed",
                            xlabel="number of influencers", ylabel="mean initial commitment")
        fig.savefig(figures / "phase_diagram_hf_all_closed.png", dpi=120)
        plt.close(fig)
        # the two slices of 25 May 2023: 16 influencers, and initial commitment 0.45
        if 16 in set(runs["n_influencers"]):
            fig = phase_transition(runs, x="initial_commitment", fixed={"n_influencers": 16},
                                   xlabel="mean initial commitment")
            fig.savefig(figures / "transition_vs_commitment_16_influencers.png", dpi=120)
            plt.close(fig)
        if 0.45 in set(runs["initial_commitment"]):
            fig = phase_transition(runs, x="n_influencers", fixed={"initial_commitment": 0.45},
                                   xlabel="number of influencers")
            fig.savefig(figures / "transition_vs_influencers_commitment_0.45.png", dpi=120)
            plt.close(fig)
    elif len(grid_keys) == 1:
        (key,) = grid_keys
        fig = phase_transition(runs, x=key, fixed={})
        fig.savefig(figures / f"transition_vs_{key}.png", dpi=120)
        plt.close(fig)


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "master.toml")
    source.add_argument("--scenarios", type=Path, nargs="+", help="config files, one cell each")
    parser.add_argument("--grid", type=parse_grid, action="append", default=[], metavar="KEY=[...]")
    parser.add_argument("--seed", type=int, default=2023)
    parser.add_argument("--seeds", type=int, default=10, help="replicates per cell")
    parser.add_argument("--workers", type=int, default=None, help="processes (default: all cores)")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    if args.scenarios and args.grid:
        parser.error("--grid applies to --config, not to --scenarios")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("classes").setLevel(logging.WARNING)
    started = datetime.now(timezone.utc)
    out = args.out or REPO_ROOT / "results" / f"sweep_{started:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=False)

    tasks = build_tasks(args)
    logger.info("%d runs on %s workers", len(tasks), args.workers or "all")
    rows, overviews = [], {}
    tic = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for done, (row, ts) in enumerate(pool.map(_run_one, tasks, chunksize=1), start=1):
            rows.append(row)
            if ts is not None:
                name = row.get("scenario") or "_".join(f"{k}={v}" for k, v in row.items()
                                                        if k in {key for key, _ in args.grid})
                overviews[name or "base"] = ts
            if done % max(1, len(tasks) // 20) == 0 or done == len(tasks):
                logger.info("%d/%d runs done (%.0fs)", done, len(tasks), time.perf_counter() - tic)

    runs = pd.DataFrame(rows)
    runs.to_csv(out / "runs.csv", index=False)
    meta = {
        "config": None if args.scenarios else str(args.config),
        "scenarios": [str(p) for p in args.scenarios or []],
        "grid": {key: values for key, values in args.grid},
        "seed": args.seed, "seeds_per_cell": args.seeds, "n_runs": len(rows),
        "seeding": "replicate r of every cell uses SeedSequence(seed, spawn_key=(r,))",
        "git": git_state(), "python": sys.version, "packages": package_versions(), "command": sys.argv,
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
    }
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    if not args.no_figures:
        save_figures(runs, overviews, out, args)
    logger.info("wrote %s", out)
    return out


if __name__ == "__main__":
    main()
