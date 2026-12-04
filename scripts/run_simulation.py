"""Run the model from a config file and write everything needed to reproduce the run.

    uv run python scripts/run_simulation.py --config configs/master.toml --seed 0
    uv run python scripts/run_simulation.py --config configs/master.toml --seed 0 --n-runs 20 --set miu=0.3
    uv run python scripts/run_simulation.py --config configs/smoke.toml --plots

Output folder (default results/<config>_seed<seed>_<UTC timestamp>/):
    config.toml        the fully resolved parameters, including the seed
    metadata.json      seed, per-run seeds, git commit, Python and package versions, timings, command line
    run_000/timeseries.csv, run_001/... one row per simulated day
    run_000/plots/     figures, only with --plots

Runs with the same config, seed, git commit and package versions produce identical output. Run k draws from
child k of SeedSequence(seed) (classes.SimulationConfig.run_seed_sequence), so it is the same whatever --n-runs is,
and runs are statistically independent of each other.
"""

import argparse
import json
import logging
import platform
import subprocess
import sys
import time
import tomllib
from dataclasses import replace
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from classes.SimulationConfig import SimulationConfig, make_rng, run_seed_sequence  # noqa: E402

logger = logging.getLogger("run_simulation")
PACKAGES = ["numpy", "pandas", "networkx", "matplotlib", "seaborn", "statsmodels"]


def parse_override(text: str) -> tuple[str, object]:
    """'miu=0.3' -> ('miu', 0.3). Values use TOML syntax: 0.3, 10000, true, [0.2, 0.4], "none"."""
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"expected key=value, got {text!r}")
    try:
        parsed = tomllib.loads(f"v = {value.strip()}")["v"]
    except tomllib.TOMLDecodeError:
        parsed = value.strip()  # bare strings such as dates
    return key.strip(), None if parsed == "none" else parsed


def git_state() -> dict:
    def git(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()

    try:
        return {"commit": git("rev-parse", "HEAD") or None, "dirty": bool(git("status", "--porcelain"))}
    except FileNotFoundError:
        return {"commit": None, "dirty": None}


def package_versions() -> dict:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def main(argv=None) -> Path:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "master.toml")
    parser.add_argument("--seed", type=int, help="overrides the config's seed; if neither is set one is drawn and recorded")
    parser.add_argument("--n-runs", type=int, default=1)
    parser.add_argument("--set", dest="overrides", type=parse_override, action="append", default=[],
                        metavar="KEY=VALUE", help="override a config value, e.g. --set miu=0.3 (repeatable)")
    parser.add_argument("--out", type=Path, help="output folder (must not exist yet)")
    parser.add_argument("--plots", action="store_true", help="also save the per-run figures")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    config = replace(SimulationConfig.from_toml(args.config), **dict(args.overrides))
    seed = args.seed if args.seed is not None else config.seed
    if seed is None:
        seed = int(np.random.SeedSequence().entropy % 2 ** 63)
        logger.info("no seed given; drew seed %d", seed)
    config = replace(config, seed=seed)

    started = datetime.now(timezone.utc)
    out = args.out or REPO_ROOT / "results" / f"{args.config.stem}_seed{seed}_{started:%Y%m%dT%H%M%SZ}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.toml").write_text(config.to_toml())

    if args.plots:
        import matplotlib
        matplotlib.use("Agg")  # write files, never open windows

    # imported after the backend is chosen
    from classes.SimulationClass import build_simulation
    from helpers import figures

    meta = {
        "config_file": str(args.config),
        "overrides": dict(args.overrides),
        "seed": seed,
        "n_runs": args.n_runs,
        "git": git_state(),
        "python": sys.version,
        "platform": platform.platform(),
        "packages": package_versions(),
        "command": sys.argv,
        "started_utc": started.isoformat(),
        "runs": [],
    }
    if meta["git"]["dirty"]:
        logger.warning("working tree has uncommitted changes: this run cannot be tied to a commit")

    for index in range(args.n_runs):
        child = run_seed_sequence(seed, index)
        run_dir = out / f"run_{index:03d}"
        run_dir.mkdir()
        tic = time.perf_counter()
        market, simulation = build_simulation(config, make_rng(child))
        simulation.run_simulation(halt_trading=config.halt_trading)
        simulation.timeseries().to_csv(run_dir / "timeseries.csv")
        if args.plots:
            import matplotlib.pyplot as plt
            figures.set_figure_dir(run_dir / "plots")
            show = plt.show
            plt.show = lambda *a, **k: figures.save_open_figures()  # the helpers call show() instead of saving
            try:
                simulation.plot_results()
                figures.save_open_figures()
            finally:
                plt.show = show
        elapsed = time.perf_counter() - tic
        prices = simulation.history["price"]
        meta["runs"].append({
            "run": index,
            "seed_sequence": {"entropy": child.entropy, "spawn_key": list(child.spawn_key)},
            "elapsed_seconds": round(elapsed, 2),
            "max_price": max(prices),
            "final_price": prices[-1],
        })
        logger.info("run %d/%d done in %.1fs (max price %.2f)", index + 1, args.n_runs, elapsed, max(prices))

    meta["finished_utc"] = datetime.now(timezone.utc).isoformat()
    (out / "metadata.json").write_text(json.dumps(meta, indent=2, default=str) + "\n")
    logger.info("wrote %s", out)
    return out


if __name__ == "__main__":
    main()
