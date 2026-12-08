"""Figures requested during the 2023 paper discussions (see docs/model_changes_2023.md).

All functions take plain DataFrames (a run's timeseries or a sweep's runs table) and return the matplotlib Figure,
so they work the same from scripts, notebooks and tests.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _mark_halts(ax, ts):
    for day in ts.index[ts["halted"].astype(bool)]:
        ax.axvline(day, color="0.4", linestyle=":", linewidth=1)


def scenario_overview(ts: pd.DataFrame, title: str = "") -> plt.Figure:
    """Four panels for one run, all against simulation day (dotted lines = trading halts).

    (a) price with average commitment, (b) volume with price, (c) hedge funds still short and YOLO traders,
    (d) share of the day's sampled decisions by short funds where prospect theory says close (they can only close
    above hf_close_min_price; funds are sampled with replacement), and the mean margin
    V(gain) - V(loss) (symlog scale; dominated by a few large values).
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    day = ts.index

    ax = axes[0, 0]
    ax.plot(day, ts["price"], color="tab:red", label="price")
    ax.set_ylabel("price")
    twin = ax.twinx()
    twin.plot(day, ts["average_commitment"], color="tab:blue", label="average commitment")
    twin.set_ylabel("average commitment")
    ax.set_title("(a) price and average commitment")
    _mark_halts(ax, ts)

    ax = axes[0, 1]
    ax.plot(day, ts["volume"], color="tab:green")
    ax.set_ylabel("volume (agents trading)")
    twin = ax.twinx()
    twin.plot(day, ts["price"], color="tab:red", alpha=0.6)
    twin.set_ylabel("price")
    ax.set_title("(b) volume and price")
    _mark_halts(ax, ts)

    ax = axes[1, 0]
    ax.plot(day, ts["hf_involved"], color="black", label="hedge funds still short")
    ax.set_ylabel("hedge funds still short")
    twin = ax.twinx()
    twin.plot(day, ts["yolo_traders"], color="tab:purple", label="YOLO traders (bought options)")
    twin.set_ylabel("YOLO traders")
    ax.set_title("(c) hedge funds and YOLO traders")
    ax.set_xlabel("simulation day")
    _mark_halts(ax, ts)

    ax = axes[1, 1]
    ax.plot(day, ts["hf_share_wanting_out"], color="black")
    ax.set_ylim(-0.02, 1.02)
    ax.set_ylabel("share of sampled decisions: close")
    twin = ax.twinx()
    twin.plot(day, ts["hf_prospect_margin"], color="tab:orange", alpha=0.7)
    twin.axhline(0, color="tab:orange", linewidth=0.6, linestyle="--")
    twin.set_yscale("symlog", linthresh=1.0)
    twin.set_ylabel("mean V(gain) - V(loss)", color="tab:orange")
    ax.set_title("(d) hedge-fund prospect-theory decision")
    ax.set_xlabel("simulation day")
    _mark_halts(ax, ts)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig


def phase_transition(runs: pd.DataFrame, x: str, fixed: dict, outcome: str = "squeeze_triggered",
                     xlabel: str | None = None) -> plt.Figure:
    """Outcome against one swept parameter, other parameters held at `fixed` (May 2023 analysis).

    Left: share of runs with a squeeze (Wilson 95% interval). Right: max price, median with IQR and every run.
    """
    subset = runs
    for key, value in fixed.items():
        subset = subset[subset[key] == value]
    if subset.empty:
        raise ValueError(f"no runs with {fixed}")
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5))

    grouped = subset.groupby(x)[outcome]
    k, n = grouped.sum(), grouped.count()
    p = k / n
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    left.errorbar(p.index, p.values, yerr=[(p - (centre - half)).clip(lower=0).values,
                                           ((centre + half) - p).clip(lower=0).values], marker="o", capsize=3)
    left.set_ylim(-0.05, 1.05)
    left.set_ylabel(f"P({outcome})")
    left.set_xlabel(xlabel or x)

    right.scatter(subset[x], subset["max_price"], s=8, alpha=0.3, color="0.4")
    # outcomes are bimodal (squeeze or not), so show median and interquartile range rather than mean +- CI
    quartiles = subset.groupby(x)["max_price"].quantile([0.25, 0.5, 0.75]).unstack()
    right.errorbar(quartiles.index, quartiles[0.5], yerr=[quartiles[0.5] - quartiles[0.25], quartiles[0.75] - quartiles[0.5]],
                   marker="o", capsize=3, color="tab:red", label="median, IQR")
    right.legend(loc="lower right")
    right.set_yscale("log")
    right.set_ylabel("max price")
    right.set_xlabel(xlabel or x)

    fixed_text = ", ".join(f"{key}={value}" for key, value in fixed.items())
    fig.suptitle(f"{outcome} against {xlabel or x}" + (f" ({fixed_text})" if fixed_text else "") + f", n={int(n.iloc[0])} per point")
    fig.tight_layout()
    return fig


def phase_diagram(runs: pd.DataFrame, x: str, y: str, outcome: str = "squeeze_triggered",
                  xlabel: str | None = None, ylabel: str | None = None) -> plt.Figure:
    """Heatmap of the share of runs with `outcome` over two swept parameters (the June 2023 3D plot, with
    probabilities instead of single runs)."""
    table = runs.pivot_table(index=y, columns=x, values=outcome, aggfunc="mean").sort_index(ascending=False)
    counts = runs.groupby([y, x]).size()
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(table.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(table.columns)), [f"{c:g}" for c in table.columns])
    ax.set_yticks(range(len(table.index)), [f"{r:g}" for r in table.index])
    for i, row in enumerate(table.index):
        for j, col in enumerate(table.columns):
            value = table.loc[row, col]
            if not np.isnan(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if value < 0.6 else "black")
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or y)
    fig.colorbar(image, ax=ax, label=f"share of runs: {outcome}")
    ax.set_title(f"{outcome}, n={int(counts.min())}-{int(counts.max())} runs per cell")
    fig.tight_layout()
    return fig


def ledger_overview(ts: pd.DataFrame, title: str = "") -> plt.Figure:
    """Four panels for one ledger-market run (dotted lines = trading halts).

    (a) price (log scale) and average commitment, (b) positions as shares of the float: hedge funds' short interest
    and retail holdings, (c) the day's executed flows, (d) where the price is: log(price / initial price) split into
    retail buying, short selling and buying back (the three lines add up to the price line).
    """
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex=True)
    day = ts.index

    ax = axes[0, 0]
    ax.plot(day, ts["price"], color="tab:red")
    ax.set_yscale("log")
    ax.set_ylabel("price (log scale)")
    twin = ax.twinx()
    twin.plot(day, ts["average_commitment"], color="tab:blue")
    twin.set_ylabel("average commitment", color="tab:blue")
    ax.set_title("(a) price and average commitment")
    _mark_halts(ax, ts)

    ax = axes[0, 1]
    ax.plot(day, ts["short_interest"], color="black", label="hedge funds' short interest")
    ax.plot(day, ts["retail_holdings"], color="tab:purple", label="retail holdings")
    ax.set_ylabel("share of the float")
    ax.legend(loc="upper right")
    ax.set_title("(b) positions")
    _mark_halts(ax, ts)

    ax = axes[1, 0]
    ax.bar(day, ts["retail_flow"], color="tab:purple", label="retail net buying", width=1.0)
    ax.bar(day, -ts["short_sales"], color="0.5", label="short selling", width=1.0)
    ax.bar(day, ts["voluntary_covers"], bottom=ts["retail_flow"].clip(lower=0), color="tab:green",
           label="buying back (voluntary)", width=1.0)
    ax.bar(day, ts["forced_covers"], bottom=ts["retail_flow"].clip(lower=0) + ts["voluntary_covers"],
           color="tab:orange", label="buying back (margin calls)", width=1.0)
    ax.set_ylabel("shares traded, share of the float")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("(c) the day's orders")
    ax.set_xlabel("simulation day")
    _mark_halts(ax, ts)

    ax = axes[1, 1]
    ax.plot(day, ts["impact_retail"], color="tab:purple", label="retail buying")
    ax.plot(day, ts["impact_short_selling"], color="0.5", label="short selling")
    ax.plot(day, ts["impact_buying_back"], color="tab:orange", label="buying back")
    total = ts["impact_retail"] + ts["impact_short_selling"] + ts["impact_buying_back"]
    ax.plot(day, total, color="tab:red", linestyle="--", label="total = log(price / day-0 price)")
    ax.axhline(0, color="0.3", linewidth=0.6)
    ax.set_ylabel("log price change from day 0, by source")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("(d) where the price comes from")
    ax.set_xlabel("simulation day")
    _mark_halts(ax, ts)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    return fig
