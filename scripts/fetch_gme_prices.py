"""Download the GME daily price data the model uses and write it to data/gme_daily_2020-11-01_2021-03-31.csv.

The simulation reads the bundled CSV, so runs never depend on the network or on Yahoo's
adjustments changing over time. Run this only to regenerate that file:

    uv run --extra data python scripts/fetch_gme_prices.py
"""

from pathlib import Path

import yfinance as yf

START, END = "2020-11-01", "2021-03-31"
OUT = Path(__file__).resolve().parent.parent / "data" / f"gme_daily_{START}_{END}.csv"


def main() -> None:
    # Prices are split-adjusted (GME split 4:1 in July 2022); helpers.data converts back to pre-split.
    history = yf.Ticker("GME").history(start=START, end=END, auto_adjust=True)
    history.index = history.index.tz_localize(None).date
    history.index.name = "Date"
    history[["Open", "High", "Low", "Close", "Volume"]].to_csv(OUT, float_format="%.6f")
    print(f"wrote {len(history)} rows to {OUT}")


if __name__ == "__main__":
    main()
