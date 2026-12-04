"""Access to the GME price data bundled with the repository (see scripts/fetch_gme_prices.py)."""

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
GME_DAILY_CSV = DATA_DIR / "gme_daily_2020-11-01_2021-03-31.csv"
GME_SPLIT_FACTOR = 4  # 4:1 split in July 2022; the thesis works in pre-split prices


@lru_cache(maxsize=None)
def _load_gme_daily() -> pd.DataFrame:
    return pd.read_csv(GME_DAILY_CSV, index_col="Date", parse_dates=True)


def load_gme_closes(start_date: str, end_date: str) -> list[float]:
    """Pre-split GME closing prices for trading days in [start_date, end_date).

    Matches what the thesis code got from ``yf.Ticker("GME").history(start, end)`` followed by
    ``select_closing_prices`` (end date exclusive, prices multiplied by 4).
    """
    daily = _load_gme_daily()
    window = daily.loc[(daily.index >= start_date) & (daily.index < end_date), "Close"]
    if window.empty:
        raise ValueError(f"no bundled GME prices between {start_date} and {end_date}")
    return [price * GME_SPLIT_FACTOR for price in window.to_list()]
