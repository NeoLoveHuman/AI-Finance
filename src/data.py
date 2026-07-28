"""
Market data layer.

Everything the system knows about prices comes from here. The LLM never
sees a price it did not receive through this module.
"""

from __future__ import annotations

import datetime as dt
from typing import Dict, List

import pandas as pd


class DataError(Exception):
    """Raised when market data cannot be retrieved for a ticker."""


def fetch_prices(tickers: List[str], period: str = "1y") -> pd.DataFrame:
    """
    Fetch daily adjusted close prices for a list of tickers.

    Returns a DataFrame indexed by date, one column per ticker.
    Raises DataError if nothing usable comes back — we fail loudly rather
    than handing the model an empty frame it might narrate around.
    """
    import yfinance as yf

    if not tickers:
        raise DataError("No tickers supplied.")

    raw = yf.download(
        tickers=" ".join(tickers),
        period=period,
        interval="1d",
        auto_adjust=True,
        progress=False,
        group_by="column",
    )

    if raw is None or raw.empty:
        raise DataError(f"No price data returned for {tickers}.")

    # yfinance shape differs for one ticker vs many; normalise both to
    # a flat DataFrame of close prices.
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
    else:
        close = raw[["Close"]]
        close.columns = [tickers[0]]

    close = close.dropna(how="all")
    if close.empty:
        raise DataError(f"Price data for {tickers} was empty after cleaning.")

    missing = [t for t in tickers if t not in close.columns]
    if missing:
        raise DataError(f"No data for tickers: {missing}")

    return close


def fetch_snapshot(tickers: List[str], period: str = "1y") -> Dict:
    """
    Bundle prices plus light metadata into a single dict.

    This dict is the only factual input downstream stages are allowed to use.
    """
    prices = fetch_prices(tickers, period=period)

    return {
        "tickers": list(prices.columns),
        "period": period,
        "start_date": str(prices.index[0].date()),
        "end_date": str(prices.index[-1].date()),
        "observations": int(len(prices)),
        "latest_close": {
            t: round(float(prices[t].iloc[-1]), 2) for t in prices.columns
        },
        "retrieved_at": dt.datetime.now().isoformat(timespec="seconds"),
        "_prices": prices,  # kept out of the prompt; used by metrics.py
    }
