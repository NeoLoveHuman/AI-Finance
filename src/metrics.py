"""
Numeric layer.

This is the core design decision of the project: every number the user
ever sees is computed here, in deterministic Python. The language model
receives these values as input and is instructed never to produce a
figure of its own. That removes the largest class of hallucination
outright rather than trying to prompt it away.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def daily_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def total_return(prices: pd.Series) -> float:
    return float(prices.iloc[-1] / prices.iloc[0] - 1)


def annualised_return(prices: pd.Series) -> float:
    years = len(prices) / TRADING_DAYS
    if years <= 0:
        return 0.0
    return float((prices.iloc[-1] / prices.iloc[0]) ** (1 / years) - 1)


def annualised_volatility(returns: pd.Series) -> float:
    return float(returns.std() * np.sqrt(TRADING_DAYS))


def sharpe_ratio(returns: pd.Series, risk_free: float = 0.06) -> float:
    """Risk-free defaults to 6%, roughly the Indian 10-year yield."""
    vol = returns.std() * np.sqrt(TRADING_DAYS)
    if vol == 0:
        return 0.0
    excess = returns.mean() * TRADING_DAYS - risk_free
    return float(excess / vol)


def max_drawdown(prices: pd.Series) -> float:
    """Largest peak-to-trough fall over the window. Returned as a negative number."""
    running_max = prices.cummax()
    drawdown = prices / running_max - 1
    return float(drawdown.min())


def moving_average(prices: pd.Series, window: int) -> float:
    if len(prices) < window:
        return float("nan")
    return float(prices.rolling(window).mean().iloc[-1])


def correlation_matrix(returns: pd.DataFrame) -> Dict[str, Dict[str, float]]:
    corr = returns.corr().round(3)
    return {c: corr[c].to_dict() for c in corr.columns}


def concentration(weights: Dict[str, float]) -> float:
    """
    Herfindahl-Hirschman Index of portfolio weights.

    1.0 means everything sits in a single holding; lower is more diversified.
    """
    return float(sum(w ** 2 for w in weights.values()))


def compute_all(snapshot: Dict, weights: Dict[str, float] | None = None) -> Dict:
    """
    Run the full numeric pass over a data snapshot.

    Returns a plain dict of JSON-safe values. This dict is what gets pasted
    into the prompt — nothing else numeric ever does.
    """
    prices: pd.DataFrame = snapshot["_prices"]
    rets = daily_returns(prices)

    per_ticker = {}
    for t in prices.columns:
        p = prices[t].dropna()
        r = rets[t].dropna()
        per_ticker[t] = {
            "latest_close": round(float(p.iloc[-1]), 2),
            "total_return_pct": round(total_return(p) * 100, 2),
            "annualised_return_pct": round(annualised_return(p) * 100, 2),
            "annualised_volatility_pct": round(annualised_volatility(r) * 100, 2),
            "sharpe_ratio": round(sharpe_ratio(r), 2),
            "max_drawdown_pct": round(max_drawdown(p) * 100, 2),
            "ma_50": round(moving_average(p, 50), 2),
            "ma_200": round(moving_average(p, 200), 2),
        }

    result = {
        "window": {
            "start": snapshot["start_date"],
            "end": snapshot["end_date"],
            "observations": snapshot["observations"],
        },
        "per_ticker": per_ticker,
        "correlations": correlation_matrix(rets) if len(prices.columns) > 1 else {},
    }

    if weights:
        total = sum(weights.values())
        norm = {k: v / total for k, v in weights.items()}
        aligned = [c for c in prices.columns if c in norm]
        port_rets = sum(rets[c] * norm[c] for c in aligned)
        port_curve = (1 + port_rets).cumprod()

        result["portfolio"] = {
            "weights_pct": {k: round(v * 100, 2) for k, v in norm.items()},
            "annualised_return_pct": round(annualised_return(port_curve) * 100, 2),
            "annualised_volatility_pct": round(annualised_volatility(port_rets) * 100, 2),
            "sharpe_ratio": round(sharpe_ratio(port_rets), 2),
            "max_drawdown_pct": round(max_drawdown(port_curve) * 100, 2),
            "concentration_hhi": round(concentration(norm), 3),
        }

    return result


def extract_numbers(text: str) -> List[float]:
    """
    Pull every number out of a block of text.

    Used by the verification step to check the model has not introduced a
    figure that was never in its input.
    """
    import re

    found = re.findall(r"-?\d+(?:,\d{3})*(?:\.\d+)?", text)
    out = []
    for f in found:
        try:
            out.append(float(f.replace(",", "")))
        except ValueError:
            continue
    return out
