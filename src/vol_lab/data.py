"""S&P 500 daily OHLC data and the series the models are built on.

The prices are the S&P 500 index from January 1999 to December 2018 (5,031 sessions), as
distributed with the ``arch`` package. Returns are in percent, so variances are in %².

One quirk matters for range estimators. Before 2006 the recorded open is almost always the
previous close, so the overnight gap is zero by construction and every estimator that uses
the open is wrong on those days. :func:`stale_open_share` measures it; the study therefore
uses the Parkinson estimator, which needs only the high and the low.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .estimators import parkinson

OHLC = ["Open", "High", "Low", "Close"]


def load_sp500() -> pd.DataFrame:
    """Daily S&P 500 open, high, low and close, indexed by date."""
    from arch.data import sp500

    raw = sp500.load()
    frame = raw[OHLC].astype(float).copy()
    frame.index = pd.DatetimeIndex(frame.index, name="date")
    validate_ohlc(frame)
    return frame


def validate_ohlc(ohlc: pd.DataFrame) -> None:
    """Raise if prices are missing, non-positive or inconsistent (high below open, etc.)."""
    missing = [c for c in OHLC if c not in ohlc]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    values = ohlc[OHLC]
    if values.isna().any().any():
        raise ValueError("prices contain NaN")
    if (values <= 0).any().any():
        raise ValueError("prices must be positive")
    upper = values[["Open", "Close"]].max(axis=1)
    lower = values[["Open", "Close"]].min(axis=1)
    if (values["High"] < upper).any() or (values["Low"] > lower).any():
        raise ValueError("high must bound open and close from above, low from below")
    if not values.index.is_monotonic_increasing:
        raise ValueError("index must be sorted by date")


def stale_open_share(ohlc: pd.DataFrame) -> pd.Series:
    """Share of sessions per year whose open equals the previous close."""
    stale = np.isclose(ohlc["Open"], ohlc["Close"].shift(1), rtol=0, atol=1e-6)
    return pd.Series(stale[1:], index=ohlc.index[1:]).groupby(ohlc.index[1:].year).mean()


def model_frame(ohlc: pd.DataFrame) -> pd.DataFrame:
    """The inputs every model uses, one row per session after the first.

    ``ret``  close-to-close log return in percent.
    ``rv``   Parkinson range variance of the session in %², a realized-variance proxy that
             needs no open price. It measures the trading day only, not the overnight gap.
    """
    ret = 100.0 * np.log(ohlc["Close"]).diff()
    rv = 100.0**2 * parkinson(ohlc)
    return pd.DataFrame({"ret": ret, "rv": rv}).iloc[1:]
