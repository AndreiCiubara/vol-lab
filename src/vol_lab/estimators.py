"""Historical volatility estimators from daily open, high, low and close prices.

Per-session estimators return one unbiased estimate of that session's log-price variance
(open to close) under driftless continuous-time Brownian motion. Windowed estimators
return one estimate per day from the trailing ``window`` sessions. All results are
variances in log-return units squared; take ``sqrt(252 * v)`` for annualised volatility.

Efficiency relative to close-to-close under Brownian motion: Parkinson about 5, Garman-Klass
about 7, Rogers-Satchell about 6 (and unaffected by drift), Yang-Zhang the most efficient
estimator that also handles drift and overnight gaps. Discrete monitoring makes every range
estimator biased low, because the recorded high and low miss the true extremes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

LOG2 = np.log(2.0)


def _logs(ohlc: pd.DataFrame) -> tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    o, h, lo, c = (np.log(ohlc[k]) for k in ("Open", "High", "Low", "Close"))
    return o, h, lo, c


def parkinson(ohlc: pd.DataFrame) -> pd.Series:
    """Parkinson (1980): ``(ln H/L)² / (4 ln 2)``. Uses only the high and the low."""
    _, h, lo, _ = _logs(ohlc)
    return ((h - lo) ** 2 / (4.0 * LOG2)).rename("parkinson")


def garman_klass(ohlc: pd.DataFrame) -> pd.Series:
    """Garman & Klass (1980): ``0.5 (ln H/L)² - (2 ln 2 - 1)(ln C/O)²``."""
    o, h, lo, c = _logs(ohlc)
    return (0.5 * (h - lo) ** 2 - (2.0 * LOG2 - 1.0) * (c - o) ** 2).rename("garman_klass")


def rogers_satchell(ohlc: pd.DataFrame) -> pd.Series:
    """Rogers & Satchell (1991): ``ln(H/C) ln(H/O) + ln(L/C) ln(L/O)``. Drift independent."""
    o, h, lo, c = _logs(ohlc)
    return ((h - c) * (h - o) + (lo - c) * (lo - o)).rename("rogers_satchell")


def close_to_close(ohlc: pd.DataFrame, window: int) -> pd.Series:
    """Sample variance of the last ``window`` close-to-close log returns."""
    _check_window(window)
    r = np.log(ohlc["Close"]).diff()
    return r.rolling(window).var(ddof=1).rename("close_to_close")


def yang_zhang(ohlc: pd.DataFrame, window: int) -> pd.Series:
    """Yang & Zhang (2000): overnight variance + k * open-to-close + (1 - k) * Rogers-Satchell.

    ``k = 0.34 / (1.34 + (n + 1) / (n - 1))`` minimises the estimator's variance. It covers the
    whole close-to-close day, overnight gap included, and is unbiased under drift.
    """
    _check_window(window)
    o, _, _, c = _logs(ohlc)
    overnight = o - c.shift(1)
    intraday = c - o
    k = 0.34 / (1.34 + (window + 1) / (window - 1))
    v_overnight = overnight.rolling(window).var(ddof=1)
    v_intraday = intraday.rolling(window).var(ddof=1)
    v_rs = rogers_satchell(ohlc).rolling(window).mean()
    return (v_overnight + k * v_intraday + (1.0 - k) * v_rs).rename("yang_zhang")


def rolling(per_session: pd.Series, window: int) -> pd.Series:
    """Average a per-session estimator over the trailing ``window`` sessions."""
    _check_window(window)
    return per_session.rolling(window).mean()


def annualise(variance: pd.Series | np.ndarray, periods: int = 252) -> pd.Series | np.ndarray:
    """Daily variance in log units to annualised volatility (a fraction, not percent)."""
    return np.sqrt(periods * variance)


def _check_window(window: int) -> None:
    if window < 2:
        raise ValueError("window must be at least 2")
