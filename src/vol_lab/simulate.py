"""Simulators with known volatility, used by the tests and the estimator study."""

from __future__ import annotations

import numpy as np
import pandas as pd


def simulate_ohlc(
    n_days: int,
    *,
    sigma: float = 0.01,
    steps: int = 390,
    overnight_share: float = 0.0,
    drift: float = 0.0,
    seed: int | None = None,
) -> pd.DataFrame:
    """Daily OHLC prices from a log-price random walk with a known variance.

    Each day has ``sigma²`` of total log variance: a share ``overnight_share`` arrives as a
    gap between the previous close and the open, the rest is spread over ``steps`` equally
    spaced intraday prices. The high and low are taken over those discrete prices, as an
    exchange would record them. ``drift`` is the expected intraday log return per day.
    """
    if not 0.0 <= overnight_share < 1.0:
        raise ValueError("overnight_share must be in [0, 1)")
    rng = np.random.default_rng(seed)
    v_night = overnight_share * sigma**2
    v_day = (1.0 - overnight_share) * sigma**2

    gaps = rng.normal(0.0, np.sqrt(v_night), n_days) if v_night > 0 else np.zeros(n_days)

    # Intraday paths relative to the open, a chunk of days at a time to bound memory.
    hi, lo, close = np.empty(n_days), np.empty(n_days), np.empty(n_days)
    chunk = max(1, 2_000_000 // steps)
    for start in range(0, n_days, chunk):
        stop = min(start + chunk, n_days)
        steps_ = rng.normal(drift / steps, np.sqrt(v_day / steps), (stop - start, steps))
        path = np.cumsum(steps_, axis=1)
        hi[start:stop] = np.maximum(path.max(axis=1), 0.0)  # the open is part of the day
        lo[start:stop] = np.minimum(path.min(axis=1), 0.0)
        close[start:stop] = path[:, -1]

    open_ = np.cumsum(gaps + np.concatenate([[0.0], close[:-1]]))
    return pd.DataFrame(
        {
            "Open": np.exp(open_),
            "High": np.exp(open_ + hi),
            "Low": np.exp(open_ + lo),
            "Close": np.exp(open_ + close),
        },
        index=pd.bdate_range("2000-01-03", periods=n_days, name="date"),
    )


def simulate_garch(
    n: int,
    omega: float,
    alpha: float,
    beta: float,
    *,
    gamma: float = 0.0,
    nu: float | None = None,
    burn: int = 500,
    seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate a GJR-GARCH(1,1) process; returns ``(returns, conditional_variance)``.

    ``nu`` draws standardised Student-t innovations (unit variance); ``None`` draws normals.
    """
    rng = np.random.default_rng(seed)
    total = n + burn
    if nu is None:
        z = rng.standard_normal(total)
    else:
        z = rng.standard_t(nu, total) * np.sqrt((nu - 2.0) / nu)
    persistence = alpha + 0.5 * gamma + beta
    sigma2 = np.empty(total)
    eps = np.empty(total)
    sigma2[0] = omega / (1.0 - persistence)
    eps[0] = np.sqrt(sigma2[0]) * z[0]
    for t in range(1, total):
        e2 = eps[t - 1] ** 2
        sigma2[t] = omega + (alpha + gamma * (eps[t - 1] < 0)) * e2 + beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * z[t]
    return eps[burn:], sigma2[burn:]
