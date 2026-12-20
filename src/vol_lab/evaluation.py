"""Forecast evaluation: losses, Diebold-Mariano, Mincer-Zarnowitz and the model confidence set.

True variance is never observed, so forecasts are scored against a noisy proxy (the squared
return, or a range estimate). Patton (2011) shows that only a few losses rank forecasts the
same way under a noisy proxy as they would under the truth: MSE and QLIKE are two of them.
QLIKE is the Gaussian negative log-likelihood up to constants. It penalises under-prediction
more than over-prediction, which matches how a risk manager feels about the two errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats


def mse(forecast: np.ndarray, proxy: np.ndarray) -> np.ndarray:
    """Squared error of a variance forecast, per observation."""
    return (np.asarray(proxy) - np.asarray(forecast)) ** 2


def qlike(forecast: np.ndarray, proxy: np.ndarray) -> np.ndarray:
    """``proxy / forecast + log(forecast)``, per observation.

    This is Patton's QLIKE without the terms that depend only on the proxy. Those terms are
    the same for every model, so differences, rankings and tests are unchanged. Unlike the
    normalised form, it stays finite when the proxy is zero.
    """
    f = np.asarray(forecast, dtype=float)
    return np.asarray(proxy, dtype=float) / f + np.log(f)


def newey_west_lags(n: int) -> int:
    """Newey & West (1994) rule of thumb: ``floor(4 (n/100)^(2/9))``."""
    return int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))


def long_run_variance(x: np.ndarray, lags: int | None = None) -> float:
    """Bartlett-kernel (Newey-West) long-run variance of a series."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = x.shape[0]
    lags = newey_west_lags(n) if lags is None else lags
    lrv = x @ x / n
    for j in range(1, lags + 1):
        lrv += 2.0 * (1.0 - j / (lags + 1.0)) * (x[j:] @ x[:-j]) / n
    return float(lrv)


@dataclass(frozen=True)
class DMResult:
    mean_diff: float  # mean of loss_a - loss_b: negative means a is better
    stat: float
    pvalue: float  # two-sided


def diebold_mariano(loss_a: np.ndarray, loss_b: np.ndarray, *, lags: int | None = None) -> DMResult:
    """Test of equal predictive accuracy (Diebold & Mariano 1995) with a HAC variance."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    if not np.all(np.isfinite(d)):
        raise ValueError("losses must be finite")
    n = d.shape[0]
    lrv = long_run_variance(d, lags)
    stat = d.mean() / np.sqrt(lrv / n)
    return DMResult(float(d.mean()), float(stat), float(2.0 * stats.norm.sf(abs(stat))))


@dataclass(frozen=True)
class MZResult:
    alpha: float
    beta: float
    r2: float
    wald: float  # H0: alpha = 0 and beta = 1, chi-squared with 2 degrees of freedom
    pvalue: float


def mincer_zarnowitz(
    proxy: np.ndarray, forecast: np.ndarray, *, lags: int | None = None
) -> MZResult:
    """Regress the proxy on the forecast. An unbiased forecast has intercept 0 and slope 1.

    The coefficient covariance is Newey-West, because squared returns are autocorrelated
    and heteroskedastic.
    """
    y = np.asarray(proxy, dtype=float)
    x = np.column_stack([np.ones_like(y), np.asarray(forecast, dtype=float)])
    n = y.shape[0]
    xtx_inv = np.linalg.inv(x.T @ x)
    b = xtx_inv @ x.T @ y
    e = y - x @ b
    g = x * e[:, None]
    lags = newey_west_lags(n) if lags is None else lags
    s = g.T @ g
    for j in range(1, lags + 1):
        w = 1.0 - j / (lags + 1.0)
        gamma = g[j:].T @ g[:-j]
        s += w * (gamma + gamma.T)
    cov = xtx_inv @ s @ xtx_inv
    diff = b - np.array([0.0, 1.0])
    wald = float(diff @ np.linalg.solve(cov, diff))
    r2 = 1.0 - (e @ e) / ((y - y.mean()) @ (y - y.mean()))
    return MZResult(float(b[0]), float(b[1]), float(r2), wald, float(stats.chi2.sf(wald, 2)))


def stationary_bootstrap_indices(
    n: int, reps: int, block: float, rng: np.random.Generator
) -> np.ndarray:
    """Politis & Romano (1994): blocks of geometric length with mean ``block``, wrapping."""
    idx = np.empty((reps, n), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n, reps)
    new_block = rng.random((reps, n)) < 1.0 / block
    starts = rng.integers(0, n, (reps, n))
    for t in range(1, n):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n)
    return idx


@dataclass(frozen=True)
class MCSResult:
    pvalues: pd.Series  # MCS p-value of every model
    alpha: float

    @property
    def included(self) -> list[str]:
        """Models in the confidence set: those whose p-value is at least ``alpha``."""
        return list(self.pvalues[self.pvalues >= self.alpha].index)


def model_confidence_set(
    losses: pd.DataFrame,
    *,
    alpha: float = 0.10,
    reps: int = 1000,
    block: float = 10.0,
    seed: int | None = 0,
) -> MCSResult:
    """Hansen, Lunde & Nason (2011) model confidence set with the ``T_max`` statistic.

    Starting from all models, test whether they are equally good; if not, drop the one
    whose loss is furthest above the set's average and test again. The surviving set
    contains the best model with probability at least ``1 - alpha``.
    """
    values = np.asarray(losses, dtype=float)
    n, k = values.shape
    rng = np.random.default_rng(seed)
    boot = np.empty((reps, k))
    for lo in range(0, reps, 100):
        hi = min(lo + 100, reps)
        idx = stationary_bootstrap_indices(n, hi - lo, block, rng)
        boot[lo:hi] = values[idx].mean(axis=1)
    mean = values.mean(axis=0)

    alive = list(range(k))
    order: list[int] = []
    pvals: list[float] = []
    while len(alive) > 1:
        m = np.asarray(alive)
        d = mean[m] - mean[m].mean()
        d_boot = boot[:, m] - boot[:, m].mean(axis=1, keepdims=True)
        se = np.sqrt(((d_boot - d) ** 2).mean(axis=0))
        t = d / se
        t_boot = ((d_boot - d) / se).max(axis=1)
        pvals.append(float((t_boot >= t.max()).mean()))
        worst = int(m[np.argmax(t)])
        order.append(worst)
        alive.remove(worst)
    order.append(alive[0])
    pvals.append(1.0)

    mcs_p = np.maximum.accumulate(np.asarray(pvals))
    series = pd.Series(mcs_p, index=[losses.columns[i] for i in order], name="mcs_pvalue")
    return MCSResult(series.reindex(losses.columns), alpha)


def loss_table(
    forecasts: pd.DataFrame,
    proxy: pd.Series,
    *,
    benchmark: str,
    losses: Sequence[str] = ("qlike", "mse"),
) -> pd.DataFrame:
    """Mean loss of each model and a Diebold-Mariano test against ``benchmark``."""
    fns = {"qlike": qlike, "mse": mse}
    rows = {}
    for name in forecasts:
        row: dict[str, float] = {}
        for loss in losses:
            fn = fns[loss]
            own = fn(forecasts[name].to_numpy(), proxy.to_numpy())
            ref = fn(forecasts[benchmark].to_numpy(), proxy.to_numpy())
            row[loss] = float(own.mean())
            if name != benchmark:
                dm = diebold_mariano(own, ref)
                row[f"{loss}_dm"] = dm.stat
                row[f"{loss}_p"] = dm.pvalue
        rows[name] = row
    return pd.DataFrame(rows).T
