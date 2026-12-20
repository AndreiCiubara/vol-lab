"""Heterogeneous autoregressive models of realized variance (Corsi 2009).

    RV[t] = b0 + bd RV[t-1] + bw RV_w[t-1] + bm RV_m[t-1] + e[t]

``RV_w`` and ``RV_m`` are averages over the last 5 and 22 sessions: daily, weekly and monthly
traders reacting to volatility at their own horizon. The cascade gives long memory with four
OLS coefficients.

There are no intraday prices in this dataset, so ``RV`` is the Parkinson range variance. It
misses the overnight gap. Each fit therefore rescales it by ``c = Σ r² / Σ range`` over the
training window, so forecasts are of close-to-close variance (Hansen & Lunde 2005). The log
version regresses ``log RV`` and corrects for the log-normal bias with ``exp(s²/2)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import normal_ppf

LAGS = (1, 5, 22)


def har_features(rv: np.ndarray) -> np.ndarray:
    """Columns ``[1, RV[t-1], mean RV[t-5..t-1], mean RV[t-22..t-1]]``; rows before 22 are NaN."""
    s = pd.Series(np.asarray(rv, dtype=float))
    cols = [s.rolling(n).mean().shift(1).to_numpy() for n in LAGS]
    return np.column_stack([np.ones(s.shape[0]), *cols])


@dataclass(frozen=True)
class HAR:
    log: bool = False

    @property
    def name(self) -> str:
        return "log-HAR" if self.log else "HAR"

    def fit(self, frame: pd.DataFrame) -> HARFit:
        r2 = frame["ret"].to_numpy() ** 2
        rv_raw = frame["rv"].to_numpy()
        if np.any(rv_raw <= 0):
            raise ValueError("range variance must be positive")
        scale = float(r2.sum() / rv_raw.sum())
        rv = scale * rv_raw
        x = har_features(np.log(rv) if self.log else rv)
        y = np.log(rv) if self.log else rv
        ok = np.all(np.isfinite(x), axis=1)
        if ok.sum() < 100:
            raise ValueError("need at least 100 usable observations to fit a HAR model")
        beta, *_ = np.linalg.lstsq(x[ok], y[ok], rcond=None)
        resid = y[ok] - x[ok] @ beta
        sigma2 = float(resid @ resid / (ok.sum() - beta.size))
        return HARFit(
            log=self.log,
            beta=beta,
            scale=scale,
            resid_var=sigma2,
            floor=0.01 * float(rv.mean()),
        )


@dataclass(frozen=True)
class HARFit:
    log: bool
    beta: np.ndarray  # [b0, bd, bw, bm]
    scale: float  # close-to-close variance per unit of range variance
    resid_var: float
    floor: float  # lower bound on a variance forecast: 1% of the training mean

    @property
    def params(self) -> pd.Series:
        return pd.Series(self.beta, index=["b0", "b_day", "b_week", "b_month"])

    def one_step(self, frame: pd.DataFrame) -> np.ndarray:
        rv = self.scale * frame["rv"].to_numpy()
        x = har_features(np.log(rv) if self.log else rv)
        # The first 22 rows have no full history; fall back to the expanding mean.
        fill = pd.Series(rv).expanding().mean().shift(1).to_numpy(copy=True)
        fill[0] = rv[0]
        for j in range(1, 4):
            col = np.log(fill) if self.log else fill
            x[:, j] = np.where(np.isnan(x[:, j]), col, x[:, j])
        pred = x @ self.beta
        if self.log:
            pred = np.exp(pred + 0.5 * self.resid_var)
        return np.maximum(pred, self.floor)

    def ppf(self, level: float) -> float:
        return normal_ppf(level)
