"""Benchmarks with no estimated parameters: a rolling window and RiskMetrics EWMA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.signal import lfilter

from .base import exp_weighted_backcast, normal_ppf


@dataclass(frozen=True)
class RollingWindow:
    """Mean squared return over the previous ``window`` sessions (zero-mean variance)."""

    window: int = 63
    name: str = "Rolling 63d"

    def fit(self, frame: pd.DataFrame) -> _RollingPredictor:
        return _RollingPredictor(self.window)


@dataclass(frozen=True)
class _RollingPredictor:
    window: int

    def one_step(self, frame: pd.DataFrame) -> np.ndarray:
        r = frame["ret"].to_numpy()
        trailing = pd.Series(r**2).rolling(self.window, min_periods=1).mean().shift(1)
        out = trailing.to_numpy(copy=True)
        out[0] = exp_weighted_backcast(r)
        return out

    def ppf(self, level: float) -> float:
        return normal_ppf(level)


@dataclass(frozen=True)
class EWMA:
    """RiskMetrics (1996): ``σ²[t] = λ σ²[t-1] + (1 - λ) r²[t-1]`` with λ = 0.94 for daily data."""

    lam: float = 0.94
    name: str = "EWMA (RiskMetrics)"

    def __post_init__(self) -> None:
        if not 0.0 < self.lam < 1.0:
            raise ValueError("lam must be in (0, 1)")

    def fit(self, frame: pd.DataFrame) -> _EWMAPredictor:
        return _EWMAPredictor(self.lam)


@dataclass(frozen=True)
class _EWMAPredictor:
    lam: float

    def one_step(self, frame: pd.DataFrame) -> np.ndarray:
        return ewma_variance(frame["ret"].to_numpy(), self.lam)

    def ppf(self, level: float) -> float:
        return normal_ppf(level)


def ewma_variance(returns: np.ndarray, lam: float, start: float | None = None) -> np.ndarray:
    """One-step EWMA variance forecasts; ``out[t]`` uses returns before ``t`` only."""
    r = np.asarray(returns, dtype=float)
    s0 = exp_weighted_backcast(r) if start is None else start
    x = np.empty_like(r)
    x[0] = s0
    x[1:] = (1.0 - lam) * r[:-1] ** 2
    # y[t] = lam * y[t-1] + x[t], with y[0] = s0.
    return lfilter([1.0], [1.0, -lam], x)
