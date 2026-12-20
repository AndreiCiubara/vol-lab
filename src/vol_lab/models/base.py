"""The interface every variance model implements.

A model is fitted on a training frame and returns a *predictor*. The predictor maps any
frame that starts at the training window's first row to one-step-ahead variance forecasts:
``forecast[t]`` is the variance of ``ret[t]`` predicted from rows ``< t`` only. The one
exception is the starting value of a recursion, which may use the frame's first 75 rows;
those are always training rows. The backtester relies on this contract to stay free of
look-ahead, and a test checks it for every model.

Frames have the columns built by :func:`vol_lab.data.model_frame`: ``ret`` (percent) and
``rv`` (Parkinson range variance, %²).
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import pandas as pd
from scipy import stats


class Predictor(Protocol):
    def one_step(self, frame: pd.DataFrame) -> np.ndarray:
        """Variance forecast for each row of ``frame``, using earlier rows only."""
        ...

    def ppf(self, level: float) -> float:
        """Quantile of the standardised (unit-variance) innovation at ``level``."""
        ...


class Model(Protocol):
    name: str

    def fit(self, frame: pd.DataFrame) -> Predictor: ...


def normal_ppf(level: float) -> float:
    return float(stats.norm.ppf(level))


def student_t_ppf(level: float, nu: float) -> float:
    """Quantile of a Student-t rescaled to unit variance."""
    return float(stats.t.ppf(level, nu) * np.sqrt((nu - 2.0) / nu))


def exp_weighted_backcast(returns: np.ndarray, tau: int = 75, decay: float = 0.94) -> float:
    """Starting variance for recursions: exponentially weighted mean of the first ``tau``
    squared returns, as in the ``arch`` package."""
    r = np.asarray(returns, dtype=float)[:tau]
    w = decay ** np.arange(r.shape[0])
    return float(np.sum(w * r**2) / w.sum())
