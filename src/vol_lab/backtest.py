"""Rolling-origin out-of-sample forecasts.

Every ``refit_every`` sessions from ``start`` on, each model is refitted on the data before
that origin: either all of it (expanding) or the last ``window`` sessions. The fitted model
then forecasts each session of the following block one step ahead, with its parameters held
fixed while the data keep arriving. No forecast can see the return it is predicting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .models.base import Model


@dataclass(frozen=True)
class Backtest:
    """One-step forecasts made out of sample, aligned with the realised data."""

    variance: pd.DataFrame  # forecast of the variance of ret[t], one column per model
    var: dict[float, pd.DataFrame]  # value-at-risk (a positive loss, in %) by tail level
    data: pd.DataFrame  # the rows of the input frame that were forecast
    refits: pd.DatetimeIndex  # the origins at which models were refitted

    @property
    def models(self) -> list[str]:
        return list(self.variance.columns)

    def hits(self, level: float) -> pd.DataFrame:
        """1 where the session's loss exceeded its value-at-risk, else 0."""
        loss = -self.data["ret"]
        return self.var[level].lt(loss, axis=0).astype(int)


def rolling_origin(
    frame: pd.DataFrame,
    models: Sequence[Model],
    *,
    start: str | pd.Timestamp,
    refit_every: int = 21,
    window: int | None = None,
    min_train: int = 750,
    var_levels: Sequence[float] = (0.01, 0.05),
) -> Backtest:
    """Run every model through the same refit schedule.

    ``window=None`` uses an expanding window; an integer keeps only the last ``window``
    sessions. The first origin is the first session on or after ``start``.
    """
    if refit_every < 1:
        raise ValueError("refit_every must be positive")
    names = [m.name for m in models]
    if len(set(names)) != len(names):
        raise ValueError("model names must be unique")

    first = int(frame.index.searchsorted(pd.Timestamp(start)))
    if first < min_train:
        raise ValueError(f"need {min_train} sessions before the first origin, have {first}")
    n = len(frame)
    origins = list(range(first, n, refit_every))

    variance = np.full((n - first, len(models)), np.nan)
    ppf = {level: np.full_like(variance, np.nan) for level in var_levels}
    for origin in origins:
        lo = 0 if window is None else max(0, origin - window)
        hi = min(origin + refit_every, n)
        train = frame.iloc[lo:origin]
        history = frame.iloc[lo:hi]  # training rows, then the block to forecast
        block = slice(origin - first, hi - first)
        for j, model in enumerate(models):
            predictor = model.fit(train)
            variance[block, j] = predictor.one_step(history)[origin - lo :]
            for level in var_levels:
                ppf[level][block, j] = predictor.ppf(level)

    index = frame.index[first:]
    var_frames = {
        level: pd.DataFrame(-np.sqrt(variance) * q, index=index, columns=names)
        for level, q in ppf.items()
    }
    return Backtest(
        variance=pd.DataFrame(variance, index=index, columns=names),
        var=var_frames,
        data=frame.iloc[first:],
        refits=frame.index[origins],
    )
