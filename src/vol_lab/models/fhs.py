"""Filtered historical simulation (Barone-Adesi, Giannopoulos & Vosper 1999).

Keep a model's variance forecast but replace its assumed innovation distribution with the
empirical distribution of the training residuals ``r[t] / σ[t]``. S&P 500 residuals are
negatively skewed, and no symmetric distribution, Student-t included, can place enough mass
in the left tail at 1% without overstating the right tail.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .base import Model, Predictor


@dataclass(frozen=True)
class FilteredHS:
    inner: Model
    burn: int = 22  # residuals from the first sessions depend on the starting value

    @property
    def name(self) -> str:
        return f"{self.inner.name} + FHS"

    def fit(self, frame: pd.DataFrame) -> _FHSPredictor:
        predictor = self.inner.fit(frame)
        sigma2 = predictor.one_step(frame)
        z = frame["ret"].to_numpy()[self.burn :] / np.sqrt(sigma2[self.burn :])
        return _FHSPredictor(predictor, np.sort(z))


@dataclass(frozen=True)
class _FHSPredictor:
    inner: Predictor
    residuals: np.ndarray  # sorted standardised training residuals

    def one_step(self, frame: pd.DataFrame) -> np.ndarray:
        return self.inner.one_step(frame)

    def ppf(self, level: float) -> float:
        return float(np.quantile(self.residuals, level))
