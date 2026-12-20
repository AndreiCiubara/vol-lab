"""Variance models. Each one is fitted on a training frame and returns a predictor of
one-step-ahead variance; see :mod:`vol_lab.models.base` for the contract."""

from .base import Model, Predictor
from .baselines import EWMA, RollingWindow, ewma_variance
from .fhs import FilteredHS
from .garch import Garch, GarchFit, garch_variance
from .har import HAR, HARFit, har_features

__all__ = [
    "EWMA",
    "HAR",
    "FilteredHS",
    "Garch",
    "GarchFit",
    "HARFit",
    "Model",
    "Predictor",
    "RollingWindow",
    "ewma_variance",
    "garch_variance",
    "har_features",
]
