"""vol-lab: volatility estimation, forecasting and evaluation from first principles."""

from .backtest import Backtest, rolling_origin
from .data import load_sp500, model_frame
from .evaluation import (
    diebold_mariano,
    loss_table,
    mincer_zarnowitz,
    model_confidence_set,
    mse,
    qlike,
)
from .models import EWMA, HAR, Garch, RollingWindow
from .risk import christoffersen, kupiec, var_test

__all__ = [
    "EWMA",
    "HAR",
    "Backtest",
    "Garch",
    "RollingWindow",
    "christoffersen",
    "diebold_mariano",
    "kupiec",
    "load_sp500",
    "loss_table",
    "mincer_zarnowitz",
    "model_confidence_set",
    "model_frame",
    "mse",
    "qlike",
    "rolling_origin",
    "var_test",
]

__version__ = "0.1.0"
