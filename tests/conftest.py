from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vol_lab.data import load_sp500, model_frame
from vol_lab.simulate import simulate_garch


@pytest.fixture(scope="session")
def sp500() -> pd.DataFrame:
    return load_sp500()


@pytest.fixture(scope="session")
def frame(sp500: pd.DataFrame) -> pd.DataFrame:
    return model_frame(sp500)


@pytest.fixture(scope="session")
def gjr_sample() -> np.ndarray:
    """4,000 draws from a GJR-GARCH-t process with S&P-like parameters (returns in %)."""
    r, _ = simulate_garch(4000, 0.02, 0.02, 0.88, gamma=0.14, nu=7.0, seed=11)
    return r
