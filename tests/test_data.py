import numpy as np
import pandas as pd
import pytest

from vol_lab.data import stale_open_share, validate_ohlc


def test_sp500_shape_and_range(sp500):
    assert list(sp500.columns) == ["Open", "High", "Low", "Close"]
    assert len(sp500) == 5031
    assert sp500.index[0] == pd.Timestamp("1999-01-04")
    assert sp500.index[-1] == pd.Timestamp("2018-12-31")


def test_model_frame_units(sp500, frame):
    assert len(frame) == len(sp500) - 1
    first = 100 * np.log(sp500["Close"].iloc[1] / sp500["Close"].iloc[0])
    assert frame["ret"].iloc[0] == pytest.approx(first)
    assert (frame["rv"] > 0).all()
    # Daily S&P 500 volatility is around 1.2% over 1999-2018.
    assert frame["ret"].std() == pytest.approx(1.2, abs=0.05)


def test_stale_opens_are_detected_before_2006(sp500):
    share = stale_open_share(sp500)
    assert share.loc[1999:2005].min() > 0.9
    assert share.loc[2014:2018].max() < 0.01  # an occasional exact match is chance


def test_validation_rejects_bad_prices(sp500):
    bad = sp500.copy()
    bad.iloc[10, bad.columns.get_loc("High")] = bad["Low"].iloc[10] * 0.5
    with pytest.raises(ValueError, match="high must bound"):
        validate_ohlc(bad)
    with pytest.raises(ValueError, match="missing"):
        validate_ohlc(sp500.drop(columns="Open"))
    neg = sp500.copy()
    neg.iloc[0, 0] = -1.0
    with pytest.raises(ValueError):
        validate_ohlc(neg)
