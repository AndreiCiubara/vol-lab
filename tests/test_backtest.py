import numpy as np
import pandas as pd
import pytest

from vol_lab import EWMA, Garch, rolling_origin


@pytest.fixture(scope="module")
def short(frame):
    return frame.loc[:"2006-12-31"]


def test_schedule_and_alignment(short):
    bt = rolling_origin(short, [EWMA(), Garch()], start="2004-01-01", refit_every=21)
    assert bt.variance.index[0] == pd.Timestamp("2004-01-02")
    assert bt.variance.index.equals(bt.data.index)
    assert bt.variance.notna().all().all()
    assert len(bt.refits) == int(np.ceil(len(bt.data) / 21))
    assert bt.refits[0] == bt.variance.index[0]
    assert bt.models == ["EWMA (RiskMetrics)", "GARCH(1,1)"]


def test_forecasts_equal_a_manual_fit_on_the_past(short):
    bt = rolling_origin(short, [Garch()], start="2004-01-01", refit_every=21)
    origin = short.index.get_loc(bt.refits[3])
    fit = Garch().fit(short.iloc[:origin])
    manual = fit.variance(short.iloc[: origin + 21])[origin:]
    np.testing.assert_allclose(bt.variance["GARCH(1,1)"].iloc[63:84], manual, rtol=1e-10)


def test_future_data_cannot_change_past_forecasts(short):
    base = rolling_origin(short, [Garch()], start="2004-01-01", refit_every=21)
    shocked = short.copy()
    cut = short.index.get_loc(pd.Timestamp("2005-06-01"))
    shocked.iloc[cut:, :] *= 4.0
    other = rolling_origin(shocked, [Garch()], start="2004-01-01", refit_every=21)
    before = base.variance.index < short.index[cut + 1]
    pd.testing.assert_frame_equal(base.variance[before], other.variance[before])


def test_rolling_window_only_sees_its_window(short):
    bt = rolling_origin(short, [Garch()], start="2004-01-01", refit_every=63, window=1000)
    origin = short.index.get_loc(bt.refits[1])
    fit = Garch().fit(short.iloc[origin - 1000 : origin])
    manual = fit.variance(short.iloc[origin - 1000 : origin + 63])[1000:]
    np.testing.assert_allclose(bt.variance.iloc[63:126, 0], manual, rtol=1e-10)


def test_var_and_hits(short):
    bt = rolling_origin(short, [EWMA()], start="2004-01-01", var_levels=(0.05,))
    expected = 1.6448536 * np.sqrt(bt.variance["EWMA (RiskMetrics)"])
    np.testing.assert_allclose(bt.var[0.05]["EWMA (RiskMetrics)"], expected, rtol=1e-6)
    hits = bt.hits(0.05)["EWMA (RiskMetrics)"]
    assert hits.sum() == int((-bt.data["ret"] > expected).sum())


def test_rejects_bad_setups(short):
    with pytest.raises(ValueError, match="sessions before"):
        rolling_origin(short, [EWMA()], start="2000-01-01")
    with pytest.raises(ValueError, match="unique"):
        rolling_origin(short, [EWMA(), EWMA()], start="2004-01-01")
    with pytest.raises(ValueError):
        rolling_origin(short, [EWMA()], start="2004-01-01", refit_every=0)
