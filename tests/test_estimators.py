import numpy as np
import pandas as pd
import pytest

from vol_lab import estimators as est
from vol_lab.simulate import simulate_ohlc

SIGMA = 0.01


@pytest.fixture(scope="module")
def fine_paths() -> pd.DataFrame:
    """Fine monitoring (one price every 2.4 seconds), no overnight gap."""
    return simulate_ohlc(3000, sigma=SIGMA, steps=10_000, seed=1)


@pytest.mark.parametrize("fn", [est.parkinson, est.garman_klass, est.rogers_satchell])
def test_range_estimators_are_unbiased_in_the_continuous_limit(fn):
    means = [fn(simulate_ohlc(3000, sigma=SIGMA, steps=s, seed=1)).mean() for s in (13, 390)]
    fine = fn(simulate_ohlc(3000, sigma=SIGMA, steps=10_000, seed=1)).mean()
    # The bias shrinks as monitoring gets finer and is within Monte Carlo error at the end.
    assert means[0] < means[1] < fine
    assert fine == pytest.approx(SIGMA**2, rel=0.04)


def test_range_estimators_beat_close_to_close(fine_paths):
    cc = np.log(fine_paths["Close"]).diff().dropna() ** 2
    var_cc = cc.var()
    assert var_cc / est.parkinson(fine_paths).var() > 4.0
    assert var_cc / est.garman_klass(fine_paths).var() > 6.0
    assert var_cc / est.rogers_satchell(fine_paths).var() > 5.0


def test_discrete_monitoring_biases_the_range_down():
    coarse = simulate_ohlc(4000, sigma=SIGMA, steps=13, seed=2)  # 30-minute bars
    assert est.parkinson(coarse).mean() < 0.85 * SIGMA**2


def test_rogers_satchell_ignores_drift():
    # A drift of two standard deviations a day, e.g. a strong trend in a calm market.
    still = simulate_ohlc(3000, sigma=SIGMA, steps=10_000, seed=3)
    moving = simulate_ohlc(3000, sigma=SIGMA, steps=10_000, drift=2 * SIGMA, seed=3)
    ratio = est.rogers_satchell(moving).mean() / est.rogers_satchell(still).mean()
    assert ratio == pytest.approx(1.0, abs=0.02)
    assert est.parkinson(moving).mean() > 2.0 * est.parkinson(still).mean()


def test_yang_zhang_covers_the_overnight_gap():
    gaps = simulate_ohlc(3000, sigma=SIGMA, steps=10_000, overnight_share=0.3, seed=4)
    yz = est.yang_zhang(gaps, 21).dropna().mean()
    assert yz == pytest.approx(SIGMA**2, rel=0.04)
    # The intraday range misses the 30% that arrives overnight.
    assert est.parkinson(gaps).mean() == pytest.approx(0.7 * SIGMA**2, rel=0.04)


def test_close_to_close_matches_pandas(fine_paths):
    r = np.log(fine_paths["Close"]).diff()
    expected = r.iloc[1:22].var(ddof=1)
    assert est.close_to_close(fine_paths, 21).iloc[21] == pytest.approx(expected)


def test_hand_computed_session():
    ohlc = pd.DataFrame({"Open": [100.0], "High": [110.0], "Low": [95.0], "Close": [105.0]})
    hl = np.log(110 / 95)
    co = np.log(105 / 100)
    assert est.parkinson(ohlc).iloc[0] == pytest.approx(hl**2 / (4 * np.log(2)))
    assert est.garman_klass(ohlc).iloc[0] == pytest.approx(
        0.5 * hl**2 - (2 * np.log(2) - 1) * co**2
    )
    rs = np.log(110 / 105) * np.log(110 / 100) + np.log(95 / 105) * np.log(95 / 100)
    assert est.rogers_satchell(ohlc).iloc[0] == pytest.approx(rs)


def test_window_validation(fine_paths):
    with pytest.raises(ValueError):
        est.yang_zhang(fine_paths, 1)
    assert est.annualise(np.array([1e-4]))[0] == pytest.approx(np.sqrt(252) * 0.01)
