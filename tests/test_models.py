import numpy as np
import pandas as pd
import pytest
from arch.univariate import EWMAVariance, ZeroMean

from vol_lab.models import EWMA, HAR, FilteredHS, Garch, RollingWindow, ewma_variance, har_features
from vol_lab.models.base import student_t_ppf


def test_ewma_matches_a_loop(gjr_sample):
    out = ewma_variance(gjr_sample, 0.94, start=1.0)
    expected = np.empty_like(out)
    expected[0] = 1.0
    for t in range(1, out.size):
        expected[t] = 0.94 * expected[t - 1] + 0.06 * gjr_sample[t - 1] ** 2
    np.testing.assert_allclose(out, expected, rtol=1e-12)
    with pytest.raises(ValueError):
        EWMA(lam=1.0)


def test_ewma_matches_arch_riskmetrics(gjr_sample):
    res = ZeroMean(gjr_sample, volatility=EWMAVariance(0.94)).fit(disp="off")
    theirs = res.conditional_volatility**2
    np.testing.assert_allclose(ewma_variance(gjr_sample, 0.94), theirs, rtol=1e-10)


def test_rolling_window_is_the_trailing_mean():
    frame = pd.DataFrame({"ret": np.arange(1.0, 11.0)})
    out = RollingWindow(window=3).fit(frame).one_step(frame)
    assert out[5] == pytest.approx(np.mean([3.0**2, 4.0**2, 5.0**2]))


def test_har_features_alignment():
    rv = np.arange(1.0, 31.0)
    x = har_features(rv)
    t = 25
    np.testing.assert_allclose(x[t], [1.0, rv[t - 1], rv[t - 5 : t].mean(), rv[t - 22 : t].mean()])
    assert np.isnan(x[21, 3]) and not np.isnan(x[22, 3])


def test_har_recovers_a_known_cascade():
    rng = np.random.default_rng(5)
    n, beta = 20_000, np.array([0.1, 0.35, 0.3, 0.2])
    rv = np.full(n, 0.67)
    for t in range(22, n):
        x = [1.0, rv[t - 1], rv[t - 5 : t].mean(), rv[t - 22 : t].mean()]
        rv[t] = max(np.dot(beta, x) + 0.1 * rng.standard_normal(), 0.01)
    # ret is scaled so that the range-to-return rescaling factor is exactly 1.
    frame = pd.DataFrame({"ret": np.sqrt(rv), "rv": rv})
    fit = HAR().fit(frame)
    assert fit.scale == pytest.approx(1.0)
    np.testing.assert_allclose(fit.beta, beta, atol=0.05)


def test_log_har_forecasts_are_positive_and_bias_corrected(frame):
    train = frame.iloc[:2500]
    fit = HAR(log=True).fit(train)
    pred = fit.one_step(train)
    assert (pred > 0).all()
    # Exponentiating a log forecast without the correction would land below the mean.
    target = fit.scale * train["rv"].to_numpy()[22:]
    assert pred[22:].mean() == pytest.approx(target.mean(), rel=0.1)


def test_fhs_uses_the_empirical_residual_quantile(frame):
    train = frame.iloc[:2000]
    fhs = FilteredHS(Garch()).fit(train)
    z = train["ret"].to_numpy()[22:] / np.sqrt(fhs.one_step(train)[22:])
    assert fhs.ppf(0.01) == pytest.approx(np.quantile(z, 0.01))
    # S&P 500 residuals have a fatter left tail than the normal.
    assert fhs.ppf(0.01) < -2.33


def test_student_t_quantile_has_unit_variance_scaling():
    assert student_t_ppf(0.01, 1e6) == pytest.approx(-2.3263, abs=1e-3)
    assert student_t_ppf(0.01, 5.0) < -2.3263  # fatter tail at the same variance


@pytest.mark.parametrize(
    "model",
    [RollingWindow(), EWMA(), Garch(asymmetric=True, dist="t"), HAR(), HAR(log=True)],
    ids=lambda m: m.name,
)
def test_no_model_looks_ahead(model, frame):
    """Changing the future must not change any earlier forecast."""
    data = frame.iloc[:1500]
    predictor = model.fit(data.iloc[:1000])
    base = predictor.one_step(data)
    shocked = data.copy()
    shocked.iloc[1200:, :] *= 3.0
    np.testing.assert_allclose(predictor.one_step(shocked)[:1201], base[:1201], rtol=1e-12)
    assert not np.allclose(predictor.one_step(shocked)[1201:], base[1201:])
