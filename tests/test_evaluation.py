import numpy as np
import pandas as pd
import pytest
from arch.bootstrap import MCS

from vol_lab.evaluation import (
    diebold_mariano,
    long_run_variance,
    loss_table,
    mincer_zarnowitz,
    model_confidence_set,
    mse,
    qlike,
    stationary_bootstrap_indices,
)


def test_qlike_is_minimised_by_the_true_variance():
    rng = np.random.default_rng(0)
    true = np.exp(rng.normal(0, 0.5, 20000))
    proxy = true * rng.chisquare(1, true.size)  # squared return: unbiased but noisy
    losses = {k: qlike(k * true, proxy).mean() for k in (0.7, 0.9, 1.0, 1.1, 1.4)}
    assert min(losses, key=losses.get) == 1.0
    assert qlike(np.array([2.0]), np.array([0.0]))[0] == pytest.approx(np.log(2.0))
    assert mse(np.array([1.0]), np.array([3.0]))[0] == 4.0


def test_long_run_variance_without_lags_is_the_variance():
    x = np.random.default_rng(1).normal(size=500)
    assert long_run_variance(x, lags=0) == pytest.approx(x.var())


def test_long_run_variance_accounts_for_autocorrelation():
    rng = np.random.default_rng(2)
    e = rng.normal(size=50000)
    ar = np.empty_like(e)
    ar[0] = e[0]
    for t in range(1, e.size):
        ar[t] = 0.5 * ar[t - 1] + e[t]
    # Long-run variance of an AR(1) with phi = 0.5 and unit shocks is 1 / (1 - 0.5)^2 = 4.
    assert long_run_variance(ar, lags=60) == pytest.approx(4.0, rel=0.1)


def test_diebold_mariano_hand_computed_and_signed():
    a = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.array([2.0, 2.0, 4.0, 4.0, 7.0])
    d = a - b
    res = diebold_mariano(a, b, lags=0)
    assert res.mean_diff == pytest.approx(-0.8)
    assert res.stat == pytest.approx(d.mean() / np.sqrt(d.var() / 5))
    assert res.stat < 0
    with pytest.raises(ValueError):
        diebold_mariano(np.array([np.inf, 1.0]), np.array([1.0, 1.0]))


def test_diebold_mariano_has_the_right_size():
    rng = np.random.default_rng(3)
    rejections = [
        diebold_mariano(rng.normal(size=400), rng.normal(size=400)).pvalue < 0.05
        for _ in range(400)
    ]
    assert 0.02 < np.mean(rejections) < 0.09


def test_mincer_zarnowitz_on_a_perfect_forecast():
    rng = np.random.default_rng(4)
    f = np.exp(rng.normal(0, 0.5, 5000))
    proxy = f * rng.chisquare(1, f.size)
    res = mincer_zarnowitz(proxy, f)
    assert res.alpha == pytest.approx(0.0, abs=0.1)
    assert res.beta == pytest.approx(1.0, abs=0.1)
    assert res.pvalue > 0.01
    assert mincer_zarnowitz(proxy, 2 * f).pvalue < 0.01


def test_stationary_bootstrap_blocks():
    idx = stationary_bootstrap_indices(1000, 50, 10.0, np.random.default_rng(5))
    assert idx.shape == (50, 1000)
    assert idx.min() >= 0 and idx.max() < 1000
    continues = np.mean(idx[:, 1:] == (idx[:, :-1] + 1) % 1000)
    assert continues == pytest.approx(0.9, abs=0.02)


@pytest.fixture(scope="module")
def losses() -> pd.DataFrame:
    rng = np.random.default_rng(6)
    base = rng.normal(size=(1500, 1)) ** 2
    noise = 0.3 * rng.normal(size=(1500, 5))
    return pd.DataFrame(
        base + noise + np.array([0.0, 0.01, 0.02, 0.4, 0.8]),
        columns=["best", "close_1", "close_2", "worse", "worst"],
    )


def test_mcs_drops_dominated_models_and_keeps_the_best(losses):
    res = model_confidence_set(losses, alpha=0.1, reps=500)
    assert "best" in res.included
    assert "worse" not in res.included and "worst" not in res.included
    assert res.pvalues["best"] == 1.0 or res.pvalues.max() == 1.0


def test_mcs_agrees_with_arch(losses):
    ours = model_confidence_set(losses, alpha=0.1, reps=500, block=10)
    ref = MCS(losses, size=0.1, reps=500, block_size=10, method="max", seed=0)
    ref.compute()
    assert set(ours.included) == set(ref.included)


def test_loss_table_reports_dm_against_the_benchmark():
    rng = np.random.default_rng(7)
    true = np.exp(rng.normal(0, 0.5, 3000))
    proxy = pd.Series(true * rng.chisquare(1, true.size))
    forecasts = pd.DataFrame({"truth": true, "biased": 1.6 * true})
    table = loss_table(forecasts, proxy, benchmark="biased")
    assert table.loc["truth", "qlike"] < table.loc["biased", "qlike"]
    assert table.loc["truth", "qlike_dm"] < -2
    assert np.isnan(table.loc["biased", "qlike_dm"])
