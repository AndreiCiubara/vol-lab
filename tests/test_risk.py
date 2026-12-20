import numpy as np
import pytest
from scipy import stats

from vol_lab.risk import christoffersen, kupiec, var_test


def test_kupiec_hand_computed():
    hits = np.zeros(250, dtype=int)
    hits[:7] = 1
    lr, p = kupiec(hits, 0.01)
    pi = 7 / 250
    expected = -2 * (243 * np.log(0.99) + 7 * np.log(0.01) - 243 * np.log(1 - pi) - 7 * np.log(pi))
    assert lr == pytest.approx(expected)
    assert p == pytest.approx(stats.chi2.sf(expected, 1))
    assert p < 0.05  # seven hits in a year at 1% is a red zone result under Basel


def test_kupiec_with_no_hits_is_finite():
    lr, _ = kupiec(np.zeros(100, dtype=int), 0.01)
    assert lr == pytest.approx(-2 * 100 * np.log(0.99))


def test_christoffersen_detects_clustering():
    spread = np.zeros(1000, dtype=int)
    spread[::100] = 1
    clustered = np.zeros(1000, dtype=int)
    clustered[500:510] = 1
    assert christoffersen(spread)[1] > 0.5
    assert christoffersen(clustered)[1] < 1e-6


def test_christoffersen_hand_computed():
    hits = np.array([0, 0, 1, 1, 0, 0, 0, 1, 0, 0])
    # Transitions: 00 x4, 01 x2, 10 x2, 11 x1.
    n00, n01, n10, n11 = 4, 2, 2, 1
    pi0, pi1, pi = n01 / (n00 + n01), n11 / (n10 + n11), 3 / 9
    unrestricted = n00 * np.log(1 - pi0) + n01 * np.log(pi0) + n10 * np.log(1 - pi1)
    unrestricted += n11 * np.log(pi1)
    restricted = 6 * np.log(1 - pi) + 3 * np.log(pi)
    assert christoffersen(hits)[0] == pytest.approx(-2 * (restricted - unrestricted))


def test_var_test_combines_both():
    rng = np.random.default_rng(0)
    hits = (rng.random(2000) < 0.05).astype(int)
    res = var_test(hits, 0.05)
    assert res.lr_cc == pytest.approx(res.lr_pof + res.lr_ind)
    assert res.p_cc > 0.01
    with pytest.raises(ValueError):
        var_test(np.array([0, 2, 1]), 0.05)
