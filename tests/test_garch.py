import numpy as np
import pytest
from arch import arch_model

from vol_lab.models import Garch, garch_variance
from vol_lab.models.garch import loglik_terms

SPECS = [Garch(), Garch(dist="t"), Garch(asymmetric=True), Garch(asymmetric=True, dist="t")]


def _arch(spec: Garch, r: np.ndarray):
    return arch_model(
        r,
        mean="Zero",
        vol="GARCH",
        p=1,
        o=1 if spec.asymmetric else 0,
        q=1,
        dist="studentst" if spec.dist == "t" else "normal",
    )


def test_vectorised_recursion_matches_a_loop(gjr_sample):
    vol = np.array([0.02, 0.03, 0.12, 0.88])
    bc = 1.3
    out = garch_variance(vol, gjr_sample, bc, asymmetric=True)
    expected = np.empty_like(out)
    expected[0] = 0.02 + (0.03 + 0.06 + 0.88) * bc
    for t in range(1, out.size):
        e = gjr_sample[t - 1]
        expected[t] = 0.02 + (0.03 + 0.12 * (e < 0)) * e**2 + 0.88 * expected[t - 1]
    np.testing.assert_allclose(out, expected, rtol=1e-12)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_likelihood_matches_arch_at_the_same_parameters(spec, frame):
    r = frame["ret"].to_numpy()[:2000]
    model = _arch(spec, r)
    res = model.fit(disp="off")
    fit = spec.fit(r)
    ours = np.sum(loglik_terms(spec, res.params.to_numpy(), r, fit.backcast))
    assert ours == pytest.approx(res.loglikelihood, abs=1e-6)


@pytest.mark.parametrize("spec", SPECS, ids=lambda s: s.name)
def test_estimates_and_robust_errors_match_arch_on_the_sp500(spec, frame):
    r = frame["ret"].to_numpy()
    res = _arch(spec, r).fit(disp="off")
    fit = spec.fit(r, std_errors=True)
    assert fit.converged
    assert fit.loglik == pytest.approx(res.loglikelihood, abs=1e-3)
    np.testing.assert_allclose(fit.theta, res.params.to_numpy(), rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(fit.std_errors.to_numpy(), res.std_err.to_numpy(), rtol=0.02)


def test_recovers_simulated_parameters(gjr_sample):
    fit = Garch(asymmetric=True, dist="t").fit(gjr_sample, std_errors=True)
    true = np.array([0.02, 0.02, 0.14, 0.88, 7.0])
    z = (fit.theta - true) / fit.std_errors.to_numpy()
    assert np.all(np.abs(z) < 3.0), fit.summary()


def test_multi_step_forecast_matches_arch(frame):
    r = frame["ret"].to_numpy()
    spec = Garch(asymmetric=True, dist="t")
    res = _arch(spec, r).fit(disp="off")
    fit = spec.fit(r)
    theirs = res.forecast(horizon=10, reindex=False).variance.to_numpy().ravel()
    np.testing.assert_allclose(fit.forecast(r, 10), theirs, rtol=1e-3)


def test_long_horizon_forecast_reverts_to_the_unconditional_variance(gjr_sample):
    fit = Garch().fit(gjr_sample)
    path = fit.forecast(gjr_sample, 2000)
    assert path[-1] == pytest.approx(fit.unconditional_variance, rel=1e-4)
    assert fit.half_life == pytest.approx(np.log(0.5) / np.log(fit.persistence))


def test_sp500_shows_a_leverage_effect(frame):
    fit = Garch(asymmetric=True, dist="t").fit(frame["ret"], std_errors=True)
    assert fit.params["gamma"] > 0.1
    assert fit.summary().loc["gamma", "t_stat"] > 5
    nic = fit.news_impact(np.array([-2.0, 2.0]))
    assert nic[0] > nic[1]
    assert fit.nu is not None and 4 < fit.nu < 15
    assert fit.persistence < 1


def test_input_validation():
    with pytest.raises(ValueError):
        Garch(dist="skewt")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Garch().fit(np.zeros(10))
    with pytest.raises(ValueError):
        Garch().fit(np.array([np.nan] * 200))
    with pytest.raises(ValueError, match="std_errors"):
        _ = Garch().fit(np.random.default_rng(0).normal(size=500)).std_errors
