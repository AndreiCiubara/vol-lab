"""GARCH(1,1) and GJR-GARCH(1,1) by maximum likelihood, written from scratch.

    σ²[t] = ω + (α + γ·1[ε[t-1] < 0]) ε²[t-1] + β σ²[t-1]

with zero conditional mean (``ε = r``) and normal or standardised Student-t innovations.
``γ = 0`` is Bollerslev's (1986) GARCH; ``γ > 0`` is the leverage effect of Glosten,
Jagannathan & Runkle (1993): bad news raises volatility more than good news of the same size.

The recursion is linear in its inputs once the data are fixed, so it runs as one
``scipy.signal.lfilter`` call instead of a Python loop. That is what makes refitting three
GARCH models every month of a 15-year backtest take seconds. Starting values, the backcast
and the parameter constraints follow the ``arch`` package, and the tests check that
likelihoods and estimates agree with it.

Standard errors are the Bollerslev-Wooldridge (1992) sandwich, robust to a misspecified
innovation distribution.
"""

from __future__ import annotations

import itertools
import warnings
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd
from scipy import optimize
from scipy.signal import lfilter
from scipy.special import gammaln

from .base import exp_weighted_backcast, normal_ppf, student_t_ppf

Dist = Literal["normal", "t"]
LOG_2PI = np.log(2.0 * np.pi)


@dataclass(frozen=True)
class Garch:
    """Specification. ``asymmetric=True`` adds the GJR term; ``dist`` picks the innovations."""

    asymmetric: bool = False
    dist: Dist = "normal"

    def __post_init__(self) -> None:
        if self.dist not in ("normal", "t"):
            raise ValueError("dist must be 'normal' or 't'")

    @property
    def name(self) -> str:
        base = "GJR-GARCH(1,1)" if self.asymmetric else "GARCH(1,1)"
        return base + ("-t" if self.dist == "t" else "")

    @property
    def param_names(self) -> list[str]:
        names = ["omega", "alpha"] + (["gamma"] if self.asymmetric else []) + ["beta"]
        return names + (["nu"] if self.dist == "t" else [])

    def fit(
        self,
        data: pd.DataFrame | pd.Series | np.ndarray,
        *,
        std_errors: bool = False,
    ) -> GarchFit:
        """Maximise the log-likelihood with SLSQP under the stationarity constraint."""
        r = _returns(data)
        if r.shape[0] < 100:
            raise ValueError("need at least 100 observations to fit a GARCH model")
        backcast = exp_weighted_backcast(r)
        scale = float(np.mean(r**2))
        bounds = self._bounds(scale)
        constraints = self._constraints()

        def objective(theta: np.ndarray) -> float:
            ll = loglik_terms(self, theta, r, backcast)
            return -float(np.mean(ll)) if np.all(np.isfinite(ll)) else 1e10

        x0 = self._starting_values(r, backcast, scale)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            res = optimize.minimize(
                objective,
                x0,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"ftol": 1e-10, "maxiter": 500},
            )
        theta = np.asarray(res.x, dtype=float)
        loglik = float(np.sum(loglik_terms(self, theta, r, backcast)))
        cov = _robust_cov(self, theta, r, backcast) if std_errors else None
        return GarchFit(
            model=self,
            theta=theta,
            loglik=loglik,
            nobs=int(r.shape[0]),
            backcast=backcast,
            converged=bool(res.success),
            cov=cov,
        )

    # -- internals ------------------------------------------------------------------------

    def _bounds(self, scale: float) -> list[tuple[float, float]]:
        b = [(1e-8 * scale, 2.0 * scale), (0.0, 1.0)]
        if self.asymmetric:
            b.append((-1.0, 2.0))
        b.append((0.0, 1.0))
        if self.dist == "t":
            b.append((2.05, 500.0))
        return b

    def _constraints(self) -> list[dict]:
        k = 4 if self.asymmetric else 3

        def stationarity(theta: np.ndarray) -> float:
            return 1.0 - _persistence(theta[:k], self.asymmetric) - 1e-6

        cons = [{"type": "ineq", "fun": stationarity}]
        if self.asymmetric:
            cons.append({"type": "ineq", "fun": lambda theta: theta[1] + theta[2]})
        return cons

    def _starting_values(self, r: np.ndarray, backcast: float, scale: float) -> np.ndarray:
        """Best of a small grid of persistence patterns, like ``arch``."""
        alphas = (0.01, 0.05, 0.1, 0.2)
        gammas = (0.0, 0.1, 0.2) if self.asymmetric else (0.0,)
        persist = (0.5, 0.7, 0.9, 0.98)
        best, best_ll = None, -np.inf
        for a, g, p in itertools.product(alphas, gammas, persist):
            b = p - a - 0.5 * g
            if b < 0:
                continue
            vol = [scale * (1.0 - p), a] + ([g] if self.asymmetric else []) + [b]
            theta = np.array(vol + ([8.0] if self.dist == "t" else []))
            ll = np.sum(loglik_terms(self, theta, r, backcast))
            if np.isfinite(ll) and ll > best_ll:
                best, best_ll = theta, ll
        assert best is not None
        return best


@dataclass(frozen=True)
class GarchFit:
    """A fitted model. ``theta`` follows ``model.param_names``."""

    model: Garch
    theta: np.ndarray
    loglik: float
    nobs: int
    backcast: float
    converged: bool
    cov: np.ndarray | None = field(default=None, repr=False)

    @property
    def params(self) -> pd.Series:
        return pd.Series(self.theta, index=self.model.param_names, name=self.model.name)

    @property
    def std_errors(self) -> pd.Series:
        if self.cov is None:
            raise ValueError("fit with std_errors=True to get standard errors")
        return pd.Series(np.sqrt(np.diag(self.cov)), index=self.model.param_names)

    @property
    def _vol(self) -> np.ndarray:
        return self.theta[: 4 if self.model.asymmetric else 3]

    @property
    def persistence(self) -> float:
        """``α + γ/2 + β``: how much of today's variance shock survives to tomorrow."""
        return _persistence(self._vol, self.model.asymmetric)

    @property
    def unconditional_variance(self) -> float:
        return float(self.theta[0] / (1.0 - self.persistence))

    @property
    def half_life(self) -> float:
        """Sessions for a variance shock to decay by half."""
        return float(np.log(0.5) / np.log(self.persistence))

    @property
    def nu(self) -> float | None:
        return float(self.theta[-1]) if self.model.dist == "t" else None

    @property
    def aic(self) -> float:
        return 2.0 * self.theta.size - 2.0 * self.loglik

    @property
    def bic(self) -> float:
        return self.theta.size * np.log(self.nobs) - 2.0 * self.loglik

    def variance(self, data: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
        """Conditional variances ``σ²[t]`` given returns before ``t``, from the fit's backcast."""
        return garch_variance(self._vol, _returns(data), self.backcast, self.model.asymmetric)

    def one_step(self, frame: pd.DataFrame) -> np.ndarray:
        return self.variance(frame)

    def ppf(self, level: float) -> float:
        nu = self.nu
        return normal_ppf(level) if nu is None else student_t_ppf(level, nu)

    def forecast(self, data: pd.DataFrame | pd.Series | np.ndarray, horizon: int) -> np.ndarray:
        """Variance forecasts for 1..``horizon`` sessions after the last observation.

        ``σ²[T+h] = ω + (α + γ/2 + β) σ²[T+h-1]`` for ``h ≥ 2``: the asymmetric term enters
        with its expectation, 1/2, because the innovations are symmetric.
        """
        r = _returns(data)
        sigma2 = self.variance(r)
        omega, alpha, *rest = self._vol
        gamma = rest[0] if self.model.asymmetric else 0.0
        beta = rest[-1]
        out = np.empty(horizon)
        out[0] = omega + (alpha + gamma * (r[-1] < 0)) * r[-1] ** 2 + beta * sigma2[-1]
        for h in range(1, horizon):
            out[h] = omega + self.persistence * out[h - 1]
        return out

    def news_impact(self, shocks: np.ndarray) -> np.ndarray:
        """Next-session variance as a function of today's shock, with today's variance at
        its unconditional level (Engle & Ng 1993)."""
        omega, alpha, *rest = self._vol
        gamma = rest[0] if self.model.asymmetric else 0.0
        beta = rest[-1]
        e = np.asarray(shocks, dtype=float)
        return omega + (alpha + gamma * (e < 0)) * e**2 + beta * self.unconditional_variance

    def summary(self) -> pd.DataFrame:
        out = pd.DataFrame({"estimate": self.params})
        if self.cov is not None:
            out["std_error"] = self.std_errors
            out["t_stat"] = out["estimate"] / out["std_error"]
        return out


def garch_variance(
    vol: np.ndarray, returns: np.ndarray, backcast: float, asymmetric: bool
) -> np.ndarray:
    """The variance recursion, vectorised as a first-order linear filter.

    ``σ²[t] = x[t] + β σ²[t-1]`` where ``x[t]`` depends on data only, so ``lfilter`` runs it
    in C. Pre-sample terms use the backcast, with the asymmetric term at half of it.
    """
    if asymmetric:
        omega, alpha, gamma, beta = vol
    else:
        (omega, alpha, beta), gamma = vol, 0.0
    r = np.asarray(returns, dtype=float)
    x = np.empty_like(r)
    x[0] = omega + (alpha + 0.5 * gamma + beta) * backcast
    lag = r[:-1]
    x[1:] = omega + (alpha + gamma * (lag < 0)) * lag**2
    sigma2 = lfilter([1.0], [1.0, -beta], x)
    return np.maximum(sigma2, 1e-12 * backcast)


def loglik_terms(spec: Garch, theta: np.ndarray, r: np.ndarray, backcast: float) -> np.ndarray:
    """Log-likelihood of every observation."""
    k = 4 if spec.asymmetric else 3
    sigma2 = garch_variance(theta[:k], r, backcast, spec.asymmetric)
    if spec.dist == "normal":
        return -0.5 * (LOG_2PI + np.log(sigma2) + r**2 / sigma2)
    nu = theta[k]
    const = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * (nu - 2.0))
    return const - 0.5 * np.log(sigma2) - 0.5 * (nu + 1.0) * np.log1p(r**2 / (sigma2 * (nu - 2.0)))


def _persistence(vol: np.ndarray, asymmetric: bool) -> float:
    if asymmetric:
        _, alpha, gamma, beta = vol
        return float(alpha + 0.5 * gamma + beta)
    _, alpha, beta = vol
    return float(alpha + beta)


def _robust_cov(spec: Garch, theta: np.ndarray, r: np.ndarray, backcast: float) -> np.ndarray:
    """Sandwich covariance ``H⁻¹ (S'S) H⁻¹`` from numerical scores ``S`` and Hessian ``H``."""
    k = theta.size
    steps = 1e-5 * np.maximum(np.abs(theta), 1e-2)

    def terms(t: np.ndarray) -> np.ndarray:
        return loglik_terms(spec, t, r, backcast)

    def scores(t: np.ndarray) -> np.ndarray:
        s = np.empty((r.shape[0], k))
        for i in range(k):
            e = np.zeros(k)
            e[i] = steps[i]
            s[:, i] = (terms(t + e) - terms(t - e)) / (2.0 * steps[i])
        return s

    s = scores(theta)
    hess = np.empty((k, k))
    for i in range(k):
        e = np.zeros(k)
        e[i] = steps[i]
        hess[i] = (scores(theta + e).sum(axis=0) - scores(theta - e).sum(axis=0)) / (2 * steps[i])
    hess = 0.5 * (hess + hess.T)
    h_inv = np.linalg.inv(hess)
    return h_inv @ (s.T @ s) @ h_inv


def _returns(data: pd.DataFrame | pd.Series | np.ndarray) -> np.ndarray:
    if isinstance(data, pd.DataFrame):
        data = data["ret"]
    r = np.asarray(data, dtype=float)
    if r.ndim != 1 or not np.all(np.isfinite(r)):
        raise ValueError("returns must be a finite 1-d array")
    return r
