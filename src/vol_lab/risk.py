"""Value-at-risk backtests.

A hit is a session whose loss exceeds the value-at-risk. A good model at tail level ``p``
has hits with probability ``p`` (unconditional coverage, Kupiec 1995) that arrive
independently of each other (Christoffersen 1998). Clustered hits mean the forecast reacts
too slowly to a change in volatility, even if the total count is right.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import xlogy


def _bernoulli_ll(hits: int, n: int, p: float) -> float:
    return float(xlogy(n - hits, 1.0 - p) + xlogy(hits, p))


@dataclass(frozen=True)
class VaRTest:
    n: int
    hits: int
    rate: float
    lr_pof: float  # Kupiec proportion of failures, chi-squared(1)
    p_pof: float
    lr_ind: float  # Christoffersen independence, chi-squared(1)
    p_ind: float
    lr_cc: float  # conditional coverage = pof + ind, chi-squared(2)
    p_cc: float


def kupiec(hits: np.ndarray, level: float) -> tuple[float, float]:
    """Likelihood-ratio test that the hit rate equals ``level``."""
    h = _as_hits(hits)
    n, x = h.size, int(h.sum())
    lr = -2.0 * (_bernoulli_ll(x, n, level) - _bernoulli_ll(x, n, x / n))
    return float(lr), float(stats.chi2.sf(lr, 1))


def christoffersen(hits: np.ndarray) -> tuple[float, float]:
    """Likelihood-ratio test that a hit today does not change the chance of a hit tomorrow."""
    h = _as_hits(hits)
    prev, curr = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (curr == 0)))
    n01 = int(np.sum((prev == 0) & (curr == 1)))
    n10 = int(np.sum((prev == 1) & (curr == 0)))
    n11 = int(np.sum((prev == 1) & (curr == 1)))
    pi01 = n01 / max(n00 + n01, 1)
    pi11 = n11 / max(n10 + n11, 1)
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    restricted = _bernoulli_ll(n01 + n11, n00 + n01 + n10 + n11, pi)
    unrestricted = _bernoulli_ll(n01, n00 + n01, pi01) + _bernoulli_ll(n11, n10 + n11, pi11)
    lr = -2.0 * (restricted - unrestricted)
    return float(lr), float(stats.chi2.sf(lr, 1))


def var_test(hits: np.ndarray, level: float) -> VaRTest:
    h = _as_hits(hits)
    lr_pof, p_pof = kupiec(h, level)
    lr_ind, p_ind = christoffersen(h)
    lr_cc = lr_pof + lr_ind
    return VaRTest(
        n=int(h.size),
        hits=int(h.sum()),
        rate=float(h.mean()),
        lr_pof=lr_pof,
        p_pof=p_pof,
        lr_ind=lr_ind,
        p_ind=p_ind,
        lr_cc=lr_cc,
        p_cc=float(stats.chi2.sf(lr_cc, 2)),
    )


def _as_hits(hits: np.ndarray) -> np.ndarray:
    h = np.asarray(hits).astype(int).ravel()
    if h.size < 2 or not np.isin(h, (0, 1)).all():
        raise ValueError("hits must be a 0/1 sequence of length at least 2")
    return h
