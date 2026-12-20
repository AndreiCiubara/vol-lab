"""Reproduce the study in the README: write docs/results.md and the figures in docs/.

python scripts/run_study.py               # full study, about a minute
python scripts/run_study.py --out /tmp/x  # write somewhere else
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib
import matplotlib.dates

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from arch import arch_model
from matplotlib.ticker import FuncFormatter

from vol_lab import estimators as est
from vol_lab.backtest import Backtest, rolling_origin
from vol_lab.data import load_sp500, model_frame, stale_open_share
from vol_lab.evaluation import (
    loss_table,
    mincer_zarnowitz,
    model_confidence_set,
    qlike,
)
from vol_lab.models import EWMA, HAR, FilteredHS, Garch, RollingWindow
from vol_lab.risk import var_test
from vol_lab.simulate import simulate_ohlc

START = "2004-01-01"  # first out-of-sample session; 1999-2003 is the first training window
REFIT = 21  # sessions between refits (monthly)
BENCH = "EWMA (RiskMetrics)"
DOCS = Path(__file__).resolve().parents[1] / "docs"

MODELS = [
    Garch(asymmetric=True, dist="t"),
    HAR(),
    HAR(log=True),
    Garch(),
    Garch(dist="t"),
    EWMA(),
    RollingWindow(),
]
# Sell-offs that ended a calm stretch: the days the cumulative loss figure marks.
SHOCKS = [
    ("2007-02-27", "27 Feb 2007", "center"),
    ("2011-08-08", "Aug 2011", "center"),
    ("2015-08-24", "Aug 2015", "center"),
    ("2018-02-05", "Feb 2018 ", "right"),
    ("2018-10-10", " Oct", "left"),
]
VAR_EXTRA = [FilteredHS(Garch(asymmetric=True, dist="t")), FilteredHS(EWMA())]

# Chart styling. Categorical slots in fixed order over MODELS; a model keeps its colour in
# every figure. The benchmark and the naive baseline are greys.
SURFACE, INK, INK_2, GRID, AXIS = "#ffffff", "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COLORS = {
    "GJR-GARCH(1,1)-t": "#257de0",
    "HAR": "#f47230",
    "log-HAR": "#00b894",
    "GARCH(1,1)": "#f2a600",
    "GARCH(1,1)-t": "#ee7fac",
    BENCH: INK_2,
    "Rolling 63d": AXIS,
}

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK_2,
        "axes.titlecolor": INK,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 22,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "legend.labelcolor": INK,
        "font.size": 10,
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.25,
    }
)


def subtitle(ax: plt.Axes, text: str) -> None:
    ax.text(0, 1.02, text, transform=ax.transAxes, color=INK_2, fontsize=9.5, va="bottom")


def md_table(df: pd.DataFrame, fmt: dict[str, str] | None = None, index: str = "") -> str:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = [
        "| " + " | ".join([index, *cols]) + " |",
        "|---|" + "|".join("---:" for _ in cols) + "|",
    ]
    for name, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, str):
                cells.append(v)
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append("")
            else:
                cells.append(format(v, fmt.get(c, ".3f")))
        lines.append("| " + " | ".join([str(name), *cells]) + " |")
    return "\n".join(lines)


# -- 1. Estimators on simulated prices ------------------------------------------------------


def estimator_study(seed: int = 7) -> pd.DataFrame:
    """Bias and efficiency of 21-day estimators on paths with a known variance."""
    sigma, window, days = 0.01, 21, 6000
    scenarios = {
        "clean": simulate_ohlc(days, sigma=sigma, steps=390, seed=seed),
        "gap_drift": simulate_ohlc(
            days, sigma=sigma, steps=390, overnight_share=0.2, drift=0.5 * sigma, seed=seed + 1
        ),
    }
    rows = {}
    for label, ohlc in scenarios.items():
        estimates = {
            "Close-to-close": est.close_to_close(ohlc, window),
            "Parkinson": est.rolling(est.parkinson(ohlc), window),
            "Garman-Klass": est.rolling(est.garman_klass(ohlc), window),
            "Rogers-Satchell": est.rolling(est.rogers_satchell(ohlc), window),
            "Yang-Zhang": est.yang_zhang(ohlc, window),
        }
        # Non-overlapping windows, so the efficiency ratio is not smeared by overlap.
        sampled = {k: v.iloc[window::window].dropna() for k, v in estimates.items()}
        base = sampled["Close-to-close"].var()
        for name, s in sampled.items():
            rows.setdefault(name, {})
            rows[name][f"bias_{label}"] = s.mean() / sigma**2 - 1.0
            rows[name][f"efficiency_{label}"] = base / s.var()
    return pd.DataFrame(rows).T


def plot_estimators(table: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), gridspec_kw={"wspace": 0.55})
    names = list(table.index)[::-1]
    y = np.arange(len(names))

    ax = axes[0]
    vals = table.loc[names, "efficiency_clean"].to_numpy()
    ax.barh(y, vals, height=0.56, color=INK_2, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, vals, strict=True):
        ax.text(v + 0.15, yi, f"{v:.1f}x", va="center", color=INK, fontsize=9.5)
    ax.set_yticks(y, names)
    ax.set_xlim(0, vals.max() * 1.25)
    ax.grid(axis="y", visible=False)
    ax.set_title("Efficiency")
    subtitle(ax, "variance of close-to-close ÷ variance of the estimator")

    ax = axes[1]
    vals = 100 * table.loc[names, "bias_gap_drift"].to_numpy()
    ax.barh(y, vals, height=0.56, color=INK_2, edgecolor=SURFACE, linewidth=2)
    for yi, v in zip(y, vals, strict=True):
        ax.text(
            v + (0.8 if v >= 0 else -0.8),
            yi,
            f"{v:+.0f}%",
            va="center",
            ha="left" if v >= 0 else "right",
            color=INK,
            fontsize=9.5,
        )
    ax.axvline(0.0, color=INK_2, linewidth=1, zorder=3)
    ax.set_yticks(y, names)
    lim = np.abs(vals).max() * 1.45
    ax.set_xlim(-lim, lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.grid(axis="y", visible=False)
    ax.set_title("Bias with an overnight gap and drift")
    subtitle(ax, "20% of the variance overnight, drift of 0.5 sd a day")

    fig.text(
        0.0,
        -0.04,
        "Simulated prices: 6,000 days of 390 one-minute steps, 21-day windows.",
        color=INK_2,
        fontsize=9,
    )
    fig.savefig(path)
    plt.close(fig)


# -- 2. In-sample fits ------------------------------------------------------------------------


def in_sample(frame: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    fits, rows = {}, []
    r = frame["ret"].to_numpy()
    for spec in (Garch(), Garch(dist="t"), Garch(asymmetric=True, dist="t")):
        fit = spec.fit(r, std_errors=True)
        ref = arch_model(
            r,
            mean="Zero",
            p=1,
            o=1 if spec.asymmetric else 0,
            q=1,
            dist="studentst" if spec.dist == "t" else "normal",
        ).fit(disp="off")
        fits[spec.name] = fit
        for name, est_, se in zip(
            spec.param_names, fit.theta, fit.std_errors.to_numpy(), strict=True
        ):
            rows.append(
                {
                    "model": spec.name,
                    "parameter": name,
                    "estimate": est_,
                    "robust s.e.": se,
                    "arch estimate": float(ref.params[_arch_name(name)]),
                }
            )
        rows.append(
            {
                "model": spec.name,
                "parameter": "log-likelihood",
                "estimate": fit.loglik,
                "robust s.e.": np.nan,
                "arch estimate": ref.loglikelihood,
            }
        )
    return fits, pd.DataFrame(rows)


def _arch_name(name: str) -> str:
    return {
        "omega": "omega",
        "alpha": "alpha[1]",
        "gamma": "gamma[1]",
        "beta": "beta[1]",
        "nu": "nu",
    }[name]


def plot_news_impact(fits: dict, path: Path) -> None:
    shocks = np.linspace(-5, 5, 401)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name in ("GJR-GARCH(1,1)-t", "GARCH(1,1)"):
        fit = fits[name]
        vol = np.sqrt(252 * fit.news_impact(shocks))
        ax.plot(shocks, vol, color=COLORS[name], linewidth=2)
        ax.text(-5.1, vol[0], name, ha="right", va="center", color=INK, fontsize=9.5)
    ax.set_xlim(-8.3, 5.2)
    ax.set_xticks(np.arange(-5, 6, 1))
    ax.spines["bottom"].set_bounds(-5, 5)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("today's return (%)")
    ax.set_ylabel("tomorrow's volatility, annualised")
    ax.set_title("News impact curves")
    subtitle(ax, "S&P 500 1999-2018, in sample. Today's variance held at its long-run level.")
    fig.savefig(path)
    plt.close(fig)


# -- 3. Out-of-sample forecasts ---------------------------------------------------------------


def evaluate(bt: Backtest, frame: pd.DataFrame, scale: float) -> dict[str, object]:
    forecasts = bt.variance[[m.name for m in MODELS]]
    r2 = bt.data["ret"] ** 2
    rng = scale * bt.data["rv"]
    out: dict[str, object] = {}
    for label, proxy in (("r2", r2), ("range", rng)):
        out[f"loss_{label}"] = loss_table(forecasts, proxy, benchmark=BENCH)
        losses = pd.DataFrame(
            {m: qlike(forecasts[m].to_numpy(), proxy.to_numpy()) for m in forecasts}
        )
        out[f"mcs_{label}"] = model_confidence_set(losses, alpha=0.10, reps=2000, seed=0)
    mz = {}
    for m in forecasts:
        res = mincer_zarnowitz(r2.to_numpy(), forecasts[m].to_numpy())
        mz[m] = {"intercept": res.alpha, "slope": res.beta, "R²": res.r2, "p (0, 1)": res.pvalue}
    out["mz"] = pd.DataFrame(mz).T
    rows = {}
    for level in (0.01, 0.05):
        hits = bt.hits(level)
        for m in hits:
            t = var_test(hits[m].to_numpy(), level)
            row = rows.setdefault(m, {})
            pct = round(level * 100)
            row[f"hits {pct}%"] = f"{t.hits} ({100 * t.rate:.2f}%)"
            row[f"Kupiec p {pct}%"] = t.p_pof
            row[f"Christoffersen p {pct}%"] = t.p_ind
    out["var"] = pd.DataFrame(rows).T

    gain = pd.Series(
        qlike(forecasts["GJR-GARCH(1,1)-t"].to_numpy(), r2.to_numpy())
        - qlike(forecasts[BENCH].to_numpy(), r2.to_numpy()),
        index=forecasts.index,
    )
    top = gain.nsmallest(20)
    ann = np.sqrt(252 * forecasts)
    worst = top.index[0]
    out["notes"] = [
        f"Lowest RiskMetrics forecast out of sample: {ann[BENCH].min():.1f}% a year.",
        f"On {worst.date()} (return {bt.data['ret'].loc[worst]:+.2f}%) the one-day-ahead "
        "forecasts were: "
        + ", ".join(f"{m} {ann[m].loc[worst]:.1f}%" for m in (BENCH, "GJR-GARCH(1,1)-t", "HAR"))
        + " (annualised).",
    ]
    name = "GJR-GARCH(1,1)-t"
    z = bt.data["ret"] / np.sqrt(bt.variance[name])
    t_q = (-bt.var[0.01][name] / np.sqrt(bt.variance[name])).mean()
    first = VAR_EXTRA[0].fit(frame.loc[frame.index < bt.refits[0]])
    out["notes"] += [
        f"{name}: 1% quantile of out-of-sample standardised returns {np.quantile(z, 0.01):.2f}; "
        f"Student-t quantile used for VaR, averaged over refits, {t_q:.2f}; empirical "
        f"quantile from the first training window (FHS) {first.ppf(0.01):.2f}.",
    ]
    out["gain_share_top20"] = float(top.sum() / gain.sum())
    out["gain_days"] = pd.DataFrame(
        {"return %": bt.data["ret"].loc[top.index], "QLIKE difference": top}
    ).rename(index=lambda d: d.date())
    return out


def plot_hero(bt: Backtest, scale: float, path: Path) -> None:
    name = "GJR-GARCH(1,1)-t"
    color = COLORS[name]
    idx = bt.data.index
    realised = np.sqrt(252 * (scale * bt.data["rv"]).rolling(5, min_periods=1).mean())
    forecast = np.sqrt(252 * bt.variance[name])

    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(12, 6.6), sharex=True, gridspec_kw={"height_ratios": [1, 1], "hspace": 0.32}
    )
    top.plot(idx, realised, color=AXIS, linewidth=0.9, label="realised (5-day range estimate)")
    top.plot(idx, forecast, color=color, linewidth=1.3, label=f"{name} forecast, one day ahead")
    top.set_yscale("log")
    top.set_yticks([5, 10, 20, 40, 80])
    top.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    top.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    top.set_ylabel("annualised volatility")
    top.set_title("S&P 500 volatility, forecast one day ahead out of sample")
    subtitle(top, "2004-2018, refitted every month on past data only")
    top.set_ylim(2.5, 260)
    top.legend(loc="upper right", ncols=2)

    ret = bt.data["ret"]
    var1 = bt.var[0.01][name]
    hits = bt.hits(0.01)[name].astype(bool)
    bottom.vlines(idx, 0, ret, color=AXIS, linewidth=0.6)
    bottom.plot(idx, -var1, color=color, linewidth=1.1, label="1% value-at-risk")
    bottom.scatter(
        idx[hits],
        ret[hits],
        s=16,
        color=INK,
        edgecolor=SURFACE,
        linewidth=0.8,
        zorder=3,
        label=f"loss beyond VaR: {hits.sum()} of {len(hits):,} days",
    )
    bottom.axhline(0, color=AXIS, linewidth=0.8)
    bottom.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    bottom.set_ylabel("daily return")
    bottom.set_title("Daily returns and the 1% value-at-risk")
    bottom.set_ylim(-15, 17)
    bottom.legend(loc="upper right", ncols=2)
    for ax in (top, bottom):
        ax.margins(x=0.005)
    fig.savefig(path)
    plt.close(fig)


def plot_losses(bt: Backtest, path: Path) -> None:
    r2 = (bt.data["ret"] ** 2).to_numpy()
    bench = qlike(bt.variance[BENCH].to_numpy(), r2)
    names = ["GJR-GARCH(1,1)-t", "HAR", "log-HAR", "GARCH(1,1)"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ends = {}
    for name in names:
        diff = np.cumsum(qlike(bt.variance[name].to_numpy(), r2) - bench)
        ax.plot(bt.data.index, diff, color=COLORS[name], linewidth=1.6)
        ends[name] = diff[-1]
    # Direct labels at the right edge, nudged apart where lines end close together.
    placed: list[float] = []
    span = max(abs(v) for v in ends.values())
    for name, v in sorted(ends.items(), key=lambda kv: kv[1]):
        y = v
        for p in placed:
            if abs(y - p) < 0.045 * span:
                y = p + 0.045 * span
        placed.append(y)
        ax.text(bt.data.index[-1] + pd.Timedelta(days=60), y, name, va="center", color=INK)
    first, last = bt.data.index[0], bt.data.index[-1]
    ax.hlines(0, first, last, color=INK_2, linewidth=1)
    top = max(
        max(np.max(np.cumsum(qlike(bt.variance[n].to_numpy(), r2) - bench)) for n in names), 0
    )
    for day, label, align in SHOCKS:
        x = pd.Timestamp(day)
        ax.vlines(
            x,
            -1.2 * span,
            top + 0.07 * span,
            color=AXIS,
            linewidth=0.8,
            linestyle=(0, (2, 3)),
            zorder=0,
        )
        ax.text(x, top + 0.09 * span, label, ha=align, va="bottom", color=INK_2, fontsize=8.5)
    ax.set_ylim(-1.08 * span, top + 0.17 * span)
    ax.text(
        bt.data.index[-1] + pd.Timedelta(days=60), 0, "EWMA (RiskMetrics)", va="center", color=INK_2
    )
    ax.set_xlim(first, last + pd.Timedelta(days=1500))
    ax.set_xticks(pd.date_range("2004", "2018", freq="2YS"))
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.spines["bottom"].set_bounds(
        matplotlib.dates.date2num(first), matplotlib.dates.date2num(last)
    )
    ax.set_ylabel("cumulative QLIKE difference")
    ax.set_title("Where the forecasting gains come from")
    subtitle(ax, "loss of each model minus RiskMetrics, summed over time. Lower is better.")
    fig.savefig(path)
    plt.close(fig)


def plot_var(table: pd.DataFrame, n: int, path: Path) -> None:
    from scipy import stats

    rates = table["hits 1%"].str.extract(r"\(([\d.]+)%\)")[0].astype(float)
    order = rates.sort_values(ascending=False).index
    lo, hi = (100 * stats.binom.ppf(q, n, 0.01) / n for q in (0.025, 0.975))
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y = np.arange(len(order))
    ax.axvspan(lo, hi, color=GRID, zorder=0)
    ax.axvline(1.0, color=INK_2, linewidth=1, zorder=1)
    ax.text(1.0, len(order) - 0.25, "target 1%", ha="center", color=INK_2, fontsize=9)
    ax.hlines(y, 1.0, rates[order], color=AXIS, linewidth=1, zorder=1)
    ax.scatter(rates[order], y, s=60, color=INK_2, edgecolor=SURFACE, linewidth=2, zorder=3)
    for yi, name in zip(y, order, strict=True):
        ax.text(rates[name] + 0.06, yi, f"{rates[name]:.2f}%", va="center", color=INK, fontsize=9)
    ax.set_yticks(y, order)
    ax.set_xlim(0.5, rates.max() + 0.45)
    ax.set_ylim(-0.6, len(order) + 0.1)
    ax.grid(axis="y", visible=False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.set_title("1% value-at-risk: how often the loss was worse")
    subtitle(ax, f"{n:,} sessions, 2004-2018. Shaded: 95% range for a correct model.")
    fig.savefig(path)
    plt.close(fig)


# -- Main -------------------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args()
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ohlc = load_sp500()
    frame = model_frame(ohlc)
    stale = stale_open_share(ohlc)
    scale = float((frame["ret"] ** 2).sum() / frame["rv"].sum())

    sim = estimator_study()
    plot_estimators(sim, out / "estimators.png")

    fits, params = in_sample(frame)
    plot_news_impact(fits, out / "news_impact.png")

    bt = rolling_origin(frame, MODELS + VAR_EXTRA, start=START, refit_every=REFIT)
    res = evaluate(bt, frame, scale)
    plot_hero(bt, scale, out / "hero.png")
    plot_losses(bt, out / "losses.png")
    plot_var(res["var"], len(bt.data), out / "var.png")

    gjr = fits["GJR-GARCH(1,1)-t"]
    lines = [
        "# Results",
        "",
        "Generated by `python scripts/run_study.py`. Do not edit by hand.",
        "",
        "## Data",
        "",
        f"- S&P 500 daily OHLC, {ohlc.index[0].date()} to {ohlc.index[-1].date()} "
        f"({len(ohlc):,} sessions, {len(frame):,} returns).",
        f"- Opens equal to the previous close: {100 * stale.loc[1999:2005].mean():.0f}% of "
        f"sessions in 1999-2005, {100 * stale.loc[2014:2018].mean():.1f}% in 2014-2018.",
        f"- Close-to-close variance per unit of Parkinson range variance: {scale:.3f}. The range "
        f"misses {100 * (1 - 1 / scale):.0f}% of close-to-close variance (overnight gaps and "
        "discrete monitoring).",
        f"- Out of sample: {bt.data.index[0].date()} to {bt.data.index[-1].date()}, "
        f"{len(bt.data):,} sessions, {len(bt.refits)} refits (every {REFIT} sessions, "
        "expanding window).",
        "",
        "## Estimators on simulated prices",
        "",
        md_table(
            sim,
            {
                "bias_clean": "+.1%",
                "efficiency_clean": ".2f",
                "bias_gap_drift": "+.1%",
                "efficiency_gap_drift": ".2f",
            },
            index="estimator",
        ),
        "",
        "## In-sample estimates, 1999-2018",
        "",
        md_table(
            params.set_index(params["model"] + ": " + params["parameter"]).drop(
                columns=["model", "parameter"]
            ),
            {"estimate": ".5f", "robust s.e.": ".5f", "arch estimate": ".5f"},
            index="model: parameter",
        ),
        "",
        f"GJR-GARCH-t persistence {gjr.persistence:.4f}, half-life {gjr.half_life:.0f} sessions, "
        f"long-run volatility {np.sqrt(252 * gjr.unconditional_variance):.1f}% a year.",
        "",
    ]
    fmt = {
        "qlike": ".4f",
        "qlike_dm": ".2f",
        "qlike_p": ".4f",
        "mse": ".3f",
        "mse_dm": ".2f",
        "mse_p": ".4f",
    }
    for label, title in (("r2", "squared returns"), ("range", "rescaled range")):
        mcs = res[f"mcs_{label}"]
        table = res[f"loss_{label}"].copy()
        table["MCS p"] = mcs.pvalues
        lines += [
            f"## Out-of-sample losses, proxy: {title}",
            "",
            "DM: Diebold-Mariano statistic against RiskMetrics (negative = better), with p-value. "
            "MCS p: model confidence set p-value; the 90% set holds models with MCS p >= 0.10.",
            "",
            md_table(table, {**fmt, "MCS p": ".3f"}, index="model"),
            "",
            f"90% model confidence set: {', '.join(mcs.included)}.",
            "",
        ]
    lines += [
        "## Where GJR-GARCH-t beats RiskMetrics",
        "",
        f"The 20 sessions below account for {100 * res['gain_share_top20']:.0f}% of the total "
        f"QLIKE difference over {len(bt.data):,} sessions (squared-return proxy).",
        "",
        md_table(res["gain_days"], {"return %": "+.2f", "QLIKE difference": ".1f"}, index="date"),
        "",
        "## Notes",
        "",
        *[f"- {note}" for note in res["notes"]],
        "",
        "## Mincer-Zarnowitz regressions (squared returns on forecasts)",
        "",
        md_table(
            res["mz"],
            {"intercept": ".3f", "slope": ".3f", "R²": ".3f", "p (0, 1)": ".4f"},
            index="model",
        ),
        "",
        "## Value-at-risk backtests",
        "",
        md_table(res["var"], {c: ".4f" for c in res["var"].columns if " p " in c}, index="model"),
        "",
    ]
    (out / "results.md").write_text("\n".join(lines))
    print(f"wrote {out} in {time.perf_counter() - t0:.0f}s")


if __name__ == "__main__":
    main()
