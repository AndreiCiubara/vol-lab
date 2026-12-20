"""Render the animated README hero, docs/assets/hero-{light,dark}.svg, from the real backtest.

python scripts/render_hero.py

The left panel replays the out-of-sample run: a sweep moves through 2004-2018 and reveals
the GJR-GARCH-t volatility forecast against realised volatility, then the daily returns
against the 1% value-at-risk, with each breach appearing as the sweep reaches it. The right
panel ranks the seven models by QLIKE loss and marks the 90% model confidence set.

Animation is CSS keyframes only, which GitHub plays inside <img>; reduced-motion users see
the final frame.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_study import BENCH, MODELS, REFIT, START

from vol_lab.backtest import rolling_origin
from vol_lab.data import load_sp500, model_frame
from vol_lab.evaluation import model_confidence_set, qlike
from vol_lab.models import Garch
from vol_lab.risk import var_test

OUT = Path(__file__).resolve().parents[1] / "docs" / "assets"
HERO = "GJR-GARCH(1,1)-t"
SHORT = {
    "GJR-GARCH(1,1)-t": "GJR-GARCH-t",
    "HAR": "HAR",
    "log-HAR": "log-HAR",
    "GARCH(1,1)": "GARCH",
    "GARCH(1,1)-t": "GARCH-t",
    BENCH: "RiskMetrics",
    "Rolling 63d": "Rolling 63d",
}
EVENTS = [
    ("2008-10-15", "Oct 2008"),
    ("2011-08-08", "Aug 2011"),
    ("2015-08-24", "Aug 2015"),
    ("2018-02-05", "Feb 2018"),
]


@dataclass(frozen=True)
class Theme:
    surface: str
    border: str
    ink: str
    ink2: str
    grid: str
    spike: str
    realised: str
    models: dict[str, str]


THEMES = {
    "light": Theme(
        surface="#ffffff",
        border="#d1d9e0",
        ink="#1f2328",
        ink2="#59636e",
        grid="#e6eaef",
        spike="#b7bfc8",
        realised="#9aa4ae",
        models={
            "GJR-GARCH(1,1)-t": "#257de0",
            "HAR": "#f47230",
            "log-HAR": "#00b894",
            "GARCH(1,1)": "#f2a600",
            "GARCH(1,1)-t": "#ee7fac",
            BENCH: "#59636e",
            "Rolling 63d": "#9aa4ae",
        },
    ),
    "dark": Theme(
        surface="#0d1117",
        border="#3d444d",
        ink="#f0f6fc",
        ink2="#9198a1",
        grid="#21262d",
        spike="#3d444d",
        realised="#656c76",
        models={
            "GJR-GARCH(1,1)-t": "#338ced",
            "HAR": "#e76624",
            "log-HAR": "#00a888",
            "GARCH(1,1)": "#d28e05",
            "GARCH(1,1)-t": "#e24d8b",
            BENCH: "#9198a1",
            "Rolling 63d": "#656c76",
        },
    ),
}


def f1(x: float) -> str:
    return f"{x:.1f}".rstrip("0").rstrip(".")


def s(t: float) -> str:
    return f"{t:.2f}s"


# --- Data ----------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Study:
    dates: pd.DatetimeIndex
    ret: np.ndarray
    realised: np.ndarray  # annualised, 5-day range estimate
    forecast: np.ndarray  # annualised one-day-ahead GJR-GARCH-t forecast
    var1: np.ndarray  # 1% value-at-risk, a positive loss in %
    hits: np.ndarray  # bool
    qlike: pd.Series  # mean QLIKE by model, ascending
    mcs: list[str]
    hit_rate: float
    kupiec_p: float
    gain_top20: float
    half_life: float  # sessions, GJR-GARCH-t fitted on 1999-2018
    long_run: float  # annualised volatility, same fit


def run() -> Study:
    frame = model_frame(load_sp500())
    scale = float((frame["ret"] ** 2).sum() / frame["rv"].sum())
    bt = rolling_origin(frame, MODELS, start=START, refit_every=REFIT)
    r2 = (bt.data["ret"] ** 2).to_numpy()
    losses = pd.DataFrame({m: qlike(bt.variance[m].to_numpy(), r2) for m in bt.models})
    mcs = model_confidence_set(losses, alpha=0.10, reps=2000, seed=0)
    hits = bt.hits(0.01)[HERO].to_numpy()
    test = var_test(hits, 0.01)
    gain = losses[HERO] - losses[BENCH]
    rv = (scale * bt.data["rv"]).rolling(5, min_periods=1).mean()
    fit = Garch(asymmetric=True, dist="t").fit(frame)
    return Study(
        dates=bt.data.index,
        ret=bt.data["ret"].to_numpy(),
        realised=np.sqrt(252 * rv.to_numpy()),
        forecast=np.sqrt(252 * bt.variance[HERO].to_numpy()),
        var1=bt.var[0.01][HERO].to_numpy(),
        hits=hits.astype(bool),
        qlike=losses.mean().sort_values(),
        mcs=mcs.included,
        hit_rate=test.rate,
        kupiec_p=test.p_pof,
        gain_top20=float(gain.nsmallest(20).sum() / gain.sum()),
        half_life=fit.half_life,
        long_run=float(np.sqrt(252 * fit.unconditional_variance)),
    )


# --- Layout --------------------------------------------------------------------------------------

W, H = 1040, 532
X0, X1 = 70, 668  # plot area of the left panel
VOL_Y0, VOL_Y1 = 84, 236  # top chart (log volatility)
RET_Y0, RET_Y1 = 300, 470  # bottom chart (returns)
VOL_LO, VOL_HI = 3.5, 140.0
RET_LO, RET_HI = -11.0, 11.0
RX0, RX1 = 724, 1012  # right panel
SWEEP_START, SWEEP = 0.6, 6.0
DONE = SWEEP_START + SWEEP


def build(study: Study, theme: Theme) -> str:
    n = len(study.dates)
    cols = X1 - X0
    col = np.minimum((np.arange(n) * cols) // n, cols - 1)

    def xd(i: float) -> float:
        return X0 + (i + 0.5) * cols / n

    def yv(v: float) -> float:
        v = min(max(v, VOL_LO), VOL_HI)
        frac = (math.log(v) - math.log(VOL_LO)) / (math.log(VOL_HI) - math.log(VOL_LO))
        return VOL_Y1 - frac * (VOL_Y1 - VOL_Y0)

    def yr(r: float) -> float:
        r = min(max(r, RET_LO), RET_HI)
        return RET_Y1 - (r - RET_LO) / (RET_HI - RET_LO) * (RET_Y1 - RET_Y0)

    def at(x: float) -> float:
        """When the sweep reaches x."""
        return SWEEP_START + SWEEP * (x - X0) / (X1 - X0)

    def per_column(values: np.ndarray, how: str) -> np.ndarray:
        out = np.empty(cols)
        for c in range(cols):
            v = values[col == c]
            out[c] = getattr(np, how)(v)
        return out

    def line(values: np.ndarray, y) -> str:
        pts = [f"{X0 + c + 0.5:.1f} {y(v):.1f}" for c, v in enumerate(values)]
        return "M" + " L".join(pts)

    realised = per_column(study.realised, "mean")
    forecast = per_column(study.forecast, "mean")
    lo = per_column(np.minimum(study.ret, 0), "min")
    hi = per_column(np.maximum(study.ret, 0), "max")
    var_line = per_column(-study.var1, "mean")
    blue = theme.models[HERO]
    years = pd.DatetimeIndex(study.dates)

    out: list[str] = []
    out.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" '
        f'role="img" aria-labelledby="title desc">'
        f'<title id="title">vol-lab: S&amp;P 500 volatility forecast out of sample, 2004 to 2018</title>'
        f'<desc id="desc">A sweep runs through {n:,} trading days. Above, the one-day-ahead '
        f"GJR-GARCH-t volatility forecast follows realised volatility; below, daily returns sit "
        f"inside the 1% value-at-risk, with {int(study.hits.sum())} breaches marked. On the right, "
        f"seven models ranked by QLIKE loss; GJR-GARCH-t, log-HAR and HAR form the 90% model "
        f"confidence set.</desc>"
    )
    out.append(f"""<style>
svg{{font-family:system-ui,-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}}
.mono{{font-family:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace}}
.fx{{transform-box:fill-box;transform-origin:center}}
.on{{animation:on .5s ease both}}
.pop{{animation:pop .4s cubic-bezier(.2,.9,.3,1.4) both}}
.draw{{stroke-dasharray:1 1;animation:draw .9s ease-out both}}
.curtain{{transform-box:fill-box;transform-origin:right center;transform:scaleX(0);animation:sweep {s(SWEEP)} linear {s(SWEEP_START)} both}}
.head{{opacity:0;animation:head {s(SWEEP)} linear {s(SWEEP_START)} both}}
.live{{opacity:0;animation:live 2.4s ease-out {s(DONE + 0.4)} infinite}}
@keyframes on{{from{{opacity:0}}}}
@keyframes pop{{from{{opacity:0;transform:scale(0)}}}}
@keyframes draw{{from{{stroke-dashoffset:1}}}}
@keyframes sweep{{from{{transform:scaleX(1)}}to{{transform:scaleX(0)}}}}
@keyframes head{{0%{{opacity:1;transform:translateX(0)}}98%{{opacity:1}}100%{{opacity:0;transform:translateX({X1 - X0}px)}}}}
@keyframes live{{0%{{opacity:.7;transform:scale(.4)}}100%{{opacity:0;transform:scale(2.6)}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style>""")
    out.append(
        f'<rect x=".5" y=".5" width="{W - 1}" height="{H - 1}" rx="12" fill="{theme.surface}" '
        f'stroke="{theme.border}"/>'
    )
    out.append(
        f'<g class="mono" font-size="12" fill="{theme.ink2}">'
        f'<text x="{X0 - 42}" y="36">S&amp;P 500 · {years[0].year}–{years[-1].year} · {n:,} '
        f"sessions out of sample · refitted monthly</text>"
        f'<text x="{RX0}" y="36">forecast loss, QLIKE</text></g>'
    )

    # Gridlines and axis labels: present from the start, the data arrive under them.
    grid: list[str] = []
    labels: list[str] = []
    for v in (5, 10, 20, 40, 80):
        y = yv(v)
        grid.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}"/>')
        labels.append(f'<text x="{X0 - 8}" y="{y + 4:.1f}" text-anchor="end">{v}%</text>')
    for r in (-8, -4, 0, 4, 8):
        y = yr(r)
        if r:
            grid.append(f'<line x1="{X0}" y1="{y:.1f}" x2="{X1}" y2="{y:.1f}"/>')
        text = "0%" if r == 0 else f"{r:+d}%"
        labels.append(f'<text x="{X0 - 8}" y="{y + 4:.1f}" text-anchor="end">{text}</text>')
    for year in range(years[0].year, years[-1].year + 2, 2):
        i = int(years.searchsorted(pd.Timestamp(f"{year}-01-01")))
        if i >= n:
            continue
        x = xd(i)
        labels.append(f'<text x="{x:.1f}" y="{RET_Y1 + 22}" text-anchor="middle">{year}</text>')
        grid.append(f'<line x1="{x:.1f}" y1="{RET_Y1}" x2="{x:.1f}" y2="{RET_Y1 + 5}"/>')
    out.append(f'<g stroke="{theme.grid}" stroke-width="1">{"".join(grid)}</g>')

    # Data, revealed by the sweep.
    out.append(
        f'<path d="{line(realised, yv)}" fill="none" stroke="{theme.realised}" stroke-width="1.1" '
        f'stroke-linejoin="round"/>'
        f'<path d="{line(forecast, yv)}" fill="none" stroke="{blue}" stroke-width="1.8" '
        f'stroke-linejoin="round"/>'
    )
    spikes = "".join(f"M{X0 + c + 0.5:.1f} {yr(lo[c]):.1f}V{yr(hi[c]):.1f}" for c in range(cols))
    out.append(f'<path d="{spikes}" stroke="{theme.spike}" stroke-width="1"/>')
    out.append(
        f'<path d="{line(var_line, yr)}" fill="none" stroke="{blue}" stroke-width="1.6" '
        f'stroke-linejoin="round"/>'
    )
    out.append(
        f'<rect class="curtain" x="{X0}" y="{VOL_Y0 - 8}" width="{X1 - X0 + 4}" '
        f'height="{RET_Y1 - VOL_Y0 + 16}" fill="{theme.surface}"/>'
    )
    out.append(
        f'<line x1="{X0}" y1="{yr(0):.1f}" x2="{X1}" y2="{yr(0):.1f}" stroke="{theme.realised}" '
        f'stroke-width="1"/>'
    )

    # Breaches: every day the loss went past the 1% value-at-risk.
    dots = []
    for i in np.flatnonzero(study.hits):
        x, y = xd(i), yr(study.ret[i])
        dots.append(
            f'<circle class="pop fx" cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{theme.ink}" '
            f'stroke="{theme.surface}" stroke-width="1.2" style="animation-delay:{s(at(x))}"/>'
        )
    out.append("".join(dots))

    # Events, labelled as the sweep passes.
    for day, label in EVENTS:
        i = int(years.searchsorted(pd.Timestamp(day)))
        x = xd(i)
        peak = float(study.realised[max(0, i - 10) : i + 30].max())
        y = yv(peak) - 8
        out.append(
            f'<text class="on" x="{x:.1f}" y="{max(y, VOL_Y0 - 2):.1f}" font-size="11" '
            f'fill="{theme.ink2}" text-anchor="middle" style="animation-delay:{s(at(x))}">{label}</text>'
        )

    # Sweep head.
    out.append(
        f'<line class="head" x1="{X0}" y1="{VOL_Y0 - 8}" x2="{X0}" y2="{RET_Y1 + 4}" '
        f'stroke="{theme.ink2}" stroke-width="1" stroke-dasharray="2 3"/>'
    )
    # The last forecast keeps a quiet pulse once the run is over.
    lx, ly = X0 + cols - 0.5, yv(forecast[-1])
    out.append(
        f'<circle class="fx live" cx="{lx:.1f}" cy="{ly:.1f}" r="6" fill="none" stroke="{blue}" '
        f'stroke-width="1.4"/>'
        f'<circle class="pop fx" cx="{lx:.1f}" cy="{ly:.1f}" r="3.2" fill="{blue}" '
        f'style="animation-delay:{s(DONE)}"/>'
    )

    out.append(f'<g font-size="11.5" fill="{theme.ink2}">{"".join(labels)}</g>')

    # Chart titles with their keys.
    hits = int(study.hits.sum())
    out.append(
        f'<g font-size="13" fill="{theme.ink}">'
        f'<text x="{X0}" y="{VOL_Y0 - 22}" font-weight="600">Volatility, a year</text>'
        f'<text x="{X0}" y="{RET_Y0 - 22}" font-weight="600">Daily return</text></g>'
    )

    def key(x: float, y: float, color: str, text: str, kind: str = "line") -> str:
        mark = (
            f'<line x1="{x}" y1="{y - 4}" x2="{x + 16}" y2="{y - 4}" stroke="{color}" stroke-width="2"/>'
            if kind == "line"
            else f'<circle cx="{x + 8}" cy="{y - 4}" r="3.4" fill="{color}"/>'
        )
        return f'{mark}<text x="{x + 22}" y="{y}">{text}</text>'

    out.append(
        f'<g font-size="12" fill="{theme.ink2}">'
        + key(X0 + 140, VOL_Y0 - 22, blue, "GJR-GARCH-t forecast, one day ahead")
        + key(X0 + 412, VOL_Y0 - 22, theme.realised, "realised")
        + key(X0 + 100, RET_Y0 - 22, blue, "1% value-at-risk")
        + key(X0 + 238, RET_Y0 - 22, theme.ink, f"loss beyond it: {hits} of {n:,} days", "dot")
        + "</g>"
    )

    # Right panel: models ranked by QLIKE.
    q = study.qlike
    lo_q, hi_q = 0.68, 0.87
    track0, track1 = RX0 + 98, RX1 - 46

    def xq(v: float) -> float:
        return track0 + (v - lo_q) / (hi_q - lo_q) * (track1 - track0)

    row0, row_h = 78, 32
    rows = {m: row0 + k * row_h for k, m in enumerate(q.index)}
    mcs_rows = [rows[m] for m in study.mcs]
    t_rank = DONE + 0.2
    bracket_top, bracket_bot = min(mcs_rows) - 16, max(mcs_rows) + 14
    out.append(
        f'<rect class="on" x="{RX0 - 8}" y="{bracket_top}" width="{RX1 - RX0 + 8}" '
        f'height="{bracket_bot - bracket_top}" rx="8" fill="{blue}" fill-opacity=".07" '
        f'stroke="{blue}" stroke-opacity=".45" style="animation-delay:{s(t_rank + 1.2)}"/>'
    )
    slide: list[str] = []
    for k, m in enumerate(q.index):
        y = rows[m]
        x = xq(float(q[m]))
        c = theme.models[m]
        t = t_rank + 0.12 * k
        dx = track1 + 30 - x
        out.append(
            f'<text class="on" x="{RX0}" y="{y + 4}" font-size="12.5" fill="{theme.ink}" '
            f'style="animation-delay:{s(t)}">{SHORT[m]}</text>'
            f'<line x1="{track0}" y1="{y}" x2="{track1}" y2="{y}" stroke="{theme.grid}" stroke-width="2" '
            f'stroke-linecap="round"/>'
            f'<line class="draw" x1="{track0}" y1="{y}" x2="{x:.1f}" y2="{y}" pathLength="1" stroke="{c}" '
            f'stroke-opacity=".45" stroke-width="2" stroke-linecap="round" style="animation-delay:{s(t)}"/>'
            f'<circle cx="{x:.1f}" cy="{y}" r="5" fill="{c}" stroke="{theme.surface}" stroke-width="1.5" '
            f'style="animation:in{k} .9s cubic-bezier(.2,.8,.2,1) {s(t)} both"/>'
            f'<text class="mono on" x="{RX1}" y="{y + 4}" font-size="11.5" fill="{theme.ink2}" '
            f'text-anchor="end" style="animation-delay:{s(t + 0.6)}">{q[m]:.3f}</text>'
        )
        slide.append(f"@keyframes in{k}{{from{{opacity:0;transform:translateX({dx:.0f}px)}}}}")
    out.append(f"<style>{''.join(slide)}</style>")
    axis_y = row0 + len(q) * row_h - 6
    out.append(
        f'<g font-size="11" fill="{theme.ink2}">'
        f'<text x="{track0}" y="{axis_y}">lower is better</text>'
        f'<text class="on" x="{RX1 - 4}" y="{bracket_top - 6}" text-anchor="end" '
        f'style="animation-delay:{s(t_rank + 1.2)}">90% model confidence set</text></g>'
    )

    # Two facts from the study, in plain words.
    fy = axis_y + 42
    rate = 100 * study.hit_rate
    facts = [
        (
            f"{rate:.2f}%",
            f"of days lost more than the 1% VaR of GJR-GARCH-t (Kupiec p = {study.kupiec_p:.3f})",
        ),
        (f"{100 * study.gain_top20:.0f}%", "of its QLIKE gain over RiskMetrics comes from 20 days"),
        (
            f"{study.half_life:.0f} d",
            f"half-life of a volatility shock; long-run volatility {study.long_run:.1f}% a year",
        ),
    ]
    for k, (big, small) in enumerate(facts):
        y = fy + k * 54
        t = t_rank + 1.8 + 0.3 * k
        words = small.split()
        first, second = [], []
        for w in words:
            (first if len(" ".join([*first, w])) <= 38 and not second else second).append(w)
        out.append(
            f'<g class="on" style="animation-delay:{s(t)}">'
            f'<line x1="{RX0}" y1="{y - 20}" x2="{RX1}" y2="{y - 20}" stroke="{theme.grid}"/>'
            f'<text x="{RX0}" y="{y + 6}" font-size="22" font-weight="650" fill="{theme.ink}">{big}</text>'
            f'<text x="{RX0 + 84}" y="{y - 2}" font-size="11.5" fill="{theme.ink2}">{" ".join(first)}</text>'
            f'<text x="{RX0 + 84}" y="{y + 13}" font-size="11.5" fill="{theme.ink2}">{" ".join(second)}</text></g>'
        )

    out.append(
        f'<text x="{W - 28}" y="{H - 16}" font-size="11" fill="{theme.ink2}" text-anchor="end">'
        f"data: S&amp;P 500 daily OHLC bundled with the arch package</text>"
    )
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> None:
    study = run()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, theme in THEMES.items():
        svg = build(study, theme)
        (OUT / f"hero-{name}.svg").write_text(svg)
        print(f"docs/assets/hero-{name}.svg  {len(svg) / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
