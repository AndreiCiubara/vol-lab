# vol-lab

[![CI](https://github.com/AndreiCiubara/vol-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreiCiubara/vol-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-0B1B3F)
![License](https://img.shields.io/badge/license-MIT-0B1B3F)

Volatility estimation and forecasting built from the equations up. It includes five
range-based estimators, **RiskMetrics**, **GARCH** and **GJR-GARCH** by maximum likelihood,
**HAR** models of realized variance, and **filtered historical simulation**. Each is checked
against the `arch` package or a closed form. They are then compared out of sample on 15
years of the S&P 500, with the tests a risk team would use: QLIKE, Diebold-Mariano, the
model confidence set, Mincer-Zarnowitz, and the Kupiec and Christoffersen VaR backtests.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/assets/hero-dark.svg">
  <img alt="A sweep through 2004-2018 draws the GJR-GARCH-t volatility forecast against realised volatility and the daily returns against the 1% value-at-risk, marking the 53 breaches; seven models are then ranked by QLIKE loss, with GJR-GARCH-t, log-HAR and HAR in the 90% model confidence set" src="docs/assets/hero-light.svg" width="100%">
</picture>

## Results

S&P 500 daily prices, January 1999 to December 2018. From January 2004, every 21 sessions
each model is refitted on all the data before that date. It then forecasts each of the next
21 sessions one day ahead, with its parameters held fixed. That gives 3,775 out-of-sample
forecasts per model and 180 refits. Returns are in percent, with a zero conditional mean.

| Model | QLIKE | DM vs RiskMetrics | In the 90% MCS | 1% VaR hits | 5% VaR hits |
|---|---:|---:|:---:|---:|---:|
| GJR-GARCH(1,1), Student-t | **0.700** | -4.83 | yes (p = 1.00) | 1.40% | 5.40% |
| log-HAR on daily range | 0.704 | -4.28 | yes (p = 0.72) | 2.30% | 6.04% |
| HAR on daily range | 0.708 | -3.23 | yes (p = 0.66) | 1.88% | 5.06% |
| GARCH(1,1), normal | 0.748 | -2.12 | no | 1.83% | 4.85% |
| GARCH(1,1), Student-t | 0.749 | -2.38 | no | 1.56% | 5.06% |
| EWMA, λ = 0.94 (RiskMetrics) | 0.776 | | no | 2.36% | 5.80% |
| Rolling 63-day window | 0.849 | +3.55 | no | 2.44% | 5.99% |

QLIKE is scored against squared returns; lower is better. DM is the Diebold-Mariano
statistic with a Newey-West variance (negative means better than RiskMetrics). The model
confidence set (MCS) holds the best model with 90% probability. Scored against the rescaled
range instead, the top three and the confidence set are the same. Full tables, including MSE,
Mincer-Zarnowitz and every VaR test, are in [docs/results.md](docs/results.md).

**What the numbers say**

- **Asymmetry is the largest single gain.** GJR-GARCH-t has the lowest loss under both
  proxies, and only the two HAR models stay with it in the confidence set; every other
  model is rejected at p ≤ 0.001. Fitted on the full sample, positive returns have no
  effect on tomorrow's variance (α = 0.000), while negative ones carry all of it
  (γ = 0.190, t = 8.3). A -2% day lifts next-day volatility from 21% to 25% a year, and a
  +2% day leaves it unchanged.
- **Range data buys what asymmetry buys.** HAR has no leverage term, but it reads the
  daily high-low range, which is about five times more informative than a squared return.
  That is enough to put it in the same confidence set.
- **The gains come from a few days.** 60% of GJR-GARCH's QLIKE advantage over RiskMetrics
  comes from 20 of the 3,775 sessions. Most are sharp moves that arrive while the forecast
  is low, such as the sell-offs of 27 Feb 2007, Aug 2015, and Feb and Oct 2018.
  RiskMetrics has no mean reversion, so in calm markets its forecast falls as low as 4.6% a
  year. On 10 Oct 2018 it forecast 6.3% before a -3.3% day; GJR-GARCH said 9.1%, HAR 11.6%.
- **MSE cannot separate the models.** Against squared returns, no model beats RiskMetrics
  on MSE at the 5% level, because a handful of extreme days dominate squared errors. QLIKE
  separates them clearly. Both rank forecasts correctly under a noisy proxy (Patton 2011),
  but QLIKE has far more power here.
- **A 1% VaR is hard to get right.** Every model breaches it too often. The best is
  GJR-GARCH-t at 1.40% (53 hits against 38 expected), and Kupiec still rejects it
  (p = 0.019). The misses are spread over the years rather than bunched in 2008. Out of
  sample, returns divided by their forecast volatility have a 1% quantile of -2.64, while
  the fitted Student-t says -2.45 on average. Filtered historical simulation uses the
  empirical tail instead. It brings RiskMetrics from 2.36% to 1.72% but not GJR-GARCH
  (1.43%), because the early training residuals had a thinner left tail still (-2.33 in
  1999-2003). At 5%, the GARCH models and HAR all pass. At 1%, hits do not cluster for any
  model but the rolling window (Christoffersen p > 0.05).

![Cumulative QLIKE difference against RiskMetrics](docs/losses.png)

### Asymmetry in one picture

![News impact curves](docs/news_impact.png)

GJR-GARCH(1,1)-t on 1999-2018: ω = 0.0150, α = 0.000, γ = 0.190, β = 0.897, ν = 7.9.
Persistence is 0.992, so a variance shock has a half-life of 90 sessions, and long-run
volatility is 22.2% a year. The estimates, robust standard errors and log-likelihoods
agree with `arch` ([results](docs/results.md#in-sample-estimates-1999-2018)).

### Value-at-risk coverage

![1% value-at-risk hit rates](docs/var.png)

A correct 1% VaR model would land in the shaded band 95% of the time. "+ FHS" keeps the
model's volatility forecast and swaps its assumed distribution for the empirical
distribution of its training residuals.

### How the volatility estimators compare

![Efficiency and bias of range estimators on simulated prices](docs/estimators.png)

These are Monte Carlo results on prices whose variance is known: 6,000 days of one-minute
steps, scored over 21-day windows.

- **Range estimators are 5.7 to 8.2 times as efficient as close-to-close.** Garman-Klass is
  the most efficient on clean paths (8.2x), with Yang-Zhang next (7.9x).
- **Only Yang-Zhang survives overnight gaps and drift.** When 20% of the variance arrives
  overnight, Parkinson, Garman-Klass and Rogers-Satchell miss it and come out 16-28% low.
- **Every range estimator is biased low, even with one-minute bars (6-9%).** The recorded high and
  low miss the true extremes between prints. This is why the HAR models rescale the range
  inside each fit.

## Engineering notes

- **The GARCH recursion runs as a linear filter.** Once the data are fixed,
  `σ²[t] = x[t] + β σ²[t-1]`, where `x` depends only on past returns. One
  `scipy.signal.lfilter` call evaluates the likelihood of 5,030 returns in 87 µs, 86 times
  faster than a Python loop. A fit takes 20-50 ms, and the whole study, with over 700 GARCH
  fits, runs in under 20 seconds.
- **One contract for every model.** `model.fit(train)` returns a predictor whose
  `one_step(frame)` gives the variance of `ret[t]` from rows before `t`. The backtester
  depends only on that contract. A test multiplies future returns by 3 and checks that no
  earlier forecast moves, for every model.
- **Checked against a reference.** Likelihoods match `arch` to 1e-6 at the same
  parameters, and fitted estimates and robust standard errors agree with it on the S&P 500.
  EWMA matches `arch` to 1e-10, the model confidence set selects the same models as
  `arch.bootstrap.MCS`, and h-step GARCH forecasts match its analytic ones.
- **The data were audited first.** Before 2006, 96% of the recorded S&P 500 opens equal
  the previous close, which makes every open-based estimator wrong for those years. The
  study therefore uses Parkinson's range, which needs only the high and the low, and
  rescales it in each fit. The range misses 31% of close-to-close variance.

| Module | What it does | How it is tested |
|---|---|---|
| [`estimators.py`](src/vol_lab/estimators.py) | Close-to-close, **Parkinson**, **Garman-Klass**, **Rogers-Satchell**, **Yang-Zhang** | Unbiased in the continuous limit on simulated paths; efficiency against close-to-close; Rogers-Satchell is drift free; Yang-Zhang covers overnight gaps; a hand-computed session |
| [`models/garch.py`](src/vol_lab/models/garch.py) | **GARCH(1,1)** and **GJR-GARCH(1,1)** with normal or Student-t innovations. Maximum likelihood (SLSQP) under the stationarity constraint, robust sandwich errors, h-step forecasts, news impact | Likelihood, estimates, standard errors and forecasts match `arch`; simulated parameters recovered within 3 standard errors |
| [`models/har.py`](src/vol_lab/models/har.py) | **HAR** and **log-HAR** (Corsi 2009) on range variance, rescaled to close-to-close in each fit | Recovers a simulated cascade; feature alignment; log forecasts are bias corrected |
| [`models/baselines.py`](src/vol_lab/models/baselines.py) | **RiskMetrics EWMA**, rolling window | Equals a loop and `arch`'s EWMA to 1e-10 |
| [`models/fhs.py`](src/vol_lab/models/fhs.py) | **Filtered historical simulation** for value-at-risk, around any model | Quantile is the empirical quantile of training residuals |
| [`backtest.py`](src/vol_lab/backtest.py) | **Rolling-origin** engine: expanding or rolling windows, refit schedule, VaR and hits | Equals a manual refit; future data cannot change past forecasts |
| [`evaluation.py`](src/vol_lab/evaluation.py) | **QLIKE**, MSE, **Diebold-Mariano** (Newey-West), **Mincer-Zarnowitz** (HAC Wald test), **model confidence set** (stationary bootstrap) | DM has a 5% size under the null; long-run variance of an AR(1) is right; MCS agrees with `arch` |
| [`risk.py`](src/vol_lab/risk.py) | **Kupiec**, **Christoffersen** and conditional coverage tests | Hand-computed likelihood ratios |
| [`simulate.py`](src/vol_lab/simulate.py) | OHLC prices with known variance, discrete monitoring, gaps and drift; GJR-GARCH-t paths | Used by the tests and the estimator study |

There are 62 tests. CI runs them with ruff on Python 3.10, 3.12 and 3.13, then reruns the
whole study.

## Quickstart

```bash
git clone https://github.com/AndreiCiubara/vol-lab.git
cd vol-lab
pip install -e ".[dev]"
pytest
python scripts/run_study.py        # rewrites docs/results.md and the figures
python scripts/render_hero.py      # rewrites the animated figure at the top of this page
```

```python
import pandas as pd

from vol_lab import EWMA, HAR, Garch, load_sp500, model_confidence_set, model_frame, qlike
from vol_lab import rolling_origin

frame = model_frame(load_sp500())            # ret (%) and rv (Parkinson range variance, %²)

fit = Garch(asymmetric=True, dist="t").fit(frame, std_errors=True)
print(fit.summary())                         # omega, alpha, gamma, beta, nu with robust s.e.
print(fit.forecast(frame, horizon=10))       # variance for the next 10 sessions

bt = rolling_origin(frame, [EWMA(), Garch(asymmetric=True, dist="t"), HAR()], start="2004-01-01")
proxy = bt.data["ret"] ** 2
losses = pd.DataFrame({m: qlike(bt.variance[m], proxy) for m in bt.models})
print(model_confidence_set(losses).included)  # ['GJR-GARCH(1,1)-t', 'HAR']
```

## Data

The data are S&P 500 daily open, high, low and close, 4 January 1999 to 31 December 2018
(5,031 sessions). They are the copy distributed with the `arch` package, so the study runs
offline and reproduces exactly. `arch` is a runtime dependency only for this dataset; every
model is implemented here.

## Limitations

- **Daily range, not intraday realized variance.** HAR is usually fitted to 5-minute
  realized variance, and with it HAR typically beats GARCH outright. Here it ties with
  GJR-GARCH on daily data.
- **Symmetric innovations.** Normal and Student-t only. A skewed t (Hansen 1994) is the
  natural next step for the 1% VaR.
- **One index, one horizon.** These are one-day forecasts for the S&P 500. Multi-step
  forecasts are implemented but not evaluated.
- **Parameter uncertainty is ignored.** VaR uses point estimates refitted monthly.
- **The sample ends in 2018,** the last year in the bundled data.

## References

- Engle (1982). Autoregressive Conditional Heteroscedasticity. *Econometrica*.
- Bollerslev (1986). Generalized Autoregressive Conditional Heteroskedasticity. *Journal of Econometrics*.
- Glosten, Jagannathan & Runkle (1993). On the Relation between the Expected Value and the Volatility of the Nominal Excess Return on Stocks. *Journal of Finance*.
- Bollerslev & Wooldridge (1992). Quasi-Maximum Likelihood Estimation and Inference in Dynamic Models with Time-Varying Covariances. *Econometric Reviews*.
- Engle & Ng (1993). Measuring and Testing the Impact of News on Volatility. *Journal of Finance*.
- J.P. Morgan/Reuters (1996). *RiskMetrics Technical Document*.
- Corsi (2009). A Simple Approximate Long-Memory Model of Realized Volatility. *Journal of Financial Econometrics*.
- Hansen & Lunde (2005). A Realized Variance for the Whole Day Based on Intermittent High-Frequency Data. *Journal of Financial Econometrics*.
- Parkinson (1980); Garman & Klass (1980); Rogers & Satchell (1991); Yang & Zhang (2000). Range-based variance estimators.
- Barone-Adesi, Giannopoulos & Vosper (1999). VaR without Correlations for Portfolios of Derivative Securities. *Journal of Futures Markets*.
- Diebold & Mariano (1995). Comparing Predictive Accuracy. *Journal of Business & Economic Statistics*.
- Patton (2011). Volatility Forecast Comparison Using Imperfect Volatility Proxies. *Journal of Econometrics*.
- Hansen, Lunde & Nason (2011). The Model Confidence Set. *Econometrica*.
- Politis & Romano (1994). The Stationary Bootstrap. *Journal of the American Statistical Association*.
- Kupiec (1995). Techniques for Verifying the Accuracy of Risk Measurement Models. *Journal of Derivatives*.
- Christoffersen (1998). Evaluating Interval Forecasts. *International Economic Review*.

## License

MIT
