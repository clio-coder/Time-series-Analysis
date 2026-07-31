# 1. Foundations

## 1.1 Why time series breaks the CS229 setup

Almost everything in CS229's supervised learning story assumes training
examples are **i.i.d.** draws from some distribution. A time series
$y_1, y_2, \dots, y_T$ violates this on purpose: the whole point is that
observations are *dependent*, and the dependence structure is the signal.

Consequences we must handle explicitly:

- **Estimation**: sample averages still work, but their variance depends on
  the correlation structure (effective sample size < $T$).
- **Validation**: random train/test splits leak the future into the past.
  Cross-validation must respect time order (note 5).
- **Modeling**: the object we model is the *joint* distribution of the
  process, usually via its conditional
  $p(y_t \mid y_{t-1}, y_{t-2}, \dots)$.

## 1.2 Stochastic processes and stationarity

A time series model treats $(y_t)$ as one realization of a stochastic
process. Since we typically observe a *single* realization, we need an
assumption that lets time averages stand in for ensemble averages.
That assumption is stationarity.

**Strict stationarity**: all finite-dimensional joint distributions are
invariant to time shifts. Too strong to check; we use:

**Weak (covariance) stationarity**:

1. $\mathbb{E}[y_t] = \mu$ for all $t$,
2. $\mathrm{Var}(y_t) = \sigma^2 < \infty$ for all $t$,
3. $\mathrm{Cov}(y_t, y_{t-h}) = \gamma(h)$ depends only on the lag $h$.

$\gamma(\cdot)$ is the **autocovariance function**; normalizing gives the
**autocorrelation function (ACF)** $\rho(h) = \gamma(h)/\gamma(0) \in
[-1, 1]$.

## 1.3 Building blocks

**White noise** $\epsilon_t \sim \mathrm{WN}(0, \sigma^2)$: mean zero,
constant variance, $\gamma(h) = 0$ for $h \ne 0$. The "no structure left"
reference process — a good model's residuals should look like it.

**Random walk** $y_t = y_{t-1} + \epsilon_t$: *not* stationary
($\mathrm{Var}(y_t) = t\sigma^2$ grows), but its first difference
$\Delta y_t = \epsilon_t$ is. Differencing is the standard trick for
converting a "unit-root" nonstationary series into a stationary one (the
"I" in ARIMA).

**Trend/seasonality**: deterministic components $y_t = m_t + s_t + x_t$ are
removed by regression or differencing before modeling the stochastic part
$x_t$.

## 1.4 The sample ACF and its use

Given data $y_1, \dots, y_T$, estimate

$$\hat\gamma(h) = \frac{1}{T} \sum_{t=1}^{T-h} (y_t - \bar y)(y_{t+h} -
\bar y), \qquad \hat\rho(h) = \hat\gamma(h) / \hat\gamma(0).$$

(The $1/T$ normalization — not $1/(T-h)$ — keeps the estimated
autocovariance sequence positive semidefinite.)

**White-noise bands**: for i.i.d. data, $\hat\rho(h) \approx
\mathcal N(0, 1/T)$ for $h \ne 0$, so values outside $\pm 1.96/\sqrt{T}$
are evidence of real correlation at that lag. This is the basic residual
diagnostic: after fitting a model, the residual ACF should stay inside the
bands.

Reading ACFs:

| Process | ACF signature |
|---|---|
| White noise | ≈ 0 at all lags ≥ 1 |
| AR(1), $\phi > 0$ | geometric decay $\phi^h$ |
| MA(q) | cuts off to 0 after lag $q$ |
| Random walk / trend | very slow, near-linear decay |

## 1.5 Ergodicity (why one realization is enough)

For stationary processes with $\gamma(h) \to 0$ fast enough,
$\bar y \to \mu$ and $\hat\gamma(h) \to \gamma(h)$ as $T \to \infty$
(law of large numbers for dependent data). This is what licenses everything
downstream: we estimate population moments of the process from a single
observed path.
