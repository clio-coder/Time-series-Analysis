# 1. Foundations: Stationarity and Autocorrelation

## Stochastic processes

A time series $y_1, y_2, \ldots, y_T$ is one realization of a stochastic
process $\{Y_t\}$. This breaks the central assumption behind most of CS229:
the observations are **not i.i.d.** — each $Y_t$ depends on its past.
Everything in this repo is about doing statistics anyway.

## Stationarity

$\{Y_t\}$ is **(weakly) stationary** if its first two moments are
time-invariant:

- $\mathbb{E}[Y_t] = \mu$ for all $t$
- $\mathrm{Cov}(Y_t, Y_{t-k}) = \gamma_k$ depends only on the lag $k$

Why it matters: with one realization, we can only estimate quantities that
are stable across time — stationarity is what lets time-averages stand in
for ensemble-averages (ergodicity). Trends, seasonality, and variance
growth all violate it; chapter 2 covers the standard fixes (differencing,
detrending, log transforms).

**Strict stationarity** (all finite-dimensional distributions
time-invariant) implies weak stationarity when second moments exist; for
Gaussian processes the two coincide, because a Gaussian process is fully
determined by its first two moments.

## White noise

The elementary building block: $\varepsilon_t$ with
$\mathbb{E}[\varepsilon_t] = 0$, $\mathrm{Var}(\varepsilon_t) = \sigma^2$,
and $\gamma_k = 0$ for $k \ne 0$. White noise is what a *correct* model's
residuals should look like — "no structure left to extract." Model
diagnostics in this repo always end with "are the residuals white?"

## Autocorrelation function (ACF)

$$
\rho_k = \frac{\gamma_k}{\gamma_0}, \qquad
\hat{\rho}_k = \frac{\sum_{t=k+1}^{T} (y_t - \bar{y})(y_{t-k} - \bar{y})}{\sum_{t=1}^{T} (y_t - \bar{y})^2}
$$

Note the estimator divides by the *same* $\gamma_0$ sum (with $T$ terms)
for every lag — this biases $\hat\rho_k$ toward zero slightly but
guarantees a positive-semidefinite autocovariance sequence.

**Significance bands**: for white noise, $\hat{\rho}_k \approx
\mathcal{N}(0, 1/T)$, so spikes outside $\pm 1.96/\sqrt{T}$ are evidence of
real correlation at that lag. Expect ~5% false positives across a long ACF
plot — one marginal spike at lag 17 means nothing.

## Partial autocorrelation function (PACF)

The PACF at lag $k$, $\phi_{kk}$, is the correlation between $Y_t$ and
$Y_{t-k}$ **after regressing away** lags $1, \ldots, k-1$ — concretely,
it is the last coefficient when you fit an AR($k$) model. This is CS229's
"effect of a feature holding others fixed" interpretation of regression
coefficients, applied to lags.

The classic identification table (derived in chapter 2):

| | ACF | PACF |
|---|---|---|
| AR($p$) | decays gradually (geometric/oscillating) | **cuts off after lag $p$** |
| MA($q$) | **cuts off after lag $q$** | decays gradually |
| ARMA | decays | decays |

## Code: `src/acf.py`

Implements `acf()` and `pacf()` (via successive AR fits) from scratch and
prints them for simulated white noise, AR(2), and MA(2) processes — the
cut-off patterns in the table are visible directly in the numbers, and the
white-noise ACF stays inside the $\pm 1.96/\sqrt{T}$ band.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 1–3.
