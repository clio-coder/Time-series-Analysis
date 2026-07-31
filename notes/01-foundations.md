# 1. Foundations: Dependence over Time

CS229's supervised-learning theory leans on training examples being **i.i.d.**
Time series is the setting where that assumption fails by construction: the
whole point of the data is that $y_t$ depends on $y_{t-1}, y_{t-2}, \dots$
This note sets up the vocabulary for describing that dependence.

## 1.1 Stochastic processes and stationarity

A time series $\{y_t\}$ is one realization of a stochastic process — a
sequence of random variables. We usually observe a *single* trajectory, so to
estimate anything we need the process to be statistically "the same"
throughout time.

**Strict stationarity**: the joint distribution of
$(y_{t_1}, \dots, y_{t_k})$ is invariant to shifting all indices by $h$. Too
strong to check in practice.

**Weak (covariance) stationarity** — the workhorse assumption:

1. $\mathbb{E}[y_t] = \mu$ for all $t$ (constant mean),
2. $\operatorname{Var}(y_t) = \sigma^2 < \infty$ for all $t$,
3. $\operatorname{Cov}(y_t, y_{t-h}) = \gamma(h)$ depends only on the lag $h$.

The function $\gamma(h)$ is the **autocovariance function**; normalizing gives
the **autocorrelation function (ACF)**

$$
\rho(h) = \frac{\gamma(h)}{\gamma(0)} \in [-1, 1].
$$

Why stationarity matters: it is what lets time averages stand in for ensemble
averages (ergodicity), i.e. lets us learn from one trajectory at all. It plays
the role for time series that i.i.d. plays in CS229's learning theory.

## 1.2 White noise, and two canonical processes

**White noise** $\varepsilon_t \sim \mathcal{WN}(0, \sigma^2)$: mean zero,
constant variance, $\rho(h) = 0$ for all $h \neq 0$. It is the "nothing left
to model" residual target: a good time-series model should leave white
residuals.

**AR(1)**: $y_t = \phi\, y_{t-1} + \varepsilon_t$. For $|\phi| < 1$ it is
stationary with

$$
\gamma(0) = \frac{\sigma^2}{1 - \phi^2}, \qquad \rho(h) = \phi^{|h|},
$$

so the ACF decays geometrically — dependence fades but never vanishes.

**Random walk**: $y_t = y_{t-1} + \varepsilon_t$ (the $\phi = 1$ boundary).
Then $\operatorname{Var}(y_t) = t\sigma^2$ grows without bound —
**not stationary**. Sample ACFs of a random walk hover near 1 for many lags.
The practical fix is **differencing**: $\Delta y_t = y_t - y_{t-1}$ is white
noise, hence stationary. (This is the "I" in ARIMA: model the differenced
series, then integrate back.)

The distinction matters because regressions on nonstationary series produce
**spurious** results: two independent random walks will appear strongly
correlated. Difference first, or model the trend explicitly.

## 1.3 Estimating the ACF

From data $y_1, \dots, y_T$ with sample mean $\bar y$:

$$
\hat\gamma(h) = \frac{1}{T} \sum_{t=h+1}^{T} (y_t - \bar y)(y_{t-h} - \bar y),
\qquad
\hat\rho(h) = \frac{\hat\gamma(h)}{\hat\gamma(0)}.
$$

(The $1/T$ normalization — rather than $1/(T-h)$ — biases high lags slightly
toward zero but guarantees a positive-semidefinite autocovariance sequence.)

**Sampling error**: for white noise,
$\hat\rho(h) \approx \mathcal{N}(0, 1/T)$, so the usual diagnostic plot draws
bands at $\pm 1.96/\sqrt{T}$; sample correlations inside the bands are
indistinguishable from zero.

**Ljung–Box test** — an aggregate white-noise test over the first $m$ lags:

$$
Q = T(T+2) \sum_{h=1}^{m} \frac{\hat\rho(h)^2}{T - h}
\;\sim\; \chi^2_m \quad \text{under } H_0: \text{white noise}.
$$

Large $Q$ ⇒ reject "no autocorrelation". Its two standard uses: confirming a
raw series has structure worth modeling, and checking that a fitted model's
*residuals* don't.

## 1.4 The decomposition view

A useful mental model for real series:

$$
y_t = \underbrace{T_t}_{\text{trend}} + \underbrace{S_t}_{\text{seasonality}} + \underbrace{x_t}_{\text{stationary remainder}}.
$$

Trend and seasonality are handled with explicit features (note 5) or removed
by differencing; the stationary remainder is what AR/HMM/state-space models
(notes 2–4) are for.

## 1.5 The demo

[`foundations.py`](../src/foundations.py) simulates white noise, an AR(1) with
$\phi = 0.8$, and a random walk, then prints for each: the sample ACF with the
$\pm 1.96/\sqrt{T}$ band, and the Ljung–Box statistic and its rough p-value.
Things to check against the theory: the AR(1) sample ACF tracks $0.8^h$; the
white-noise ACF stays inside the band and Ljung–Box does not reject; the random
walk's ACF barely decays, and differencing it restores whiteness.
