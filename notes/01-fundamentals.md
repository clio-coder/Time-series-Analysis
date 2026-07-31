# 1. Time Series Fundamentals

A **time series** is a sequence of observations $x_1, x_2, \dots, x_T$
indexed by time. The modeling premise: treat it as one realization of a
**stochastic process** $\{X_t\}$ and learn the process's structure. The
key departure from the i.i.d. setting assumed through most of CS229 is that
observations are **dependent** — and that dependence is exactly what we
want to model, because it is what makes forecasting possible.

## Stationarity

We can only learn from a single realization if the process's statistical
character is stable over time. $\{X_t\}$ is **(weakly) stationary** if

1. $\mathbb{E}[X_t] = \mu$ for all $t$ (constant mean),
2. $\operatorname{Cov}(X_t, X_{t+h}) = \gamma(h)$ depends only on the lag
   $h$, not on $t$ (and is finite).

Stationarity plays the role that i.i.d. sampling plays in supervised
learning: it is the assumption that makes time averages converge to the
quantities we care about, so a single long series can stand in for many
draws.

Common violations and standard fixes:

- **Trend** — remove by differencing $\nabla x_t = x_t - x_{t-1}$ or by
  regressing out a deterministic trend.
- **Seasonality** — seasonal differencing $x_t - x_{t-s}$, or seasonal
  dummy/Fourier features.
- **Changing variance** — log or Box–Cox transform.

## Autocovariance and autocorrelation

The **autocovariance function** $\gamma(h) = \operatorname{Cov}(X_t, X_{t+h})$
and the **autocorrelation function (ACF)**

$$\rho(h) = \frac{\gamma(h)}{\gamma(0)} \in [-1, 1]$$

summarize the linear dependence structure. Sample estimates from data
$x_1, \dots, x_T$:

$$\hat{\gamma}(h) = \frac{1}{T} \sum_{t=1}^{T-h} (x_t - \bar{x})(x_{t+h} - \bar{x}),
\qquad \hat{\rho}(h) = \hat{\gamma}(h) / \hat{\gamma}(0)$$

The $1/T$ (rather than $1/(T-h)$) convention biases each estimate slightly
toward zero but guarantees the estimated autocovariance sequence is
positive semidefinite.

## White noise

$\{w_t\}$ is **white noise**, $w_t \sim \mathrm{WN}(0, \sigma^2)$, if it
has mean zero, variance $\sigma^2$, and $\gamma(h) = 0$ for all $h \neq 0$.
White noise is the "nothing left to model" reference point: a good model's
residuals should look like white noise. For i.i.d. noise, sample
autocorrelations at each lag are approximately
$\mathcal{N}(0, 1/T)$, so values outside $\pm 1.96/\sqrt{T}$ are
individually significant at the 5% level — the bands drawn on ACF plots.

## Partial autocorrelation (PACF)

The **partial autocorrelation** $\alpha(h)$ is the correlation between
$X_t$ and $X_{t+h}$ *after linearly regressing away* the intermediate
values $X_{t+1}, \dots, X_{t+h-1}$. Equivalently, $\alpha(h)$ is the last
coefficient $\phi_{hh}$ when an AR($h$) model is fit to the series — which
is how the **Durbin–Levinson recursion** computes it efficiently from the
ACF (see [code/acf.py](../code/acf.py)).

## ACF/PACF as model identification

The two functions have complementary signatures, which is what makes them
useful for choosing a model class (developed in
[02-ar-ma-arma.md](02-ar-ma-arma.md)):

| Process | ACF | PACF |
|---------|-----|------|
| AR($p$) | decays gradually (exponential / damped sine) | **cuts off after lag $p$** |
| MA($q$) | **cuts off after lag $q$** | decays gradually |
| ARMA($p,q$) | decays gradually | decays gradually |
