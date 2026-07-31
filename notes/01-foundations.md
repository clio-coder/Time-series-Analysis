# 1. Foundations: Stochastic Processes and Stationarity

## What makes time series different

In CS229's supervised learning, examples $(x^{(i)}, y^{(i)})$ are assumed
**i.i.d.** A time series $\{y_t\}$ breaks exactly that assumption: the
observations are *ordered* and *dependent*, and the dependence structure is
the object of study — it is what makes forecasting possible at all.

A time series is modeled as one realization of a **stochastic process**: a
sequence of random variables $Y_1, Y_2, \dots$. We usually observe a single
finite path $y_1, \dots, y_n$ and must infer properties of the whole
process from it.

## Stationarity

The process $\{Y_t\}$ is **strictly stationary** if the joint distribution
of $(Y_{t_1}, \dots, Y_{t_k})$ equals that of
$(Y_{t_1 + h}, \dots, Y_{t_k + h})$ for all $k, h$ — statistical
properties don't depend on *when* you look.

The workhorse condition is weaker. $\{Y_t\}$ is **weakly (covariance)
stationary** if:

1. $\mathbb{E}[Y_t] = \mu$ (constant in $t$),
2. $\operatorname{Var}(Y_t) = \sigma^2 < \infty$ (constant in $t$),
3. $\operatorname{Cov}(Y_t, Y_{t+h}) = \gamma(h)$ depends only on the lag $h$.

$\gamma(h)$ is the **autocovariance function**;
$\gamma(0) = \operatorname{Var}(Y_t)$. The normalized version is the
**autocorrelation function (ACF)**:

$$\rho(h) = \frac{\gamma(h)}{\gamma(0)} \in [-1, 1]$$

Why stationarity matters: it is the time-series substitute for i.i.d. — it
guarantees that averages over *time* estimate properties of the *process*
(ergodicity, given mild extra conditions), so one observed path is enough
to learn from.

## Sample estimates

From data $y_1, \dots, y_n$ with sample mean $\bar{y}$:

$$\hat{\gamma}(h) = \frac{1}{n} \sum_{t=1}^{n-h} (y_t - \bar{y})(y_{t+h} - \bar{y}), \qquad \hat{\rho}(h) = \hat{\gamma}(h)/\hat{\gamma}(0)$$

(The $1/n$ — rather than $1/(n-h)$ — convention biases slightly toward zero
but guarantees a positive semi-definite autocovariance sequence.)

**Whiteness test:** for i.i.d. data, $\hat{\rho}(h) \approx \mathcal{N}(0, 1/n)$
for $h \ne 0$, so sample autocorrelations outside $\pm 1.96/\sqrt{n}$ are
significant at the 5% level — these are the horizontal bands on every
correlogram.

## Three benchmark processes

**White noise** $\varepsilon_t \sim \text{WN}(0, \sigma^2)$: uncorrelated,
mean 0, constant variance. ACF: $\rho(0) = 1$, $\rho(h) = 0$ otherwise.
White noise is the "nothing left to model" residual target: a good model's
residuals should look like this.

**Random walk** $Y_t = Y_{t-1} + \varepsilon_t$: **not stationary** —
$\operatorname{Var}(Y_t) = t\sigma^2$ grows without bound, and shocks are
permanent. Its sample ACF decays extremely slowly from 1, the classic
signature of a unit root. First differences $\nabla Y_t = Y_t - Y_{t-1} = \varepsilon_t$
are white noise: differencing cures it (note 03).

**AR(1)** $Y_t = \phi Y_{t-1} + \varepsilon_t$ with $|\phi| < 1$:
stationary, with $\rho(h) = \phi^{|h|}$ — geometric decay. As
$\phi \to 1$ it approaches the random walk; the boundary $\phi = 1$ is the
**unit root**.

## Decomposition view

Practical series are often modeled as

$$Y_t = \underbrace{T_t}_{\text{trend}} + \underbrace{S_t}_{\text{seasonal}} + \underbrace{X_t}_{\text{stationary remainder}}$$

Classical analysis removes $T_t$ and $S_t$ (by regression, moving averages,
or differencing) and models the remainder with the stationary machinery of
notes 02–03.

## Code

[`code/simulate.py`](../code/simulate.py) generates all three benchmark
processes; [`code/acf_pacf.py`](../code/acf_pacf.py) draws their
correlograms so you can learn the signatures by sight.

## Checklist

- [ ] I can state weak stationarity's three conditions.
- [ ] I can compute the ACF of an AR(1) and of white noise.
- [ ] I can prove the random walk is not stationary.
- [ ] I know why $\pm 1.96/\sqrt{n}$ bands appear on correlograms.
