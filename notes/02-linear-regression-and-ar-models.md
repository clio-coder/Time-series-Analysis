# 2. Linear Regression and AR Models

The first CS229 lecture — least squares — is already a complete estimation
theory for the most-used family of time series models.

## 2.1 The AR(p) model

An **autoregression of order p**:

$$y_t = c + \phi_1 y_{t-1} + \phi_2 y_{t-2} + \cdots + \phi_p y_{t-p} +
\epsilon_t, \qquad \epsilon_t \sim \mathrm{WN}(0, \sigma^2).$$

This is exactly a linear regression where the features are the series' own
lags:

$$x^{(t)} = (1, y_{t-1}, \dots, y_{t-p}), \qquad \theta = (c, \phi_1,
\dots, \phi_p).$$

## 2.2 Estimation = OLS

Stack rows for $t = p+1, \dots, T$ into a design matrix $X$ and target
vector $y$; the **conditional least squares** estimate is the CS229 normal
equation

$$\hat\theta = (X^\top X)^{-1} X^\top y .$$

- Conditional MLE under Gaussian noise coincides with OLS — the same
  argument as in CS229's probabilistic interpretation of least squares
  (conditioning on the first $p$ observations).
- The i.i.d. assumption behind OLS's classical inference is violated, but
  consistency survives: for a stable AR process, $\hat\theta \to \theta$
  with the usual $\sqrt{T}$ asymptotics. Estimates carry an $O(1/T)$ bias
  toward zero in small samples.
- The alternative **Yule–Walker** estimator solves the linear system
  relating $(\phi_i)$ to the sample autocovariances; asymptotically
  equivalent, slightly more biased in small samples, but always yields a
  stationary model.

## 2.3 Stability / stationarity condition

The AR(p) recursion defines a stationary process iff all roots $z$ of the
characteristic polynomial

$$1 - \phi_1 z - \phi_2 z^2 - \cdots - \phi_p z^p = 0$$

lie **outside the unit circle** (equivalently, the companion matrix of the
recursion has spectral radius < 1). For AR(1) this is just $|\phi_1| < 1$:

- $|\phi| < 1$ → mean-reverting, ACF decays as $\phi^h$;
- $\phi = 1$ → random walk (unit root, nonstationary);
- $|\phi| > 1$ → explosive.

The stationary mean is $\mu = c / (1 - \sum_i \phi_i)$.

## 2.4 Forecasting

The optimal (minimum-MSE) forecast is the conditional expectation. One step:

$$\hat y_{T+1|T} = c + \phi_1 y_T + \cdots + \phi_p y_{T-p+1}.$$

Multi-step forecasts **iterate the recursion, feeding forecasts back in as
pseudo-observations** (the $\epsilon$'s are replaced by their mean, 0).
As the horizon grows, forecasts decay toward the unconditional mean $\mu$
and the forecast variance grows toward the unconditional variance
$\gamma(0)$ — an honest statement of how much predictability the model
believes exists.

## 2.5 Model order selection

Choosing $p$ is model selection, and the CS229 tools apply with
time-respecting modifications:

- **Information criteria**: fit by MLE, penalize complexity —
  $\mathrm{AIC} = -2\log\hat L + 2k$, $\mathrm{BIC} = -2\log\hat L +
  k\log T$. BIC is consistent (recovers the true order); AIC leans toward
  better prediction.
- **PACF cutoff**: the partial autocorrelation at lag $h$ is the
  coefficient on $y_{t-h}$ in an AR(h) fit; for a true AR(p) it drops to
  ≈ 0 for $h > p$.
- **Out-of-sample**: walk-forward evaluation (note 5) is the most honest
  arbiter.

## 2.6 MA and ARMA in brief

The **moving average** MA(q), $y_t = \mu + \epsilon_t + \theta_1
\epsilon_{t-1} + \cdots + \theta_q \epsilon_{t-q}$, has an ACF that cuts
off after lag $q$ and captures short, sharp dependence. ARMA(p, q)
combines both for parsimony. MA estimation is *not* a linear regression
(the regressors $\epsilon_{t-j}$ are unobserved) — it needs nonlinear
optimization, or the state-space/Kalman machinery of note 4, which handles
the whole ARMA family in one framework.
