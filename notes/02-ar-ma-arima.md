# 2. AR, MA, ARMA, and ARIMA

## Autoregressive models: AR($p$)

$$
Y_t = c + \phi_1 Y_{t-1} + \cdots + \phi_p Y_{t-p} + \varepsilon_t,
\qquad \varepsilon_t \sim \text{WN}(0, \sigma^2)
$$

**This is CS229 linear regression** with feature vector
$x_t = (1, y_{t-1}, \ldots, y_{t-p})$ and target $y_t$. Fitting by
conditional least squares = solving the normal equations
$\theta = (X^\top X)^{-1} X^\top y$; under Gaussian noise this is
(conditional) maximum likelihood, by exactly the argument in the CS229
notes that OLS = MLE under Gaussian errors. `src/ar_model.py` does
literally this — build the lag matrix, call least squares.

What's *different* from the i.i.d. setting: the regressors are lagged
copies of the target, so the classical fixed-design guarantees don't apply.
Consistency still holds for stationary AR processes, but estimates are
biased in small samples, and everything falls apart at unit roots (below).

**Stationarity condition**: the roots of
$1 - \phi_1 z - \cdots - \phi_p z^p = 0$ must lie outside the unit circle.
For AR(1) this is just $|\phi_1| < 1$: recursing
$Y_t = \phi^t Y_0 + \sum_j \phi^j \varepsilon_{t-j}$ shows the variance
converges iff $|\phi| < 1$, and $\rho_k = \phi^k$ — the geometric ACF
decay from chapter 1's table.

## Moving average models: MA($q$)

$$
Y_t = \mu + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \cdots + \theta_q \varepsilon_{t-q}
$$

A finite window of past *shocks*. Always stationary; the ACF is exactly
zero beyond lag $q$ (the cut-off pattern). Unlike AR, the regressors
($\varepsilon$'s) are unobserved, so MA fitting is not a simple least
squares problem — it needs iterative/nonlinear optimization, which is why
this repo fits AR models in closed form and treats MA estimation as
"use a library" territory (`statsmodels.tsa.arima.model.ARIMA`).

**Duality**: an invertible MA($q$) equals an AR($\infty$), and a stationary
AR($p$) equals an MA($\infty$). In practice this means a low-order AR can
approximate an MA process reasonably well and vice versa — parsimonious
ARMA($p,q$) mixes both to fit with the fewest parameters.

## Unit roots and differencing: the I in ARIMA

A **random walk** $Y_t = Y_{t-1} + \varepsilon_t$ has a unit root
($\phi = 1$): variance grows like $t \sigma^2$, shocks never decay, and the
series is not stationary. Its first difference
$\Delta Y_t = Y_t - Y_{t-1} = \varepsilon_t$ *is* stationary.

**ARIMA($p, d, q$)** = difference the series $d$ times, then fit
ARMA($p, q$). Rules of thumb:

- Trending level → try $d = 1$; changing *slope* of trend → $d = 2$ (rare).
- Seasonal pattern of period $m$ → seasonal differencing
  $Y_t - Y_{t-m}$ (SARIMA adds seasonal AR/MA terms too).
- Over-differencing shows up as a strong *negative* ACF spike at lag 1 in
  the differenced series.

**Spurious regression warning**: regressing one random walk on an
independent random walk yields "significant" coefficients and high $R^2$
most of the time. Differencing (or cointegration analysis) is not optional
hygiene — it's what keeps the CS229 regression toolkit *valid* on
integrated series.

## Order selection

Balancing fit against complexity — CS229's generalization chapter in
information-criterion form:

$$
\text{AIC} = -2 \log \hat{L} + 2k, \qquad
\text{BIC} = -2 \log \hat{L} + k \log T
$$

with $k$ the parameter count. For an AR model fit by least squares,
$-2\log\hat L$ reduces (up to constants) to $T \log \hat\sigma^2$, which is
what `src/ar_model.py` uses to select $p$: fit $p = 1 \ldots p_{\max}$,
pick the AIC minimizer. BIC penalizes harder and is consistent (recovers
the true order asymptotically); AIC is better for pure prediction.
Cross-checking with the PACF cut-off and with walk-forward validation
(chapter 3) beats trusting any single criterion.

## Forecasting with a fitted AR

Iterate the recursion, replacing unknown future values with their own
forecasts:

$$
\hat{y}_{T+h} = \hat{c} + \sum_{i=1}^{p} \hat{\phi}_i\, \tilde{y}_{T+h-i},
\qquad \tilde{y}_s = \begin{cases} y_s & s \le T \\ \hat{y}_s & s > T \end{cases}
$$

Multi-step forecasts revert geometrically toward the unconditional mean
$c / (1 - \sum_i \phi_i)$ — an AR model's long-horizon forecast is honest
about its ignorance.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 4–6.
