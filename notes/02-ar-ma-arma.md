# 2. AR, MA, and ARMA Models

Throughout, $\varepsilon_t \sim \text{WN}(0, \sigma^2)$ and $B$ is the
**backshift operator** $B Y_t = Y_{t-1}$.

## Autoregressive models — AR(p)

$$Y_t = c + \phi_1 Y_{t-1} + \cdots + \phi_p Y_{t-p} + \varepsilon_t$$

This is literally **linear regression of the series on its own past** —
CS229's least squares with lagged copies of $y$ as features (note 05 makes
this precise). In operator form $\phi(B) Y_t = c + \varepsilon_t$ with
$\phi(z) = 1 - \phi_1 z - \cdots - \phi_p z^p$.

**Stationarity condition:** all roots of $\phi(z) = 0$ lie strictly
*outside* the unit circle. For AR(1) this is $|\phi_1| < 1$; a root *on*
the circle is a unit root (random walk).

**Moments of AR(1)** ($c = 0$): $\operatorname{Var}(Y_t) = \sigma^2/(1 - \phi^2)$,
ACF $\rho(h) = \phi^{|h|}$. Oscillating decay when $\phi < 0$.

**Yule–Walker equations.** Multiply the AR(p) equation by $Y_{t-h}$ and
take expectations; for $h = 1, \dots, p$:

$$\rho(h) = \phi_1 \rho(h-1) + \phi_2 \rho(h-2) + \cdots + \phi_p \rho(h-p)$$

Plugging in sample autocorrelations gives a $p \times p$ linear system for
$(\phi_1, \dots, \phi_p)$ — a moment-matching estimator (implemented in
[`code/fit_ar.py`](../code/fit_ar.py)), with
$\hat\sigma^2 = \hat\gamma(0)\left[1 - \sum_h \hat\phi_h \hat\rho(h)\right]$.

## Moving average models — MA(q)

$$Y_t = \mu + \varepsilon_t + \theta_1 \varepsilon_{t-1} + \cdots + \theta_q \varepsilon_{t-q}$$

$Y_t$ is a finite window over past *shocks*. MA processes are **always
stationary** (finite linear combination of white noise), with

$$\gamma(h) = \sigma^2 \sum_{j=0}^{q-h} \theta_j \theta_{j+h} \;\; (h \le q, \; \theta_0 = 1), \qquad \gamma(h) = 0 \; (h > q)$$

The hard **cutoff of the ACF after lag $q$** is MA's fingerprint.

**Invertibility:** roots of $\theta(z) = 1 + \theta_1 z + \cdots + \theta_q z^q$
outside the unit circle. An invertible MA can be rewritten as an AR($\infty$),
which makes the shocks recoverable from the observed history and the model
identifiable (an MA(1) with $\theta$ and $1/\theta$ produce the same ACF —
invertibility picks one).

## ARMA(p, q)

$$\phi(B)\, Y_t = c + \theta(B)\, \varepsilon_t$$

combines both: parsimonious models for ACFs that geometric-decay *and*
have short-range structure. Stationarity is governed by $\phi$,
invertibility by $\theta$ (assume no common roots).

**Wold decomposition** (why this family is canonical): *every* purely
non-deterministic weakly stationary process can be written as an
MA($\infty$), $Y_t = \sum_{j \ge 0} \psi_j \varepsilon_{t-j}$; ARMA models
are rational approximations $\psi(z) = \theta(z)/\phi(z)$ to that
representation.

## Reading ACF and PACF

The **partial autocorrelation** $\alpha(h)$ is the correlation between
$Y_t$ and $Y_{t-h}$ *after regressing away* $Y_{t-1}, \dots, Y_{t-h+1}$ —
equivalently, the last coefficient of the best linear predictor of order
$h$ (computable recursively by Durbin–Levinson).

| | ACF | PACF |
|---|---|---|
| AR(p) | decays (geometric/oscillating) | **cuts off after lag $p$** |
| MA(q) | **cuts off after lag $q$** | decays |
| ARMA(p, q) | decays after lag $q$ | decays after lag $p$ |

This duality is the primary diagnostic for choosing $p$ and $q$ — see it in
[`code/acf_pacf.py`](../code/acf_pacf.py).

## Forecasting

For AR(p), the one-step forecast is
$\hat{y}_{t+1} = c + \phi_1 y_t + \cdots + \phi_p y_{t-p+1}$; multi-step
forecasts feed forecasts back in as inputs. Forecasts revert to the process
mean geometrically, and forecast variance grows toward the process
variance — long-horizon prediction of a stationary series is just its mean.

## Checklist

- [ ] I can state stationarity (AR) and invertibility (MA) conditions via roots.
- [ ] I can derive the Yule–Walker equations for AR(2).
- [ ] I can compute the ACF of an MA(1) and explain the cutoff.
- [ ] I can reproduce the ACF/PACF signature table from memory.
