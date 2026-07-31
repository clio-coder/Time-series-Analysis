# 2. AR, MA, and ARMA Models

The classical linear models build a stationary series out of white noise
$w_t \sim \mathrm{WN}(0, \sigma^2)$.

## Autoregressive models — AR(p)

$$X_t = c + \phi_1 X_{t-1} + \phi_2 X_{t-2} + \cdots + \phi_p X_{t-p} + w_t$$

Today is a linear function of the last $p$ values plus noise. An AR(1) with
$|\phi_1| < 1$ is stationary and has ACF $\rho(h) = \phi_1^h$ — geometric
decay. In general the AR(p) is stationary ("causal") iff every root of
$1 - \phi_1 z - \cdots - \phi_p z^p$ lies **outside** the unit circle;
equivalently, the companion matrix of $(\phi_1, \dots, \phi_p)$ has all
eigenvalues inside the unit circle. $\phi_1 = 1$, the boundary case, is
the **random walk** — not stationary, and the reason differencing is the
first move on trending data.

### Estimation is just linear regression

This is the direct bridge to CS229. Treat each time step as a training
example whose features are the previous $p$ values:

$$y^{(t)} = x_t, \qquad
\mathbf{x}^{(t)} = (1,\, x_{t-1},\, \dots,\, x_{t-p}),
\qquad t = p+1, \dots, T$$

and minimize squared error. The estimate is the **normal equations**
solution $\hat{\beta} = (X^\top X)^{-1} X^\top y$ from the CS229 linear
regression notes — nothing new except that the "examples" overlap in time
(conditional maximum likelihood under Gaussian noise, which the CS229
notes show is the same thing as least squares). The alternative
**Yule–Walker** method solves the linear system relating $(\phi_i)$ to the
sample ACF; both are consistent and agree closely for reasonable $T$. See
[code/ar_model.py](../code/ar_model.py).

## Moving-average models — MA(q)

$$X_t = \mu + w_t + \theta_1 w_{t-1} + \cdots + \theta_q w_{t-q}$$

Today is a finite window over the recent *noise*. An MA(q) is always
stationary, and its ACF is exactly zero beyond lag $q$ — the cutoff
signature. The noise terms are unobserved, so estimation is not a linear
regression on observables; it requires iterative maximum likelihood
(innovations algorithm or state-space methods).

## ARMA(p, q)

$$X_t = c + \sum_{i=1}^{p} \phi_i X_{t-i} + w_t + \sum_{j=1}^{q} \theta_j w_{t-j}$$

combines both, often fitting data with far fewer parameters than a pure AR
or MA would need (parsimony). ARIMA(p, d, q) = ARMA(p, q) fit to the
series after $d$ rounds of differencing.

## Forecasting

For an AR(p), the one-step-ahead conditional expectation is just the
regression prediction:

$$\hat{x}_{T+1} = c + \phi_1 x_T + \cdots + \phi_p x_{T-p+1}$$

Multi-step forecasts iterate this, **feeding predictions back in as
lagged inputs**. Because $|\phi|$'s roots are inside the unit circle, the
forecast decays toward the process mean, and the forecast-error variance
grows toward the process variance — long-horizon forecasts of a
stationary series say "the mean," which is exactly right.

## Order selection

Higher $p$ always lowers training error (more features never hurt in-fit —
the overfitting story from the CS229 bias–variance discussion). Penalized
criteria trade fit against complexity, with $k = p + 2$ parameters
(coefficients, intercept, noise variance) and $n$ the number of regression
rows:

$$\mathrm{AIC} = n \ln \hat{\sigma}^2 + 2k, \qquad
\mathrm{BIC} = n \ln \hat{\sigma}^2 + k \ln n$$

BIC penalizes harder and is consistent (recovers the true order as
$T \to \infty$ when the true model is in the family); AIC is better when
the true process is outside the family and you just want predictions.
Complementary checks: the PACF cutoff, and out-of-sample error from
walk-forward validation
([03-forecasting-as-supervised-learning.md](03-forecasting-as-supervised-learning.md)).
