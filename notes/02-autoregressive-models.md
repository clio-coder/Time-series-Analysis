# 2. Autoregressive Models: Time Series as Linear Regression

The AR model is where CS229 and classical time series meet head-on: fitting an
AR(p) by maximum likelihood **is** ordinary least squares on lagged copies of
the series.

## 2.1 The AR(p) model

$$
y_t = c + \phi_1 y_{t-1} + \phi_2 y_{t-2} + \cdots + \phi_p y_{t-p} + \varepsilon_t,
\qquad \varepsilon_t \sim \mathcal{N}(0, \sigma^2) \text{ i.i.d.}
$$

The next value is a linear function of the last $p$ values plus Gaussian
noise. Equivalently: it is the CS229 linear-regression model
$y = \theta^\top x + \varepsilon$ with feature vector
$x_t = (1, y_{t-1}, \dots, y_{t-p})$ built from the series' own past.

### Stationarity condition

Write the lag polynomial $\phi(z) = 1 - \phi_1 z - \cdots - \phi_p z^p$. The
process is (covariance) stationary iff every root of $\phi(z) = 0$ lies
**outside** the unit circle. For AR(1) this is the familiar $|\phi_1| < 1$.
Equivalently, the companion matrix

$$
F = \begin{pmatrix}
\phi_1 & \phi_2 & \cdots & \phi_p \\
1 & 0 & \cdots & 0 \\
& \ddots & & \vdots \\
0 & \cdots & 1 & 0
\end{pmatrix}
$$

must have spectral radius $< 1$ — the same matrix that turns an AR(p) into a
vector AR(1), which is how the Kalman filter (note 4) will absorb AR models as
a special case.

## 2.2 Fitting = conditional MLE = least squares

Condition on the first $p$ observations. The log-likelihood of the rest is

$$
\log L = \sum_{t=p+1}^{T} \log \mathcal{N}\!\left(y_t \mid c + \textstyle\sum_j \phi_j y_{t-j},\ \sigma^2\right)
= -\frac{T-p}{2}\log(2\pi\sigma^2) - \frac{1}{2\sigma^2}\sum_{t=p+1}^{T} e_t^2,
$$

with $e_t$ the one-step prediction error. Maximizing over $(c, \phi)$
minimizes $\sum e_t^2$ — exactly the least-squares problem with design matrix

$$
X = \begin{pmatrix}
1 & y_p & y_{p-1} & \cdots & y_1 \\
1 & y_{p+1} & y_p & \cdots & y_2 \\
\vdots & & & & \vdots \\
1 & y_{T-1} & y_{T-2} & \cdots & y_{T-p}
\end{pmatrix},
\qquad
\hat\theta = (X^\top X)^{-1} X^\top y_{p+1:T}.
$$

The noise variance MLE is the mean squared residual. Everything CS229 says
about least squares — normal equations, geometric projection, Gaussian MLE
interpretation — transfers verbatim. (The alternative moment-matching route,
the **Yule–Walker equations** $\gamma(h) = \sum_j \phi_j \gamma(h-j)$, solves
for $\phi$ from the sample ACF and agrees with OLS asymptotically.)

One caveat versus the i.i.d. theory: the regressors are *lagged responses*,
so they are correlated with past errors. OLS is then biased in small samples
(e.g. $\hat\phi$ in AR(1) is biased toward 0) but remains **consistent**: the
bias vanishes as $T$ grows.

## 2.3 Choosing the order p

Higher $p$ always lowers training error — the overfitting story from CS229.
Standard remedy: penalized likelihood. With $k = p + 2$ parameters
(intercept, $p$ coefficients, variance),

$$
\mathrm{AIC} = 2k - 2\log \hat L,
\qquad
\mathrm{BIC} = k \log(T-p) - 2\log \hat L .
$$

Fit all candidate orders on the same data and keep the minimizer. BIC
penalizes harder and is consistent for the true order; AIC is better for
prediction when the true model isn't in the candidate set. (Cross-validation
also works, but must respect time order — see note 5.)

## 2.4 Forecasting

Point forecasts iterate the fitted recursion, feeding predictions back in as
future lags:

$$
\hat y_{T+h} = \hat c + \sum_{j} \hat\phi_j\, \tilde y_{T+h-j},
\qquad \tilde y_s = \begin{cases} y_s & s \le T \\ \hat y_s & s > T. \end{cases}
$$

Uncertainty grows with horizon. Writing the model in companion form
$z_{t+1} = F z_t + \varepsilon$, the $h$-step error variance is

$$
\operatorname{Var}(y_{T+h} - \hat y_{T+h}) = \sigma^2 \sum_{i=0}^{h-1} \left[ (F^i)_{11} \right]^2,
$$

which converges (for stationary models) to the unconditional variance
$\gamma(0)$: at long horizons the best forecast collapses to the mean and the
interval to $\pm 1.96\sqrt{\gamma(0)}$. Honest forecast intervals **widen with
$h$** — a qualitative check every forecasting system should pass.

## 2.5 The demo

[`ar_model.py`](../src/ar_model.py) simulates an AR(2) with known
$(c, \phi_1, \phi_2, \sigma)$, then:

1. fits AR(p) for $p = 1, \dots, 6$ by OLS and prints the AIC/BIC table — BIC
   recovers the true order $p = 2$, while AIC's weaker penalty can tack on
   spurious extra lags (their fitted coefficients sit within one standard
   error of zero — the §2.3 theory made visible);
2. compares recovered coefficients and their standard errors against truth;
3. produces multi-step forecasts with 95% intervals and verifies empirical
   coverage over many simulated futures.
