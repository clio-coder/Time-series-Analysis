# 1. Linear Regression & Autoregressive Models

*CS229 lecture notes, ch. 1 (Linear Regression), applied to sequences. Implementation: [`code/ar_model.py`](../code/ar_model.py).*

## 1.1 CS229 linear regression in one page

Hypothesis $h_{\theta}(x) = \theta^{\top} x$; least-squares cost

$$J(\theta) = \frac{1}{2} \sum_{i=1}^{m} \left( h_{\theta}(x^{(i)}) - y^{(i)} \right)^2 .$$

Stacking inputs into the design matrix $X \in \mathbb{R}^{m \times n}$ and targets into $\vec y$, the **normal equations** give the closed-form minimizer

$$\theta = (X^{\top} X)^{-1} X^{\top} \vec y .$$

**Probabilistic interpretation** (the part that matters below): if

$$y^{(i)} = \theta^{\top} x^{(i)} + \epsilon^{(i)}, \qquad \epsilon^{(i)} \stackrel{iid}{\sim} \mathcal{N}(0, \sigma^2),$$

then maximizing the likelihood of the data is *exactly* minimizing $J(\theta)$ — least squares = Gaussian MLE.

## 1.2 The autoregressive model AR(p)

A time series $\{x_t\}$ follows an **AR(p)** process if each value is a linear function of its $p$ most recent values plus Gaussian noise:

$$x_t = c + \phi_1 x_{t-1} + \phi_2 x_{t-2} + \cdots + \phi_p x_{t-p} + \epsilon_t, \qquad \epsilon_t \sim \mathcal{N}(0, \sigma^2).$$

This is *literally* CS229 linear regression where the features of "example $t$" are the lagged values:

$$x^{(t)} = \left(1,\, x_{t-1},\, \dots,\, x_{t-p}\right), \qquad y^{(t)} = x_t .$$

So everything from the regression chapter transfers:

- **Fitting** = normal equations (or gradient descent) on the lag design matrix. The MLE of $(c, \phi)$ conditional on the first $p$ values is the least-squares solution.
- **Noise variance** estimate: $\hat\sigma^2 = \frac{1}{m}\sum_t (x_t - \hat x_t)^2$ over the fitted residuals.
- **The iid caveat:** examples built from overlapping windows are *not* independent — but conditional on the past, each $\epsilon_t$ is, and that is what the conditional likelihood factorizes over. The regression machinery survives.

**Stationarity.** The process is (weakly) stationary iff all roots of $1 - \phi_1 z - \cdots - \phi_p z^p$ lie outside the unit circle; for AR(1) this is just $|\phi_1| < 1$. Non-stationary series (trends, unit roots) are typically differenced first — regressing on lags of a random walk gives spurious results.

## 1.3 Forecasting

- **One-step forecast:** plug the last $p$ observed values into the fitted equation: $\hat x_{t+1} = \hat c + \sum_j \hat\phi_j x_{t+1-j}$. Its variance is $\hat\sigma^2$.
- **Multi-step (iterated) forecast:** feed forecasts back in as inputs and repeat. Uncertainty compounds; for a stationary AR the forecast decays toward the process mean $\hat c / (1 - \sum_j \hat\phi_j)$ and the forecast variance grows toward the marginal variance of the process.

## 1.4 Choosing the order p — bias/variance in action

CS229's model-selection ideas apply directly. Larger $p$ always fits the training residuals better (more features never hurt in-sample) but overfits. Two standard tools:

- **Hold-out / time-series cross-validation** — validate on *later* data than you train on (never shuffle a time series: that leaks the future into training).
- **Information criteria** — penalized log-likelihood, e.g.

  $$\mathrm{AIC}(p) = 2k - 2 \log \hat{L}(p), \qquad \mathrm{BIC}(p) = k \log m - 2 \log \hat{L}(p), \qquad k = p + 2,$$

  choosing $p$ with minimal criterion ($k$ parameters: intercept, $p$ lag coefficients, $\sigma^2$). Worth knowing: AIC is *efficient* for prediction but **not consistent** — even with lots of data it may pick an order slightly above the truth (the code demo shows exactly this). BIC's harsher $\log m$ penalty is consistent: it recovers the true order as $m \to \infty$.

## 1.5 Extensions in the same frame

- **Exogenous inputs (ARX):** append other series' lags as extra regression features.
- **Nonlinear AR:** replace lags with features $\phi(x_{t-1}, \dots, x_{t-p})$ — polynomial features, kernels (locally weighted regression from CS229 works nicely for smooth nonlinear dynamics).
- **Vector AR (VAR):** $x_t \in \mathbb{R}^k$, one regression per component — still least squares.

When the interesting structure is *hidden* (regimes, unobserved level/trend), plain regression on lags is not enough — that's where the latent-variable models of the next notes come in.
