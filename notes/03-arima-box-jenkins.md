# 3. ARIMA, Seasonality, and the Box–Jenkins Workflow

## Differencing and integration

Most real series are not stationary — they trend, wander, or grow. The
ARIMA fix is to **difference until stationary**:

$$\nabla Y_t = (1 - B) Y_t = Y_t - Y_{t-1}$$

- A random walk (stochastic trend) becomes white noise after one difference.
- A linear deterministic trend also disappears under $\nabla$ (a quadratic
  trend needs $\nabla^2$).

A series is **integrated of order $d$**, written $I(d)$, if $\nabla^d Y_t$
is stationary but $\nabla^{d-1} Y_t$ is not. Then

$$\text{ARIMA}(p, d, q): \qquad \phi(B)\, (1 - B)^d\, Y_t = c + \theta(B)\, \varepsilon_t$$

i.e. an ARMA(p, q) model on the $d$-times differenced series. In practice
$d \in \{0, 1, 2\}$; over-differencing injects artificial MA structure
(a spurious $\rho(1) \approx -0.5$) and inflates variance, so difference
only as much as needed.

**Diagnosing $d$:** a sample ACF that decays very slowly from values near 1
signals a unit root. Formal tests exist (augmented Dickey–Fuller: null =
unit root; KPSS: null = stationary), but the slow-decay signature plus a
plot goes a long way.

**Variance stabilization:** if fluctuations grow with the level (common in
economic data), take logs *before* differencing; $\nabla \log Y_t$ is
approximately the period-over-period growth rate.

## Seasonality: SARIMA

Periodic structure with period $s$ (12 for monthly, 4 for quarterly) gets
its own operators — seasonal difference $\nabla_s = 1 - B^s$ and seasonal
AR/MA polynomials in $B^s$:

$$\text{ARIMA}(p,d,q)\times(P,D,Q)_s: \quad \phi(B)\, \Phi(B^s)\, \nabla^d\, \nabla_s^D\, Y_t = \Theta(B^s)\, \theta(B)\, \varepsilon_t$$

The seasonal fingerprint: ACF spikes at lags $s, 2s, 3s, \dots$. The
classic model for monthly data is the "airline model"
ARIMA$(0,1,1)\times(0,1,1)_{12}$.

## The Box–Jenkins workflow

An iterative model-building loop — the time-series version of the
train/diagnose/revise cycle:

1. **Identification.** Plot the series. Stabilize variance (log?), choose
   $d$ (and $D, s$) by differencing until the ACF dies out quickly.
   Read candidate $(p, q)$ off the ACF/PACF signature table (note 02).
2. **Estimation.** Fit the candidate model(s): Yule–Walker or least squares
   for pure AR; maximum likelihood (usually via the state-space form +
   Kalman filter, note 04) for anything with an MA part.
3. **Diagnostic checking.** Residuals should be white noise: inspect the
   residual ACF; the **Ljung–Box** statistic
   $Q = n(n+2) \sum_{h=1}^{H} \hat{\rho}_e^2(h)/(n-h) \sim \chi^2_{H - p - q}$
   under the null of adequate fit. Structure left in the residuals →
   revise the model and repeat.
4. **Forecast** with the accepted model.

## Order selection by information criteria

Competing $(p, q)$ choices are scored by penalized likelihood:

$$\text{AIC} = -2 \log L + 2k, \qquad \text{BIC} = -2 \log L + k \log n$$

with $k$ the parameter count. This is exactly the bias–variance trade-off
from CS229's model-selection lecture in likelihood form: more lags always
fit better in-sample; the penalty term stands in for generalization error.
BIC penalizes harder → smaller models, and is consistent (recovers the true
order as $n \to \infty$ if it's in the candidate set); AIC aims at
predictive accuracy. For a pure AR fit by least squares with Gaussian
errors, $-2\log L \approx n \log \hat\sigma^2 + \text{const}$, which is the
form used in [`code/fit_ar.py`](../code/fit_ar.py).

The honest alternative/complement: **out-of-sample evaluation** on a
held-out *final* segment of the series (never a random split — note 05).

## Checklist

- [ ] I can explain what $I(1)$ means and why differencing a random walk works.
- [ ] I can write the full SARIMA operator equation and identify each factor.
- [ ] I can walk through Box–Jenkins on a fresh series, naming the decision at each step.
- [ ] I can state AIC vs BIC and connect them to bias–variance.
