# Exercises

Attempt these before reading [solutions.md](solutions.md). Problems marked
💻 involve modifying the code in `src/`.

## Chapter 1 — Foundations

**1.** For each process, say whether it is weakly stationary and why:
(a) $Y_t = \varepsilon_t + 0.5\,\varepsilon_{t-1}$;
(b) $Y_t = Y_{t-1} + \varepsilon_t$;
(c) $Y_t = \alpha + \beta t + \varepsilon_t$;
(d) $Y_t = s_t + \varepsilon_t$ where $s_t$ is a deterministic periodic
function with period 7.
For the non-stationary ones, give a transform that fixes them.

**2.** Derive the ACF of the AR(1) process $Y_t = \phi Y_{t-1} + \varepsilon_t$
with $|\phi| < 1$: show $\gamma_0 = \sigma^2/(1 - \phi^2)$ and
$\rho_k = \phi^k$.

**3.** 💻 The white-noise significance band is $\pm 1.96/\sqrt{T}$ *per
lag*. Using `acf.py`, simulate white noise and count how many of the first
20 lags fall outside the band, over 200 seeds. What fraction do you expect,
and what does that imply about reading ACF plots?

## Chapter 2 — AR/MA/ARIMA

**4.** Derive the ACF of the MA(1) process
$Y_t = \varepsilon_t + \theta\,\varepsilon_{t-1}$: show
$\rho_1 = \theta/(1 + \theta^2)$ and $\rho_k = 0$ for $k \ge 2$. Conclude
that an MA(1) can never have $|\rho_1| > 0.5$, and that $\theta$ and
$1/\theta$ produce the same ACF (this is why invertibility is imposed).

**5.** 💻 Fit an AR(2) to a simulated *random walk* (`np.cumsum` of noise)
using `ar_model.py`, without differencing. What do the estimated
coefficients look like? Check the residual ACF — does the fit *look*
adequate? Explain why forecasts from this model are still dangerous
(hint: what does the near-unit root do to long-horizon behavior and to
the estimate's distribution?).

**6.** The AIC table in `ar_model.py` was computed on a series simulated
from an AR(2). BIC's penalty $k \log T$ exceeds AIC's $2k$ once $T > e^2
\approx 7.4$. Explain why BIC tends to pick smaller orders, in what sense
BIC is "consistent," and why AIC can still be preferable for forecasting.

## Chapter 3 — Evaluation

**7.** A colleague reports 0.95 $R^2$ predicting tomorrow's stock price
with 5-fold random cross-validation. Their live model loses money. Name the
two distinct evaluation errors (beyond market efficiency) and describe what
an honest evaluation would look like, including the baseline you'd demand
they beat and the metric you'd use.

**8.** 💻 In `walk_forward.py`, change `_features` so `rolling_mean` uses
`y[t - season + 1: t + 1].mean()` — an off-by-one that includes $y_t$
itself. Rerun the bake-off. How does the ridge model's MASE change, and why
is exactly this bug so easy to ship to production?

## Chapter 4 — State space

**9.** For the scalar local-level model ($A = C = 1$), the steady-state
predicted variance $P$ satisfies the Riccati recursion fixed point
$P = \frac{P R}{P + R} + Q$, and the steady-state gain is $K = P/(P+R)$.
(a) Verify numerically for $Q = 0.05$, $R = 1$: iterate the recursion to a
fixed point and compare $K$ with the value `kalman.py` prints.
(b) Show analytically that $Q \to 0$ gives $K \to 0$ and $R \to 0$ gives
$K \to 1$, and interpret both limits.

## Chapter 5 — ML for time series

**10.** 💻 Add a differenced contender to `walk_forward.py`: fit the ridge
model on *first differences* (build features on $\Delta y$, predict
$\Delta y_t$, add back $y_{t-1}$) and compare its MASE with the levels
version, on `make_series` and again after doubling the trend slope to
`0.1 * t`. Two things to explain: (a) why the differenced version wins,
and (b) the surprise — why doubling the trend barely hurts the one-step
*levels* model, seemingly contradicting the extrapolation warning in the
notes. What experimental change would make the levels model's extrapolation
weakness actually show up?
