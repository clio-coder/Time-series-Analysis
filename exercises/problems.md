# Practice Problems — Time Series

Attempt each problem before opening its solution.

---

## Problem 1 — Stationarity check

For each process (with $\varepsilon_t \sim \text{WN}(0, \sigma^2)$), decide
whether it is weakly stationary and justify briefly:

(a) $Y_t = \varepsilon_t + 0.5\, \varepsilon_{t-1}$
(b) $Y_t = Y_{t-1} + \varepsilon_t$
(c) $Y_t = 0.5\, Y_{t-1} + \varepsilon_t$
(d) $Y_t = \alpha + \beta t + \varepsilon_t$ with $\beta \neq 0$

<details><summary>Solution</summary>

(a) **Stationary** — MA(1); any finite MA is stationary (finite linear
combination of white noise, moments don't depend on $t$).
(b) **Not stationary** — random walk; $\operatorname{Var}(Y_t) = t \sigma^2$
grows with $t$ (unit root: $\phi(z) = 1 - z$ has root on the unit circle).
(c) **Stationary** — AR(1) with $|\phi| = 0.5 < 1$; root of $1 - 0.5z$ is
$z = 2$, outside the unit circle.
(d) **Not stationary** — the mean $\alpha + \beta t$ depends on $t$
(trend-stationary: removing the deterministic trend leaves white noise, but
as written condition 1 fails).
</details>

---

## Problem 2 — ACF of an MA(1)

Derive the autocorrelation function of $Y_t = \varepsilon_t + \theta \varepsilon_{t-1}$,
and show $|\rho(1)| \le 1/2$ for every real $\theta$.

<details><summary>Solution</summary>

$\gamma(0) = \operatorname{Var}(Y_t) = \sigma^2 (1 + \theta^2)$.
$\gamma(1) = \operatorname{Cov}(\varepsilon_t + \theta\varepsilon_{t-1},\; \varepsilon_{t-1} + \theta\varepsilon_{t-2}) = \theta \sigma^2$.
$\gamma(h) = 0$ for $h \ge 2$ (no shared shocks). So

$$\rho(1) = \frac{\theta}{1 + \theta^2}, \qquad \rho(h) = 0 \;\; (h \ge 2)$$

Since $(1 - |\theta|)^2 \ge 0 \Rightarrow 1 + \theta^2 \ge 2|\theta|$, we get
$|\rho(1)| \le 1/2$, with equality iff $\theta = \pm 1$. Consequence: a
sample $\hat\rho(1) \approx 0.7$ can never come from an MA(1). Also note
$\theta$ and $1/\theta$ give the same $\rho(1)$ — the identifiability issue
that invertibility resolves.
</details>

---

## Problem 3 — Yule–Walker for AR(2)

Starting from $Y_t = \phi_1 Y_{t-1} + \phi_2 Y_{t-2} + \varepsilon_t$,
derive the Yule–Walker equations for $h = 1, 2$ and solve them for
$\phi_1, \phi_2$ in terms of $\rho(1), \rho(2)$.

<details><summary>Solution</summary>

Multiply by $Y_{t-h}$ and take expectations (for $h \ge 1$,
$\mathbb{E}[\varepsilon_t Y_{t-h}] = 0$ since $Y_{t-h}$ involves only past
shocks); divide by $\gamma(0)$:

$$\rho(1) = \phi_1 + \phi_2\, \rho(1) \qquad (\text{using } \rho(-1) = \rho(1))$$
$$\rho(2) = \phi_1\, \rho(1) + \phi_2$$

Solving the $2 \times 2$ system:

$$\phi_1 = \frac{\rho(1)\,(1 - \rho(2))}{1 - \rho(1)^2}, \qquad
\phi_2 = \frac{\rho(2) - \rho(1)^2}{1 - \rho(1)^2}$$

Note $\phi_2$ is exactly the lag-2 partial autocorrelation — consistent
with "PACF at lag $p$ equals the last AR($p$) coefficient."
</details>

---

## Problem 4 — Differencing decisions

A monthly series shows: fluctuations proportional to its level, a steady
upward drift, and ACF spikes at lags 12, 24, 36 after one ordinary
difference. Give a transformation pipeline and the resulting model family.

<details><summary>Solution</summary>

1. **Log transform** — fluctuations proportional to level → multiplicative
   noise → $\log$ makes it additive.
2. **One ordinary difference** $\nabla$ — removes the drift
   ($\nabla \log Y_t$ ≈ monthly growth rate).
3. **One seasonal difference** $\nabla_{12}$ — the surviving spikes at
   multiples of 12 indicate seasonal nonstationarity.

Then fit ARMA structure to what remains: the family is
$\text{SARIMA}(p, 1, q) \times (P, 1, Q)_{12}$ on $\log Y_t$ — with the
airline model $(0,1,1) \times (0,1,1)_{12}$ the natural first candidate.
</details>

---

## Problem 5 — The leakage trap

A student forecasts daily sales with gradient boosting. Features for day
$t$: (i) sales lags $t-1, \dots, t-7$; (ii) the 7-day *centered* moving
average of sales; (iii) day-of-week; (iv) all features standardized using
full-dataset mean/std. Validation: random 80/20 split. Test MASE: 0.4.
Deployed MASE: 1.3. Name every mistake and the fix.

<details><summary>Solution</summary>

Three leaks and one invalid protocol:

1. **Centered moving average** uses days $t+1, \dots, t+3$ — future data.
   Fix: trailing window ending at $t-1$.
2. **Full-dataset standardization** leaks test-period statistics into
   training features. Fix: compute normalization from the training period
   only (or within each CV fold's training window).
3. **Random split** puts future days in training while validating on
   interleaved past days, and neighboring days are strongly dependent.
   Fix: forward-chaining CV; final test = last contiguous segment.
4. The lags (i) and day-of-week (iii) are fine.

The 0.4 → 1.3 gap is the signature outcome: leakage manufactures
optimism that evaporates in deployment. Deployed MASE 1.3 also means the
model currently loses to the naive forecast — the honest baseline it must
beat.
</details>

---

## Problem 6 — Kalman gain intuition

In the local level model ($x_{t+1} = x_t + w_t$, $y_t = x_t + v_t$,
$\operatorname{Var}(w) = q$, $\operatorname{Var}(v) = r$), what happens to
the steady-state Kalman gain $K$ as (a) $r \to 0$, (b) $q \to 0$? What does
the filter reduce to in each case?

<details><summary>Solution</summary>

With $\lambda = q/r$, the steady-state gain is
$K = \left(\lambda + \sqrt{\lambda^2 + 4\lambda}\right) / \left(2 + \lambda + \sqrt{\lambda^2 + 4\lambda}\right)$
(derived from the scalar Riccati fixed point; verified numerically in
`code/kalman_filter.py`).

(a) $r \to 0 \Rightarrow \lambda \to \infty \Rightarrow K \to 1$:
observations are perfect, so the best estimate is the newest observation —
the filter reduces to $\hat{x}_t = y_t$ (the naive forecast).

(b) $q \to 0 \Rightarrow \lambda \to 0 \Rightarrow K \to 0$: the level
never moves, each $y_t$ is an equally noisy reading of one constant, and
the filter reduces to the running **sample mean** (gain $\approx 1/t$ in
the transient, $\to 0$).

Between the extremes, $\hat{x}_t = (1-K)\hat{x}_{t-1} + K y_t$ is
exponential smoothing — the gain *is* the model's answer to "how fast does
the world change relative to how noisy my measurements are?"
</details>
