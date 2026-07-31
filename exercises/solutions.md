# Solutions

## 1. Stationarity zoo

(a) **MA(1) — stationary.** Finite linear combination of white noise:
mean 0, $\gamma_0 = (1 + 0.25)\sigma^2$, $\gamma_1 = 0.5\sigma^2$,
$\gamma_k = 0$ beyond — none depend on $t$.

(b) **Random walk — not stationary.** $\mathrm{Var}(Y_t) = t\sigma^2$
grows without bound. Fix: first difference, $\Delta Y_t = \varepsilon_t$.

(c) **Linear trend — not stationary.** Mean $\alpha + \beta t$ depends on
$t$. Fix: subtract a fitted trend (trend-stationary), or difference
($\Delta Y_t = \beta + \varepsilon_t - \varepsilon_{t-1}$ — stationary,
though differencing a trend-stationary series introduces an MA unit root;
detrending is the cleaner fix here).

(d) **Deterministic seasonality — not stationary** (mean varies with
$t \bmod 7$). Fix: seasonal differencing $Y_t - Y_{t-7}$, or regress out
seasonal dummies.

## 2. AR(1) ACF

Multiply $Y_t = \phi Y_{t-1} + \varepsilon_t$ by $Y_{t-k}$ and take
expectations. For $k = 0$:
$\gamma_0 = \phi \gamma_1 + \sigma^2$ (since
$\mathbb{E}[\varepsilon_t Y_t] = \sigma^2$). For $k \ge 1$:
$\gamma_k = \phi\, \gamma_{k-1}$ (the shock $\varepsilon_t$ is independent
of $Y_{t-k}$), so $\gamma_k = \phi^k \gamma_0$ and $\rho_k = \phi^k$.
Combining the two equations at $k = 1$:
$\gamma_0 = \phi^2 \gamma_0 + \sigma^2 \Rightarrow
\gamma_0 = \sigma^2 / (1 - \phi^2)$. Note the geometric decay never *cuts
off* — matching the identification table.

## 3. Band false positives

Each lag of white noise lands outside $\pm 1.96/\sqrt{T}$ with probability
~5%, so across 20 lags expect about one excursion per plot ($20 \times
0.05$); over 200 seeds, roughly 200 excursions among 4000 lag-tests.
A quick script confirms ~5%:

```python
from acf import acf
import numpy as np
count = total = 0
for seed in range(200):
    y = np.random.default_rng(seed).normal(size=2000)
    a = acf(y, 20)[1:]
    count += (np.abs(a) > 1.96 / np.sqrt(len(y))).sum(); total += 20
print(count / total)  # ~0.05
```

Implication: never react to a single marginal ACF spike at an arbitrary
lag; look for *patterns* (low-lag structure, seasonal lags) or use a
portmanteau test (Ljung–Box) that aggregates across lags.

## 4. MA(1) ACF

$\gamma_0 = (1 + \theta^2)\sigma^2$;
$\gamma_1 = \mathbb{E}[(\varepsilon_t + \theta\varepsilon_{t-1})
(\varepsilon_{t-1} + \theta\varepsilon_{t-2})] = \theta \sigma^2$;
for $k \ge 2$ no shocks overlap, so $\gamma_k = 0$. Hence
$\rho_1 = \theta/(1+\theta^2)$, maximized at $\theta = \pm 1$ where
$|\rho_1| = 1/2$. Since $\theta/(1+\theta^2)$ is invariant under
$\theta \mapsto 1/\theta$, both parameters explain the data equally well —
the invertible root ($|\theta| < 1$) is chosen by convention so the model
has a convergent AR($\infty$) representation.

## 5. AR fit to a random walk

The fit typically returns $\hat\phi_1 \approx 1$, $\hat\phi_2 \approx 0$
(coefficients summing to just under 1), and the residual ACF looks white —
the fit *looks* fine, because a random walk really is an AR(1) with
$\phi = 1$; the model class contains the truth on its boundary. The dangers:

- **Long-horizon forecasts and intervals are wrong in kind.** With
  $\hat\phi$ slightly below 1, forecasts revert to a spurious "mean" and
  the implied forecast variance converges, while the true random walk's
  variance grows linearly forever.
- **Nonstandard inference.** At a unit root, $\hat\phi$'s distribution is
  not asymptotically normal (Dickey–Fuller), and it is biased downward in
  finite samples, so tests/intervals computed the usual way mislead.
- Practical rule from the notes: difference first (or test with ADF/KPSS),
  then model the stationary series.

## 6. AIC vs. BIC

BIC's penalty grows with $T$, so extra parameters must buy ever-larger
likelihood gains as data accumulates — spurious coefficients (whose gain
is $O_p(1)$) get rejected, and BIC selects the true order with probability
$\to 1$ when the truth is in the candidate set (**consistency**). AIC's
fixed penalty tolerates small persistent improvements, which is exactly
right when the true process is *not* in the model class (e.g. the real
world): AIC is asymptotically **efficient** — it minimizes one-step
prediction error among the candidates. Rule of thumb: BIC for "what is the
order," AIC (plus walk-forward validation) for "what forecasts best."

## 7. The 0.95 R² stock model

The two evaluation errors:

1. **Look-ahead leakage**: random folds train on days after the test days;
   with a near-random-walk price level, adjacent days are near-copies, so
   the model just interpolates its own training data. (Predicting the
   *level* also inflates $R^2$ by itself — today's price "explains" ~all of
   tomorrow's variance.)
2. **No temporal test / no baseline**: performance was never measured
   forward-in-time against the strategy it must beat.

Honest evaluation: walk-forward, expanding or rolling window, predicting
*returns* (or differenced prices), scored with MASE (or, for a trading
claim, out-of-sample P&L after costs), against the **naive forecast**
$\hat y_{t+1} = y_t$ — which is nearly optimal for prices. Beating naive
consistently and significantly is the entire game; 0.95 $R^2$ on levels is
consistent with losing to it.

## 8. The off-by-one leak

Including $y_t$ in its own rolling-mean feature hands the model
$\tfrac{1}{7}$ of the answer directly. The ridge contender's walk-forward
MASE improves (on this series from ~0.66 to ~0.63 — modest here because the
leaked value carries only a $1/7$ weight inside one feature, and the ridge
penalty shrinks its coefficient; with a shorter window or weaker
regularization the fictional gain grows) — but *any* improvement is
fictional and disappears in deployment, where $y_t$ doesn't exist at
prediction time. It ships easily because (i) the code *runs* fine — the
feature is computable in backtests, only unavailable live; (ii) the metric
*improves*, so the bug looks like progress; (iii) `t + 1` vs `t` in a slice
is invisible in review unless someone asks "is every feature computable at
the forecast origin?" — which is the review question to institutionalize.

## 9. Steady-state Riccati

(a) Iterating $P \leftarrow \frac{PR}{P+R} + Q$ with $Q = 0.05, R = 1$:

```python
P = 10.0
for _ in range(200):
    P = P * 1.0 / (P + 1.0) + 0.05
print(P, P / (P + 1.0))   # -> P ≈ 0.250, K ≈ 0.200
```

matching the steady-state gain 0.200 printed by `kalman.py`. (The exact
fixed point solves $P^2 - QP - QR = 0$, giving
$P = (Q + \sqrt{Q^2 + 4QR})/2 = 0.25$ here.)

(b) From $P = \frac{Q + \sqrt{Q^2 + 4QR}}{2}$: as $Q \to 0$, $P \to 0$ so
$K = P/(P+R) \to 0$ — the level barely moves, so the filter averages over
long history and mostly ignores each noisy observation. As $R \to 0$,
$K = P/(P+R) \to 1$ — observations are exact, so the filter just adopts
them. The gain is precisely the model-vs-data trust dial.

## 10. Levels vs. differences under trend

Measured (expanding window, refit each step):

| series | levels MASE | differences MASE |
|---|---|---|
| default (`0.05 t`) | ~0.66 | ~0.56 |
| steep (`0.10 t`) | ~0.66 | ~0.56 |

(a) **Differences win** in both settings: $\Delta y_t$ is stationary, so
the trend becomes a small constant to estimate instead of a moving target,
the ridge penalty shrinks coefficients toward a *sensible* zero (rather
than toward an outdated mean level), and adding back $y_{t-1}$ anchors the
forecast at the current level exactly.

(b) **The surprise**: doubling the slope leaves the levels model
essentially unharmed. The extrapolation warning applies to models that
must produce values outside their training range *without access to the
current level*. Here the lag-1 feature hands the model the current level
every step, and refitting at every origin keeps coefficients current — the
model only ever needs to extrapolate one step of trend, which its lag
features absorb. To expose the weakness, remove the crutches: forecast
multi-step recursively (errors compound as predictions drift above all
training targets), drop the lag features and keep only seasonal/calendar
ones, or swap ridge for a tree model, which caps predictions at the
historical max no matter what features it sees. The notes' warning is
really about *model + feature + horizon* combinations, and this exercise
shows the honest way to find out: run the experiment, don't trust the
slogan.
