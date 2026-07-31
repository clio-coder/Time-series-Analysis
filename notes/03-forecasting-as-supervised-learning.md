# 3. Forecasting as Supervised Learning

Any regression method from CS229 becomes a forecaster once the series is
recast as a supervised dataset. The transformation is the easy part; the
discipline around evaluation is where time series punishes carelessness.

## The lag-feature construction

To predict $h$ steps ahead with $p$ lags, build examples

$$\mathbf{x}^{(t)} = \big(x_{t-1},\, x_{t-2},\, \dots,\, x_{t-p},\; \text{exogenous features}_t\big),
\qquad y^{(t)} = x_{t+h-1}$$

Linear regression on pure lag features *is* an AR(p) model (note 2). The
same table feeds ridge/lasso, kernel regression, trees, or neural nets.
Useful extra features: calendar indicators (day-of-week, month), rolling
means and variances over trailing windows, and known-in-advance exogenous
variables. Every feature must be computable **at prediction time** — a
rolling mean must trail, never center.

## Multi-step strategies

- **Recursive:** fit a one-step model, iterate it $h$ times feeding
  predictions back in. One model; errors compound.
- **Direct:** fit a separate model per horizon $h$, each predicting
  $x_{t+h}$ from features at time $t$. More models; no compounding, but
  each horizon has fewer effective examples.

Recursive tends to win for clean, well-specified dynamics; direct is more
robust to model misspecification.

## Evaluation: respect the arrow of time

Random train/test splits and ordinary $k$-fold cross-validation are
**invalid** for time series: examples are dependent, so shuffling leaks
the future into training (a form of the data-leakage failure mode —
train/test contamination — warned about in ML practice generally). The
correct protocol is **walk-forward validation**:

1. Train on $x_1, \dots, x_n$; predict $x_{n+1}$ (or $x_{n+h}$).
2. Extend the training window to include the truth; step forward; repeat.
3. Aggregate errors over all steps.

Either an **expanding** window (use all history) or a **rolling** window
(fixed length — better under drift) works; both only ever test on data
strictly after everything trained on. See the implementation in
[code/demo.py](../code/demo.py).

## Baselines

Always report a naive baseline before celebrating a model:

- **Persistence:** $\hat{x}_{t+1} = x_t$ — unbeatable on a random walk.
- **Historical mean**, and **seasonal persistence** $\hat{x}_{t+1} = x_{t+1-s}$.

A sophisticated model that fails to beat persistence is a negative result,
and near-unit-root series make this outcome common.

## Bias–variance in the time-series setting

The CS229 bias–variance story carries over with a twist: increasing lag
order $p$ (or model flexibility) always improves in-sample fit but
inflates variance, and dependence between examples means the *effective*
sample size is smaller than $T$ — overfitting arrives sooner than i.i.d.
intuition suggests. Controls: penalized criteria (AIC/BIC, note 2),
regularization (ridge shrinks lag coefficients gracefully), and
walk-forward error as the final arbiter.

Two more time-series-specific failure modes:

- **Spurious regression:** two independent trending/random-walk series
  show high $R^2$ against each other. Difference to stationarity first.
- **Distribution shift:** the process itself drifts (regime changes), so
  recent data matters more — rolling windows and periodic refits are the
  standard mitigation.
