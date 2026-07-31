# 5. Forecasting as Supervised Learning

The classical models of notes 2–4 are generative stories. There is a more
pragmatic route that reuses the entire CS229 supervised-learning stack:
**turn forecasting into regression on lagged features**.

## 5.1 The reduction

To predict $y_{t+h}$ from information available at time $t$, build examples

$$x^{(t)} = \big(y_t, y_{t-1}, \dots, y_{t-p+1},\; \text{calendar
features},\; \text{rolling stats},\; \text{exogenous covariates}\big),
\qquad \text{target } y_{t+h},$$

and fit any regressor — linear (then an AR model is the special case),
trees, boosting, neural nets. Everything from CS229 applies: features,
regularization, bias–variance, model selection.

Two standard strategies for multi-step horizons:

- **Recursive**: fit a one-step model, iterate it forward feeding
  predictions back in (what AR forecasting does). One model; errors
  compound.
- **Direct**: fit a separate model per horizon $h$. More models; each is a
  clean single-shot regression, often more robust at long horizons.

## 5.2 The cardinal sin: leakage

Every serious forecasting mistake is some version of information from the
future contaminating training or features:

- **Random train/test splits** put future rows in the training set —
  temporal correlation means the model has effectively seen the test set.
- **Features computed over the full series** (a global mean/std used to
  normalize, a rolling window centered rather than trailing) leak future
  values into the past.
- **Target-adjacent preprocessing** (detrending/differencing fit on all
  data before splitting) does the same more subtly.

Rule: at training row $t$, every input must be computable from data with
timestamp $\le t$ only. Fit all preprocessing inside the training window.

## 5.3 Honest evaluation: walk-forward validation

The time-series replacement for cross-validation:

```
for each fold origin t_0 < t_1 < ... (expanding or rolling window):
    train on data up to t_i
    predict the next block (t_i, t_i + horizon]
    record errors
aggregate errors across folds
```

- **Expanding window** uses all history each fold; **rolling window** keeps
  a fixed length, more robust when the process drifts.
- Metrics: RMSE/MAE in the original units; **MASE** (errors scaled by the
  naive forecast's in-sample MAE) for scale-free comparison across series.

## 5.4 Respect the baselines

Two trivial forecasters are shockingly hard to beat and must always be in
the comparison:

- **Naive / random walk**: $\hat y_{t+1} = y_t$. Optimal if the series is a
  random walk — approximately true for many economic/financial series.
- **Seasonal naive**: $\hat y_{t+1} = y_{t+1-m}$ (same period last cycle).

A complex model that fails to beat the naive baseline out-of-sample is
worse than useless — it adds variance without signal. Beating naive by a
consistent margin across folds is the real bar for "this model works."

## 5.5 When ML models earn their keep

- Many related series (retail SKUs, sensors) → pooled/global models can
  share strength across series, where classical per-series models can't.
- Rich exogenous drivers (promotions, weather, holidays).
- Nonlinearities and interactions that AR/state-space linearity misses.

For a single short series with modest structure, the classical models of
notes 2–4 — with their exact likelihoods and coherent uncertainty — are
usually the better tool. Know both; validate honestly; let walk-forward
error decide.
