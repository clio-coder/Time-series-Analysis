# 5. Machine Learning for Time Series

Everything from CS229's supervised toolbox — regularized linear models,
trees/boosting, neural networks — forecasts time series well, *if* the
problem is framed and evaluated correctly. The framing is this chapter;
the evaluation rules were chapter 3.

## Reduction to supervised learning

Choose a horizon $h$ and build a design matrix from the past:

$$
x_t = \big(\underbrace{y_{t-1}, \ldots, y_{t-p}}_{\text{lags}},\
\underbrace{\bar{y}^{(w)}_{t-1}, \sigma^{(w)}_{t-1}}_{\text{rolling stats}},\
\underbrace{\text{dow}_t, \text{month}_t}_{\text{calendar}},\
\underbrace{z_t}_{\text{exogenous}}\big)
\longrightarrow \text{target } y_{t+h-1}
$$

Then fit any regressor. With only lag features and a linear model this *is*
the AR model of chapter 2 — the reduction strictly generalizes it.

Feature notes:

- **Rolling statistics** (means, stds, mins/maxes over trailing windows)
  must end at $t-1$: a window that includes $y_t$ leaks the target's
  neighborhood. Off-by-one bugs here are the most common leakage source.
- **Calendar features**: day-of-week/month as categoricals for trees, or
  sine/cosine encodings for linear/NN models.
- **Exogenous covariates** must be values you would actually *have* at
  prediction time — use the forecast of tomorrow's temperature, not the
  recorded actual.

## Multi-step strategies

- **Recursive**: train one-step model, feed predictions back in.
  Parsimonious; errors compound.
- **Direct**: train a separate model per horizon $h$. No compounding; more
  models, and horizons are fit independently.
- **Multi-output**: one model emits the whole $h$-vector (natural for NNs).

Empirically direct tends to win at longer horizons; recursive at short.

## Handling non-stationarity

Tree ensembles **cannot extrapolate** outside the target range they saw —
a boosted model trained on an uptrending series flatlines at the historical
max. Standard fixes: model differences $\Delta y_t$ instead of levels,
or detrend first and add the trend back. Linear models extrapolate but
still benefit from the same stabilization. (This is chapter 2's
differencing lesson resurfacing inside ML.)

## Deep sequence models, briefly

RNNs/LSTMs and temporal convolutions consume the sequence directly instead
of hand-built lag features; attention/Transformer variants and pretrained
"foundation" forecasters extend this. They shine with **many related
series** (thousands of SKUs, sensors) where cross-series patterns can be
learned — the global-model setting. On a single moderate-length series,
chapter 2's ARIMA or the feature-based reduction above, properly
validated, is very hard to beat; the M-competitions have made this point
repeatedly. Earn complexity: baseline → AR/ARIMA → features + GBM → deep,
advancing only on walk-forward evidence.

## The bake-off (`src/walk_forward.py`)

The script generates a trending + seasonal + AR-noise series and
walk-forward-evaluates, with refitting at every origin:

1. naive and seasonal-naive baselines,
2. AR($p$) on first differences (chapter 2's model, applied per its own
   differencing advice),
3. ridge regression on lag + seasonal-lag + rolling-mean features
   (this chapter's reduction).

Output is a MASE/RMSE table. The point isn't which model wins this
particular synthetic series — it's the harness: every number comes from
simulated deployment with leakage-safe features, so the comparison means
something.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problem 10.
