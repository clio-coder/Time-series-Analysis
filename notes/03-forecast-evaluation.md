# 3. Forecast Evaluation

CS229's generalization story — training error understates test error;
validate on held-out data — carries over, but temporal dependence changes
*how* you hold data out. This chapter is the methodological core of the
repo: most real-world forecasting failures are evaluation failures.

## Why i.i.d. cross-validation is invalid

Random K-fold CV puts future observations in training folds and past
observations in test folds. Two distinct sins:

1. **Look-ahead leakage.** The model trains on $y_{t+1}$ while being tested
   on $y_t$; with autocorrelated data, neighboring points practically give
   the answer away. Scores become wildly optimistic.
2. **Distribution shift.** The deployed model will forecast the *future*
   under possibly drifted conditions; random CV never measures that.

## Walk-forward (rolling-origin) validation

Simulate deployment: pick an initial training window, forecast the next
point(s), then advance the origin and repeat.

```
train [1 .. t0]        → forecast t0+1 .. t0+h
train [1 .. t0+1]      → forecast t0+2 .. t0+1+h     (expanding window)
...
train [t-w+1 .. t]     → forecast t+1 .. t+h          (rolling window)
```

- **Expanding window** uses all history — right when the process is stable.
- **Rolling window** of fixed width $w$ adapts to drift at the cost of
  variance — right when old data misleads.
- Refit every step (expensive, cleanest) or every $k$ steps.

`src/walk_forward.py` implements expanding-window evaluation with
refitting and runs a bake-off between the baselines and models below.

## Metrics

For forecast errors $e_t = y_t - \hat{y}_t$:

- **MAE** $= \text{mean}|e_t|$ — robust, in the series' units.
- **RMSE** $= \sqrt{\text{mean}(e_t^2)}$ — punishes large misses; the
  natural companion of squared-error training.
- **MAPE** $= \text{mean}|e_t / y_t|$ — scale-free but explodes near
  $y_t = 0$ and asymmetrically penalizes over-forecasting. Avoid unless
  the series is strictly positive and far from zero.
- **MASE** $= \text{MAE} / \text{MAE}_{\text{naive, in-sample}}$ —
  scale-free, well-defined at zero, and self-benchmarking: MASE $< 1$
  means "beats the naive forecast." Recommended default.

## Baselines are non-negotiable

- **Naive**: $\hat{y}_{t+1} = y_t$. Optimal for a random walk — which many
  real series (prices!) approximately are.
- **Seasonal naive**: $\hat{y}_{t+1} = y_{t+1-m}$ for season length $m$.
- **Historical mean**: optimal for white noise around a constant.

A sophisticated model that cannot beat these on walk-forward MASE is worse
than useless — it adds complexity and risk for negative value. Much of
published "ML beats statistics on time series" work dissolves against
properly-evaluated naive baselines; run the baselines first, always.

## Leakage checklist

Beyond fold design, leakage sneaks in through preprocessing — every one of
these must be computed on the training window only, then *applied* forward:

- normalization/standardization statistics
- differencing/detrending parameters, seasonal indices
- feature scalers, PCA rotations, imputation values
- hyperparameters (order selection included — selecting $p$ on the full
  series then "validating" on its tail is quiet leakage)

The symptom of leakage is always the same: great backtest, dead live model.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problems 7–8.
