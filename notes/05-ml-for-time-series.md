# 5. Machine Learning for Time Series (the CS229 bridge)

Classical models (notes 02–04) *are* machine learning models in light
disguise. This note makes the correspondences explicit, then covers what
changes when you bring the general CS229 toolkit to sequential data.

## Correspondences

| Time-series object | CS229 counterpart |
|---|---|
| AR(p) fit | Linear regression (least squares) on lagged features |
| Yule–Walker | Method of moments for the same regression |
| ARMA via state space + EM | Latent-variable models, EM (mixtures, factor analysis) |
| Kalman filter | Inference in a continuous-state HMM; LQG estimation |
| AIC/BIC order selection | Model selection, bias–variance trade-off |
| Ljung–Box residual check | Diagnostics: is anything left to learn? |
| Local level model | Exponential smoothing with a principled gain |

## Forecasting as supervised learning

Turn a series into a design matrix by **windowing**: predict $y_t$ from
features of the past,

$$x_t = \left( y_{t-1}, \dots, y_{t-p},\; \text{rolling means/stds},\; \text{calendar dummies},\; \text{known covariates} \right)$$

then apply *any* CS229 regressor — linear regression recovers AR;
regularized (ridge/lasso) versions handle many lags gracefully; trees and
neural networks capture nonlinearity and interactions. Useful feature
families:

- **Lags** of the target (and of covariates), chosen via ACF/PACF or CV.
- **Rolling statistics**: windowed means, stds, mins/maxes — local level
  and volatility.
- **Calendar/seasonal encodings**: day-of-week or month dummies, or
  $\sin/\cos(2\pi t / s)$ pairs for smooth seasonality.
- **Trend terms**: $t$, or piecewise-linear basis.

Two rules that don't exist in i.i.d. learning:

1. **No leakage.** Every feature for predicting $y_t$ must be computable
   from information available *strictly before* $t$. Centered rolling
   windows, "future" covariates, and full-sample normalization all leak.
   Even the mean used to standardize features must come from the training
   period only.
2. **Multi-step strategy.** For horizon $h > 1$: either iterate one-step
   predictions (compounds model bias) or train a *direct* model per horizon
   (more models, no compounding). Both are legitimate; compare on
   validation data.

## Cross-validation without cheating

Random K-fold CV is **invalid**: shuffling puts the future in the training
set, and dependence between neighboring points inflates scores. Use
**forward chaining** (expanding-window CV):

```text
fold 1:  train [1 .. k]        validate [k+1  .. k+m]
fold 2:  train [1 .. k+m]      validate [k+m+1 .. k+2m]
fold 3:  train [1 .. k+2m]     validate ...
```

Optionally leave a **gap** between train and validation to break serial
correlation at the boundary. The final test set is the last segment,
touched once. Baselines to beat before celebrating: the **naive forecast**
$\hat{y}_{t+1} = y_t$, the seasonal naive $\hat{y}_{t+1} = y_{t+1-s}$, and
the historical mean. On near-random-walk data (asset prices!) the naive
forecast is embarrassingly hard to beat — a model with impressive-looking
$R^2$ that merely learned $\hat y_{t+1} \approx y_t$ has learned nothing.

## Evaluation metrics

MSE/MAE on the held-out horizon; MAPE if scale-free errors are wanted
(beware zeros); **MASE** (MAE scaled by the naive forecast's MAE) is the
robust default — MASE < 1 means "beats naive."

## When classical vs. ML?

- **Short, clean, univariate, strong seasonality** → ARIMA/state-space
  shine; they encode structure that data alone can't teach a flexible model.
- **Many related series, rich covariates, nonlinearities** → windowed ML
  (gradient boosting is a strong default) or sequence neural networks.
- Hybrids are common: model trend/seasonality classically, learn residuals
  with ML — or use classical forecasts as features.

## Checklist

- [ ] I can name the CS229 counterpart of each classical estimator.
- [ ] I can list three leakage traps in feature construction.
- [ ] I can draw the forward-chaining CV diagram from memory.
- [ ] I know why beating the naive forecast is the real bar.
