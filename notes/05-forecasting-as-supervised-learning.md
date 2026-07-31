# 5. Forecasting as Supervised Learning

The modern practical recipe: turn the forecasting problem into a regression
dataset and use the full CS229 toolkit — features, regularization, model
selection. The catch is that **evaluation** must respect time, and most of the
ways this recipe fails are evaluation failures.

## 5.1 The reduction

To forecast $h$ steps ahead, build examples

$$
x_t = \big(\underbrace{y_{t-1}, \dots, y_{t-p}}_{\text{lags}},\ \underbrace{\text{calendar}_t}_{\text{seasonal dummies}},\ \underbrace{\bar y_{t-1:t-k}}_{\text{rolling stats}}, \dots\big)
\qquad \rightarrow \qquad
\text{target } y_{t+h-1},
$$

and fit any regressor $f_\theta$. With linear $f$ and lag features only, this
*is* the AR model of note 2 — the reduction strictly generalizes it. Useful
feature families:

- **Lags** of the target (and of related series).
- **Seasonal encodings**: day-of-week/month dummies, or Fourier pairs
  $\sin(2\pi k t / s), \cos(2\pi k t / s)$ for period $s$.
- **Trend**: $t$ itself (linear) or growth transforms.
- **Rolling statistics**: moving means/stds over trailing windows.

For multi-step forecasts, either iterate a one-step model (feeding predictions
back in — simple, but errors compound) or train a **direct** model per horizon
(the target above with each desired $h$) — more robust at long horizons, at
the cost of fitting several models.

## 5.2 Regularization

Lag + seasonal features are many and collinear; plain least squares overfits.
Ridge regression

$$
\hat\theta = \arg\min_\theta \|X\theta - y\|^2 + \lambda \|\theta\|^2
= (X^\top X + \lambda I)^{-1} X^\top y
$$

is the standard first tool (CS229: MAP estimation with a Gaussian prior).
Standardize features first so the penalty treats them symmetrically; don't
penalize the intercept. Choose $\lambda$ by time-respecting validation
(below), never by shuffled CV.

## 5.3 Evaluation that respects time

**The cardinal sin is leakage from the future.** Shuffled $k$-fold CV puts
observations from *after* the test point into training; with autocorrelated
data this inflates scores badly and selects overfit models.

**Walk-forward (rolling-origin) validation** is the honest protocol:

```
train [1 .. t0]        -> predict t0+1 .. t0+h
train [1 .. t0+h]      -> predict t0+h+1 .. t0+2h
train [1 .. t0+2h]     -> ...
```

Every prediction is made by a model fit only on data that precedes it —
exactly the deployment situation. Aggregate the errors across folds.

Other leakage traps: computing feature standardization, imputation, or
rolling statistics over the full series before splitting (fit them on the
training window only); tuning hyperparameters on the test period; and
resetting the model with future data between folds.

**Baselines are non-negotiable.** Always report against:

- **Naive**: $\hat y_{t+h} = y_t$ (optimal for a random walk).
- **Seasonal naive**: $\hat y_{t+h} = y_{t+h-s}$ (last season's value).

Sophisticated models frequently fail to beat these on noisy series — that is a
finding, not a bug in the protocol. Standard metrics: RMSE and MAE (scale of
the data), MASE (MAE scaled by the naive method's MAE — $< 1$ means "beats
naive").

## 5.4 When does ML beat classical models?

Rules of thumb consistent with forecasting-competition results (M4/M5):

- Short, univariate, stable series → simple statistical models (exponential
  smoothing, ARIMA) are very hard to beat.
- Many related series, rich covariates (prices, promotions, holidays),
  nonlinear effects → feature-based ML (gradient-boosted trees) and global
  models trained across series win.
- Either way, the honest-evaluation machinery of §5.3 decides — never
  in-sample fit.

## 5.5 The demo

[`forecasting.py`](../src/forecasting.py) simulates a series with trend +
weekly seasonality + AR(1) noise — deliberately **nonstationary**: the trend
has a slow nonmonotonic cycle and the seasonal amplitude drifts upward, the
way real series drift. It builds lag/seasonal/trend features and
walk-forward-evaluates one-step-ahead: ridge regression vs naive vs seasonal
naive, reporting RMSE, MAE, and MASE. The feature model clearly beats both
baselines, and a deliberately leaky evaluation (shuffled CV on the same model
and features) runs alongside, scoring several percent better than the honest
protocol — the gap between the two numbers is the size of the lie, and it is
precisely the drift that creates it: models trained with access to the future
have already seen the regime the test points live in. On a perfectly
stationary, well-specified problem the two protocols would roughly agree —
which is why leakage so often goes unnoticed on toy benchmarks and then bites
in production.
