"""Walk-forward (rolling-origin) forecast evaluation.

Bake-off on a synthetic trend + weekly-seasonal + AR-noise series:

  1. naive               y_hat_{t+1} = y_t
  2. seasonal naive      y_hat_{t+1} = y_{t+1-m}
  3. AR(p) on first differences (chapter 2)
  4. ridge regression on lag/seasonal/rolling features (chapter 5)

Every forecaster sees only data up to the forecast origin and is refit at
every step — simulated deployment, no leakage. Metrics: RMSE, MAE, MASE.

Run:  python src/walk_forward.py
"""

from __future__ import annotations

import numpy as np

from ar_model import ARModel


def make_series(T: int = 600, season: int = 7, seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(T)
    trend = 0.05 * t
    seasonal = 2.0 * np.sin(2 * np.pi * t / season) + 1.0 * np.cos(4 * np.pi * t / season)
    noise = np.zeros(T)
    for i in range(1, T):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0, 0.8)
    return 10 + trend + seasonal + noise


# --- forecasters: each maps history -> one-step-ahead prediction ----------

def naive(history: np.ndarray, season: int) -> float:
    return history[-1]


def seasonal_naive(history: np.ndarray, season: int) -> float:
    return history[-season]


def ar_on_differences(history: np.ndarray, season: int, p: int = 7) -> float:
    """Difference to remove the trend, fit AR(p), forecast, integrate back."""
    dy = np.diff(history)
    model = ARModel(p).fit(dy)
    return history[-1] + model.forecast(dy, horizon=1)[0]


def _features(y: np.ndarray, t: int, season: int) -> np.ndarray:
    """Leakage-safe features for predicting y[t]: everything ends at t-1."""
    lags = y[t - 3: t][::-1]                     # y_{t-1}, y_{t-2}, y_{t-3}
    seasonal_lag = y[t - season]
    rolling_mean = y[t - season: t].mean()
    return np.concatenate([lags, [seasonal_lag, rolling_mean, 1.0]])


def ridge_features(history: np.ndarray, season: int, lam: float = 1.0) -> float:
    """Ridge regression on lag + seasonal + rolling-mean features."""
    start = season  # first t with a full feature window
    X = np.array([_features(history, t, season) for t in range(start, len(history))])
    y = history[start:]
    d = X.shape[1]
    reg = lam * np.eye(d)
    reg[-1, -1] = 0.0  # don't penalize the intercept
    theta = np.linalg.solve(X.T @ X + reg, X.T @ y)
    x_next = _features(np.append(history, np.nan), len(history), season)
    return float(theta @ x_next)


# --- evaluation harness ---------------------------------------------------

def walk_forward(y: np.ndarray, forecaster, season: int,
                 initial: int = 200) -> np.ndarray:
    """Expanding-window one-step-ahead errors, refitting at every origin."""
    errors = []
    for t in range(initial, len(y)):
        pred = forecaster(y[:t], season)
        errors.append(y[t] - pred)
    return np.array(errors)


def mase_denominator(y: np.ndarray, initial: int) -> float:
    """In-sample one-step naive MAE on the initial training window."""
    return float(np.mean(np.abs(np.diff(y[:initial]))))


if __name__ == "__main__":
    season, initial = 7, 200
    y = make_series()
    scale = mase_denominator(y, initial)

    contenders = [
        ("naive", naive),
        ("seasonal naive", seasonal_naive),
        ("AR(7) on differences", ar_on_differences),
        ("ridge lag/seasonal features", ridge_features),
    ]

    print(f"Walk-forward, expanding window, refit every step "
          f"({len(y) - initial} one-step forecasts)\n")
    print(f"{'model':<30}{'RMSE':>8}{'MAE':>8}{'MASE':>8}")
    results = {}
    for name, fn in contenders:
        e = walk_forward(y, fn, season, initial)
        rmse = float(np.sqrt(np.mean(e ** 2)))
        mae = float(np.mean(np.abs(e)))
        results[name] = mae / scale
        print(f"{name:<30}{rmse:8.3f}{mae:8.3f}{mae / scale:8.3f}")

    print("\nMASE < 1 beats the naive baseline; the structured models")
    print("should clear that bar on this trending, seasonal series.")
    assert results["AR(7) on differences"] < 1.0
    assert results["ridge lag/seasonal features"] < 1.0
    print("OK: both models beat naive under honest evaluation.")
