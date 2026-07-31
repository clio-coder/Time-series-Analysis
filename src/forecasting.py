"""Forecasting as supervised learning, with honest evaluation (notes/05).

Simulates two years of daily data (trend + weekly seasonality + AR(1) noise),
builds lag/seasonal/trend features, and evaluates one-step-ahead ridge
regression by walk-forward validation against naive and seasonal-naive
baselines. A deliberately leaky evaluation (shuffled k-fold on the same
model) runs alongside to quantify how much future-leakage flatters the score.
"""

import numpy as np

LAGS = (1, 2, 3, 7, 14)
ROLL = 7  # trailing-window mean over y_{t-1} .. y_{t-ROLL}


def simulate(T, rng):
    """Trend + weekly seasonality + AR(1) noise, deliberately NON-stationary:
    the trend has a slow nonmonotonic cycle and the seasonal amplitude drifts
    upward over time. Real series drift like this -- and drift is exactly what
    makes shuffled cross-validation lie (see the demo's protocol comparison).
    """
    t = np.arange(T)
    trend = 0.015 * t + 4.0 * np.sin(2 * np.pi * t / 450.0)
    amplitude = 1.0 + 2.0 * t / T              # seasonality triples over time
    weekly = np.array([0.0, -0.6, -0.9, -0.3, 0.6, 2.2, 2.8])[t % 7] * amplitude
    noise = np.zeros(T)
    for i in range(1, T):
        noise[i] = 0.7 * noise[i - 1] + rng.normal(0.0, 0.7)
    return trend + weekly + noise


def build_features(y):
    """Feature matrix and aligned targets for one-step-ahead prediction.

    Row for time t uses only information available strictly before t:
    lagged values, a trailing rolling mean, day-of-week dummies, and t itself.
    Rows start at t = max(LAGS) so every lag exists.
    """
    T = len(y)
    t0 = max(max(LAGS), ROLL)
    rows = range(t0, T)
    feats = []
    for t in rows:
        row = [y[t - lag] for lag in LAGS]
        row.append(y[t - ROLL:t].mean())
        dow = np.zeros(7)
        dow[t % 7] = 1.0
        row.extend(dow[:-1])         # drop one dummy: intercept handles it
        row.append(t / T)            # normalized trend
        feats.append(row)
    return np.array(feats), y[t0:], t0


def ridge_fit(X, y, lam):
    """Standardize on the given data only, then solve the ridge normal equations."""
    mean, std = X.mean(axis=0), X.std(axis=0) + 1e-12
    Xs = (X - mean) / std
    Xs = np.column_stack([np.ones(len(Xs)), Xs])
    k = Xs.shape[1]
    reg = lam * np.eye(k)
    reg[0, 0] = 0.0                  # don't penalize the intercept
    theta = np.linalg.solve(Xs.T @ Xs + reg, Xs.T @ y)
    return theta, mean, std


def ridge_predict(model, X):
    theta, mean, std = model
    Xs = (X - mean) / std
    return np.column_stack([np.ones(len(Xs)), Xs]) @ theta


def walk_forward(X, y, initial, lam, refit_every=7):
    """Expanding-window one-step-ahead predictions for t >= initial."""
    preds = np.empty(len(y) - initial)
    model = None
    for i, t in enumerate(range(initial, len(y))):
        if model is None or i % refit_every == 0:
            model = ridge_fit(X[:t], y[:t], lam)
        preds[i] = ridge_predict(model, X[t:t + 1])[0]
    return preds


def shuffled_cv(X, y, lam, n_folds, rng):
    """The WRONG protocol: random folds ignore time; test errors are polluted
    by models trained on the test points' future. For comparison only."""
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, n_folds)
    errs = np.empty(len(y))
    for f in range(n_folds):
        test = folds[f]
        train = np.concatenate([folds[g] for g in range(n_folds) if g != f])
        model = ridge_fit(X[train], y[train], lam)
        errs[test] = y[test] - ridge_predict(model, X[test])
    return errs


def metrics(y_true, y_pred):
    err = y_true - y_pred
    return float(np.sqrt(np.mean(err**2))), float(np.mean(np.abs(err)))


def main():
    rng = np.random.default_rng(11)
    T, lam, initial = 730, 1.0, 400
    y = simulate(T, rng)
    X, target, t0 = build_features(y)

    preds = walk_forward(X, target, initial, lam)
    test = target[initial:]
    test_times = np.arange(t0 + initial, T)

    naive = y[test_times - 1]
    seasonal_naive = y[test_times - 7]

    rmse_m, mae_m = metrics(test, preds)
    rmse_n, mae_n = metrics(test, naive)
    rmse_s, mae_s = metrics(test, seasonal_naive)

    print(f"Walk-forward one-step evaluation on the last {len(test)} days "
          f"(train starts with {initial} rows):\n")
    print(f"{'model':<22} {'RMSE':>7} {'MAE':>7} {'MASE':>7}")
    for name, (r, m) in [("ridge + features", (rmse_m, mae_m)),
                         ("naive (y[t-1])", (rmse_n, mae_n)),
                         ("seasonal naive (y[t-7])", (rmse_s, mae_s))]:
        print(f"{name:<22} {r:>7.3f} {m:>7.3f} {m / mae_s:>7.3f}")
    print("\n(MASE scaled by the seasonal-naive MAE; < 1 beats that baseline.)")

    errs = shuffled_cv(X, target, lam, n_folds=5, rng=rng)
    rmse_leaky = float(np.sqrt(np.mean(errs[initial:] ** 2)))
    print(f"\nLeaky protocol (shuffled 5-fold CV, same model & features):")
    print(f"  apparent RMSE = {rmse_leaky:.3f}   vs honest walk-forward "
          f"{rmse_m:.3f}")
    print(f"  future leakage flatters the score by "
          f"{100 * (rmse_m - rmse_leaky) / rmse_m:.1f}%")


if __name__ == "__main__":
    main()
