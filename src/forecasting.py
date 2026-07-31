"""Forecasting as supervised learning with walk-forward validation
(notes/05).

Builds lag features, fits ridge-regularized linear regression inside each
walk-forward fold (all preprocessing inside the training window -- no
leakage), and compares against the naive and seasonal-naive baselines.
Verified on a simulated seasonal AR series where the learned model must
beat both baselines.
"""

import numpy as np


def make_lag_matrix(y, lags):
    """Design matrix of [y_{t-l} for l in lags] with matching targets."""
    lags = sorted(lags)
    max_lag = lags[-1]
    X = np.column_stack([y[max_lag - l : len(y) - l] for l in lags])
    return X, y[max_lag:]


def ridge_fit(X, y, lam=1e-3):
    Xb = np.column_stack([np.ones(len(X)), X])
    d = Xb.shape[1]
    reg = lam * np.eye(d)
    reg[0, 0] = 0.0  # don't shrink the intercept
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def ridge_predict(coef, X):
    return np.column_stack([np.ones(len(X)), X]) @ coef


def walk_forward(y, lags, n_folds=5, test_len=100, lam=1e-3):
    """Expanding-window one-step-ahead evaluation.

    Returns dict of RMSE for the model, naive, and seasonal-naive
    (season inferred as the largest lag).
    """
    max_lag = max(lags)
    season = max_lag
    T = len(y)
    fold_ends = [T - (n_folds - i) * test_len for i in range(n_folds)]

    sq_err = {"model": [], "naive": [], "seasonal_naive": []}
    for start in fold_ends:
        train, test = y[:start], y[start : start + test_len]
        X_tr, t_tr = make_lag_matrix(train, lags)
        coef = ridge_fit(X_tr, t_tr, lam)
        # One-step-ahead predictions over the test block, using true
        # history (rolling origin) -- information up to each t only.
        hist = np.concatenate([train, test])
        for i in range(len(test)):
            t = start + i  # index of the value being predicted
            x = np.array([hist[t - l] for l in sorted(lags)])
            pred = ridge_predict(coef, x[None, :])[0]
            sq_err["model"].append((pred - hist[t]) ** 2)
            sq_err["naive"].append((hist[t - 1] - hist[t]) ** 2)
            sq_err["seasonal_naive"].append((hist[t - season] - hist[t]) ** 2)
    return {k: float(np.sqrt(np.mean(v))) for k, v in sq_err.items()}


def simulate_seasonal_ar(T, season=12, phi=0.6, beta=0.8, sigma=1.0, seed=0):
    """y_t = phi*y_{t-1} + beta*y_{t-season} interactions + noise."""
    rng = np.random.default_rng(seed)
    y = np.zeros(T + 5 * season)
    for t in range(season, len(y)):
        y[t] = (phi * y[t - 1] + beta * (y[t - season] - phi * y[t - season - 1])
                + sigma * rng.standard_normal())
    return y[5 * season:]


if __name__ == "__main__":
    season = 12
    y = simulate_seasonal_ar(T=2000, season=season, seed=9)

    lags = [1, 2, season, season + 1]
    scores = walk_forward(y, lags, n_folds=5, test_len=100)

    print("walk-forward one-step RMSE over 5 folds x 100 steps:")
    for k, v in scores.items():
        print(f"  {k:15s} {v:.3f}")
    skill_naive = 1 - scores["model"] / scores["naive"]
    skill_snaive = 1 - scores["model"] / scores["seasonal_naive"]
    print(f"skill vs naive: {skill_naive:.1%}, vs seasonal naive: {skill_snaive:.1%}")

    assert scores["model"] < scores["naive"], "must beat the naive baseline"
    assert scores["model"] < scores["seasonal_naive"], "must beat seasonal naive"
    # The noise floor is sigma = 1.0; the model should get close to it.
    assert scores["model"] < 1.15
    print("all checks passed")
