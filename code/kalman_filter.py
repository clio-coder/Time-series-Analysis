"""Kalman filter on the local level model (note 04).

Truth: a random-walk level x_t. Observed: y_t = x_t + noise. The filter's
running estimate of the level should track the truth much better than the
raw observations do, and the steady-state gain should match the closed-form
value for the local level model.
"""

import numpy as np


def kalman_filter(y, A, C, Q, R, mu0, Sigma0):
    """Generic linear-Gaussian Kalman filter (matrices as 2-D arrays).

    Returns (filtered means, filtered covariances, gains, log-likelihood).
    """
    A, C, Q, R = (np.atleast_2d(m) for m in (A, C, Q, R))
    n_obs = len(y)
    dim = A.shape[0]
    means = np.zeros((n_obs, dim))
    covs = np.zeros((n_obs, dim, dim))
    gains = np.zeros((n_obs, dim))
    loglik = 0.0

    x, P = np.atleast_1d(np.asarray(mu0, float)), np.atleast_2d(Sigma0)
    for t in range(n_obs):
        if t > 0:  # predict (the prior at t=0 already is the prediction)
            x = A @ x
            P = A @ P @ A.T + Q
        # update
        e = y[t] - C @ x                      # innovation
        S = C @ P @ C.T + R                   # innovation covariance
        K = P @ C.T @ np.linalg.inv(S)        # Kalman gain
        x = x + K @ e
        P = (np.eye(dim) - K @ C) @ P
        means[t], covs[t], gains[t] = x, P, K[:, 0]
        loglik += -0.5 * (np.log(2 * np.pi * S[0, 0]) + e[0] ** 2 / S[0, 0])
    return means, covs, gains, loglik


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    n, q, r = 2000, 0.1, 1.0

    # Simulate the local level model.
    level = np.cumsum(rng.normal(0, np.sqrt(q), n))       # hidden random walk
    y = level + rng.normal(0, np.sqrt(r), n)              # noisy observations

    means, covs, gains, loglik = kalman_filter(
        y.reshape(-1, 1), A=[[1.0]], C=[[1.0]], Q=[[q]], R=[[r]],
        mu0=[0.0], Sigma0=[[10.0]])
    est = means[:, 0]

    rmse_raw = np.sqrt(np.mean((y - level) ** 2))
    rmse_kf = np.sqrt(np.mean((est - level) ** 2))
    print(f"RMSE of raw observations vs true level: {rmse_raw:.3f}")
    print(f"RMSE of Kalman filtered estimate:       {rmse_kf:.3f}")
    print(f"Log-likelihood: {loglik:.1f}")

    # Steady-state gain for the local level model: with ratio lam = q/r,
    # K = (lam + sqrt(lam^2 + 4 lam)) / (2 + lam + sqrt(lam^2 + 4 lam)).
    lam = q / r
    disc = np.sqrt(lam ** 2 + 4 * lam)
    k_theory = (lam + disc) / (2 + lam + disc)
    k_final = gains[-1, 0]
    print(f"Steady-state Kalman gain: {k_final:.4f} (closed form: {k_theory:.4f})")
    print("(Equivalent to exponential smoothing with that gain -- note 04.)")

    assert rmse_kf < 0.6 * rmse_raw, "filtering should beat raw observations"
    assert abs(k_final - k_theory) < 1e-4, (k_final, k_theory)
    print("\nOK: filter tracks the hidden level and matches steady-state theory.")
