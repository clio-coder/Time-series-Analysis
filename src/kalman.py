"""Kalman filter and RTS smoother for linear-Gaussian state-space models.

    x_{t+1} = A x_t + w_t,   w ~ N(0, Q)
    y_t     = C x_t + v_t,   v ~ N(0, R)

Demo: a local-level model (random-walk level observed in noise). The script
verifies that (a) filtering beats using raw observations as state
estimates, and (b) smoothing beats filtering, measured in MSE against the
true simulated states.

Run:  python src/kalman.py
"""

from __future__ import annotations

import numpy as np


def kalman_filter(y: np.ndarray, A: np.ndarray, C: np.ndarray,
                  Q: np.ndarray, R: np.ndarray,
                  x0: np.ndarray, P0: np.ndarray):
    """Forward pass. y has shape (T, obs_dim).

    Returns dict with filtered means/covariances, one-step predictions,
    and the innovations log-likelihood.
    """
    T = len(y)
    n = A.shape[0]
    x_pred = np.zeros((T, n)); P_pred = np.zeros((T, n, n))
    x_filt = np.zeros((T, n)); P_filt = np.zeros((T, n, n))
    loglik = 0.0

    x, P = x0, P0
    for t in range(T):
        # Predict.
        if t > 0:
            x = A @ x_filt[t - 1]
            P = A @ P_filt[t - 1] @ A.T + Q
        x_pred[t], P_pred[t] = x, P

        # Update on y_t (Gaussian conditioning).
        S = C @ P @ C.T + R                      # innovation covariance
        innov = y[t] - C @ x
        K = P @ C.T @ np.linalg.inv(S)           # Kalman gain
        x_filt[t] = x + K @ innov
        P_filt[t] = (np.eye(n) - K @ C) @ P

        sign, logdet = np.linalg.slogdet(S)
        loglik -= 0.5 * (len(innov) * np.log(2 * np.pi) + logdet
                         + innov @ np.linalg.solve(S, innov))

    return {"x_pred": x_pred, "P_pred": P_pred,
            "x_filt": x_filt, "P_filt": P_filt, "loglik": loglik}


def rts_smoother(filt: dict, A: np.ndarray):
    """Backward Rauch-Tung-Striebel pass; returns smoothed means/covs."""
    x_filt, P_filt = filt["x_filt"], filt["P_filt"]
    x_pred, P_pred = filt["x_pred"], filt["P_pred"]
    T, n = x_filt.shape
    x_smooth = x_filt.copy()
    P_smooth = P_filt.copy()
    for t in range(T - 2, -1, -1):
        J = P_filt[t] @ A.T @ np.linalg.inv(P_pred[t + 1])
        x_smooth[t] = x_filt[t] + J @ (x_smooth[t + 1] - x_pred[t + 1])
        P_smooth[t] = P_filt[t] + J @ (P_smooth[t + 1] - P_pred[t + 1]) @ J.T
    return x_smooth, P_smooth


def simulate_local_level(T: int, q: float, r: float, seed: int = 0):
    """Random-walk level x observed as y = x + noise."""
    rng = np.random.default_rng(seed)
    x = np.cumsum(rng.normal(0, np.sqrt(q), T))
    y = x + rng.normal(0, np.sqrt(r), T)
    return x, y


if __name__ == "__main__":
    T, q, r = 500, 0.05, 1.0
    true_x, y = simulate_local_level(T, q, r, seed=3)

    A = np.eye(1); C = np.eye(1)
    Q = np.array([[q]]); R = np.array([[r]])
    filt = kalman_filter(y[:, None], A, C, Q, R,
                         x0=np.zeros(1), P0=np.eye(1) * 10.0)
    x_smooth, _ = rts_smoother(filt, A)

    mse = lambda est: float(np.mean((est - true_x) ** 2))
    mse_obs = mse(y)
    mse_filt = mse(filt["x_filt"][:, 0])
    mse_smooth = mse(x_smooth[:, 0])

    print("Local-level model: x_{t+1} = x_t + w,  y_t = x_t + v")
    print(f"  signal/noise: Q={q}, R={r},  T={T}")
    print(f"  MSE vs true level — raw observations: {mse_obs:.4f}")
    print(f"  MSE vs true level — Kalman filtered:  {mse_filt:.4f}")
    print(f"  MSE vs true level — RTS smoothed:     {mse_smooth:.4f}")
    print(f"  innovations log-likelihood: {filt['loglik']:.1f}")

    assert mse_filt < mse_obs, "filtering should beat raw observations"
    assert mse_smooth < mse_filt, "smoothing should beat filtering"

    # The filter's steady-state gain interpolates model vs. data trust.
    S = C @ filt["P_pred"][-1] @ C.T + R
    K = (filt["P_pred"][-1] @ C.T @ np.linalg.inv(S))[0, 0]
    print(f"  steady-state Kalman gain: {K:.3f} "
          "(0 = trust model, 1 = trust observation)")
    print("OK: filter and smoother behave as theory predicts.")
