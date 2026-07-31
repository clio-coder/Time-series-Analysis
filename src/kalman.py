"""Kalman filter and RTS smoother for linear-Gaussian models (notes/04).

    z_{t+1} = A z_t + w_t,   w ~ N(0, Q)
    y_t     = C z_t + v_t,   v ~ N(0, R)

The filter also accumulates the exact innovations log-likelihood. Verified
on a tracked constant-velocity target: filtered RMSE must beat the raw
measurements, smoothed RMSE must beat filtered, and the log-likelihood
must peak near the true measurement noise.
"""

import numpy as np


def kalman_filter(y, A, C, Q, R, mu0, Sigma0):
    """Returns (filtered means, filtered covs, predicted means,
    predicted covs, log-likelihood)."""
    T = len(y)
    d = A.shape[0]
    zf = np.zeros((T, d))
    Pf = np.zeros((T, d, d))
    zp = np.zeros((T, d))
    Pp = np.zeros((T, d, d))
    loglik = 0.0

    z_pred, P_pred = mu0, Sigma0
    for t in range(T):
        zp[t], Pp[t] = z_pred, P_pred
        # Update
        e = y[t] - C @ z_pred
        S = C @ P_pred @ C.T + R
        K = P_pred @ C.T @ np.linalg.inv(S)
        zf[t] = z_pred + K @ e
        Pf[t] = (np.eye(d) - K @ C) @ P_pred
        sign, logdet = np.linalg.slogdet(S)
        loglik += -0.5 * (len(e) * np.log(2 * np.pi) + logdet
                          + e @ np.linalg.solve(S, e))
        # Predict
        z_pred = A @ zf[t]
        P_pred = A @ Pf[t] @ A.T + Q
    return zf, Pf, zp, Pp, loglik


def rts_smoother(A, zf, Pf, zp, Pp):
    """Backward pass; returns (smoothed means, smoothed covs)."""
    T, d = zf.shape
    zs = zf.copy()
    Ps = Pf.copy()
    for t in range(T - 2, -1, -1):
        J = Pf[t] @ A.T @ np.linalg.inv(Pp[t + 1])
        zs[t] = zf[t] + J @ (zs[t + 1] - zp[t + 1])
        Ps[t] = Pf[t] + J @ (Ps[t + 1] - Pp[t + 1]) @ J.T
    return zs, Ps


if __name__ == "__main__":
    # Constant-velocity tracking: state (position, velocity), observe
    # noisy position.
    dt, q, r = 1.0, 0.05, 4.0
    A = np.array([[1.0, dt], [0.0, 1.0]])
    C = np.array([[1.0, 0.0]])
    Q = q * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    R = np.array([[r]])

    rng = np.random.default_rng(5)
    T = 400
    z = np.zeros((T, 2))
    z[0] = [0.0, 1.0]
    for t in range(1, T):
        z[t] = A @ z[t - 1] + rng.multivariate_normal(np.zeros(2), Q)
    y = z[:, :1] @ C[:, :1].T + np.sqrt(r) * rng.standard_normal((T, 1))

    mu0, Sigma0 = np.zeros(2), 10.0 * np.eye(2)
    zf, Pf, zp, Pp, ll = kalman_filter(y, A, C, Q, R, mu0, Sigma0)
    zs, Ps = rts_smoother(A, zf, Pf, zp, Pp)

    rmse = lambda est: np.sqrt(np.mean((est - z[:, 0]) ** 2))
    raw_rmse = rmse(y[:, 0])
    filt_rmse = rmse(zf[:, 0])
    smooth_rmse = rmse(zs[:, 0])
    print(f"position RMSE  raw {raw_rmse:.3f} | filtered {filt_rmse:.3f}"
          f" | smoothed {smooth_rmse:.3f}")
    print(f"log-likelihood at true params: {ll:.1f}")

    assert filt_rmse < raw_rmse, "filter must beat raw measurements"
    assert smooth_rmse < filt_rmse, "smoother must beat filter"

    # The innovations likelihood should prefer the true measurement noise:
    # profile over R and check the max is near r = 4.
    grid = [1.0, 2.0, 4.0, 8.0, 16.0]
    lls = [
        kalman_filter(y, A, C, Q, np.array([[g]]), mu0, Sigma0)[4]
        for g in grid
    ]
    best = grid[int(np.argmax(lls))]
    print("profile loglik over R:",
          {g: round(l, 1) for g, l in zip(grid, lls)})
    assert best == 4.0, "likelihood should peak at the true R"
    print("all checks passed")
