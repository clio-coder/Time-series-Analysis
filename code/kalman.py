"""Kalman filter and RTS smoother for linear-Gaussian state-space models.

    z_{t+1} = A z_t + w_t,   w ~ N(0, Q)
    x_t     = C z_t + v_t,   v ~ N(0, R)

The filter alternates predict (push the Gaussian through the dynamics) and
update (condition on the new observation); the smoother runs one backward
pass. Also computes the exact log-likelihood from the innovations. See
notes/04-state-space-kalman.md.
"""

import numpy as np


def kalman_filter(xs, A, C, Q, R, mu0, Sigma0):
    """Run the filter over observations xs (T x d_obs).

    Returns dict with filtered means/covariances, one-step predictions,
    and the log-likelihood.
    """
    xs = np.atleast_2d(np.asarray(xs, dtype=float))
    if xs.shape[0] == 1 and xs.shape[1] > 1:
        xs = xs.T  # allow a 1-D series to be passed directly
    T = xs.shape[0]
    n = A.shape[0]

    filt_mean = np.zeros((T, n))
    filt_cov = np.zeros((T, n, n))
    pred_mean = np.zeros((T, n))
    pred_cov = np.zeros((T, n, n))
    loglik = 0.0

    m, P = mu0, Sigma0
    for t in range(T):
        # Predict (for t=0 the prior is the prediction).
        if t > 0:
            m = A @ filt_mean[t - 1]
            P = A @ filt_cov[t - 1] @ A.T + Q
        pred_mean[t], pred_cov[t] = m, P

        # Update.
        e = xs[t] - C @ m                     # innovation
        S = C @ P @ C.T + R                   # innovation covariance
        K = P @ C.T @ np.linalg.inv(S)        # Kalman gain
        filt_mean[t] = m + K @ e
        filt_cov[t] = (np.eye(n) - K @ C) @ P

        d = len(e)
        _, logdet = np.linalg.slogdet(S)
        loglik += -0.5 * (d * np.log(2 * np.pi) + logdet + e @ np.linalg.solve(S, e))

    return {
        "filt_mean": filt_mean,
        "filt_cov": filt_cov,
        "pred_mean": pred_mean,
        "pred_cov": pred_cov,
        "loglik": float(loglik),
    }


def rts_smoother(filt, A):
    """Rauch-Tung-Striebel backward pass over kalman_filter output."""
    fm, fP = filt["filt_mean"], filt["filt_cov"]
    pm, pP = filt["pred_mean"], filt["pred_cov"]
    T, n = fm.shape

    sm = np.zeros_like(fm)
    sP = np.zeros_like(fP)
    sm[-1], sP[-1] = fm[-1], fP[-1]
    for t in range(T - 2, -1, -1):
        J = fP[t] @ A.T @ np.linalg.inv(pP[t + 1])
        sm[t] = fm[t] + J @ (sm[t + 1] - pm[t + 1])
        sP[t] = fP[t] + J @ (sP[t + 1] - pP[t + 1]) @ J.T
    return {"smooth_mean": sm, "smooth_cov": sP}


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    T = 300
    q, r = 0.05, 1.0  # slow-moving level, noisy observations

    # Local level model: latent random walk observed in noise.
    level = np.cumsum(rng.normal(0, np.sqrt(q), T))
    obs = level + rng.normal(0, np.sqrt(r), T)

    A = np.array([[1.0]])
    C = np.array([[1.0]])
    Q = np.array([[q]])
    R = np.array([[r]])

    filt = kalman_filter(obs, A, C, Q, R, mu0=np.zeros(1), Sigma0=np.eye(1) * 10)
    smooth = rts_smoother(filt, A)

    def rmse(est):
        return float(np.sqrt(np.mean((est - level) ** 2)))

    print(f"Local level model, T={T}, state noise q={q}, obs noise r={r}\n")
    print(f"RMSE of raw observations vs. true level: {rmse(obs):.3f}")
    print(f"RMSE of filtered state estimate:         {rmse(filt['filt_mean'][:, 0]):.3f}")
    print(f"RMSE of smoothed state estimate:         {rmse(smooth['smooth_mean'][:, 0]):.3f}")
    print(f"\nLog-likelihood of the data: {filt['loglik']:.2f}")
    print(
        "\nExpected ordering: smoothed < filtered < raw. The filter cuts"
        "\nobservation noise using the past; the smoother also uses the future."
    )
