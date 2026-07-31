"""Kalman filter and RTS smoother for linear-Gaussian state space (notes/04).

    z_{t+1} = A z_t + w_t,   w ~ N(0, Q)
    y_t     = C z_t + v_t,   v ~ N(0, R)

The filter runs predict/update recursions for p(z_t | y_1..t); the
Rauch-Tung-Striebel smoother makes one backward pass for p(z_t | y_1..T).
The demo tracks 1-D constant-velocity motion from noisy position-only
measurements: filtering cuts the measurement RMSE by ~40%, smoothing by ~70%,
the *unobserved* velocity is recovered, and the innovations are checked for
whiteness (the standard model diagnostic).
"""

import numpy as np


class KalmanFilter:
    def __init__(self, A, C, Q, R, mu0, Sigma0):
        self.A, self.C = np.atleast_2d(A), np.atleast_2d(C)
        self.Q, self.R = np.atleast_2d(Q), np.atleast_2d(R)
        self.mu0, self.Sigma0 = np.asarray(mu0, float), np.atleast_2d(Sigma0)

    def filter(self, ys):
        """Forward pass. Returns dict of filtered/predicted moments and loglik."""
        A, C, Q, R = self.A, self.C, self.Q, self.R
        T = len(ys)
        n = A.shape[0]
        mu_f = np.empty((T, n))       # E[z_t | y_1..t]
        P_f = np.empty((T, n, n))
        mu_p = np.empty((T, n))       # E[z_t | y_1..t-1]
        P_p = np.empty((T, n, n))
        innov = np.empty((T, self.C.shape[0]))
        loglik = 0.0

        mu, P = self.mu0, self.Sigma0
        for t, y in enumerate(np.atleast_2d(np.asarray(ys, float).reshape(T, -1))):
            mu_p[t], P_p[t] = mu, P
            e = y - C @ mu                          # innovation
            S = C @ P @ C.T + R
            K = np.linalg.solve(S.T, (P @ C.T).T).T  # P C' S^{-1}
            mu = mu + K @ e
            P = (np.eye(n) - K @ C) @ P
            mu_f[t], P_f[t] = mu, P
            innov[t] = e
            _, logdet = np.linalg.slogdet(S)
            loglik -= 0.5 * (len(e) * np.log(2 * np.pi) + logdet
                             + float(e @ np.linalg.solve(S, e)))
            # next prediction
            mu, P = A @ mu, A @ P @ A.T + Q
        return {"mu_f": mu_f, "P_f": P_f, "mu_p": mu_p, "P_p": P_p,
                "innovations": innov, "loglik": loglik}

    def smooth(self, ys):
        """RTS smoother. Returns (smoothed means, smoothed covariances)."""
        res = self.filter(ys)
        A, Q = self.A, self.Q
        mu_f, P_f = res["mu_f"], res["P_f"]
        T, n = mu_f.shape
        mu_s = mu_f.copy()
        P_s = P_f.copy()
        for t in range(T - 2, -1, -1):
            P_pred = A @ P_f[t] @ A.T + Q
            J = np.linalg.solve(P_pred.T, (P_f[t] @ A.T).T).T
            mu_s[t] = mu_f[t] + J @ (mu_s[t + 1] - A @ mu_f[t])
            P_s[t] = P_f[t] + J @ (P_s[t + 1] - P_pred) @ J.T
        return mu_s, P_s, res


def main():
    rng = np.random.default_rng(3)
    dt, T = 1.0, 300
    A = np.array([[1.0, dt], [0.0, 1.0]])        # constant velocity
    C = np.array([[1.0, 0.0]])                    # observe position only
    q = 0.02                                      # process noise intensity
    Q = q * np.array([[dt**3 / 3, dt**2 / 2],
                      [dt**2 / 2, dt]])
    sigma_obs = 2.0
    R = np.array([[sigma_obs**2]])

    # Simulate ground truth and noisy position measurements.
    z = np.zeros((T, 2))
    z[0] = [0.0, 0.5]
    chol = np.linalg.cholesky(Q + 1e-12 * np.eye(2))
    for t in range(1, T):
        z[t] = A @ z[t - 1] + chol @ rng.normal(size=2)
    ys = z[:, 0] + rng.normal(0.0, sigma_obs, T)

    kf = KalmanFilter(A, C, Q, R, mu0=[0.0, 0.0], Sigma0=np.eye(2) * 10.0)
    mu_s, _, res = kf.smooth(ys)
    mu_f = res["mu_f"]

    def rmse(a, b):
        return float(np.sqrt(np.mean((a - b) ** 2)))

    print(f"1-D constant-velocity tracking, T={T}, "
          f"position-only observations (sigma={sigma_obs})\n")
    print("Position RMSE vs ground truth:")
    print(f"  raw observations : {rmse(ys, z[:, 0]):.3f}")
    print(f"  Kalman filtered  : {rmse(mu_f[:, 0], z[:, 0]):.3f}")
    print(f"  RTS smoothed     : {rmse(mu_s[:, 0], z[:, 0]):.3f}")
    print("\nVelocity RMSE (velocity is never observed):")
    print(f"  Kalman filtered  : {rmse(mu_f[:, 1], z[:, 1]):.3f}")
    print(f"  RTS smoothed     : {rmse(mu_s[:, 1], z[:, 1]):.3f}")

    e = res["innovations"].ravel()[20:]  # drop transient before steady state
    lag1 = float(np.corrcoef(e[:-1], e[1:])[0, 1])
    print(f"\nInnovation whiteness check: lag-1 autocorr = {lag1:+.3f} "
          f"(band +/-{1.96 / np.sqrt(len(e)):.3f})")
    print(f"Filter log-likelihood: {res['loglik']:.1f}")


if __name__ == "__main__":
    main()
