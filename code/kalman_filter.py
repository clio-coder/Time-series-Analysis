"""Kalman filter and RTS smoother on a constant-velocity tracking problem.

Companion to notes/04-kalman-filter-state-space.md.

Latent state z = (position, velocity) evolves with small process noise; we
observe only a very noisy position. The demo verifies the textbook error
ordering

    smoothed error  <=  filtered error  <=  raw measurement error

and demonstrates h-step forecasting from the final filtered state.
"""

import numpy as np

rng = np.random.default_rng(3)

DT = 1.0
A = np.array([[1.0, DT],
              [0.0, 1.0]])
C = np.array([[1.0, 0.0]])
Q = np.diag([1e-4, 1e-3])   # process noise: velocity drifts slowly
R = np.array([[4.0]])       # observation noise: position +/- 2 (std)
MU0 = np.zeros(2)
SIGMA0 = np.eye(2) * 10.0
T = 400


def simulate():
    z = np.empty((T, 2))
    x = np.empty((T, 1))
    z[0] = [0.0, 1.0]  # start at origin moving right
    x[0] = C @ z[0] + rng.multivariate_normal(np.zeros(1), R)
    for t in range(1, T):
        z[t] = A @ z[t - 1] + rng.multivariate_normal(np.zeros(2), Q)
        x[t] = C @ z[t] + rng.multivariate_normal(np.zeros(1), R)
    return z, x


def kalman_filter(x):
    """Forward pass. Returns filtered and one-step-predicted moments."""
    mu_f = np.empty((T, 2));   S_f = np.empty((T, 2, 2))   # mu_{t|t}, Sigma_{t|t}
    mu_p = np.empty((T, 2));   S_p = np.empty((T, 2, 2))   # mu_{t|t-1}, Sigma_{t|t-1}
    mu, S = MU0, SIGMA0
    for t in range(T):
        # predict
        if t > 0:
            mu, S = A @ mu, A @ S @ A.T + Q
        mu_p[t], S_p[t] = mu, S
        # update
        K = S @ C.T @ np.linalg.inv(C @ S @ C.T + R)
        mu = mu + (K @ (x[t] - C @ mu)).ravel()
        S = (np.eye(2) - K @ C) @ S
        mu_f[t], S_f[t] = mu, S
    return mu_f, S_f, mu_p, S_p


def rts_smoother(mu_f, S_f, mu_p, S_p):
    """Backward pass: p(z_t | x_{1:T})."""
    mu_s = mu_f.copy()
    S_s = S_f.copy()
    for t in range(T - 2, -1, -1):
        J = S_f[t] @ A.T @ np.linalg.inv(S_p[t + 1])
        mu_s[t] = mu_f[t] + J @ (mu_s[t + 1] - mu_p[t + 1])
        S_s[t] = S_f[t] + J @ (S_s[t + 1] - S_p[t + 1]) @ J.T
    return mu_s, S_s


def main():
    z, x = simulate()
    mu_f, S_f, mu_p, S_p = kalman_filter(x)
    mu_s, _ = rts_smoother(mu_f, S_f, mu_p, S_p)

    # skip the first 20 steps so the filter has burned in
    raw_rmse = np.sqrt(np.mean((x[20:, 0] - z[20:, 0]) ** 2))
    filt_rmse = np.sqrt(np.mean((mu_f[20:, 0] - z[20:, 0]) ** 2))
    smooth_rmse = np.sqrt(np.mean((mu_s[20:, 0] - z[20:, 0]) ** 2))
    print(f"position RMSE  raw observations: {raw_rmse:.3f}")
    print(f"position RMSE  Kalman filtered:  {filt_rmse:.3f}")
    print(f"position RMSE  RTS smoothed:     {smooth_rmse:.3f}")
    assert smooth_rmse < filt_rmse < raw_rmse, "expected smoothed < filtered < raw"

    # velocity is never observed, yet the filter recovers it
    vel_rmse = np.sqrt(np.mean((mu_f[20:, 1] - z[20:, 1]) ** 2))
    print(f"velocity RMSE  (unobserved!):    {vel_rmse:.3f}")
    assert vel_rmse < 0.5, "filter should infer the unobserved velocity"

    # h-step forecast: iterate the predict step from the last filtered state
    h = 10
    mu, true_future = mu_f[-1], z[-1]
    for _ in range(h):
        mu = A @ mu
    print(f"{h}-step position forecast: {mu[0]:8.2f}  (last filtered pos {mu_f[-1, 0]:.2f}, vel {mu_f[-1, 1]:.2f})")
    expected = mu_f[-1, 0] + h * DT * mu_f[-1, 1]
    assert abs(mu[0] - expected) < 1e-9, "CV forecast should be pos + h*dt*vel"

    print("\nOK: filter beats raw data, smoother beats filter, velocity inferred")


if __name__ == "__main__":
    main()
