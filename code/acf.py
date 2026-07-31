"""Sample autocovariance, autocorrelation (ACF), and partial
autocorrelation (PACF).

The PACF is computed from the ACF with the Durbin-Levinson recursion: the
lag-h partial autocorrelation is the last coefficient of the best linear
predictor of X_t from its previous h values. See notes/01-fundamentals.md.
"""

import numpy as np


def autocovariance(x, max_lag):
    """Sample autocovariances gamma_hat(0..max_lag), 1/T convention."""
    x = np.asarray(x, dtype=float)
    T = len(x)
    xc = x - x.mean()
    return np.array(
        [np.dot(xc[: T - h], xc[h:]) / T for h in range(max_lag + 1)]
    )


def acf(x, max_lag):
    """Sample autocorrelations rho_hat(0..max_lag)."""
    gamma = autocovariance(x, max_lag)
    return gamma / gamma[0]


def pacf(x, max_lag):
    """Sample partial autocorrelations alpha_hat(1..max_lag) via
    Durbin-Levinson. Returns an array of length max_lag (lag 0 omitted;
    it is trivially 1)."""
    rho = acf(x, max_lag)
    alpha = np.zeros(max_lag)
    phi_prev = np.zeros(0)
    for h in range(1, max_lag + 1):
        if h == 1:
            phi_hh = rho[1]
        else:
            num = rho[h] - np.dot(phi_prev, rho[h - 1 : 0 : -1])
            den = 1.0 - np.dot(phi_prev, rho[1:h])
            phi_hh = num / den
        # Update all coefficients of the order-h predictor.
        phi = np.empty(h)
        phi[-1] = phi_hh
        phi[: h - 1] = phi_prev - phi_hh * phi_prev[::-1]
        alpha[h - 1] = phi_hh
        phi_prev = phi
    return alpha


def bartlett_band(T):
    """~95% significance band for the ACF/PACF of white noise."""
    return 1.96 / np.sqrt(T)


def _bar(value, scale=30):
    n = int(round(abs(value) * scale))
    bar = "#" * n
    return f"{bar:<{scale}}"


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    T = 2000

    # AR(2): x_t = 0.6 x_{t-1} - 0.3 x_{t-2} + w_t
    x = np.zeros(T)
    w = rng.standard_normal(T)
    for t in range(2, T):
        x[t] = 0.6 * x[t - 1] - 0.3 * x[t - 2] + w[t]

    max_lag = 10
    band = bartlett_band(T)
    r = acf(x, max_lag)
    a = pacf(x, max_lag)

    print(f"AR(2) sample, T={T}.  95% white-noise band: +/-{band:.3f}\n")
    print("lag    ACF                                     PACF")
    for h in range(1, max_lag + 1):
        acf_sig = "*" if abs(r[h]) > band else " "
        pacf_sig = "*" if abs(a[h - 1]) > band else " "
        print(
            f"{h:3d}  {r[h]:+.3f}{acf_sig} {_bar(r[h])} "
            f"{a[h - 1]:+.3f}{pacf_sig} {_bar(a[h - 1])}"
        )
    print(
        "\nExpected signature: ACF decays gradually, PACF cuts off sharply"
        "\nafter lag 2 (the true AR order). '*' marks lags outside the band."
    )
