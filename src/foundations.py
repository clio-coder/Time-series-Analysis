"""Sample ACF, simulators, and white-noise bands (notes/01).

The __main__ block checks the textbook ACF signatures: white noise stays
inside the +-1.96/sqrt(T) bands, AR(1) decays geometrically like phi^h,
and MA(1) cuts off after lag 1.
"""

import numpy as np


def sample_acf(y, max_lag):
    """Sample autocorrelations rho_hat(1..max_lag), 1/T normalization."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    yc = y - y.mean()
    denom = yc @ yc  # T * gamma_hat(0)
    return np.array(
        [(yc[: T - h] @ yc[h:]) / denom for h in range(1, max_lag + 1)]
    )


def white_noise_band(T, level=1.96):
    """Half-width of the approximate white-noise confidence band."""
    return level / np.sqrt(T)


def simulate_ar1(phi, T, sigma=1.0, seed=0, burn=200):
    rng = np.random.default_rng(seed)
    y = np.zeros(T + burn)
    for t in range(1, T + burn):
        y[t] = phi * y[t - 1] + sigma * rng.standard_normal()
    return y[burn:]


def simulate_ma1(theta, T, sigma=1.0, seed=0):
    rng = np.random.default_rng(seed)
    eps = sigma * rng.standard_normal(T + 1)
    return eps[1:] + theta * eps[:-1]


if __name__ == "__main__":
    T, max_lag = 5000, 10
    band = white_noise_band(T)
    rng = np.random.default_rng(42)

    wn_acf = sample_acf(rng.standard_normal(T), max_lag)
    ar_acf = sample_acf(simulate_ar1(0.7, T, seed=1), max_lag)
    ma_acf = sample_acf(simulate_ma1(0.8, T, seed=2), max_lag)

    print(f"T = {T}, white-noise band = +-{band:.3f}\n")
    print("lag   white-noise   AR(1) phi=0.7 (theory)   MA(1) theta=0.8")
    ma1_rho1 = 0.8 / (1 + 0.8**2)
    for h in range(max_lag):
        theory = 0.7 ** (h + 1)
        print(
            f"{h+1:3d}   {wn_acf[h]:+.3f}       {ar_acf[h]:+.3f} ({theory:+.3f})"
            f"          {ma_acf[h]:+.3f}"
        )

    # White noise: expect ~5% of lags outside the band; allow a little slack.
    assert (np.abs(wn_acf) > band).mean() < 0.3
    # AR(1): geometric decay, matching phi^h within sampling error.
    assert np.abs(ar_acf - 0.7 ** np.arange(1, max_lag + 1)).max() < 0.08
    # MA(1): rho(1) = theta/(1+theta^2), then cutoff to ~0.
    assert abs(ma_acf[0] - ma1_rho1) < 0.05
    assert np.abs(ma_acf[1:]).max() < 3 * band
    print("\nall checks passed")
