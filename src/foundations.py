"""Foundations: sample ACF, white-noise testing, canonical processes (notes/01).

Simulates white noise, a stationary AR(1), and a random walk, then computes
sample autocorrelations and the Ljung-Box portmanteau statistic for each. The
chi-square p-value is computed from scratch via the regularized incomplete
gamma function, so the module needs nothing beyond NumPy.
"""

import math

import numpy as np


# ---- special functions (for the chi-square survival function) -------------

def _gammq(a, x):
    """Regularized upper incomplete gamma Q(a, x) = Gamma(a,x)/Gamma(a)."""
    if x < 0 or a <= 0:
        raise ValueError("bad arguments to _gammq")
    if x == 0:
        return 1.0
    if x < a + 1:  # series expansion for P(a, x); Q = 1 - P
        term = 1.0 / a
        total = term
        denom = a
        for _ in range(1000):
            denom += 1.0
            term *= x / denom
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        p = total * math.exp(-x + a * math.log(x) - math.lgamma(a))
        return 1.0 - p
    # continued fraction (Lentz) for Q directly
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return math.exp(-x + a * math.log(x) - math.lgamma(a)) * h


def chi2_sf(x, df):
    """P(chi2_df > x)."""
    return _gammq(df / 2.0, x / 2.0)


# ---- ACF and Ljung-Box -----------------------------------------------------

def sample_acf(y, max_lag):
    """Sample autocorrelations rho(1..max_lag), 1/T normalization (notes/01)."""
    y = np.asarray(y, dtype=float)
    T = len(y)
    yc = y - y.mean()
    gamma0 = float(yc @ yc) / T
    return np.array([
        float(yc[h:] @ yc[:-h]) / T / gamma0 for h in range(1, max_lag + 1)
    ])


def ljung_box(y, m):
    """Ljung-Box Q over the first m lags. Returns (Q, p_value)."""
    T = len(y)
    rho = sample_acf(y, m)
    Q = T * (T + 2) * float(np.sum(rho**2 / (T - np.arange(1, m + 1))))
    return Q, chi2_sf(Q, m)


# ---- canonical simulators --------------------------------------------------

def simulate_ar1(phi, sigma, T, rng, burn=200):
    eps = rng.normal(0.0, sigma, T + burn)
    y = np.zeros(T + burn)
    for t in range(1, T + burn):
        y[t] = phi * y[t - 1] + eps[t]
    return y[burn:]


def main():
    rng = np.random.default_rng(0)
    T, m, max_lag = 1000, 10, 5
    band = 1.96 / math.sqrt(T)

    series = {
        "white noise": rng.normal(0, 1, T),
        "AR(1), phi=0.8": simulate_ar1(0.8, 1.0, T, rng),
        "random walk": np.cumsum(rng.normal(0, 1, T)),
    }
    series["differenced random walk"] = np.diff(series["random walk"])

    print(f"T={T}; ACF null band = +/-{band:.3f}; Ljung-Box uses m={m} lags\n")
    print(f"{'series':<26} " +
          " ".join(f"rho({h})" for h in range(1, max_lag + 1)) +
          f" {'Q':>9} {'p-value':>8}")
    for name, y in series.items():
        rho = sample_acf(y, max_lag)
        Q, p = ljung_box(y, m)
        cells = " ".join(f"{r:>6.3f}" for r in rho)
        print(f"{name:<26} {cells} {Q:>9.1f} {p:>8.4f}")

    print("\nChecks against theory:")
    rho_ar = sample_acf(series["AR(1), phi=0.8"], max_lag)
    theory = 0.8 ** np.arange(1, max_lag + 1)
    print(f"  AR(1) sample ACF vs 0.8^h: max gap = "
          f"{np.max(np.abs(rho_ar - theory)):.3f}")
    print("  white noise: p large => cannot reject whiteness (correct)")
    print("  random walk: ACF ~1 at all lags, p ~ 0 (nonstationary dependence)")
    print("  differencing the walk restores whiteness")


if __name__ == "__main__":
    main()
