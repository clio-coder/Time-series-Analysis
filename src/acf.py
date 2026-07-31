"""Autocorrelation (ACF) and partial autocorrelation (PACF) from scratch.

Run:  python src/acf.py

Prints ACF/PACF for simulated white noise, AR(2), and MA(2) series so the
identification patterns (cut-off vs. decay) can be read straight off the
numbers.
"""

from __future__ import annotations

import numpy as np


def acf(y: np.ndarray, max_lag: int) -> np.ndarray:
    """Sample autocorrelations rho_0..rho_max_lag.

    All lags share the lag-0 denominator, which keeps the estimated
    autocovariance sequence positive semidefinite.
    """
    y = np.asarray(y, dtype=float)
    d = y - y.mean()
    denom = d @ d
    return np.array([1.0] + [
        (d[k:] @ d[:-k]) / denom for k in range(1, max_lag + 1)
    ])


def _ar_ols(y: np.ndarray, p: int) -> np.ndarray:
    """Least-squares AR(p) coefficients (no intercept; y should be centered)."""
    X = np.column_stack([y[p - i - 1: len(y) - i - 1] for i in range(p)])
    coef, *_ = np.linalg.lstsq(X, y[p:], rcond=None)
    return coef


def pacf(y: np.ndarray, max_lag: int) -> np.ndarray:
    """Partial autocorrelations phi_kk for k = 1..max_lag.

    phi_kk is the last coefficient of an AR(k) fit — the correlation of y_t
    with y_{t-k} after regressing away the intervening lags.
    """
    y = np.asarray(y, dtype=float) - np.mean(y)
    return np.array([_ar_ols(y, k)[-1] for k in range(1, max_lag + 1)])


def simulate_ar(coefs, n: int, sigma: float = 1.0, seed: int = 0,
                burn: int = 500) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = len(coefs)
    y = np.zeros(n + burn)
    eps = rng.normal(0, sigma, n + burn)
    coefs = np.asarray(coefs, dtype=float)
    for t in range(p, n + burn):
        y[t] = coefs @ y[t - p: t][::-1] + eps[t]
    return y[burn:]


def simulate_ma(coefs, n: int, sigma: float = 1.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q = len(coefs)
    eps = rng.normal(0, sigma, n + q)
    theta = np.concatenate([[1.0], coefs])
    return np.array([theta @ eps[t + q: t - 1 if t else None: -1]
                     for t in range(n)])


def _show(name: str, y: np.ndarray, max_lag: int = 8) -> None:
    band = 1.96 / np.sqrt(len(y))
    a, pc = acf(y, max_lag)[1:], pacf(y, max_lag)
    print(f"{name}  (n={len(y)}, white-noise band ±{band:.3f})")
    print("  lag :" + "".join(f"{k:8d}" for k in range(1, max_lag + 1)))
    print("  ACF :" + "".join(f"{v:8.3f}" for v in a))
    print("  PACF:" + "".join(f"{v:8.3f}" for v in pc))
    print()


if __name__ == "__main__":
    n = 2000
    rng = np.random.default_rng(42)

    _show("White noise            ", rng.normal(size=n))
    _show("AR(2): phi=(0.6, 0.25) ", simulate_ar([0.6, 0.25], n))
    _show("MA(2): theta=(0.7, 0.4)", simulate_ma([0.7, 0.4], n))

    print("Expected patterns: white noise inside the band everywhere;")
    print("AR(2) PACF cuts off after lag 2 while its ACF decays;")
    print("MA(2) ACF cuts off after lag 2 while its PACF decays.")
