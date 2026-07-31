"""Simulators for the benchmark processes in notes 01-02.

All generators return a 1-D numpy array of length n. ARMA simulation
discards a burn-in prefix so the returned sample is (approximately) from
the stationary distribution.
"""

import numpy as np


def white_noise(n, sigma=1.0, rng=None):
    rng = rng or np.random.default_rng()
    return rng.normal(0.0, sigma, n)


def random_walk(n, sigma=1.0, rng=None):
    rng = rng or np.random.default_rng()
    return np.cumsum(rng.normal(0.0, sigma, n))


def arma(n, phi=(), theta=(), sigma=1.0, c=0.0, rng=None, burn=500):
    """Simulate ARMA(p, q): y_t = c + sum phi_i y_{t-i} + e_t + sum theta_j e_{t-j}."""
    rng = rng or np.random.default_rng()
    phi, theta = np.asarray(phi, float), np.asarray(theta, float)
    p, q = len(phi), len(theta)
    total = n + burn
    e = rng.normal(0.0, sigma, total)
    y = np.zeros(total)
    for t in range(total):
        ar = sum(phi[i] * y[t - 1 - i] for i in range(p) if t - 1 - i >= 0)
        ma = sum(theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= 0)
        y[t] = c + ar + e[t] + ma
    return y[burn:]


def ar(n, phi, **kw):
    return arma(n, phi=phi, **kw)


def ma(n, theta, **kw):
    return arma(n, theta=theta, **kw)


def describe(name, y):
    print(f"{name:<28} mean={y.mean():+.3f}  std={y.std():.3f}  "
          f"lag-1 corr={np.corrcoef(y[:-1], y[1:])[0, 1]:+.3f}")


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 5000
    describe("white noise", white_noise(n, rng=rng))
    describe("AR(1)  phi=0.8", ar(n, [0.8], rng=rng))
    describe("AR(1)  phi=-0.8", ar(n, [-0.8], rng=rng))
    describe("MA(1)  theta=0.7", ma(n, [0.7], rng=rng))
    describe("ARMA(1,1) 0.7/0.3", arma(n, [0.7], [0.3], rng=rng))
    describe("random walk", random_walk(n, rng=rng))

    # Theory checks (note 02): AR(1) lag-1 corr ~ phi; MA(1) lag-1 corr
    # ~ theta / (1 + theta^2); AR(1) variance ~ sigma^2 / (1 - phi^2).
    y = ar(n, [0.8], rng=rng)
    rho1 = np.corrcoef(y[:-1], y[1:])[0, 1]
    assert abs(rho1 - 0.8) < 0.05, rho1
    assert abs(y.var() - 1 / (1 - 0.64)) < 0.3, y.var()
    z = ma(n, [0.7], rng=rng)
    rho1_ma = np.corrcoef(z[:-1], z[1:])[0, 1]
    assert abs(rho1_ma - 0.7 / (1 + 0.49)) < 0.05, rho1_ma
    print("\nOK: sample moments match the closed-form AR(1)/MA(1) theory.")
