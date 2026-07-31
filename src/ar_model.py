"""AR(p) by conditional least squares (notes/02).

Fitting an autoregression is ordinary linear regression on lagged values:
build the lag design matrix and solve the normal equations. Includes the
stability check (companion-matrix spectral radius) and recursive
multi-step forecasting. Verified by parameter recovery on simulated data.
"""

import numpy as np


class ARModel:
    def __init__(self, p):
        self.p = p
        self.intercept_ = None
        self.phi_ = None
        self.sigma2_ = None

    def _design(self, y):
        p = self.p
        X = np.column_stack(
            [np.ones(len(y) - p)] + [y[p - j - 1 : len(y) - j - 1] for j in range(p)]
        )
        return X, y[p:]

    def fit(self, y):
        y = np.asarray(y, dtype=float)
        X, target = self._design(y)
        coef, *_ = np.linalg.lstsq(X, target, rcond=None)
        self.intercept_, self.phi_ = coef[0], coef[1:]
        resid = target - X @ coef
        self.sigma2_ = resid @ resid / (len(target) - self.p - 1)
        return self

    def is_stable(self):
        """Stationarity check: companion matrix spectral radius < 1."""
        p = self.p
        companion = np.zeros((p, p))
        companion[0] = self.phi_
        companion[1:, :-1] = np.eye(p - 1)
        return np.abs(np.linalg.eigvals(companion)).max() < 1.0

    def mean(self):
        return self.intercept_ / (1.0 - self.phi_.sum())

    def forecast(self, y, horizon):
        """Recursive h-step forecasts from the end of y."""
        history = list(np.asarray(y, dtype=float)[-self.p:])
        out = []
        for _ in range(horizon):
            nxt = self.intercept_ + self.phi_ @ np.array(history[::-1])
            out.append(nxt)
            history = history[1:] + [nxt]
        return np.array(out)


def simulate_ar(c, phi, T, sigma=1.0, seed=0, burn=500):
    phi = np.asarray(phi, dtype=float)
    p = len(phi)
    rng = np.random.default_rng(seed)
    y = np.zeros(T + burn)
    for t in range(p, T + burn):
        y[t] = c + phi @ y[t - p : t][::-1] + sigma * rng.standard_normal()
    return y[burn:]


if __name__ == "__main__":
    true_c, true_phi, sigma = 1.0, np.array([0.6, -0.3]), 0.8
    y = simulate_ar(true_c, true_phi, T=20_000, sigma=sigma, seed=7)

    model = ARModel(p=2).fit(y)
    print(f"true   c={true_c:.3f}  phi={true_phi}  sigma2={sigma**2:.3f}")
    print(
        f"fitted c={model.intercept_:.3f}  phi={np.round(model.phi_, 3)}"
        f"  sigma2={model.sigma2_:.3f}"
    )
    print(f"stable: {model.is_stable()}  implied mean: {model.mean():.3f}"
          f"  sample mean: {y.mean():.3f}")

    fc = model.forecast(y, horizon=50)
    print(f"forecast: 1-step {fc[0]:+.3f} ... 50-step {fc[-1]:+.3f}"
          f" (should approach the mean)")

    assert abs(model.intercept_ - true_c) < 0.05
    assert np.abs(model.phi_ - true_phi).max() < 0.02
    assert abs(model.sigma2_ - sigma**2) < 0.03
    assert model.is_stable()
    assert abs(model.mean() - y.mean()) < 0.05
    # Long-horizon forecasts converge to the unconditional mean.
    assert abs(fc[-1] - model.mean()) < 0.05

    # Overfit check: an AR(6) on the same data should put ~0 weight on
    # the extra lags.
    big = ARModel(p=6).fit(y)
    assert np.abs(big.phi_[2:]).max() < 0.03
    print("all checks passed")
