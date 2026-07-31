"""AR(p) modeling: least-squares fit, forecasting, order selection.

Fitting an AR(p) is linear regression on lagged values — the design matrix
stacks (1, x_{t-1}, ..., x_{t-p}) rows and the normal equations from the
CS229 linear regression notes give the coefficients (solved here via
lstsq for numerical stability). See notes/02-ar-ma-arma.md.
"""

import numpy as np


class ARModel:
    """AR(p) fit by conditional least squares."""

    def __init__(self, p):
        if p < 1:
            raise ValueError("AR order p must be >= 1")
        self.p = p
        self.intercept = None
        self.coef = None       # (phi_1, ..., phi_p)
        self.sigma2 = None     # residual noise variance (MLE)
        self.n_obs = None      # number of regression rows

    def _design(self, x):
        p = self.p
        rows = len(x) - p
        X = np.ones((rows, p + 1))
        for j in range(1, p + 1):
            X[:, j] = x[p - j : len(x) - j]
        y = x[p:]
        return X, y

    def fit(self, x):
        x = np.asarray(x, dtype=float)
        if len(x) <= self.p + 1:
            raise ValueError("series too short for this order")
        X, y = self._design(x)
        beta, _, _, _ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ beta
        self.intercept = beta[0]
        self.coef = beta[1:]
        self.n_obs = len(y)
        self.sigma2 = float(resid @ resid) / self.n_obs
        return self

    def forecast(self, history, steps):
        """Recursive multi-step forecast from the end of `history`."""
        buf = list(np.asarray(history, dtype=float)[-self.p:])
        out = []
        for _ in range(steps):
            nxt = self.intercept + float(np.dot(self.coef, buf[::-1]))
            out.append(nxt)
            buf = buf[1:] + [nxt]
        return np.array(out)

    def is_stationary(self):
        """Check causality: companion-matrix eigenvalues inside unit circle."""
        p = self.p
        companion = np.zeros((p, p))
        companion[0, :] = self.coef
        if p > 1:
            companion[1:, :-1] = np.eye(p - 1)
        return bool(np.all(np.abs(np.linalg.eigvals(companion)) < 1.0))

    # Order-selection criteria (k = p coefficients + intercept + variance).
    def aic(self):
        k = self.p + 2
        return self.n_obs * np.log(self.sigma2) + 2 * k

    def bic(self):
        k = self.p + 2
        return self.n_obs * np.log(self.sigma2) + k * np.log(self.n_obs)


def select_order(x, max_p, criterion="bic"):
    """Fit AR(1..max_p); return (best_order, {p: score})."""
    scores = {}
    for p in range(1, max_p + 1):
        model = ARModel(p).fit(x)
        scores[p] = model.aic() if criterion == "aic" else model.bic()
    best = min(scores, key=scores.get)
    return best, scores


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    T = 1500
    true_phi = (0.6, -0.3)

    x = np.zeros(T)
    w = rng.standard_normal(T)
    for t in range(2, T):
        x[t] = true_phi[0] * x[t - 1] + true_phi[1] * x[t - 2] + w[t]

    model = ARModel(2).fit(x)
    print(f"True coefficients:      phi = {true_phi}, sigma^2 = 1.0")
    print(
        f"Estimated (least sq.):  phi = ({model.coef[0]:+.3f}, {model.coef[1]:+.3f}), "
        f"sigma^2 = {model.sigma2:.3f}, intercept = {model.intercept:+.3f}"
    )
    print(f"Stationary (companion eigenvalues < 1): {model.is_stationary()}")

    best, scores = select_order(x, max_p=8, criterion="bic")
    print("\nBIC by order (lower is better):")
    for p, s in scores.items():
        marker = "  <-- selected" if p == best else ""
        print(f"  p={p}: {s:9.2f}{marker}")

    print("\n10-step forecast from the end of the series:")
    fc = model.forecast(x, steps=10)
    print("  " + "  ".join(f"{v:+.3f}" for v in fc))
    print(
        "  (decays toward the process mean ~0, as it should for a"
        " stationary AR)"
    )
