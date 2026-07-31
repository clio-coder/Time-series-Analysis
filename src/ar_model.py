"""AR(p) models fit by ordinary least squares — CS229 linear regression
applied to lagged features — plus AIC/BIC order selection and forecasting.

Run:  python src/ar_model.py
"""

from __future__ import annotations

import numpy as np

from acf import simulate_ar


class ARModel:
    """AR(p) with intercept: y_t = c + phi_1 y_{t-1} + ... + phi_p y_{t-p} + eps."""

    def __init__(self, p: int):
        assert p >= 1
        self.p = p
        self.intercept: float | None = None
        self.coefs: np.ndarray | None = None
        self.sigma2: float | None = None

    @staticmethod
    def _design(y: np.ndarray, p: int):
        """Lag matrix: row t has (y_{t-1}, ..., y_{t-p}); target y_t."""
        X = np.column_stack([y[p - i - 1: len(y) - i - 1] for i in range(p)])
        return X, y[p:]

    def fit(self, y: np.ndarray) -> "ARModel":
        y = np.asarray(y, dtype=float)
        X, target = self._design(y, self.p)
        Xb = np.column_stack([np.ones(len(X)), X])
        theta, *_ = np.linalg.lstsq(Xb, target, rcond=None)
        self.intercept, self.coefs = theta[0], theta[1:]
        resid = target - Xb @ theta
        self.sigma2 = float(resid @ resid) / len(resid)
        return self

    def residuals(self, y: np.ndarray) -> np.ndarray:
        X, target = self._design(np.asarray(y, dtype=float), self.p)
        return target - (self.intercept + X @ self.coefs)

    def _information_criteria(self, n_obs: int) -> tuple[float, float]:
        """(AIC, BIC) from the Gaussian conditional likelihood.

        -2 log L = n (log(2 pi sigma^2) + 1);  k counts intercept, AR
        coefficients, and the noise variance.
        """
        ll2 = n_obs * (np.log(2 * np.pi * self.sigma2) + 1)
        k = self.p + 2
        return ll2 + 2 * k, ll2 + k * np.log(n_obs)

    def forecast(self, y: np.ndarray, horizon: int) -> np.ndarray:
        """Iterated multi-step forecast from the end of y."""
        history = list(np.asarray(y, dtype=float)[-self.p:])
        out = []
        for _ in range(horizon):
            nxt = self.intercept + np.dot(self.coefs, history[::-1][:self.p])
            out.append(nxt)
            history.append(nxt)
        return np.array(out)


def select_order(y: np.ndarray, max_p: int, criterion: str = "aic"):
    """Fit AR(1..max_p); return (best_p, fitted model, table of scores).

    All candidate models are scored on the same effective sample
    (dropping max_p initial values) so the criteria are comparable.
    """
    y = np.asarray(y, dtype=float)
    scores = {}
    models = {}
    for p in range(1, max_p + 1):
        model = ARModel(p).fit(y[max_p - p:])
        aic, bic = model._information_criteria(len(y) - max_p)
        scores[p] = aic if criterion == "aic" else bic
        models[p] = model
    best = min(scores, key=scores.get)
    return best, models[best], scores


if __name__ == "__main__":
    true_phi = [0.6, 0.25]
    y = simulate_ar(true_phi, n=3000, seed=7)

    model = ARModel(p=2).fit(y)
    print("AR(2) ground-truth recovery")
    print(f"  true phi:      {np.array(true_phi)}")
    print(f"  estimated phi: {model.coefs.round(3)}   intercept {model.intercept:+.3f}")
    assert np.allclose(model.coefs, true_phi, atol=0.05), "OLS should recover phi"

    resid = model.residuals(y)
    from acf import acf
    resid_acf = acf(resid, 5)[1:]
    band = 1.96 / np.sqrt(len(resid))
    print(f"  residual ACF (lags 1-5): {resid_acf.round(3)}  [band ±{band:.3f}]")

    best_p, _, scores = select_order(y, max_p=8, criterion="aic")
    print("\nOrder selection (AIC):")
    for p, s in scores.items():
        marker = "  <-- selected" if p == best_p else ""
        print(f"  p={p}: AIC={s:10.2f}{marker}")

    print("\n10-step forecast from end of series:")
    fc = model.forecast(y, horizon=10)
    print(" ", fc.round(3))
    mean = model.intercept / (1 - model.coefs.sum())
    print(f"  unconditional mean {mean:+.3f} — forecasts revert toward it")
