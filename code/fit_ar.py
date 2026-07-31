"""Fit AR(p) models two ways, select the order with AIC, and forecast.

- Yule-Walker: solve the moment equations built from sample autocorrelations.
- Least squares: regress y_t on (y_{t-1}, ..., y_{t-p}) -- CS229 linear
  regression with lagged features (note 05).

Both should recover the true coefficients on simulated data, and AIC
should select (close to) the true order.
"""

import numpy as np

from acf_pacf import acf
from simulate import arma


def fit_ar_yule_walker(y, p):
    """Return (phi, sigma2) from the Yule-Walker equations (note 02)."""
    rho = acf(y, p)
    R = np.array([[rho[abs(i - j)] for j in range(p)] for i in range(p)])
    phi = np.linalg.solve(R, rho[1: p + 1])
    gamma0 = np.var(y)
    sigma2 = gamma0 * (1.0 - np.dot(phi, rho[1: p + 1]))
    return phi, sigma2


def fit_ar_least_squares(y, p):
    """Regress y_t on p lags (with intercept). Return (phi, sigma2, c)."""
    y = np.asarray(y, float)
    X = np.column_stack([y[p - 1 - i: len(y) - 1 - i] for i in range(p)])
    X = np.column_stack([np.ones(len(X)), X])
    target = y[p:]
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    sigma2 = resid.var()
    return beta[1:], sigma2, beta[0]


def aic_for_order(y, p):
    """Gaussian AR(p) AIC up to constants: n*log(sigma2) + 2*(p+1)."""
    if p == 0:
        return len(y) * np.log(np.var(y)) + 2
    _, sigma2, _ = fit_ar_least_squares(y, p)
    return len(y) * np.log(sigma2) + 2 * (p + 1)


def forecast_ar(history, phi, c, horizon):
    """Multi-step forecast: feed predictions back in as inputs (note 02)."""
    p = len(phi)
    buf = list(history[-p:])
    out = []
    for _ in range(horizon):
        yhat = c + np.dot(phi, buf[::-1][:p])
        out.append(yhat)
        buf.append(yhat)
    return np.array(out)


if __name__ == "__main__":
    rng = np.random.default_rng(11)
    true_phi = [0.6, 0.25]
    y = arma(4000, phi=true_phi, rng=rng)

    print(f"True coefficients: phi = {true_phi}\n")
    phi_yw, s2_yw = fit_ar_yule_walker(y, 2)
    phi_ls, s2_ls, c_ls = fit_ar_least_squares(y, 2)
    print(f"Yule-Walker:   phi = {np.round(phi_yw, 3)}  sigma2 = {s2_yw:.3f}")
    print(f"Least squares: phi = {np.round(phi_ls, 3)}  sigma2 = {s2_ls:.3f}")

    print("\nOrder selection by AIC:")
    aics = {p: aic_for_order(y, p) for p in range(0, 7)}
    best = min(aics, key=aics.get)
    for p, a in aics.items():
        print(f"  p={p}: AIC={a:9.2f}" + ("   <-- selected" if p == best else ""))

    print("\n10-step forecast from the end of the series (mean-reverting):")
    fc = forecast_ar(y, phi_ls, c_ls, 10)
    print("  " + "  ".join(f"{v:+.3f}" for v in fc))
    print(f"  (last observed value: {y[-1]:+.3f}; process mean ~ 0)")

    assert np.allclose(phi_yw, true_phi, atol=0.08), phi_yw
    assert np.allclose(phi_ls, true_phi, atol=0.08), phi_ls
    assert best == 2, f"AIC picked order {best}, expected 2"
    assert abs(fc[-1]) < abs(y[-1]) or abs(y[-1]) < 0.1, "forecast not mean-reverting"
    print("\nOK: both estimators recover the truth; AIC selects the true order.")
