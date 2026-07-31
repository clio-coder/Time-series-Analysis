"""AR(p) fitting by least squares — CS229 linear regression on lags.

Companion to notes/01-linear-regression-and-ar-models.md.

Generates a synthetic AR(2) series, fits AR(p) by the normal equations,
checks the true coefficients are recovered, selects the order with AIC/BIC,
and produces iterated multi-step forecasts.
"""

import numpy as np

rng = np.random.default_rng(42)

TRUE_C = 0.5
TRUE_PHI = np.array([0.6, -0.3])  # stationary: roots outside unit circle
SIGMA = 0.5
T = 3000


def simulate_ar(c, phi, sigma, T, burn=200):
    p = len(phi)
    x = np.zeros(T + burn)
    for t in range(p, T + burn):
        x[t] = c + phi @ x[t - p:t][::-1] + sigma * rng.standard_normal()
    return x[burn:]


def lag_design(x, p):
    """Design matrix of lagged values: row t is (1, x_{t-1}, ..., x_{t-p})."""
    T = len(x)
    X = np.column_stack([np.ones(T - p)] + [x[p - j - 1:T - j - 1] for j in range(p)])
    y = x[p:]
    return X, y


def fit_ar(x, p):
    """Least squares = conditional Gaussian MLE. Returns (c, phi, sigma2)."""
    X, y = lag_design(x, p)
    theta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ theta
    sigma2 = resid @ resid / len(y)
    return theta[0], theta[1:], sigma2


def info_criteria(x, p):
    """(AIC, BIC) with k = p + 2 parameters (intercept, p lags, sigma^2).

    AIC = 2k - 2 log L is efficient but not consistent: it may overshoot
    the true order by a little even with lots of data. BIC = k log m - 2 log L
    penalizes harder and recovers the true order as m grows.
    """
    _, _, sigma2 = fit_ar(x, p)
    m = len(x) - p
    log_lik = -0.5 * m * (np.log(2 * np.pi * sigma2) + 1)
    k = p + 2
    return 2 * k - 2 * log_lik, k * np.log(m) - 2 * log_lik


def forecast(x, c, phi, steps):
    """Iterated multi-step forecast: feed predictions back in as inputs."""
    p = len(phi)
    hist = list(x[-p:])
    preds = []
    for _ in range(steps):
        pred = c + phi @ np.array(hist[-p:][::-1])
        preds.append(pred)
        hist.append(pred)
    return np.array(preds)


def main():
    x = simulate_ar(TRUE_C, TRUE_PHI, SIGMA, T)

    c_hat, phi_hat, sigma2_hat = fit_ar(x, p=2)
    print(f"true  c={TRUE_C:.3f}  phi={TRUE_PHI}  sigma^2={SIGMA**2:.3f}")
    print(f"fit   c={c_hat:.3f}  phi={np.round(phi_hat, 3)}  sigma^2={sigma2_hat:.3f}")
    assert abs(c_hat - TRUE_C) < 0.1
    assert np.allclose(phi_hat, TRUE_PHI, atol=0.05)
    assert abs(sigma2_hat - SIGMA**2) < 0.05

    print("\norder selection:")
    crit = {p: info_criteria(x, p) for p in range(1, 7)}
    best_aic = min(crit, key=lambda p: crit[p][0])
    best_bic = min(crit, key=lambda p: crit[p][1])
    for p, (a, b) in crit.items():
        marks = (" <-- AIC min" if p == best_aic else "") + (" <-- BIC min" if p == best_bic else "")
        print(f"  p={p}: AIC={a:9.2f}  BIC={b:9.2f}{marks}")
    # BIC is consistent and should nail the true order; AIC may overshoot a bit
    assert best_bic == 2, f"BIC should recover the true order 2, got {best_bic}"
    assert best_aic >= 2, f"AIC should not underfit, got {best_aic}"

    preds = forecast(x, c_hat, phi_hat, steps=20)
    process_mean = TRUE_C / (1 - TRUE_PHI.sum())
    print(f"\n20-step forecast tail: {np.round(preds[-3:], 3)}")
    print(f"process mean:          {process_mean:.3f}")
    assert abs(preds[-1] - process_mean) < 0.05, "long-run forecast should decay to the process mean"

    print("\nOK: coefficients recovered, BIC picked p=2, forecast decays to the mean")


if __name__ == "__main__":
    main()
