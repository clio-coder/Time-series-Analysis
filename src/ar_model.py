"""AR(p) by ordinary least squares: fit, order selection, forecasting (notes/02).

Fitting an AR(p) by conditional maximum likelihood is exactly linear
regression of y_t on (1, y_{t-1}, ..., y_{t-p}). This module builds the lagged
design matrix, solves the normal equations, selects p by AIC, and produces
multi-step forecasts whose intervals widen with horizon via the MA(psi)
weights. The demo checks all three against a simulated AR(2) with known
parameters, including empirical coverage of the 95% intervals.
"""

import numpy as np


def simulate_ar(c, phis, sigma, T, rng, burn=300):
    p = len(phis)
    y = np.zeros(T + burn)
    eps = rng.normal(0.0, sigma, T + burn)
    for t in range(p, T + burn):
        y[t] = c + float(np.dot(phis, y[t - p:t][::-1])) + eps[t]
    return y[burn:]


def design_matrix(y, p):
    """Rows (1, y_{t-1}, ..., y_{t-p}) for t = p..T-1; targets y_p..y_{T-1}."""
    T = len(y)
    X = np.column_stack(
        [np.ones(T - p)] + [y[p - j:T - j] for j in range(1, p + 1)]
    )
    return X, y[p:]


def fit_ar(y, p):
    """OLS/conditional-MLE fit. Returns dict with c, phis, sigma2, loglik, se."""
    X, target = design_matrix(y, p)
    n, k = X.shape
    theta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ theta
    sigma2 = float(resid @ resid) / n  # MLE (no dof correction)
    loglik = -0.5 * n * (np.log(2 * np.pi * sigma2) + 1.0)
    # Standard errors from sigma2 * (X'X)^{-1} (dof-corrected variance).
    cov = sigma2 * n / (n - k) * np.linalg.inv(X.T @ X)
    return {
        "p": p, "c": theta[0], "phis": theta[1:], "sigma2": sigma2,
        "loglik": loglik, "se": np.sqrt(np.diag(cov)), "n": n,
    }


def aic(fit):
    k = fit["p"] + 2  # intercept, p coefficients, variance
    return 2 * k - 2 * fit["loglik"]


def bic(fit):
    k = fit["p"] + 2
    return k * np.log(fit["n"]) - 2 * fit["loglik"]


def forecast(y, fit, horizon):
    """Iterated forecasts with standard errors. Returns (means, stds)."""
    phis, p = fit["phis"], fit["p"]
    hist = list(y[-p:])
    means = np.empty(horizon)
    for h in range(horizon):
        means[h] = fit["c"] + float(np.dot(phis, hist[::-1][:p]))
        hist.append(means[h])
    # psi-weights: psi_0 = 1, psi_j = sum_k phi_k psi_{j-k}
    psi = np.zeros(horizon)
    psi[0] = 1.0
    for j in range(1, horizon):
        psi[j] = sum(phis[k] * psi[j - k - 1] for k in range(min(j, p)))
    var = fit["sigma2"] * np.cumsum(psi**2)
    return means, np.sqrt(var)


def main():
    rng = np.random.default_rng(1)
    c_true, phis_true, sigma_true = 0.5, np.array([0.6, -0.3]), 1.0
    T, horizon = 1500, 12
    y = simulate_ar(c_true, phis_true, sigma_true, T, rng)

    print(f"True model: AR(2), c={c_true}, phi={phis_true.tolist()}, "
          f"sigma={sigma_true}; T={T}\n")

    fits = {p: fit_ar(y, p) for p in range(1, 7)}
    best_aic = min(fits, key=lambda p: aic(fits[p]))
    best_p = min(fits, key=lambda p: bic(fits[p]))  # select by BIC (consistent)
    print(f"{'p':>2} {'AIC':>10} {'BIC':>10}")
    for p, f in fits.items():
        marks = ("  <- AIC min" if p == best_aic else "") + \
                ("  <- BIC min (selected)" if p == best_p else "")
        print(f"{p:>2} {aic(f):>10.2f} {bic(f):>10.2f}{marks}")
    if best_aic != best_p:
        print("\nNote: AIC's weaker penalty can pick spurious extra lags whose "
              "coefficients\nare within noise of zero; BIC is consistent for "
              "the true order.")

    fit = fits[best_p]
    print(f"\nRecovered parameters (p={best_p}):")
    print(f"  c     = {fit['c']:+.3f}  (true {c_true:+.3f}),  "
          f"se = {fit['se'][0]:.3f}")
    for j, (est, se) in enumerate(zip(fit["phis"], fit["se"][1:]), start=1):
        true = phis_true[j - 1] if j <= len(phis_true) else 0.0
        print(f"  phi_{j} = {est:+.3f}  (true {true:+.3f}),  se = {se:.3f}")
    print(f"  sigma = {np.sqrt(fit['sigma2']):.3f}  (true {sigma_true:.3f})")

    means, stds = forecast(y, fit, horizon)
    print(f"\nForecasts from t={T} (95% interval = mean +/- 1.96 sd):")
    for h in (1, 2, 4, 8, 12):
        print(f"  h={h:>2}: {means[h-1]:+.3f} +/- {1.96 * stds[h-1]:.3f}")

    # Empirical coverage: simulate futures of the TRUE process from the
    # observed history and count how often they fall in the intervals.
    n_sims, hits = 4000, np.zeros(horizon)
    for _ in range(n_sims):
        hist = list(y[-2:])
        for h in range(horizon):
            nxt = (c_true + phis_true[0] * hist[-1] + phis_true[1] * hist[-2]
                   + rng.normal(0.0, sigma_true))
            hits[h] += abs(nxt - means[h]) <= 1.96 * stds[h]
            hist.append(nxt)
    print(f"\nEmpirical 95% interval coverage over {n_sims} simulated futures:")
    print("  " + "  ".join(f"h={h}: {hits[h-1] / n_sims:.3f}"
                           for h in (1, 4, 8, 12)))


if __name__ == "__main__":
    main()
