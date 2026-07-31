"""End-to-end demo: simulate -> identify -> fit -> evaluate.

1. Simulate an AR(2) process.
2. Identify the model class and order from the ACF/PACF signature.
3. Fit AR models of several orders; check BIC's choice.
4. Compare one-step forecasts against a persistence baseline with
   walk-forward validation (train on everything before t, predict t).

See notes/03-forecasting-as-supervised-learning.md for why walk-forward,
not a random split, is the valid evaluation.
"""

import numpy as np

from acf import acf, bartlett_band, pacf
from ar_model import ARModel, select_order


def simulate_ar2(T, phi1=0.6, phi2=-0.3, sigma=1.0, seed=11, burn=200):
    rng = np.random.default_rng(seed)
    x = np.zeros(T + burn)
    w = rng.normal(0, sigma, T + burn)
    for t in range(2, T + burn):
        x[t] = phi1 * x[t - 1] + phi2 * x[t - 2] + w[t]
    return x[burn:]  # drop burn-in so the start is from the stationary law


def walk_forward_one_step(x, fit_fn, predict_fn, start, refit_every=25):
    """Expanding-window walk-forward: at each t >= start, predict x[t]
    using a model trained only on x[:t]. Refit periodically for speed."""
    preds = np.zeros(len(x) - start)
    model = None
    for i, t in enumerate(range(start, len(x))):
        if model is None or i % refit_every == 0:
            model = fit_fn(x[:t])
        preds[i] = predict_fn(model, x[:t])
    return preds


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


if __name__ == "__main__":
    T = 1200
    x = simulate_ar2(T)
    print(f"Simulated AR(2), phi=(0.6, -0.3), T={T}")

    # --- Step 1: identification -----------------------------------------
    band = bartlett_band(T)
    r = acf(x, 6)
    a = pacf(x, 6)
    print("\n[identify]  lag:      1      2      3      4      5      6")
    print("  ACF:  " + "  ".join(f"{v:+.3f}" for v in r[1:7]))
    print("  PACF: " + "  ".join(f"{v:+.3f}" for v in a[:6]))
    n_sig_pacf = int(np.sum(np.abs(a[:6]) > band))
    print(
        f"  PACF lags outside the +/-{band:.3f} band: {n_sig_pacf}"
        " -> suggests AR(2)"
    )

    # --- Step 2: order selection ----------------------------------------
    best_p, scores = select_order(x, max_p=6, criterion="bic")
    print(f"\n[select]  BIC chooses p={best_p} "
          f"(scores: {', '.join(f'p{p}={s:.1f}' for p, s in scores.items())})")

    # --- Step 3: fit ------------------------------------------------------
    fitted = ARModel(best_p).fit(x)
    coefs = ", ".join(f"{c:+.3f}" for c in fitted.coef)
    print(f"[fit]     phi_hat = ({coefs}), sigma2_hat = {fitted.sigma2:.3f}")

    # --- Step 4: walk-forward evaluation --------------------------------
    start = 800  # first forecast target; everything before is training
    truth = x[start:]

    persistence = x[start - 1 : -1]  # x_hat[t] = x[t-1]
    results = {"persistence": rmse(persistence, truth)}

    for p in (1, best_p, 6):
        preds = walk_forward_one_step(
            x,
            fit_fn=lambda hist, p=p: ARModel(p).fit(hist),
            predict_fn=lambda m, hist: m.forecast(hist, 1)[0],
            start=start,
        )
        results[f"AR({p})"] = rmse(preds, truth)

    print(f"\n[evaluate]  one-step walk-forward RMSE over the last {len(truth)} points")
    for name, err in results.items():
        print(f"  {name:<12} {err:.4f}")
    print(
        "\nExpected: every AR beats persistence (the process mean-reverts,"
        f"\nso copying yesterday is poor), AR({best_p}) is at or near the best,"
        "\nand AR(6)'s extra lags buy little — the true process is AR(2)."
    )
