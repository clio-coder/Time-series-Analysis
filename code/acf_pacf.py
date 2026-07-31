"""Sample ACF and PACF with ASCII correlograms (notes 01-02).

Prints the correlograms of an AR(2) and an MA(2) series side by side so
the identification signatures are visible: AR -> PACF cuts off at p,
MA -> ACF cuts off at q.
"""

import numpy as np

from simulate import arma


def acf(y, max_lag):
    """Sample autocorrelations rho(0..max_lag), 1/n convention (note 01)."""
    y = np.asarray(y, float) - np.mean(y)
    n = len(y)
    gamma0 = np.dot(y, y) / n
    return np.array([np.dot(y[: n - h], y[h:]) / n / gamma0
                     for h in range(max_lag + 1)])


def pacf(y, max_lag):
    """Partial autocorrelations via the Durbin-Levinson recursion."""
    rho = acf(y, max_lag)
    alpha = np.zeros(max_lag + 1)
    alpha[0] = 1.0
    phi_prev = np.zeros(0)
    for k in range(1, max_lag + 1):
        if k == 1:
            phi_k = np.array([rho[1]])
        else:
            num = rho[k] - np.dot(phi_prev, rho[k - 1:0:-1])
            den = 1.0 - np.dot(phi_prev, rho[1:k])
            last = num / den
            phi_k = np.concatenate([phi_prev - last * phi_prev[::-1], [last]])
        alpha[k] = phi_k[-1]
        phi_prev = phi_k
    return alpha


def correlogram(values, n, title, width=30):
    """ASCII bar plot; '*' marks bars outside the +/-1.96/sqrt(n) band."""
    band = 1.96 / np.sqrt(n)
    lines = [title, f"  (5% significance band: +/-{band:.3f})"]
    for h, v in enumerate(values):
        bar_len = int(round(abs(v) * width))
        bar = "#" * bar_len
        side = bar.rjust(width) + "|" + " " * width if v < 0 else " " * width + "|" + bar.ljust(width)
        mark = " *" if h > 0 and abs(v) > band else ""
        lines.append(f"  lag {h:2d} {v:+.3f} {side}{mark}")
    return "\n".join(lines)


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    n, lags = 3000, 10

    y_ar = arma(n, phi=[0.6, 0.25], rng=rng)      # AR(2)
    y_ma = arma(n, theta=[0.8, 0.5], rng=rng)     # MA(2)

    print(correlogram(acf(y_ar, lags), n, "AR(2) phi=(0.6,0.25) -- ACF (decays)"))
    print()
    print(correlogram(pacf(y_ar, lags), n, "AR(2) -- PACF (cuts off after lag 2)"))
    print()
    print(correlogram(acf(y_ma, lags), n, "MA(2) theta=(0.8,0.5) -- ACF (cuts off after lag 2)"))
    print()
    print(correlogram(pacf(y_ma, lags), n, "MA(2) -- PACF (decays)"))

    # The signatures, asserted: beyond the cutoff lag, values sit inside
    # (a small multiple of) the significance band.
    band = 1.96 / np.sqrt(n)
    assert all(abs(v) < 3 * band for v in pacf(y_ar, lags)[3:]), "AR PACF tail not cut off"
    assert all(abs(v) < 3 * band for v in acf(y_ma, lags)[3:]), "MA ACF tail not cut off"
    assert abs(pacf(y_ar, lags)[2]) > 3 * band, "AR PACF lag-2 spike missing"
    assert abs(acf(y_ma, lags)[2]) > 3 * band, "MA ACF lag-2 spike missing"
    print("\nOK: identification signatures confirmed (AR: PACF cutoff, MA: ACF cutoff).")
