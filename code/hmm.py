"""Discrete hidden Markov model: forward-backward, Viterbi, Baum-Welch.

Companion to notes/03-hidden-markov-models.md.

Simulates a 2-state HMM (think regime switching: each regime prefers
different observation symbols), then:
  1. runs the scaled forward-backward pass and checks the log-likelihood,
  2. decodes the state path with Viterbi and measures accuracy,
  3. re-learns the parameters from observations alone with Baum-Welch,
     asserting the EM log-likelihood increases monotonically.
"""

import numpy as np

rng = np.random.default_rng(7)

# Ground-truth model: 2 hidden states, 3 observation symbols, sticky regimes
PI = np.array([0.6, 0.4])
A = np.array([[0.95, 0.05],
              [0.10, 0.90]])
B = np.array([[0.7, 0.2, 0.1],
              [0.1, 0.3, 0.6]])
T = 2000


def simulate(pi, A, B, T):
    N, M = B.shape
    z = np.empty(T, dtype=int)
    x = np.empty(T, dtype=int)
    z[0] = rng.choice(N, p=pi)
    x[0] = rng.choice(M, p=B[z[0]])
    for t in range(1, T):
        z[t] = rng.choice(N, p=A[z[t - 1]])
        x[t] = rng.choice(M, p=B[z[t]])
    return z, x


def forward_backward(x, pi, A, B):
    """Scaled alpha/beta passes.

    Returns (log_likelihood, gamma, xi) where
      gamma[t, i] = p(z_t = i | x_{1:T})
      xi[t, i, j] = p(z_t = i, z_{t+1} = j | x_{1:T})
    """
    T, N = len(x), len(pi)
    alpha = np.empty((T, N))
    beta = np.empty((T, N))
    c = np.empty(T)  # scaling constants

    alpha[0] = pi * B[:, x[0]]
    c[0] = alpha[0].sum()
    alpha[0] /= c[0]
    for t in range(1, T):
        alpha[t] = B[:, x[t]] * (alpha[t - 1] @ A)
        c[t] = alpha[t].sum()
        alpha[t] /= c[t]

    beta[T - 1] = 1.0
    for t in range(T - 2, -1, -1):
        beta[t] = A @ (B[:, x[t + 1]] * beta[t + 1]) / c[t + 1]

    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)

    xi = np.empty((T - 1, N, N))
    for t in range(T - 1):
        w = alpha[t][:, None] * A * (B[:, x[t + 1]] * beta[t + 1])[None, :]
        xi[t] = w / w.sum()

    return np.log(c).sum(), gamma, xi


def viterbi(x, pi, A, B):
    """Most likely state path, computed in log-space with backpointers."""
    T, N = len(x), len(pi)
    log_pi, log_A, log_B = np.log(pi), np.log(A), np.log(B)
    delta = np.empty((T, N))
    psi = np.zeros((T, N), dtype=int)
    delta[0] = log_pi + log_B[:, x[0]]
    for t in range(1, T):
        scores = delta[t - 1][:, None] + log_A  # (from, to)
        psi[t] = scores.argmax(axis=0)
        delta[t] = scores.max(axis=0) + log_B[:, x[t]]
    path = np.empty(T, dtype=int)
    path[-1] = delta[-1].argmax()
    for t in range(T - 2, -1, -1):
        path[t] = psi[t + 1][path[t + 1]]
    return path


def baum_welch(x, N, M, n_iters=50, seed=1):
    """EM for HMM parameters from observations alone."""
    r = np.random.default_rng(seed)
    pi = r.dirichlet(np.ones(N))
    A = r.dirichlet(np.ones(N), size=N)
    B = r.dirichlet(np.ones(M), size=N)
    log_liks = []
    for _ in range(n_iters):
        # E-step
        ll, gamma, xi = forward_backward(x, pi, A, B)
        log_liks.append(ll)
        # M-step: normalized expected counts
        pi = gamma[0]
        A = xi.sum(axis=0) / gamma[:-1].sum(axis=0)[:, None]
        B = np.stack([gamma[x == k].sum(axis=0) for k in range(M)], axis=1)
        B /= gamma.sum(axis=0)[:, None]
    return pi, A, B, np.array(log_liks)


def main():
    z, x = simulate(PI, A, B, T)

    ll, gamma, _ = forward_backward(x, PI, A, B)
    print(f"log-likelihood under true params: {ll:.1f}")

    path = viterbi(x, PI, A, B)
    acc = (path == z).mean()
    print(f"Viterbi decoding accuracy: {acc:.3f}")
    assert acc > 0.8, "Viterbi should recover most of the sticky state path"

    pi_hat, A_hat, B_hat, lls = baum_welch(x, N=2, M=3)
    assert np.all(np.diff(lls) > -1e-8), "EM log-likelihood must be monotone"
    print(f"Baum-Welch: log-lik {lls[0]:.1f} -> {lls[-1]:.1f} over {len(lls)} EM iters")

    # Handle label switching: align learned states to the truth if flipped
    if abs(B_hat[0, 0] - B[0, 0]) > abs(B_hat[1, 0] - B[0, 0]):
        perm = [1, 0]
        A_hat = A_hat[np.ix_(perm, perm)]
        B_hat = B_hat[perm]
    print("true A:\n", A, "\nlearned A:\n", np.round(A_hat, 3))
    print("true B:\n", B, "\nlearned B:\n", np.round(B_hat, 3))
    assert np.allclose(A_hat, A, atol=0.1), "learned transitions should be close to truth"
    assert np.allclose(B_hat, B, atol=0.1), "learned emissions should be close to truth"

    print("\nOK: inference, decoding, and EM learning all check out")


if __name__ == "__main__":
    main()
