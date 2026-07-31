"""Gaussian HMM: scaled forward-backward, Viterbi, Baum-Welch (notes/03).

Univariate Gaussian emissions, K hidden states. Baum-Welch is EM: the
E-step runs scaled forward-backward for the state posteriors, the M-step
re-estimates (pi, A, mu, sigma2) from expected counts. Verified by
recovering the parameters of a simulated 2-regime process and checking the
monotone increase of the log-likelihood.
"""

import numpy as np


def _emission_logprobs(y, mu, sigma2):
    """(T, K) matrix of log N(y_t; mu_k, sigma2_k)."""
    y = y[:, None]
    return -0.5 * (np.log(2 * np.pi * sigma2) + (y - mu) ** 2 / sigma2)


class GaussianHMM:
    def __init__(self, n_states, seed=0):
        self.K = n_states
        self.rng = np.random.default_rng(seed)

    def _init_params(self, y):
        K = self.K
        self.pi = np.full(K, 1.0 / K)
        # Sticky-diagonal transition init.
        self.A = np.full((K, K), 0.1 / (K - 1))
        np.fill_diagonal(self.A, 0.9)
        # Spread means over the data quantiles.
        qs = np.quantile(y, np.linspace(0.15, 0.85, K))
        self.mu = qs + 0.01 * self.rng.standard_normal(K)
        self.sigma2 = np.full(K, y.var())

    def _forward_backward(self, logB):
        """Scaled alpha/beta. Returns (gamma, xi_sum, loglik)."""
        T, K = logB.shape
        B = np.exp(logB - logB.max(axis=1, keepdims=True))
        scale_log = logB.max(axis=1)

        alpha = np.zeros((T, K))
        c = np.zeros(T)  # normalizers
        alpha[0] = self.pi * B[0]
        c[0] = alpha[0].sum()
        alpha[0] /= c[0]
        for t in range(1, T):
            alpha[t] = (alpha[t - 1] @ self.A) * B[t]
            c[t] = alpha[t].sum()
            alpha[t] /= c[t]
        loglik = np.log(c).sum() + scale_log.sum()

        beta = np.zeros((T, K))
        beta[-1] = 1.0
        for t in range(T - 2, -1, -1):
            beta[t] = self.A @ (B[t + 1] * beta[t + 1]) / c[t + 1]

        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)

        # Expected transition counts summed over t.
        xi_sum = np.zeros((K, K))
        for t in range(T - 1):
            m = self.A * np.outer(alpha[t], B[t + 1] * beta[t + 1]) / c[t + 1]
            xi_sum += m / m.sum()
        return gamma, xi_sum, loglik

    def fit(self, y, n_iter=100, tol=1e-6, verbose=False):
        y = np.asarray(y, dtype=float)
        self._init_params(y)
        self.loglik_history_ = []
        for it in range(n_iter):
            logB = _emission_logprobs(y, self.mu, self.sigma2)
            gamma, xi_sum, ll = self._forward_backward(logB)
            self.loglik_history_.append(ll)
            if verbose and it % 10 == 0:
                print(f"  iter {it:3d}  loglik {ll:.2f}")
            if it > 0 and abs(ll - self.loglik_history_[-2]) < tol:
                break
            # M-step
            self.pi = gamma[0]
            self.A = xi_sum / xi_sum.sum(axis=1, keepdims=True)
            w = gamma.sum(axis=0)
            self.mu = (gamma * y[:, None]).sum(axis=0) / w
            self.sigma2 = (gamma * (y[:, None] - self.mu) ** 2).sum(axis=0) / w
            self.sigma2 = np.maximum(self.sigma2, 1e-6)
        return self

    def viterbi(self, y):
        """Most probable state path (log-space DP with back-pointers)."""
        logB = _emission_logprobs(np.asarray(y, float), self.mu, self.sigma2)
        T, K = logB.shape
        logA = np.log(self.A + 1e-300)
        delta = np.log(self.pi + 1e-300) + logB[0]
        back = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            scores = delta[:, None] + logA
            back[t] = scores.argmax(axis=0)
            delta = scores.max(axis=0) + logB[t]
        path = np.zeros(T, dtype=int)
        path[-1] = delta.argmax()
        for t in range(T - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path


def simulate_hmm(pi, A, mu, sigma2, T, seed=0):
    rng = np.random.default_rng(seed)
    K = len(pi)
    z = np.zeros(T, dtype=int)
    z[0] = rng.choice(K, p=pi)
    for t in range(1, T):
        z[t] = rng.choice(K, p=A[z[t - 1]])
    y = mu[z] + np.sqrt(sigma2[z]) * rng.standard_normal(T)
    return y, z


if __name__ == "__main__":
    true_A = np.array([[0.95, 0.05], [0.10, 0.90]])
    true_mu = np.array([-1.0, 2.0])
    true_s2 = np.array([0.5, 1.0])
    y, z = simulate_hmm(np.array([0.5, 0.5]), true_A, true_mu, true_s2,
                        T=3000, seed=11)

    hmm = GaussianHMM(n_states=2, seed=3).fit(y, verbose=True)

    # Align state labels to truth by matching means.
    order = np.argsort(hmm.mu)
    truth_order = np.argsort(true_mu)
    mu_hat = hmm.mu[order]
    s2_hat = hmm.sigma2[order]
    A_hat = hmm.A[np.ix_(order, order)]

    print(f"\ntrue   mu={true_mu[truth_order]}, sigma2={true_s2[truth_order]}")
    print(f"fitted mu={np.round(mu_hat, 2)}, sigma2={np.round(s2_hat, 2)}")
    print(f"true   A=\n{true_A}")
    print(f"fitted A=\n{np.round(A_hat, 3)}")

    path = hmm.viterbi(y)
    relabel = np.empty(2, dtype=int)
    relabel[order] = truth_order
    acc = (relabel[path] == z).mean()
    print(f"Viterbi state accuracy: {acc:.3f}")

    ll = np.array(hmm.loglik_history_)
    assert (np.diff(ll) > -1e-6).all(), "EM log-likelihood must be monotone"
    assert np.abs(mu_hat - true_mu[truth_order]).max() < 0.15
    assert np.abs(A_hat - true_A[np.ix_(truth_order, truth_order)]).max() < 0.05
    assert acc > 0.9
    print("all checks passed")
