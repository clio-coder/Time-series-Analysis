"""Gaussian-emission hidden Markov model trained with Baum-Welch EM (notes/03).

Implements the three classical HMM computations from scratch:
  - forward-backward in log space (log-sum-exp) for the likelihood and the
    posterior state marginals gamma_t(k), xi_t(i,j);
  - Viterbi decoding for the single most probable state path;
  - Baum-Welch: EM with forward-backward as the E-step and soft-count
    re-estimation as the M-step. The log-likelihood is asserted to be
    monotonically non-decreasing across iterations -- the EM guarantee.

The demo simulates a sticky 2-state HMM (a calm and a volatile regime), fits
from a deliberately rough initialization, aligns the learned states to the
true ones (label switching), and reports parameter recovery and Viterbi
decoding accuracy.
"""

import numpy as np


def _logsumexp(a, axis=None):
    m = np.max(a, axis=axis, keepdims=True)
    out = m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True))
    if axis is None:
        return float(out.ravel()[0])
    return np.squeeze(out, axis=axis)


class GaussianHMM:
    def __init__(self, pi, A, mu, sigma):
        self.pi = np.asarray(pi, float)
        self.A = np.asarray(A, float)
        self.mu = np.asarray(mu, float)
        self.sigma = np.asarray(sigma, float)
        self.K = len(self.pi)

    # ---- probabilities ----------------------------------------------------

    def _log_emissions(self, y):
        """(T, K) matrix of log p(y_t | z_t = k)."""
        y = np.asarray(y, float)[:, None]
        return (-0.5 * np.log(2 * np.pi * self.sigma**2)
                - 0.5 * ((y - self.mu) / self.sigma) ** 2)

    def forward_backward(self, y):
        """Returns (loglik, gamma (T,K), xi_sum (K,K) summed over t)."""
        logB = self._log_emissions(y)
        T, K = logB.shape
        logA, logpi = np.log(self.A), np.log(self.pi)

        la = np.empty((T, K))          # log alpha
        la[0] = logpi + logB[0]
        for t in range(1, T):
            la[t] = logB[t] + _logsumexp(la[t - 1][:, None] + logA, axis=0)

        lb = np.zeros((T, K))          # log beta
        for t in range(T - 2, -1, -1):
            lb[t] = _logsumexp(logA + (logB[t + 1] + lb[t + 1])[None, :], axis=1)

        loglik = float(_logsumexp(la[-1]))
        gamma = np.exp(la + lb - loglik)

        # xi_t(i,j) summed over t, computed in log space then exponentiated.
        xi_sum = np.zeros((K, K))
        for t in range(T - 1):
            lxi = (la[t][:, None] + logA
                   + (logB[t + 1] + lb[t + 1])[None, :] - loglik)
            xi_sum += np.exp(lxi)
        return loglik, gamma, xi_sum

    def viterbi(self, y):
        """Most probable state path (T,) via max-product dynamic programming."""
        logB = self._log_emissions(y)
        T, K = logB.shape
        logA = np.log(self.A)
        delta = np.log(self.pi) + logB[0]
        back = np.zeros((T, K), dtype=int)
        for t in range(1, T):
            scores = delta[:, None] + logA          # (from, to)
            back[t] = np.argmax(scores, axis=0)
            delta = scores[back[t], np.arange(K)] + logB[t]
        path = np.empty(T, dtype=int)
        path[-1] = int(np.argmax(delta))
        for t in range(T - 2, -1, -1):
            path[t] = back[t + 1, path[t + 1]]
        return path

    # ---- learning ---------------------------------------------------------

    def fit(self, y, n_iters=200, tol=1e-6, verbose_every=None):
        """Baum-Welch. Returns the log-likelihood trace."""
        y = np.asarray(y, float)
        trace = []
        for it in range(n_iters):
            loglik, gamma, xi_sum = self.forward_backward(y)
            if trace:
                assert loglik >= trace[-1] - 1e-8, "EM decreased the likelihood"
            trace.append(loglik)
            if verbose_every and it % verbose_every == 0:
                print(f"  iter {it:>3}: loglik = {loglik:.3f}")
            if len(trace) > 1 and abs(trace[-1] - trace[-2]) < tol:
                break

            # M-step: soft-count re-estimation.
            occ = gamma.sum(axis=0)                       # expected visits
            self.pi = gamma[0] / gamma[0].sum()
            self.A = xi_sum / gamma[:-1].sum(axis=0)[:, None]
            self.A /= self.A.sum(axis=1, keepdims=True)
            self.mu = (gamma * y[:, None]).sum(axis=0) / occ
            var = (gamma * (y[:, None] - self.mu) ** 2).sum(axis=0) / occ
            self.sigma = np.sqrt(np.maximum(var, 1e-6))
        return np.array(trace)

    def simulate(self, T, rng):
        states = np.empty(T, dtype=int)
        states[0] = rng.choice(self.K, p=self.pi)
        for t in range(1, T):
            states[t] = rng.choice(self.K, p=self.A[states[t - 1]])
        y = rng.normal(self.mu[states], self.sigma[states])
        return y, states


def main():
    rng = np.random.default_rng(7)
    true = GaussianHMM(
        pi=[0.5, 0.5],
        A=[[0.95, 0.05],
           [0.10, 0.90]],
        mu=[-1.0, 2.0],
        sigma=[0.7, 1.5],
    )
    y, states = true.simulate(T=2000, rng=rng)

    # Rough initialization: data quantiles for means, pooled std, sticky A.
    model = GaussianHMM(
        pi=[0.5, 0.5],
        A=[[0.8, 0.2], [0.2, 0.8]],
        mu=[np.quantile(y, 0.25), np.quantile(y, 0.75)],
        sigma=[y.std(), y.std()],
    )

    print("Baum-Welch on a simulated 2-state Gaussian HMM (T=2000):\n")
    trace = model.fit(y, verbose_every=10)
    print(f"  converged after {len(trace)} iterations "
          f"(loglik {trace[0]:.1f} -> {trace[-1]:.1f}, monotone: verified)\n")

    # Align learned states to true ones (label switching) by matching means.
    perm = (0, 1) if abs(model.mu[0] - true.mu[0]) <= abs(model.mu[1] - true.mu[0]) \
        else (1, 0)
    mu, sigma = model.mu[list(perm)], model.sigma[list(perm)]
    A = model.A[np.ix_(perm, perm)]

    print("Recovered parameters (after label alignment):")
    for k in range(2):
        print(f"  state {k}: mu = {mu[k]:+.3f} (true {true.mu[k]:+.3f}), "
              f"sigma = {sigma[k]:.3f} (true {true.sigma[k]:.3f})")
    print(f"  A row 0 = {np.round(A[0], 3).tolist()}  (true {true.A[0].tolist()})")
    print(f"  A row 1 = {np.round(A[1], 3).tolist()}  (true {true.A[1].tolist()})")

    decoded = model.viterbi(y)
    aligned = np.array(perm)[decoded]
    acc = float((aligned == states).mean())
    print(f"\nViterbi decoding accuracy vs true simulated states: {acc:.1%}")


if __name__ == "__main__":
    main()
