# 3. Hidden Markov Models and EM

AR models assume one fixed dynamic. Many real series instead switch between
**regimes** — calm/volatile markets, phonemes in speech, sleep stages. The
hidden Markov model is the simplest latent-variable model of such data, and it
is the classic home of CS229's **EM algorithm**.

## 3.1 The model

- A hidden state $z_t \in \{1, \dots, K\}$ follows a Markov chain: initial
  distribution $\pi$, transition matrix $A$ with
  $A_{ij} = p(z_{t+1} = j \mid z_t = i)$.
- Each observation is emitted conditionally on the current state only:
  $y_t \mid z_t = k \sim \mathcal{N}(\mu_k, \sigma_k^2)$ (Gaussian emissions
  here; any density works).

Joint distribution:

$$
p(y_{1:T}, z_{1:T}) = \pi_{z_1} \prod_{t=2}^{T} A_{z_{t-1} z_t} \prod_{t=1}^{T} p(y_t \mid z_t).
$$

Compare the Gaussian mixture model from CS229: an HMM *is* a GMM whose mixture
component is not drawn i.i.d. but follows a Markov chain. Marginally each
$y_t$ is a mixture of Gaussians; the time structure is in the correlations of
which component is active.

Three classical problems:

1. **Likelihood**: compute $p(y_{1:T})$ — sum over $K^T$ paths, naively
   intractable.
2. **Decoding**: find the most probable state path
   $\arg\max_z p(z_{1:T} \mid y_{1:T})$.
3. **Learning**: estimate $(\pi, A, \{\mu_k, \sigma_k\})$ from $y$ alone.

Dynamic programming solves 1–2 exactly; EM solves 3.

## 3.2 The forward–backward algorithm

Define the forward and backward quantities

$$
\alpha_t(k) = p(y_{1:t}, z_t = k), \qquad
\beta_t(k) = p(y_{t+1:T} \mid z_t = k).
$$

Both obey linear recursions over the chain:

$$
\alpha_{t+1}(j) = p(y_{t+1} \mid z_{t+1}=j) \sum_i \alpha_t(i) A_{ij},
\qquad
\beta_t(i) = \sum_j A_{ij}\, p(y_{t+1} \mid z_{t+1}=j)\, \beta_{t+1}(j),
$$

with $\alpha_1(k) = \pi_k\, p(y_1 \mid z_1 = k)$ and $\beta_T = 1$. Cost:
$O(TK^2)$ instead of $O(K^T)$. The likelihood is
$p(y_{1:T}) = \sum_k \alpha_T(k)$, and the **posterior marginals** are

$$
\gamma_t(k) = p(z_t = k \mid y_{1:T}) = \frac{\alpha_t(k)\beta_t(k)}{p(y_{1:T})},
\qquad
\xi_t(i,j) = p(z_t = i, z_{t+1} = j \mid y_{1:T}) \propto \alpha_t(i) A_{ij}\, p(y_{t+1}|j)\, \beta_{t+1}(j).
$$

*Numerics*: raw $\alpha, \beta$ underflow for large $T$; implementations work
in log space with log-sum-exp (as [`hmm.py`](../src/hmm.py) does) or rescale
each step.

**Viterbi decoding** is the same recursion with $\sum$ replaced by $\max$
(plus backpointers): it finds the single best path, which can differ from the
sequence of per-step argmaxes of $\gamma_t$ — the latter needn't even be a
valid path under $A$.

## 3.3 Baum–Welch: EM for HMMs

With states observed, MLE would be counting and averaging. States are hidden,
so EM alternates between *soft-completing* the data and re-solving the
complete-data MLE:

**E-step.** Run forward–backward under current parameters to get
$\gamma_t(k)$ and $\xi_t(i,j)$ — the expected sufficient statistics.

**M-step.** Re-estimate with soft counts in place of hard ones:

$$
\hat\pi_k = \gamma_1(k), \qquad
\hat A_{ij} = \frac{\sum_{t=1}^{T-1} \xi_t(i,j)}{\sum_{t=1}^{T-1} \gamma_t(i)},
$$

$$
\hat\mu_k = \frac{\sum_t \gamma_t(k)\, y_t}{\sum_t \gamma_t(k)}, \qquad
\hat\sigma_k^2 = \frac{\sum_t \gamma_t(k) (y_t - \hat\mu_k)^2}{\sum_t \gamma_t(k)}.
$$

Each iteration provably does not decrease the log-likelihood $\log p(y_{1:T})$
(the general EM monotonicity argument via Jensen's inequality from CS229
applies unchanged). Convergence is to a **local** optimum:

- Initialization matters; k-means-style initialization of $\{\mu_k\}$ or
  multiple random restarts are standard.
- **Label switching**: the likelihood is invariant to permuting states, so
  "state 1" after training need not be the generator's "state 1" — compare
  recovered parameters up to permutation.

## 3.4 The demo

[`hmm.py`](../src/hmm.py) simulates a 2-state Gaussian HMM with well-separated
regimes (a "calm" and a "volatile" state with sticky transitions), then fits a
fresh HMM by Baum–Welch from a rough initialization. It prints the
monotonically increasing log-likelihood across EM iterations, the recovered
$(\pi, A, \mu, \sigma)$ against truth (aligned up to label permutation), and
the Viterbi path's accuracy against the true simulated states.
