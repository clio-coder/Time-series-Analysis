# 3. EM and Hidden Markov Models

CS229 introduces the EM algorithm through mixture of Gaussians: latent
assignment $z^{(i)}$, observed $x^{(i)}$, alternate between inferring the
latents (E-step) and re-estimating parameters (M-step). An HMM is exactly a
mixture of Gaussians whose latent assignments **form a Markov chain over
time** instead of being i.i.d. — the natural first latent-variable model
for time series with regimes (calm/volatile markets, phonemes in speech,
sleep stages).

## 3.1 The model

- Hidden states $z_t \in \{1, \dots, K\}$ with initial distribution $\pi$
  and transition matrix $A$, $A_{jk} = p(z_{t+1} = k \mid z_t = j)$.
- Observations $y_t$ generated conditionally on the state, e.g. Gaussian
  emissions $y_t \mid z_t = k \sim \mathcal N(\mu_k, \sigma_k^2)$.

Joint likelihood:

$$p(y_{1:T}, z_{1:T}) = \pi_{z_1} \prod_{t=2}^{T} A_{z_{t-1} z_t}
\prod_{t=1}^{T} p(y_t \mid z_t).$$

Marginalizing $z_{1:T}$ naively costs $K^T$ — the three classic problems
(likelihood, decoding, learning) are all solved by dynamic programming in
$O(TK^2)$.

## 3.2 Forward–backward (the E-step machinery)

**Forward**: $\alpha_t(k) = p(y_{1:t}, z_t = k)$ with recursion

$$\alpha_{t+1}(k) = p(y_{t+1} \mid z_{t+1}=k) \sum_j \alpha_t(j) A_{jk},
\qquad \alpha_1(k) = \pi_k\, p(y_1 \mid z_1 = k).$$

Then $p(y_{1:T}) = \sum_k \alpha_T(k)$ — the likelihood in $O(TK^2)$.

**Backward**: $\beta_t(k) = p(y_{t+1:T} \mid z_t = k)$, analogous recursion
run in reverse.

**Posteriors** (the quantities EM needs):

$$\gamma_t(k) = p(z_t = k \mid y_{1:T}) \propto \alpha_t(k)\beta_t(k),$$
$$\xi_t(j,k) = p(z_t = j, z_{t+1} = k \mid y_{1:T}) \propto
\alpha_t(j)\, A_{jk}\, p(y_{t+1} \mid z_{t+1}=k)\, \beta_{t+1}(k).$$

**Scaling**: raw $\alpha$'s underflow for $T$ in the hundreds; normalize
$\alpha_t$ to sum to 1 at each step and accumulate the log of the
normalizers — this directly yields the log-likelihood.

## 3.3 Baum–Welch = EM for HMMs

- **E-step**: run forward–backward with current parameters to get
  $\gamma_t(k)$ and $\xi_t(j,k)$ — soft state assignments, exactly like
  mixture-of-Gaussians responsibilities but now informed by temporal
  context.
- **M-step**: maximize the expected complete-data log-likelihood — all
  closed form, all *expected-count* versions of the obvious estimators:

$$\hat\pi_k = \gamma_1(k), \qquad
\hat A_{jk} = \frac{\sum_{t=1}^{T-1} \xi_t(j,k)}{\sum_{t=1}^{T-1} \gamma_t(j)},$$

$$\hat\mu_k = \frac{\sum_t \gamma_t(k)\, y_t}{\sum_t \gamma_t(k)}, \qquad
\hat\sigma_k^2 = \frac{\sum_t \gamma_t(k)(y_t - \hat\mu_k)^2}{\sum_t
\gamma_t(k)}.$$

Standard EM guarantees apply: the observed-data log-likelihood increases
monotonically, converging to a local optimum. As with mixtures, the
likelihood surface is multimodal — initialization matters (k-means-style
init on the emissions is common), and the state labels are only identified
up to permutation.

## 3.4 Decoding: Viterbi

The single most probable state *path*
$\arg\max_{z_{1:T}} p(z_{1:T} \mid y_{1:T})$ comes from the same recursion
with $\sum$ replaced by $\max$ (plus back-pointers) — in log space:

$$\delta_{t+1}(k) = \log p(y_{t+1} \mid z_{t+1}=k) + \max_j
\left[\delta_t(j) + \log A_{jk}\right].$$

Note the Viterbi path can differ from the sequence of pointwise-most-likely
states $\arg\max_k \gamma_t(k)$ (the latter can even be an impossible path
if some transitions have zero probability).

## 3.5 Takeaway

HMM = "mixture of Gaussians + Markov prior on the labels". Every piece of
machinery (forward–backward, Baum–Welch) is the CS229 EM template with
sums-over-latents made tractable by dynamic programming. The next note
replaces the discrete Markov chain with a *continuous* linear-Gaussian
latent state — same graphical model, different algebra — and gets the
Kalman filter.
