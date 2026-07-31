# 2. The EM Algorithm

*CS229 lecture notes, ch. "The EM algorithm". Used by [`code/hmm.py`](../code/hmm.py) (Baum–Welch) and, in state-space form, by Kalman-filter parameter learning.*

Both sequence models in this repo (HMM, linear-Gaussian state space) have **latent variables** — quantities the likelihood sums or integrates over — which makes direct maximum likelihood awkward. EM is CS229's general recipe for these problems.

## 2.1 The problem

Given data $x^{(1)}, \dots, x^{(m)}$ and a model $p(x, z; \theta)$ with unobserved $z$, we want

$$\ell(\theta) = \sum_{i=1}^{m} \log p(x^{(i)}; \theta) = \sum_{i=1}^{m} \log \sum_{z^{(i)}} p(x^{(i)}, z^{(i)}; \theta).$$

The **log of a sum** blocks the clean closed-form updates that fully-observed MLE enjoys. If we *knew* the $z$'s, MLE would be easy (for HMMs: just count transitions and emissions).

## 2.2 The ELBO: a lower bound to climb

For any distributions $Q_i(z)$ over the latent variables, Jensen's inequality gives

$$\ell(\theta) \;\ge\; \sum_{i} \sum_{z^{(i)}} Q_i(z^{(i)}) \log \frac{p(x^{(i)}, z^{(i)}; \theta)}{Q_i(z^{(i)})} \;=:\; \mathrm{ELBO}(Q, \theta),$$

the **evidence lower bound**. The bound is *tight* (equality) exactly when $Q_i$ is the true posterior:

$$Q_i(z^{(i)}) = p(z^{(i)} \mid x^{(i)}; \theta).$$

## 2.3 The algorithm

Coordinate ascent on the ELBO:

> Repeat until convergence:
> - **E-step.** For each $i$, set $Q_i(z^{(i)}) := p(z^{(i)} \mid x^{(i)}; \theta)$ — the posterior under current parameters. (Makes the bound tight at the current $\theta$.)
> - **M-step.** $\theta := \arg\max_{\theta} \sum_i \mathbb{E}_{z \sim Q_i}\left[ \log p(x^{(i)}, z; \theta) \right]$ — fully-observed MLE with *expected* sufficient statistics.

**Monotonicity.** Each full E+M cycle can only increase $\ell(\theta)$: the E-step lifts the bound to touch $\ell$ at the current $\theta$, the M-step moves along the bound upward, and $\ell$ sits above the bound everywhere. Hence EM converges (to a **local** optimum — initialization matters; standard practice is multiple random restarts).

**Debugging tip from the notes:** the log-likelihood must increase every iteration. In `code/hmm.py` this is asserted — a non-monotone EM is a buggy EM.

## 2.4 Reference instance: Gaussian mixtures

For a mixture of Gaussians ($z^{(i)} \sim$ Multinomial($\phi$), $x^{(i)} \mid z^{(i)}{=}j \sim \mathcal{N}(\mu_j, \Sigma_j)$) the steps become

- E-step ("soft assignment"): $w^{(i)}_j = p(z^{(i)}{=}j \mid x^{(i)})$ by Bayes rule.
- M-step: update $\phi_j, \mu_j, \Sigma_j$ as *weighted* counts/means/covariances with weights $w^{(i)}_j$.

Exactly $k$-means with soft assignments — the template for every EM you will meet.

## 2.5 EM for sequence models

The sequence models in this repo follow the same template; only the E-step's *inference algorithm* changes:

| Model | Latent $z$ | E-step computes | E-step algorithm | M-step |
|---|---|---|---|---|
| Mixture of Gaussians | class label | $p(z^{(i)} \mid x^{(i)})$ | Bayes rule | weighted MLE |
| **HMM** | state *path* $z_{1:T}$ | $\gamma_t(i) = p(z_t{=}i \mid x_{1:T})$, $\xi_t(i,j) = p(z_t{=}i, z_{t+1}{=}j \mid x_{1:T})$ | **forward–backward** | normalized expected counts (Baum–Welch) |
| Linear-Gaussian SSM | continuous path $z_{1:T}$ | smoothed means/covariances $\mathbb{E}[z_t \mid x_{1:T}]$ | **Kalman filter + RTS smoother** | linear-regression-style updates |

Key point: naively the E-step sums over $|S|^T$ paths (or integrates over $\mathbb{R}^{nT}$) — the chain structure (Markov property) reduces it to $O(T)$ dynamic programming. The next two notes derive those algorithms.
