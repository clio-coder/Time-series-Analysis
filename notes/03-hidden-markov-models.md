# 3. Hidden Markov Models

*CS229 supplementary notes on HMMs. Implementation: [`code/hmm.py`](../code/hmm.py).*

HMMs model time series whose behavior is driven by an **unobserved discrete state** — market regimes (bull/bear), phonemes behind audio frames, machine health behind sensor readings.

## 3.1 Model

- Hidden states $z_t \in \{1, \dots, N\}$ form a Markov chain: initial distribution $\pi_i = p(z_1 = i)$ and transition matrix $A_{ij} = p(z_{t+1} = j \mid z_t = i)$.
- Each observation depends only on the current state: emission matrix $B_{ik} = p(x_t = k \mid z_t = i)$ (discrete emissions here; Gaussian emissions swap $B$ for $\mathcal{N}(\mu_i, \Sigma_i)$ and nothing else changes).

Joint probability of a path and observations:

$$p(x_{1:T}, z_{1:T}) = \pi_{z_1} \prod_{t=1}^{T-1} A_{z_t z_{t+1}} \prod_{t=1}^{T} B_{z_t x_t}.$$

Three canonical problems: **likelihood** $p(x_{1:T})$, **decoding** $\arg\max_{z_{1:T}} p(z_{1:T} \mid x_{1:T})$, **learning** $(\pi, A, B)$ from observations alone.

## 3.2 Forward–backward (inference)

Brute force sums over $N^T$ paths. The Markov structure gives $O(N^2 T)$ dynamic programming.

**Forward pass** — $\alpha_t(i) = p(x_{1:t}, z_t = i)$:

$$\alpha_1(i) = \pi_i B_{i x_1}, \qquad \alpha_{t+1}(j) = B_{j x_{t+1}} \sum_{i} \alpha_t(i)\, A_{ij}.$$

Likelihood: $p(x_{1:T}) = \sum_i \alpha_T(i)$.

**Backward pass** — $\beta_t(i) = p(x_{t+1:T} \mid z_t = i)$:

$$\beta_T(i) = 1, \qquad \beta_t(i) = \sum_{j} A_{ij}\, B_{j x_{t+1}}\, \beta_{t+1}(j).$$

**Posteriors** (exactly what EM's E-step needs):

$$\gamma_t(i) = p(z_t = i \mid x_{1:T}) = \frac{\alpha_t(i)\beta_t(i)}{\sum_{i'} \alpha_t(i')\beta_t(i')}, \qquad
\xi_t(i,j) = p(z_t = i, z_{t+1} = j \mid x_{1:T}) \propto \alpha_t(i)\, A_{ij}\, B_{j x_{t+1}}\, \beta_{t+1}(j).$$

**Numerical scaling.** Raw $\alpha_t$ underflows for $T$ beyond a few hundred (products of small probabilities). Standard fix: normalize $\alpha_t$ to sum to 1 at each step, keep the normalizers $c_t$, and recover the log-likelihood as $\log p(x_{1:T}) = \sum_t \log c_t$. Scale $\beta$ with the same constants. (Alternative: work in log-space with log-sum-exp.)

## 3.3 Viterbi (decoding)

The single most likely *path* — not the sequence of individually-most-likely states, which may even be an impossible path. Same recursion with $\max$ replacing $\sum$, plus backpointers:

$$\delta_1(i) = \pi_i B_{i x_1}, \qquad \delta_{t+1}(j) = B_{j x_{t+1}} \max_i \delta_t(i) A_{ij}, \qquad \psi_{t+1}(j) = \arg\max_i \delta_t(i) A_{ij}.$$

Terminate with $\max_i \delta_T(i)$ and follow backpointers $\psi$ in reverse. Run in log-space (sums of logs) — no scaling needed. Cost $O(N^2 T)$.

## 3.4 Baum–Welch (learning) = EM

With states observed, MLE would be counting: $\hat A_{ij}$ = (transitions $i{\to}j$)/(transitions out of $i$), etc. Baum–Welch replaces hard counts with **expected** counts from forward–backward:

> Repeat until the log-likelihood stops improving:
> - **E-step:** run forward–backward with current $(\pi, A, B)$; compute $\gamma_t(i)$, $\xi_t(i,j)$.
> - **M-step:**
>   $$\pi_i := \gamma_1(i), \qquad
>   A_{ij} := \frac{\sum_{t=1}^{T-1} \xi_t(i,j)}{\sum_{t=1}^{T-1} \gamma_t(i)}, \qquad
>   B_{ik} := \frac{\sum_{t=1}^{T} \gamma_t(i)\, \mathbb{1}\{x_t = k\}}{\sum_{t=1}^{T} \gamma_t(i)}.$$

Properties inherited from EM: the log-likelihood **increases monotonically**; convergence is to a **local** optimum, so use several random initializations. Note also the **label-switching** symmetry — states are recovered only up to permutation, so evaluation must match states up before comparing to ground truth (done in `code/hmm.py` for the 2-state case).

## 3.5 HMMs in the time-series toolbox

- **Regime-switching models:** e.g. two hidden states = low/high volatility; emissions = returns. The decoded $\gamma_t$ gives a probabilistic regime timeline.
- **Segmentation/changepoints:** Viterbi path boundaries mark structural changes.
- **Relation to the next note:** make $z_t$ continuous and the dynamics/emissions linear-Gaussian, and forward–backward *becomes* the Kalman filter/smoother — the same two-pass structure with integrals instead of sums.
