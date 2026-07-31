# 4. Kalman Filtering: the Continuous-State HMM

Replace the HMM's discrete hidden state with a continuous Gaussian one and
every sum in forward–backward becomes a Gaussian integral with a closed form.
The result is the **Kalman filter** — exact Bayesian inference in
linear-Gaussian state-space models, and the estimation half of the LQG story
from CS229's control lectures.

## 4.1 The linear-Gaussian state-space model

$$
\begin{aligned}
z_{t+1} &= A z_t + w_t, \qquad & w_t &\sim \mathcal{N}(0, Q), \\
y_t &= C z_t + v_t, & v_t &\sim \mathcal{N}(0, R),
\end{aligned}
\qquad z_1 \sim \mathcal{N}(\mu_0, \Sigma_0),
$$

with hidden state $z_t \in \mathbb{R}^n$ and observation
$y_t \in \mathbb{R}^m$. Structurally identical to the HMM — Markov latent
chain, conditionally independent emissions — but all conditionals are linear
and Gaussian, so **every posterior is Gaussian** and inference reduces to
propagating means and covariances.

Many models embed in this form: AR(p) in companion form, local-level and
local-trend models, seasonal components, sensor-fusion models
(position/velocity tracking, as in the demo).

## 4.2 The filter

Goal: the *filtered* posterior
$p(z_t \mid y_{1:t}) = \mathcal{N}(\hat z_{t|t}, \Sigma_{t|t})$, updated
online as observations arrive. Two steps per time tick.

**Predict** (push through the dynamics):

$$
\hat z_{t|t-1} = A \hat z_{t-1|t-1}, \qquad
\Sigma_{t|t-1} = A \Sigma_{t-1|t-1} A^\top + Q.
$$

**Update** (condition on $y_t$, using the Gaussian conditioning formula):

$$
\begin{aligned}
e_t &= y_t - C \hat z_{t|t-1} && \text{(innovation)} \\
S_t &= C \Sigma_{t|t-1} C^\top + R && \text{(innovation covariance)} \\
K_t &= \Sigma_{t|t-1} C^\top S_t^{-1} && \text{(Kalman gain)} \\
\hat z_{t|t} &= \hat z_{t|t-1} + K_t e_t \\
\Sigma_{t|t} &= (I - K_t C)\, \Sigma_{t|t-1}.
\end{aligned}
$$

Readings of the gain: $K_t$ balances trust in the model against trust in the
data. As $R \to 0$ (perfect sensor) the update snaps to the observation; as
$Q \to 0$ (perfect model) it ignores noisy data. The filter is the exact
Bayesian generalization of exponential smoothing — indeed for the scalar
local-level model the steady-state Kalman filter *is* exponential smoothing
with an optimally chosen smoothing constant.

Two structural facts worth noting:

- **Covariances are data-independent**: $\Sigma_{t|t}$ and $K_t$ depend only
  on $(A, C, Q, R, \Sigma_0)$, never on the observed $y$'s, so they can be
  precomputed; they typically converge to a steady state.
- **The innovations are white**: under the true model, the $e_t$ are
  independent $\mathcal{N}(0, S_t)$. Whiteness of innovations is the model
  diagnostic (compare residual whiteness in note 1), and the prediction-error
  decomposition $\log p(y_{1:T}) = \sum_t \log \mathcal{N}(e_t; 0, S_t)$ is
  how state-space likelihoods are computed for parameter fitting.

## 4.3 Smoothing

Filtering uses only the past; **smoothing** conditions on the whole series —
the Gaussian analogue of the HMM's $\gamma_t$ from forward–backward. The
Rauch–Tung–Striebel (RTS) smoother runs one backward pass after the filter:

$$
\begin{aligned}
J_t &= \Sigma_{t|t} A^\top \Sigma_{t+1|t}^{-1} \\
\hat z_{t|T} &= \hat z_{t|t} + J_t\left(\hat z_{t+1|T} - \hat z_{t+1|t}\right) \\
\Sigma_{t|T} &= \Sigma_{t|t} + J_t\left(\Sigma_{t+1|T} - \Sigma_{t+1|t}\right) J_t^\top.
\end{aligned}
$$

Smoothed estimates are never less certain than filtered ones
($\Sigma_{t|T} \preceq \Sigma_{t|t}$) — hindsight helps. Offline analysis
should smooth; real-time systems must filter.

## 4.4 Connections

- **To the HMM (note 3)**: same graphical model, discrete sums ↔ Gaussian
  integrals; forward pass ↔ filter, forward–backward ↔ RTS smoother, and EM
  with the smoother as E-step learns $(A, C, Q, R)$ when they are unknown.
- **To LQG control (CS229 / RL note 4)**: for a partially observed LQR
  problem, the *separation principle* says the optimal controller is LQR
  feedback applied to the Kalman filter's state estimate:
  $a_t = -K^{\text{LQR}}_t \hat z_{t|t}$ — estimation and control decouple.
- **Beyond linearity**: the extended KF linearizes nonlinear dynamics (Taylor
  expansion, as in LQR's linearization trick); the unscented KF propagates
  deterministic sigma points; particle filters replace Gaussians with samples.

## 4.5 The demo

[`kalman.py`](../src/kalman.py) tracks an object moving in 1-D with a
constant-velocity model, observing **position only** through heavy noise. It
prints RMSEs of (raw observations) vs (filtered position) vs (smoothed
position) against the true trajectory — filtering cuts the observation error
by roughly 40% and smoothing by roughly 70% — plus the filter's
estimate of the *unobserved velocity*, and a whiteness check (lag-1
autocorrelation) on the innovations.
