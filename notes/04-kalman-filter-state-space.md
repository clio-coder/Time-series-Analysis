# 4. Kalman Filter and State-Space Models

Take the HMM's graphical model — latent chain $z_t$, observations $y_t$ —
and make the latent state **continuous with linear-Gaussian dynamics**.
This is the linear-Gaussian state-space model (LG-SSM), CS229's factor
analysis unrolled over time.

## 4.1 The model

$$z_{t+1} = A z_t + w_t, \qquad w_t \sim \mathcal N(0, Q),$$
$$y_t = C z_t + v_t, \qquad v_t \sim \mathcal N(0, R), \qquad
z_1 \sim \mathcal N(\mu_0, \Sigma_0).$$

- $z_t \in \mathbb{R}^d$: unobserved state (position/velocity, the "true"
  level of a noisy series, trend + seasonal components…).
- $y_t \in \mathbb{R}^m$: what we measure.
- Everything jointly Gaussian ⇒ all conditionals are Gaussian and
  computable in closed form with matrix algebra — no integrals, no
  sampling.

Special cases: local level model (random walk + noise), ARMA models (any
ARMA(p,q) has a state-space representation, which is how modern software
computes exact ARMA likelihoods), structural trend/seasonal decompositions.

## 4.2 Filtering: the Kalman recursions

Goal: $p(z_t \mid y_{1:t}) = \mathcal N(\hat z_{t|t}, P_{t|t})$,
updated online as data arrives.

**Predict** (push the posterior through the dynamics):

$$\hat z_{t|t-1} = A \hat z_{t-1|t-1}, \qquad
P_{t|t-1} = A P_{t-1|t-1} A^\top + Q.$$

**Update** (condition the joint Gaussian on the new observation $y_t$):

innovation $\;e_t = y_t - C \hat z_{t|t-1}$, innovation covariance
$\;S_t = C P_{t|t-1} C^\top + R$, **Kalman gain**

$$K_t = P_{t|t-1} C^\top S_t^{-1},$$
$$\hat z_{t|t} = \hat z_{t|t-1} + K_t e_t, \qquad
P_{t|t} = (I - K_t C)\, P_{t|t-1}.$$

The update is the CS229 conditional-Gaussian formula
$\mathbb E[z \mid y] = \mathbb E[z] + \Sigma_{zy}\Sigma_{yy}^{-1}(y -
\mathbb E[y])$ applied once per step. The gain balances trust in the model
versus the measurement: $R$ large → small gain, lean on the dynamics; $Q$
large → large gain, chase the data.

**Likelihood for free**: the innovations are independent Gaussians,

$$\log p(y_{1:T}) = \sum_t \log \mathcal N(e_t;\, 0,\, S_t),$$

which is how state-space models are fit by (quasi-)MLE: run the filter,
get the exact log-likelihood, optimize over $(A, C, Q, R)$ — or use EM,
where this filter+smoother is the E-step (precisely parallel to note 3).

## 4.3 Smoothing

Filtering uses the past only. Offline, we want
$p(z_t \mid y_{1:T})$ — the **Rauch–Tung–Striebel (RTS) smoother** runs one
backward pass after the filter:

$$J_t = P_{t|t} A^\top P_{t+1|t}^{-1},$$
$$\hat z_{t|T} = \hat z_{t|t} + J_t (\hat z_{t+1|T} - \hat z_{t+1|t}),
\qquad
P_{t|T} = P_{t|t} + J_t (P_{t+1|T} - P_{t+1|t}) J_t^\top.$$

Smoothed estimates are never worse than filtered ones
($P_{t|T} \preceq P_{t|t}$) — the exact analogue of the HMM's
forward–backward $\gamma_t$ improving on the forward-only posterior.

## 4.4 Forecasting and missing data

- **Forecasts**: iterate predict steps with no update:
  $\hat y_{T+h|T} = C A^h \hat z_{T|T}$, with covariance built from the
  same recursions — coherent uncertainty bands at every horizon.
- **Missing observations**: just skip the update at that $t$ (the predict
  step still runs). This gracefulness is a major practical advantage over
  regression-style methods.

## 4.5 The correspondence table

| | HMM (note 3) | LG-SSM (this note) |
|---|---|---|
| Latent state | discrete, $K$ values | continuous Gaussian |
| Dynamics | transition matrix $A$ | linear map + noise |
| Filtering | forward $\alpha_t$ | Kalman filter |
| Smoothing | forward–backward $\gamma_t$ | RTS smoother |
| Best path | Viterbi | = smoothed mean (Gaussian) |
| Learning | Baum–Welch (EM) | EM or innovations MLE |

One graphical model, two parameterizations — discrete DP in one, Gaussian
algebra in the other.
