# 4. State Space Models and the Kalman Filter

## The linear-Gaussian state space model

Two equations: a hidden state that evolves, and an observation of it.

$$\text{state:} \quad x_{t+1} = A\, x_t + w_t, \qquad w_t \sim \mathcal{N}(0, Q)$$
$$\text{observation:} \quad y_t = C\, x_t + v_t, \qquad v_t \sim \mathcal{N}(0, R)$$

with $x_0 \sim \mathcal{N}(\mu_0, \Sigma_0)$, all noises independent. This
is a **hidden Markov model with continuous, Gaussian states** — the exact
counterpart of the discrete HMM in CS229, with sums replaced by Gaussian
integrals. Because everything is jointly Gaussian, all inference reduces to
propagating means and covariances.

Why care, for time series:

- ARIMA models can be **rewritten in state-space form**, and their exact
  likelihood evaluated by the Kalman filter — this is how real packages fit
  them.
- **Structural models** are naturally state-space: e.g. the *local level*
  model, $x_{t+1} = x_t + w_t$, $y_t = x_t + v_t$ — a random-walk "true
  level" observed in noise. (Its differenced form is an MA(1); the filter
  is exponential smoothing with an optimal, time-varying gain.)
- Missing data, time-varying coefficients, and multivariate series all fit
  the same framework with no new theory.

## The Kalman filter

Goal: the **filtering distribution**
$p(x_t \mid y_{1:t}) = \mathcal{N}(\hat{x}_{t|t}, \Sigma_{t|t})$,
updated online as each observation arrives. Two steps per time step:

**Predict** (push through the dynamics):

$$\hat{x}_{t|t-1} = A\, \hat{x}_{t-1|t-1}, \qquad \Sigma_{t|t-1} = A\, \Sigma_{t-1|t-1} A^\top + Q$$

**Update** (condition on $y_t$): with the innovation
$e_t = y_t - C \hat{x}_{t|t-1}$, innovation covariance
$S_t = C\, \Sigma_{t|t-1} C^\top + R$, and **Kalman gain**

$$K_t = \Sigma_{t|t-1}\, C^\top S_t^{-1}$$

$$\hat{x}_{t|t} = \hat{x}_{t|t-1} + K_t\, e_t, \qquad \Sigma_{t|t} = (I - K_t C)\, \Sigma_{t|t-1}$$

Both steps are exact Gaussian conditioning; the derivation is the standard
conditional-Gaussian formula
$\mathbb{E}[x \mid y] = \mu_x + \Sigma_{xy} \Sigma_{yy}^{-1} (y - \mu_y)$.

**Reading the gain.** $K_t$ balances trust in the model vs. the data:
observation noise $R$ large $\Rightarrow$ $K_t$ small (ignore noisy data);
process noise $Q$ large or prediction uncertain $\Rightarrow$ $K_t$ large
(track the data closely). For the scalar local-level model the steady-state
filter is exactly **exponential smoothing**
$\hat{x}_t = (1 - K)\hat{x}_{t-1} + K y_t$ with $K$ determined by $Q/R$.

## What else the machinery gives you

- **Likelihood for free:** the innovations are independent
  $\mathcal{N}(0, S_t)$, so
  $\log L = \sum_t \log \mathcal{N}(y_t;\, C\hat{x}_{t|t-1},\, S_t)$ —
  maximize over $(A, C, Q, R)$ for parameter estimation (or use EM, as in
  CS229's HMM/factor-analysis treatment).
- **Forecasting:** iterate the predict step with no updates;
  $\hat{y}_{t+h|t} = C A^h \hat{x}_{t|t}$ with widening confidence bands.
- **Smoothing:** the Rauch–Tung–Striebel backward pass gives
  $p(x_t \mid y_{1:n})$ using *all* data — better retrospective estimates
  than filtering.
- **Missing observations:** skip the update step that period; the predict
  step carries on. This elegance is hard to replicate in pure ARIMA form.

## Connection to control (RL repo)

The identical filter is the estimation half of **LQG control** — see
`notes/05-lqr-lqg.md` in the Reinforcement-Learning repo. There, the state
estimate feeds a controller; here, it feeds a forecast. Same equations,
same separation of estimation from downstream use.

## Code

[`code/kalman_filter.py`](../code/kalman_filter.py) filters a simulated
noisy local-level series and verifies the filtered estimate beats the raw
observations at recovering the true level.

## Checklist

- [ ] I can write both state-space equations and name every matrix.
- [ ] I can state the predict and update equations from memory.
- [ ] I can explain qualitatively how $Q/R$ moves the Kalman gain.
- [ ] I can explain how the filter yields the exact likelihood of an ARIMA model.
