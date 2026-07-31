# 4. Kalman Filter & Linear-Gaussian State-Space Models

*CS229 lecture notes — the LQG/Kalman-filter section of the RL-control lectures, recast for time series. Implementation: [`code/kalman_filter.py`](../code/kalman_filter.py).*

The continuous-state sibling of the HMM: the latent state is a Gaussian vector evolving linearly. This is the **structural time-series** workhorse — local level/trend models, seasonal decomposition, sensor fusion, tracking.

## 4.1 Model

$$z_{t+1} = A z_t + w_t, \qquad w_t \sim \mathcal{N}(0, Q)$$
$$x_t = C z_t + v_t, \qquad v_t \sim \mathcal{N}(0, R)$$

with initial state $z_1 \sim \mathcal{N}(\mu_0, \Sigma_0)$; all noises independent. ($z$ hidden, $x$ observed. In the CS229 control lectures the state also has a $B a_t$ control input — dropped here since time-series data has no actions.)

Examples:
- **Local level** (random-walk-plus-noise): $A = C = 1$; the classic "smooth a noisy measurement" model.
- **Constant velocity tracking** (used in the code): $z = (\text{pos}, \text{vel})$, $A = \begin{pmatrix} 1 & \Delta t \\ 0 & 1 \end{pmatrix}$, $C = (1 \; 0)$ — observe position only, infer velocity.
- **AR(p) in state-space form:** stack $(x_t, \dots, x_{t-p+1})$ as the state with a companion-form $A$ — which is how ARIMA models get filtered in practice.

Because everything is linear-Gaussian, **all posteriors stay Gaussian** — so exact inference just tracks means and covariances.

## 4.2 The Kalman filter (forward pass)

Computes the **filtering posterior** $p(z_t \mid x_{1:t}) = \mathcal{N}(\mu_{t|t}, \Sigma_{t|t})$ online, one observation at a time.

**Predict** (push the previous posterior through the dynamics):

$$\mu_{t|t-1} = A\, \mu_{t-1|t-1}, \qquad \Sigma_{t|t-1} = A\, \Sigma_{t-1|t-1} A^{\top} + Q.$$

**Update** (condition the joint Gaussian on the new observation $x_t$):

$$K_t = \Sigma_{t|t-1} C^{\top} \left( C\, \Sigma_{t|t-1} C^{\top} + R \right)^{-1} \quad \text{(Kalman gain)}$$

$$\mu_{t|t} = \mu_{t|t-1} + K_t \left( x_t - C \mu_{t|t-1} \right), \qquad \Sigma_{t|t} = \left( I - K_t C \right) \Sigma_{t|t-1}.$$

Reading the gain: $K_t$ balances trust in the model vs. the data. $R$ large (noisy sensor) → small gain, lean on the prediction; $Q$ large (unpredictable dynamics) → large gain, lean on the measurement. The **innovation** $x_t - C\mu_{t|t-1}$ is the one-step forecast error; its covariance $S_t = C \Sigma_{t|t-1} C^\top + R$ yields the exact log-likelihood

$$\log p(x_{1:T}) = \sum_t \log \mathcal{N}\left(x_t \mid C\mu_{t|t-1},\, S_t\right),$$

which is how state-space parameters are fit by maximum likelihood (directly, or via EM as in the previous note).

Cost per step is constant in $T$ — the filter never revisits old data. This is the same forward-recursion idea as the HMM $\alpha$-pass, with sums over states replaced by Gaussian integrals.

## 4.3 The RTS smoother (backward pass)

Filtering uses only the *past*; **smoothing** $p(z_t \mid x_{1:T})$ uses the whole series — offline, but strictly more accurate. The Rauch–Tung–Striebel smoother runs backward after the filter:

$$J_t = \Sigma_{t|t} A^{\top} \Sigma_{t+1|t}^{-1}$$

$$\mu_{t|T} = \mu_{t|t} + J_t \left( \mu_{t+1|T} - \mu_{t+1|t} \right), \qquad \Sigma_{t|T} = \Sigma_{t|t} + J_t \left( \Sigma_{t+1|T} - \Sigma_{t+1|t} \right) J_t^{\top}.$$

The HMM analogy again: filter ↔ $\alpha$-pass, smoother ↔ combining with the $\beta$-pass to get $\gamma_t$.

Expected error ordering (verified numerically in the code):

$$\text{smoothed error} \;\le\; \text{filtered error} \;\le\; \text{raw measurement error}.$$

## 4.4 Forecasting and missing data

Two features fall out of the recursion for free:

- **h-step forecast:** iterate the predict step alone: $\hat x_{T+h} = C A^{h} \mu_{T|T}$, with covariance grown by $Q$ each step — properly widening prediction intervals.
- **Missing observations:** skip the update step at missing time points (predict only). No imputation hacks needed.

## 4.5 Where this sits in CS229

In the control lectures the Kalman filter is step 1 of **LQG**: estimate the state from noisy observations, then apply LQR feedback to the estimate $a_t = L_t \mu_{t|t}$ (the separation principle). For time series we simply keep the estimation half. Parameter learning ($A, C, Q, R$ unknown) is EM with this filter/smoother as the E-step — the third row of the table in [note 2](02-em-algorithm.md).

Beyond linear-Gaussian: nonlinear dynamics → EKF/UKF (linearize, as in DDP); non-Gaussian/multimodal → particle filters; and the discrete-state analog of everything here is the HMM of [note 3](03-hidden-markov-models.md).
