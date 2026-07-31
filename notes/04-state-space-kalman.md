# 4. State-Space Models and the Kalman Filter

The linear-Gaussian **state-space model** posits a latent state $z_t$
evolving linearly, observed through noise:

$$z_{t+1} = A z_t + w_t, \qquad w_t \sim \mathcal{N}(0, Q)$$
$$x_t = C z_t + v_t, \qquad v_t \sim \mathcal{N}(0, R)$$

with $z_1 \sim \mathcal{N}(\mu_0, \Sigma_0)$, all noises independent. This
is the sequential cousin of **factor analysis** from the CS229 notes —
factor analysis with the latent variable given dynamics — and the
estimation machinery is the same toolkit: joint Gaussians, conditioning,
and marginalization.

Many models are special cases: the **local level model**
($z_{t+1} = z_t + w_t$, $x_t = z_t + v_t$ — a random walk observed in
noise), local linear trend (level + slope state), seasonal components, and
any ARMA model (stacked into companion form). Missing observations are
handled by simply skipping the update step.

## The Kalman filter

Goal: the posterior over the current state given observations so far,
$p(z_t \mid x_1, \dots, x_t)$. Because everything is jointly Gaussian,
this posterior is Gaussian, $\mathcal{N}(\hat{z}_{t|t}, P_{t|t})$, and can
be updated recursively in two steps.

**Predict** (push the posterior through the dynamics):

$$\hat{z}_{t|t-1} = A \hat{z}_{t-1|t-1}, \qquad
P_{t|t-1} = A P_{t-1|t-1} A^\top + Q$$

**Update** (condition the joint Gaussian on the new observation $x_t$):

$$e_t = x_t - C \hat{z}_{t|t-1} \quad \text{(innovation)}, \qquad
S_t = C P_{t|t-1} C^\top + R$$

$$K_t = P_{t|t-1} C^\top S_t^{-1} \quad \text{(Kalman gain)}$$

$$\hat{z}_{t|t} = \hat{z}_{t|t-1} + K_t e_t, \qquad
P_{t|t} = (I - K_t C)\, P_{t|t-1}$$

The gain $K_t$ is the regression coefficient of state on observation
under the joint Gaussian: when observation noise $R$ is small the filter
trusts the data ($K \to$ pseudo-inverse of $C$); when $R$ is large it
trusts the model's prediction ($K \to 0$). The innovations $e_t$ are
exactly the one-step-ahead forecast errors, and under the true model they
are independent Gaussians — which both yields the exact log-likelihood

$$\log p(x_{1:T}) = \sum_t \log \mathcal{N}(e_t;\, 0,\, S_t)$$

(so parameters $A, C, Q, R$ can be fit by maximum likelihood or EM, as in
the factor-analysis notes), and gives a model check: filtered residuals
should look like white noise (note 1).

## Smoothing

Filtering uses only the past; **smoothing** conditions on the whole
series, $p(z_t \mid x_1, \dots, x_T)$. The Rauch–Tung–Striebel (RTS)
smoother runs one backward pass after the filter:

$$J_t = P_{t|t} A^\top P_{t+1|t}^{-1}, \qquad
\hat{z}_{t|T} = \hat{z}_{t|t} + J_t\big(\hat{z}_{t+1|T} - \hat{z}_{t+1|t}\big)$$

with the analogous covariance recursion. Smoothed estimates are never less
certain than filtered ones. Use filtering for online/real-time estimates
and forecasting, smoothing for retrospective analysis (and for the E-step
of EM).

## Forecasting

Iterate the predict step with no updates: $\hat{z}_{T+h|T} = A^h \hat{z}_{T|T}$,
$\hat{x}_{T+h|T} = C \hat{z}_{T+h|T}$, with covariance accumulating $Q$ at
every step — forecast uncertainty widens honestly with horizon.

See [code/kalman.py](../code/kalman.py): a Kalman filter and RTS smoother,
demonstrated by recovering a latent random-walk level from noisy
observations, with filtered vs. smoothed RMSE compared.

## Connections back to the RL repo

The predict/update structure and the Riccati-type covariance recursion
mirror the LQR value recursion in the reinforcement-learning notes — LQR
and the Kalman filter are formal duals, and together they solve the
partially observed control problem (LQG): filter to estimate the state,
then act with LQR feedback on the estimate.
