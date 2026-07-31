# 4. State-Space Models and the Kalman Filter

## The model

A **linear-Gaussian state-space model** posits a hidden state $x_t$
evolving linearly, observed through noise:

$$
\begin{aligned}
x_{t+1} &= A x_t + w_t, & w_t &\sim \mathcal{N}(0, Q) \\
y_t &= C x_t + v_t, & v_t &\sim \mathcal{N}(0, R)
\end{aligned}
$$

This is the sequential version of CS229's **factor analysis**: factor
analysis is $y = \Lambda z + \varepsilon$ with an i.i.d. latent $z$; here
the latent state additionally carries dynamics $A$ from step to step. It is
also the continuous-state analog of the HMM — same graphical model, Gaussian
instead of discrete, which is why exact inference stays tractable.

Classical structural models are special cases:

- **Local level**: $x_{t+1} = x_t + w_t$, $y_t = x_t + v_t$ — a random-walk
  level observed noisily (used in `src/kalman.py`).
- **Local linear trend**: state = (level, slope).
- **Seasonal components**, and any ARMA model, can be written in
  state-space form — one framework subsumes chapter 2.

## The Kalman filter

Goal: the filtering distribution $p(x_t \mid y_{1:t})$. Because everything
is linear-Gaussian, it stays Gaussian, $\mathcal{N}(\hat{x}_{t|t}, P_{t|t})$,
and updates in closed form. Two steps per time point:

**Predict** (push through dynamics):

$$
\hat{x}_{t|t-1} = A \hat{x}_{t-1|t-1}, \qquad
P_{t|t-1} = A P_{t-1|t-1} A^\top + Q
$$

**Update** (condition on the new observation):

$$
\begin{aligned}
K_t &= P_{t|t-1} C^\top (C P_{t|t-1} C^\top + R)^{-1} & \text{(Kalman gain)} \\
\hat{x}_{t|t} &= \hat{x}_{t|t-1} + K_t (y_t - C \hat{x}_{t|t-1}) \\
P_{t|t} &= (I - K_t C) P_{t|t-1}
\end{aligned}
$$

The update is exactly the Gaussian conditioning formula from the CS229
notes on Gaussians, applied once per step. The gain $K_t$ interpolates
between trusting the model ($R$ large → $K \to 0$) and trusting the data
($R$ small → $K$ large): the filter is a principled, time-varying
exponential smoother.

The **innovation** $y_t - C\hat{x}_{t|t-1}$ is the one-step forecast error;
under a correct model the innovations are white — the same residual
diagnostic as everywhere else in this repo. The innovations also give the
exact log-likelihood (prediction error decomposition), which is how
state-space models are fit.

## Smoothing

Filtering uses only the past; **smoothing** computes
$p(x_t \mid y_{1:T})$ using the whole series. The RTS
(Rauch–Tung–Striebel) smoother runs one backward pass after the filter:

$$
J_t = P_{t|t} A^\top P_{t+1|t}^{-1}, \qquad
\hat{x}_{t|T} = \hat{x}_{t|t} + J_t (\hat{x}_{t+1|T} - \hat{x}_{t+1|t})
$$

Smoothed estimates are strictly better state estimates (they use more
data) but are only available offline — use filtered estimates for real-time
work, smoothed for retrospective analysis. `src/kalman.py` implements both
and verifies smoothing beats filtering in MSE against the true simulated
states.

## Learning the parameters

When $A, C, Q, R$ are unknown: the complete-data model is jointly Gaussian,
so **EM** (CS229's EM lecture, verbatim structure) applies —

- **E-step**: Kalman smoother computes the expected sufficient statistics
  of the hidden states.
- **M-step**: closed-form regression updates for $A, C, Q, R$ — the same
  updates as factor analysis, with time-lagged moments.

Alternatively, maximize the innovations log-likelihood directly with a
numerical optimizer. Either way, the filter is the computational engine.

## Exercises

See [exercises/problems.md](../exercises/problems.md), problem 9.
