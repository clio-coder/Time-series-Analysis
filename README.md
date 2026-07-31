# CS229 Study — Time Series Analysis

Study notes and reference implementations connecting **Stanford CS229 (Machine Learning)** to time-series modeling. CS229 doesn't teach "time series" as a named topic, but four of its core subjects are exactly the toolkit classical time-series analysis is built from:

| CS229 topic | Time-series role |
|---|---|
| Linear regression (least squares, probabilistic view) | Autoregressive AR(p) models — regression of a series on its own past |
| The EM algorithm | Fitting every latent-variable sequence model below |
| Hidden Markov Models | Discrete-latent-state sequences (regime switching, segmentation) |
| Kalman filter / LQG (from the RL-control lectures) | Continuous-latent-state linear-Gaussian state-space models |

## Contents

### Notes

1. [Linear Regression & Autoregressive Models](notes/01-linear-regression-and-ar-models.md)
2. [The EM Algorithm](notes/02-em-algorithm.md)
3. [Hidden Markov Models](notes/03-hidden-markov-models.md)
4. [Kalman Filter & Linear-Gaussian State-Space Models](notes/04-kalman-filter-state-space.md)

### Code

Numpy-only, runnable, self-checking:

| File | What it does |
|------|--------------|
| [`code/ar_model.py`](code/ar_model.py) | Fits AR(p) by least squares, recovers true coefficients from synthetic data, forecasts, and selects the order with AIC |
| [`code/hmm.py`](code/hmm.py) | Discrete HMM: scaled forward–backward, Viterbi decoding, and Baum–Welch (EM) learning |
| [`code/kalman_filter.py`](code/kalman_filter.py) | Kalman filter + RTS smoother tracking a noisy constant-velocity target; shows smoothing < filtering < raw error |

```bash
pip install -r requirements.txt
python code/ar_model.py
```

## How the pieces fit together

All three model families in this repo are instances of one picture — a latent chain $z_t$ emitting observations $x_t$:

```mermaid
graph LR
  z1((z1)) --> z2((z2)) --> z3((z3)) --> zd((...))
  z1 --> x1[x1]
  z2 --> x2[x2]
  z3 --> x3[x3]
```

- **AR(p)** — no latent state: $x_t$ regressed directly on $x_{t-1..t-p}$. Plain least squares (CS229 lecture 1 material).
- **HMM** — $z_t$ discrete. Exact inference by forward–backward; learning by EM (Baum–Welch).
- **Linear-Gaussian state space** — $z_t$ continuous Gaussian. Exact inference by the Kalman filter/smoother; learning by EM.

The math for inference and learning is the *same* dynamic-programming pattern in all cases; only the latent state's type changes. That's the CS229 punchline worth internalizing.
