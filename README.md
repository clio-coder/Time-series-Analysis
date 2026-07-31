# CS229 Study — Time Series Analysis

Study notes and from-scratch NumPy implementations connecting **Stanford CS229
(Machine Learning)** to time series: autoregressive models as linear
regression, hidden Markov models trained with EM, Kalman filters as the
continuous-state counterpart, and supervised-learning forecasting done with
honest time-respecting validation.

The through-line: almost every classical time-series model is a CS229 model —
least squares, maximum likelihood, EM, Gaussian inference — applied to data
with temporal structure. Everything here is self-contained NumPy with runnable
demos on synthetic data whose ground truth is known, so each algorithm can be
checked against the parameters that generated its data.

## Contents

### Notes (`notes/`)

| # | Topic | CS229 connection |
|---|-------|------------------|
| 1 | [Foundations](notes/01-foundations.md) | Stationarity, autocovariance/autocorrelation, white noise, why i.i.d. assumptions break |
| 2 | [Autoregressive models](notes/02-autoregressive-models.md) | AR(p) fitting **is** linear regression / MLE; stability, Yule–Walker |
| 3 | [Hidden Markov models](notes/03-hidden-markov-models.md) | Latent-variable models, forward–backward, Viterbi, Baum–Welch **EM** |
| 4 | [Kalman filtering](notes/04-kalman-filter.md) | Linear-Gaussian state space; the continuous-state HMM; ties to LQG control |
| 5 | [Forecasting as supervised learning](notes/05-forecasting-as-supervised-learning.md) | Feature engineering, regularization, walk-forward cross-validation |

### Code (`src/`)

| Module | What it implements |
|--------|--------------------|
| [`foundations.py`](src/foundations.py) | Sample ACF, Ljung–Box white-noise test, AR/random-walk simulators |
| [`ar_model.py`](src/ar_model.py) | AR(p) fit by ordinary least squares, order selection by AIC, multi-step forecasting with intervals |
| [`hmm.py`](src/hmm.py) | Gaussian-emission HMM: forward–backward (log-space), Viterbi, Baum–Welch EM |
| [`kalman.py`](src/kalman.py) | Kalman filter + RTS smoother for linear-Gaussian state-space models |
| [`forecasting.py`](src/forecasting.py) | Lag/seasonal feature builder, ridge regression, walk-forward evaluation vs. naive baselines |

## Running the demos

```bash
pip install -r requirements.txt
python -m src.foundations
python -m src.ar_model
python -m src.hmm
python -m src.kalman
python -m src.forecasting
```

Every demo simulates data from a known process, fits the model, and prints
recovered-vs-true parameters (or forecast error vs. baselines), so success is
measurable at a glance.

## Suggested study order

1. Note 1 + `foundations.py`: what dependence over time looks like, and how to
   detect it (ACF, Ljung–Box).
2. Note 2 + `ar_model.py`: the workhorse linear model; see least squares
   recover the true AR coefficients and AIC pick the true order.
3. Note 3 + `hmm.py`: discrete latent state; EM in its most classic setting.
4. Note 4 + `kalman.py`: continuous latent state; exact Gaussian inference.
5. Note 5 + `forecasting.py`: the modern ML workflow, and the evaluation
   mistakes (shuffled CV, leakage) that time series punishes.
