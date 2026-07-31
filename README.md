# CS229 Study — Time Series Analysis

A CS229 (Stanford Machine Learning) companion: study notes and NumPy
implementations showing how the core CS229 toolkit — least squares, maximum
likelihood, the EM algorithm, and Gaussian models — becomes the standard
toolkit of time series analysis.

## The through-line

| CS229 concept | Time series counterpart | Note |
|---|---|---|
| Linear regression / least squares | AR(p) models, Yule–Walker | [02](notes/02-linear-regression-and-ar-models.md) |
| Latent variables + EM | Hidden Markov models, Baum–Welch | [03](notes/03-em-and-hidden-markov-models.md) |
| Multivariate Gaussians, factor analysis | State-space models, Kalman filter | [04](notes/04-kalman-filter-state-space.md) |
| Supervised learning, bias/variance, CV | Forecasting, walk-forward validation | [05](notes/05-forecasting-as-supervised-learning.md) |

## Contents

### Notes

1. [Foundations](notes/01-foundations.md) — stochastic processes,
   stationarity, autocovariance/ACF, white noise, why i.i.d. assumptions
   break.
2. [Linear regression and AR models](notes/02-linear-regression-and-ar-models.md)
   — AR(p) as a regression problem, OLS vs Yule–Walker, stability,
   forecasting.
3. [EM and hidden Markov models](notes/03-em-and-hidden-markov-models.md)
   — HMMs as latent-variable models, forward–backward, Baum–Welch as EM.
4. [Kalman filter and state-space models](notes/04-kalman-filter-state-space.md)
   — linear-Gaussian state space, predict/update recursions, smoothing.
5. [Forecasting as supervised learning](notes/05-forecasting-as-supervised-learning.md)
   — feature construction, walk-forward evaluation, baselines, pitfalls
   (leakage, look-ahead).

### Code

All modules are NumPy-only and self-verifying (`__main__` runs an
experiment and asserts sanity checks, mostly parameter recovery on
simulated data).

| File | What it implements |
|------|--------------------|
| [src/foundations.py](src/foundations.py) | Sample ACF, AR/MA simulators, white-noise confidence bands |
| [src/ar_model.py](src/ar_model.py) | AR(p) fit by least squares, stability check, multi-step forecasts |
| [src/hmm.py](src/hmm.py) | Gaussian HMM: scaled forward–backward, Viterbi, Baum–Welch |
| [src/kalman.py](src/kalman.py) | Kalman filter and RTS smoother for linear-Gaussian models |
| [src/forecasting.py](src/forecasting.py) | Lag-feature regression with walk-forward evaluation vs baselines |

## Running

```bash
pip install -r requirements.txt
python -m src.foundations
python -m src.ar_model
python -m src.hmm
python -m src.kalman
python -m src.forecasting
```

## Primary sources

- CS229 lecture notes: supervised learning, EM, factor analysis (Andrew Ng)
- Hamilton, *Time Series Analysis*; Shumway & Stoffer, *Time Series
  Analysis and Its Applications* for the classical material
