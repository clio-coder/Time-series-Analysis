# CS229 Study — Time Series Analysis

Study notes and runnable code on time series analysis, written as a
companion to [Stanford CS229: Machine Learning](https://cs229.stanford.edu/).
Classical time-series models (AR/MA/ARIMA, state space models) are the
sequential cousins of the regression and latent-variable models CS229
covers, and the Kalman filter here is the same one that appears in CS229's
LQG lecture.

## Contents

### Notes

| File | Topic |
|------|-------|
| [notes/01-foundations.md](notes/01-foundations.md) | Stochastic processes, stationarity, autocovariance, ACF, white noise, random walks |
| [notes/02-ar-ma-arma.md](notes/02-ar-ma-arma.md) | AR(p), MA(q), ARMA models; stationarity/invertibility; Yule–Walker |
| [notes/03-arima-box-jenkins.md](notes/03-arima-box-jenkins.md) | Differencing, ARIMA, seasonality, the Box–Jenkins workflow, AIC/BIC |
| [notes/04-state-space-kalman.md](notes/04-state-space-kalman.md) | Linear-Gaussian state space models and the Kalman filter |
| [notes/05-ml-for-time-series.md](notes/05-ml-for-time-series.md) | Time series as supervised learning; features, cross-validation pitfalls, CS229 connections |

### Code (numpy only — no other dependencies)

| File | What it demonstrates |
|------|----------------------|
| [code/simulate.py](code/simulate.py) | Simulate white noise, random walks, AR, MA, and ARMA processes |
| [code/acf_pacf.py](code/acf_pacf.py) | Sample ACF and PACF with ASCII correlograms; the AR-vs-MA signature |
| [code/fit_ar.py](code/fit_ar.py) | Fit AR(p) by Yule–Walker and by least squares; order selection with AIC; forecasting |
| [code/kalman_filter.py](code/kalman_filter.py) | Kalman filtering of a noisy local-level series; compares filtered estimates to the truth |

Run any script directly, e.g.:

```bash
python3 code/acf_pacf.py
```

### Exercises

[exercises/problems.md](exercises/problems.md) — practice problems with
worked solutions.

## Suggested study order

1. Note 01, then run `simulate.py` to see the processes it defines.
2. Note 02, then `acf_pacf.py` — learn to *read* ACF/PACF signatures.
3. Note 03, then `fit_ar.py` — the estimation/selection/forecast loop.
4. Note 04, then `kalman_filter.py` — and compare with the LQG note in the
   Reinforcement-Learning repo.
5. Note 05 ties everything back to the CS229 supervised-learning toolkit.
6. Work the exercises.
