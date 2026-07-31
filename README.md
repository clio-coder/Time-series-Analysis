# CS229 Study — Time Series Analysis

Study materials for time series analysis, built as a companion to Stanford's
[CS229: Machine Learning](https://cs229.stanford.edu/). Time series is not a
CS229 lecture of its own, but nearly every method here is a CS229 idea wearing
temporal clothes:

- **AR models** are linear regression (CS229 lecture 1) on lagged values —
  same normal equations, same maximum-likelihood story.
- **State-space models / the Kalman filter** are the continuous-state,
  sequential cousin of CS229's factor analysis and latent-variable models,
  trainable with the same EM machinery.
- **Forecast evaluation** is CS229's generalization/bias–variance chapter,
  with the added twist that i.i.d. cross-validation is *invalid* under
  temporal dependence.
- **ML forecasting** is CS229 supervised learning applied to lag/rolling
  features — once you frame it correctly.

The notes derive the theory; the code in `src/` implements everything from
scratch in NumPy and validates it on synthetic data with known ground truth.

## Study plan

| # | Notes | Topic | Code |
|---|-------|-------|------|
| 1 | [notes/01-foundations.md](notes/01-foundations.md) | Stochastic processes, stationarity, ACF/PACF, white noise | `src/acf.py` |
| 2 | [notes/02-ar-ma-arima.md](notes/02-ar-ma-arima.md) | AR, MA, ARMA, unit roots, differencing, order selection | `src/ar_model.py` |
| 3 | [notes/03-forecast-evaluation.md](notes/03-forecast-evaluation.md) | Walk-forward validation, metrics, baselines, leakage | `src/walk_forward.py` |
| 4 | [notes/04-state-space-kalman.md](notes/04-state-space-kalman.md) | State-space models, Kalman filtering/smoothing | `src/kalman.py` |
| 5 | [notes/05-ml-for-time-series.md](notes/05-ml-for-time-series.md) | Feature engineering, supervised forecasting, deep sequence models | `src/walk_forward.py` |

Exercises (with worked solutions) are in [exercises/](exercises/).

## Running the code

```bash
pip install -r requirements.txt

python src/acf.py            # ACF/PACF of AR, MA, and white-noise processes
python src/ar_model.py       # fit AR(p) by OLS, recover true coefficients, AIC order selection
python src/walk_forward.py   # walk-forward evaluation: naive vs seasonal-naive vs AR vs feature model
python src/kalman.py         # Kalman filter/smoother on a noisy local-level series
```

Every script prints a small self-check against ground truth (true
coefficients, true latent states, or an oracle forecast), so you can verify
each implementation the way the notes describe.

## Primary references

- CS229 lecture notes: Linear Regression; Generalization; Factor Analysis;
  the EM Algorithm
- Hamilton, *Time Series Analysis* — the standard reference
- Hyndman & Athanasopoulos, *Forecasting: Principles and Practice* —
  free online, excellent for evaluation methodology
