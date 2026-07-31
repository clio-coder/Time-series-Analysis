# CS229 Study — Time Series Analysis

Study materials applying the machinery from Stanford's CS229 (Machine
Learning) to time series: linear models and the normal equations for
autoregression, supervised-learning discipline for forecasting, and
Gaussian latent-variable models for state-space filtering.

## Contents

### Notes

| File | Topic |
|------|-------|
| [notes/01-fundamentals.md](notes/01-fundamentals.md) | Stochastic processes, stationarity, autocovariance, ACF and PACF, white noise |
| [notes/02-ar-ma-arma.md](notes/02-ar-ma-arma.md) | AR, MA, and ARMA models; least-squares and Yule–Walker estimation; order selection |
| [notes/03-forecasting-as-supervised-learning.md](notes/03-forecasting-as-supervised-learning.md) | Lag features, walk-forward validation, baselines, bias–variance in the time-series setting |
| [notes/04-state-space-kalman.md](notes/04-state-space-kalman.md) | Linear-Gaussian state-space models, the Kalman filter and smoother |

### Code

| File | Description |
|------|-------------|
| [code/acf.py](code/acf.py) | Sample autocovariance, ACF, and PACF (Durbin–Levinson) |
| [code/ar_model.py](code/ar_model.py) | AR(p) fit by least squares, multi-step forecasting, AIC/BIC order selection |
| [code/kalman.py](code/kalman.py) | Kalman filter and RTS smoother for linear-Gaussian state-space models |
| [code/demo.py](code/demo.py) | End-to-end demo: simulate, identify, fit, and evaluate with walk-forward validation |

## Running the code

Requires Python 3.10+ and NumPy:

```bash
pip install -r requirements.txt
python code/acf.py
python code/ar_model.py
python code/kalman.py
python code/demo.py
```

Each script has a `__main__` demo that prints what it computes; `demo.py`
ties everything together — it simulates an AR(2) process, shows that the
ACF/PACF point to the right model class and order, fits AR models of several
orders, and compares them against a persistence baseline with walk-forward
validation.

## References

- CS229 lecture notes (Andrew Ng et al.): linear regression & the normal
  equations, bias–variance, Gaussian models, factor analysis
- Shumway & Stoffer, *Time Series Analysis and Its Applications*
- Hamilton, *Time Series Analysis*
