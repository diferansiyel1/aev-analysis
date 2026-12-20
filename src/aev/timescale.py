"""Step 5: at which lags is the dependence of the series located?

Autocorrelation is computed directly on the epoch grid, keeping rejected epochs as gaps, so that a
lag of k always means k epochs of real time. A simple exponential model separates the size of a
slow component from its duration:

    r(k) = w * exp(-k * T / tau)

r(k)   autocorrelation at a lag of k epochs
w      amplitude of the slow component (its share of the total variance, dimensionless)
tau    time constant of the slow component (s)
T      epoch length (s)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

DEFAULT_BANDS = {"lags 1-4": (1, 4), "lags 5-15": (5, 15), "lags 16-64": (16, 64)}


def autocorrelation(x: np.ndarray, max_lag: int = 64) -> np.ndarray:
    """Autocorrelation at lags 1..max_lag using only pairs in which both epochs are valid (non-NaN)."""
    x = np.asarray(x, dtype=float)
    x = x - np.nanmean(x)
    var = np.nanmean(x ** 2)
    return np.array([np.nanmean(x[:-k] * x[k:]) / var for k in range(1, max_lag + 1)])


def band_means(acf: np.ndarray, bands: dict[str, tuple[int, int]] = DEFAULT_BANDS) -> dict[str, float]:
    """Mean autocorrelation within lag bands given in epochs (inclusive)."""
    return {name: float(np.mean(acf[lo - 1:hi])) for name, (lo, hi) in bands.items()}


def fit_exponential(acf: np.ndarray, epoch_s: float = 2.0, max_lag: int = 15,
                    tau_bounds: tuple[float, float] = (0.1, 300.0)) -> dict[str, float]:
    """Least-squares fit of r(k) = w * exp(-k * T / tau) over lags 1..max_lag.

    Usually fitted to a group-mean autocorrelation curve, because single short series are noisy.
    Returns w (dimensionless) and tau (s).
    """
    k = np.arange(1, max_lag + 1)

    def model(lag, w, tau):
        return w * np.exp(-lag * epoch_s / tau)

    (w, tau), _ = curve_fit(model, k, acf[:max_lag], p0=(max(acf[0], 1e-3), 10.0),
                            bounds=([0.0, tau_bounds[0]], [1.0, tau_bounds[1]]))
    return {"w": float(w), "tau_s": float(tau)}
