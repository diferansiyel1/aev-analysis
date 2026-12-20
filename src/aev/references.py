"""Step 4: reference values against which the parameters of a series are interpreted.

The DFA exponents of a short series are biased and noisy. For white noise the box sizes used here
give alpha1 close to 0.59 rather than the theoretical 0.5, whatever the series length, and the
spread of the estimates shrinks as the series gets longer. Two references are therefore computed
with exactly the same procedure as the observed series:

* shuffled surrogates: the same values in random order. They keep the distribution of the series
  and remove its temporal order.
* white noise of the same length, which gives the expected value and the sampling spread.
"""
from __future__ import annotations

import numpy as np

from .rtlf import complexity_loss

KEYS = ("alpha1", "alpha2", "dS1", "dS2", "TdS")


def shuffled_reference(x: np.ndarray, n_shuffle: int = 40, rng: np.random.Generator | None = None) -> dict[str, float]:
    """Mean parameters of n_shuffle randomly reordered copies of the series (NaN values removed)."""
    rng = rng or np.random.default_rng()
    v = np.asarray(x, dtype=float)
    v = v[np.isfinite(v)]
    runs = [complexity_loss(rng.permutation(v)) for _ in range(n_shuffle)]
    return {f"{k}_shuffled": float(np.mean([r[k] for r in runs])) for k in KEYS}


def white_noise_reference(n_points: int, n_runs: int = 3000, rng: np.random.Generator | None = None) -> dict[str, float]:
    """Mean and standard deviation of the parameters for Gaussian white noise of length n_points."""
    rng = rng or np.random.default_rng()
    runs = [complexity_loss(rng.standard_normal(n_points)) for _ in range(n_runs)]
    out = {}
    for k in KEYS:
        values = np.array([r[k] for r in runs])
        out[f"{k}_mean"] = float(values.mean())
        out[f"{k}_sd"] = float(values.std(ddof=1))
    return out
