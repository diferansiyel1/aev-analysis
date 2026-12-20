"""Step 2: detrended fluctuation analysis (DFA-1) of the exponent series.

Peng C-K, Havlin S, Stanley HE, Goldberger AL (1995) Chaos 5:82-87.

For a series x(1..N) the profile y(k) = sum_{i<=k} (x(i) - mean(x)) is split into M = floor(N/n)
non-overlapping boxes of n points, starting once from the beginning and once from the end of the
series (2M boxes in total). A straight line is fitted in every box and

    F(n) = sqrt( (1 / (2 M n)) * sum over boxes and points of (y - fitted line)**2 )

is the fluctuation at box size n. The scaling exponent alpha is the slope of log10 F(n) on log10 n.
"""
from __future__ import annotations

import numpy as np

# 17 box sizes from 4 to 64 points, a quarter octave apart; 4, 8, 16, 32 and 64 are included.
BOXES = np.unique(np.round(4 * 2 ** (np.arange(17) / 4)).astype(int))
SPLIT = 16          # border between the short-range (4-16) and long-range (16-64) fits


def fluctuation(x: np.ndarray, boxes: np.ndarray = BOXES) -> np.ndarray:
    """DFA-1 fluctuation F(n) for each box size. NaN values are removed before the analysis."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    n_points = len(x)
    if n_points < 2 * boxes.max():
        raise ValueError(f"series of {n_points} points is too short for boxes up to {boxes.max()}")
    profile = np.cumsum(x - x.mean())
    out = []
    for n in boxes:
        m = n_points // n
        segments = np.concatenate([profile[:m * n].reshape(m, n), profile[n_points - m * n:].reshape(m, n)])
        t = np.arange(n)
        coef = np.polyfit(t, segments.T, 1)                     # one line per box
        trend = np.outer(coef[0], t) + coef[1][:, None]
        out.append(np.sqrt(np.mean((segments - trend) ** 2)))
    return np.asarray(out)


def slope(boxes: np.ndarray, F: np.ndarray) -> float:
    """Least-squares slope of log10 F(n) on log10 n."""
    return float(np.polyfit(np.log10(boxes), np.log10(F), 1)[0])


def scaling_exponents(x: np.ndarray, boxes: np.ndarray = BOXES, split: int = SPLIT) -> dict[str, float]:
    """Short-range exponent alpha1 (boxes <= split), long-range alpha2 (boxes >= split) and the
    single-fit exponent over all boxes."""
    F = fluctuation(x, boxes)
    short, long_ = boxes <= split, boxes >= split
    return {"alpha1": slope(boxes[short], F[short]),
            "alpha2": slope(boxes[long_], F[long_]),
            "alpha_all": slope(boxes, F)}
