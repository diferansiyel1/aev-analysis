"""Step 3: fractal complexity loss parameters dS1, dS2 and TdS.

Relative total logarithmic fluctuation (RTLF) analysis as defined in
Ozel HF, Kazdagli H (2023) A simple approach to determine loss of physiological complexity in heart
rate series. Biomed Phys Eng Express 9:045015. doi:10.1088/2057-1976/acd254

On a standard log-log plane (x = log10 n) two lines are rebuilt from the DFA exponents:

    DFA1(x) = alpha1 * x + (1 - alpha1) * log10(4)                 for x in [log10 4, log10 16]
    DFA2(x) = alpha2 * x + (alpha1 - 2*alpha2 + 1) * log10(4)      for x in [log10 16, log10 64]

Both start where the expected DFA line of slope 1 (1/f noise) starts, and DFA2 continues from the
end of DFA1. SS1, SS2 are the areas under DFA1 and DFA2, SE1, SE2 the areas under the expected line
over the same ranges, and

    dS1 = |SE1 - SS1| = K * |1 - alpha1|
    dS2 = |SE2 - SS2| = K * |2*alpha1 + alpha2 - 3|
    TdS = dS1 + dS2,          K = (log10 4)**2 / 2 = 0.1812

The empirical variant integrates the measured log F(n) curve instead of the two fitted lines
(trapezoidal rule, crossings of the expected line counted on both sides).
"""
from __future__ import annotations

import numpy as np

from .dfa import BOXES, SPLIT, fluctuation, slope

LOG4 = np.log10(4.0)
K = 0.5 * LOG4 ** 2


def closed_form(alpha1: float, alpha2: float) -> dict[str, float]:
    """dS1, dS2 and TdS from the two DFA exponents."""
    ds1 = K * abs(1.0 - alpha1)
    ds2 = K * abs(2.0 * alpha1 + alpha2 - 3.0)
    return {"dS1": ds1, "dS2": ds2, "TdS": ds1 + ds2}


def _area_between(u: np.ndarray, d: np.ndarray, lo: float, hi: float) -> tuple[float, float]:
    """Signed and absolute trapezoidal area of d(u) over [lo, hi]. A sign change inside an interval
    is split at the zero crossing so that both parts are counted as positive area."""
    keep = (u >= lo - 1e-12) & (u <= hi + 1e-12)
    uu, dd = u[keep], d[keep]
    signed = float(np.trapezoid(dd, uu))
    absolute = 0.0
    for i in range(len(uu) - 1):
        a, b, width = dd[i], dd[i + 1], uu[i + 1] - uu[i]
        if a * b >= 0:
            absolute += 0.5 * (abs(a) + abs(b)) * width
        else:
            share = abs(a) / (abs(a) + abs(b))
            absolute += 0.5 * abs(a) * share * width + 0.5 * abs(b) * (1 - share) * width
    return signed, absolute


def empirical(boxes: np.ndarray, F: np.ndarray, split: int = SPLIT) -> dict[str, float]:
    """Area between the measured log F(n) curve, anchored at the smallest box, and the expected line."""
    u = np.log10(boxes) - np.log10(boxes[0])
    d = (np.log10(F) - np.log10(F[0])) - u
    u_split = np.log10(split) - np.log10(boxes[0])
    s1, a1 = _area_between(u, d, 0.0, u_split)
    s2, a2 = _area_between(u, d, u_split, u[-1])
    return {"dS1_emp": a1, "dS2_emp": a2, "TdS_emp": a1 + a2}


def complexity_loss(x: np.ndarray, boxes: np.ndarray = BOXES, split: int = SPLIT) -> dict[str, float]:
    """DFA exponents and all complexity loss parameters of one series (NaN values removed first)."""
    F = fluctuation(x, boxes)
    short, long_ = boxes <= split, boxes >= split
    a1, a2 = slope(boxes[short], F[short]), slope(boxes[long_], F[long_])
    out = {"alpha1": a1, "alpha2": a2}
    out.update(closed_form(a1, a2))
    out.update(empirical(boxes, F, split))
    return out
