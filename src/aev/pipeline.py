"""Complete AEV analysis of one recording."""
from __future__ import annotations

import numpy as np

from .references import shuffled_reference
from .rtlf import complexity_loss
from .spectral import SpectralSettings, exponent_series
from .timescale import autocorrelation, band_means

MIN_EPOCHS = 256        # the largest DFA box (64) must not exceed one quarter of the series


def analyse_series(exponent: np.ndarray, min_epochs: int = MIN_EPOCHS, n_shuffle: int = 40,
                   seed: int | None = None) -> dict[str, float]:
    """AEV parameters of an exponent series (one value per epoch, NaN for rejected epochs).

    Returns the number of valid epochs, mean and standard deviation of the exponent, DFA exponents,
    complexity loss parameters (closed form and empirical), their shuffled references and the mean
    autocorrelation in the default lag bands. Raises ValueError when fewer than min_epochs are valid.
    """
    exponent = np.asarray(exponent, dtype=float)
    valid = exponent[np.isfinite(exponent)]
    if len(valid) < min_epochs:
        raise ValueError(f"{len(valid)} valid epochs, at least {min_epochs} are required")
    out = {"n_epochs": int(len(valid)), "mean": float(valid.mean()), "sd": float(valid.std(ddof=1))}
    out.update(complexity_loss(valid))
    out.update(shuffled_reference(valid, n_shuffle, np.random.default_rng(seed)))
    out.update({f"acf_{k}": v for k, v in band_means(autocorrelation(exponent)).items()})
    return out


def analyse_recording(data: np.ndarray, fs: float, settings: SpectralSettings | None = None,
                      **kwargs) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Exponent series and AEV parameters of one recording.

    data  array (channels x samples) in microvolt, ROI channels only, already cleaned as required
    fs    sampling rate (Hz)
    Further keyword arguments are passed to analyse_series.
    """
    series = exponent_series(data, fs, settings)
    return series, analyse_series(series["exponent"], **kwargs)
