"""Step 1: from a multichannel EEG recording to the epoch-by-epoch aperiodic exponent series.

The recording is cut into consecutive, non-overlapping epochs. In every accepted epoch the power
spectrum of each channel in the region of interest (ROI) is estimated with a Hann-windowed
periodogram, the spectra are averaged over the ROI, and the aperiodic exponent of the averaged
spectrum is estimated. The result is one exponent value per epoch, with NaN for rejected epochs.

Two estimators are provided:

* ``"specparam"`` (default): spectral parameterization in 'fixed' aperiodic mode
  (Donoghue et al., 2020, Nat Neurosci 23:1655). The aperiodic component is modelled as
  P(f) = 10**b * f**(-chi), and chi is returned.
* ``"linear"``: negative slope of a least-squares line fitted to log10 power against log10
  frequency, with an optional frequency band (by default the alpha range) left out of the fit.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from scipy import signal


@dataclass
class SpectralSettings:
    """Settings of the per-epoch exponent estimation.

    epoch_s          epoch length in seconds
    reject_uv        an epoch is rejected when any ROI channel exceeds +/- this value (microvolt)
    fit_range        frequency range (Hz) of the aperiodic fit
    estimator        "specparam" or "linear"
    peak_width       specparam peak width limits (Hz)
    max_peaks        specparam maximum number of peaks
    linear_exclude   band (Hz) left out of the linear fit; None keeps all frequencies
    """
    epoch_s: float = 2.0
    reject_uv: float = 150.0
    fit_range: tuple[float, float] = (2.0, 40.0)
    estimator: str = "specparam"
    peak_width: tuple[float, float] = (1.0, 8.0)
    max_peaks: int = 4
    linear_exclude: tuple[float, float] | None = (7.0, 14.0)


def epoch_spectrum(segment: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """ROI-averaged power spectrum of one epoch.

    segment  array (channels x samples), the ROI channels of one epoch
    fs       sampling rate (Hz)
    Returns the frequency vector (Hz) and the mean power spectral density over channels.
    """
    freqs, psd = signal.periodogram(segment, fs, window="hann", detrend="constant", axis=-1)
    return freqs, psd.mean(axis=0)


def linear_exponent(freqs: np.ndarray, psd: np.ndarray, fit_range=(2.0, 40.0), exclude=(7.0, 14.0)) -> float:
    """Negative slope of log10(power) on log10(frequency) within fit_range, without the excluded band."""
    keep = (freqs >= fit_range[0]) & (freqs <= fit_range[1])
    if exclude is not None:
        keep &= ~((freqs >= exclude[0]) & (freqs <= exclude[1]))
    slope = np.polyfit(np.log10(freqs[keep]), np.log10(psd[keep]), 1)[0]
    return float(-slope)


class _SpecparamFitter:
    """Thin wrapper around specparam.SpectralModel so that the model object is built only once."""

    def __init__(self, settings: SpectralSettings):
        from specparam import SpectralModel          # imported here so the linear estimator works without it
        self.model = SpectralModel(peak_width_limits=list(settings.peak_width), max_n_peaks=settings.max_peaks,
                                   aperiodic_mode="fixed", verbose=False)
        self.fit_range = list(settings.fit_range)

    def __call__(self, freqs: np.ndarray, psd: np.ndarray) -> tuple[float, float]:
        """Returns (exponent, R squared of the full model fit)."""
        self.model.fit(freqs, psd, self.fit_range)
        exponent = float(self.model.get_params("aperiodic")[1])
        r2 = float(self.model.get_metrics("gof", "rsquared")) if hasattr(self.model, "get_metrics") else np.nan
        return exponent, r2


def exponent_series(data: np.ndarray, fs: float, settings: SpectralSettings | None = None) -> dict[str, np.ndarray]:
    """Aperiodic exponent of every consecutive epoch of a recording.

    data      array (channels x samples) in microvolt, containing only the ROI channels
    fs        sampling rate (Hz)
    settings  SpectralSettings; defaults are used when None

    Returns a dict with
      "exponent"  one value per epoch, NaN for rejected epochs or failed fits
      "r2"        goodness of fit per epoch (specparam only, NaN otherwise)
      "accepted"  boolean mask of epochs that passed the amplitude criterion
    A trailing piece shorter than one epoch is ignored.
    """
    settings = settings or SpectralSettings()
    data = np.atleast_2d(np.asarray(data, dtype=float))
    n_per_epoch = int(round(settings.epoch_s * fs))
    n_epochs = data.shape[1] // n_per_epoch
    exponent = np.full(n_epochs, np.nan)
    r2 = np.full(n_epochs, np.nan)
    accepted = np.zeros(n_epochs, dtype=bool)

    fitter = _SpecparamFitter(settings) if settings.estimator == "specparam" else None
    if settings.estimator not in ("specparam", "linear"):
        raise ValueError(f"unknown estimator {settings.estimator!r}")

    for k in range(n_epochs):
        segment = data[:, k * n_per_epoch:(k + 1) * n_per_epoch]
        if not np.isfinite(segment).all() or np.abs(segment).max() > settings.reject_uv:
            continue
        accepted[k] = True
        freqs, psd = epoch_spectrum(segment, fs)
        try:
            if fitter is not None:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    exponent[k], r2[k] = fitter(freqs, psd)
            else:
                exponent[k] = linear_exponent(freqs, psd, settings.fit_range, settings.linear_exclude)
        except Exception as err:                       # a failed fit leaves the epoch as NaN
            warnings.warn(f"epoch {k}: exponent fit failed ({err}); value set to NaN")
    return {"exponent": exponent, "r2": r2, "accepted": accepted}
