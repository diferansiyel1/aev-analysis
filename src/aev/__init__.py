"""AEV: aperiodic exponent variability analysis.

The aperiodic exponent of the EEG power spectrum is estimated in consecutive short epochs, and the
temporal structure of the resulting exponent series is described with detrended fluctuation
analysis and the fractal complexity loss parameters dS1, dS2 and TdS.
"""
from .dfa import BOXES, SPLIT, fluctuation, scaling_exponents
from .pipeline import MIN_EPOCHS, analyse_recording, analyse_series
from .references import shuffled_reference, white_noise_reference
from .rtlf import K, closed_form, complexity_loss, empirical
from .spectral import SpectralSettings, epoch_spectrum, exponent_series, linear_exponent
from .timescale import autocorrelation, band_means, fit_exponential

__version__ = "1.0.0"

__all__ = [
    "BOXES", "SPLIT", "K", "MIN_EPOCHS", "SpectralSettings",
    "epoch_spectrum", "exponent_series", "linear_exponent",
    "fluctuation", "scaling_exponents", "closed_form", "empirical", "complexity_loss",
    "shuffled_reference", "white_noise_reference",
    "autocorrelation", "band_means", "fit_exponential",
    "analyse_series", "analyse_recording",
]
