# AEV: aperiodic exponent variability analysis

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25462194.svg)](https://doi.org/10.5281/zenodo.25462194)

AEV is a Python implementation of an analysis that describes how the aperiodic (1/f-like) exponent of the EEG power spectrum fluctuates from one short epoch to the next. A recording is cut into consecutive epochs, and the aperiodic exponent is estimated in each epoch. This turns the recording into an exponent series with one value per epoch. The temporal structure of that series is then summarised with detrended fluctuation analysis (DFA) and with the area-based fractal complexity loss parameters dS1, dS2 and TdS (Özel and Kazdağlı, 2023).

The mean aperiodic exponent of a recording describes the average spectral slope. AEV asks a different question: are successive values independent of each other, or does a deviation in one epoch carry over into the following epochs?

## Analysis steps

### 1. Epoch-wise aperiodic exponent

The recording (region-of-interest channels only, in microvolt) is cut into consecutive, non-overlapping epochs. An epoch is rejected when any channel exceeds the amplitude limit. For every accepted epoch, a Hann-windowed periodogram is computed for each channel and averaged over channels. The aperiodic part of the averaged spectrum is modelled as

$$P_{ap}(f) = 10^{b}\, f^{-\chi}$$

- $P_{ap}(f)$: aperiodic power at frequency $f$ (µV²/Hz)
- $f$: frequency (Hz)
- $b$: broadband offset (log10 power units)
- $\chi$: aperiodic exponent (dimensionless), the negative slope of the spectrum on log-log axes

By default $\chi$ is estimated with spectral parameterization ([specparam](https://github.com/fooof-tools/fooof), fixed aperiodic mode; Donoghue et al., 2020). A simple log-log linear fit with the alpha band left out is also available. The output is the series $\chi(1), \chi(2), \dots, \chi(N)$, with NaN for rejected epochs.

### 2. Detrended fluctuation analysis of the exponent series

Rejected epochs are removed. The series is integrated into a profile:

$$y(k) = \sum_{i=1}^{k} \left(\chi(i) - \bar{\chi}\right)$$

- $y(k)$: profile at epoch $k$
- $\chi(i)$: exponent of epoch $i$
- $\bar{\chi}$: mean of the series

The profile is divided into boxes of $n$ epochs, taken once from the start and once from the end of the series. A straight line is fitted in every box, and the root mean square of the residuals is computed:

$$F(n) = \sqrt{\frac{1}{2Mn}\sum_{\nu=1}^{2M}\sum_{j=1}^{n}\left[y_\nu(j) - \hat{y}_\nu(j)\right]^2}$$

- $F(n)$: fluctuation at box size $n$ (units of $\chi$)
- $n$: box size (epochs)
- $M = \lfloor N/n \rfloor$: number of boxes in one direction ($N$ is the number of valid epochs)
- $y_\nu(j)$: profile in box $\nu$
- $\hat{y}_\nu(j)$: straight line fitted in that box

Seventeen box sizes from 4 to 64 epochs are used, a quarter octave apart. The scaling exponent $\alpha$ is the slope of $\log_{10} F(n)$ against $\log_{10} n$:

- $\alpha_1$: short-range slope, $n$ = 4–16 epochs
- $\alpha_2$: long-range slope, $n$ = 16–64 epochs

For a series of independent values $\alpha = 0.5$. For 1/f noise $\alpha = 1$. Values between 0.5 and 1 indicate that deviations persist into later epochs.

### 3. Fractal complexity loss parameters

Two lines are rebuilt from the scaling exponents on a standard log-log plane:

$$DFA_1 = \alpha_1 x + (1-\alpha_1)\log_{10}4, \qquad DFA_2 = \alpha_2 x + (\alpha_1 - 2\alpha_2 + 1)\log_{10}4$$

- $x$: $\log_{10} n$
- $DFA_1$: rebuilt $\log_{10} F(n)$ over $[\log_{10}4, \log_{10}16]$
- $DFA_2$: rebuilt $\log_{10} F(n)$ over $[\log_{10}16, \log_{10}64]$, starting where $DFA_1$ ends

Both lines start from the same point as the expected DFA line of slope 1 (1/f noise). The areas under them are compared with the areas under the expected line:

$$dS_1 = |SE_1 - SS_1| = K\,|1-\alpha_1|, \qquad dS_2 = |SE_2 - SS_2| = K\,|2\alpha_1 + \alpha_2 - 3|, \qquad TdS = dS_1 + dS_2$$

- $SS_1$, $SS_2$: areas under $DFA_1$ and $DFA_2$
- $SE_1$, $SE_2$: areas under the expected line over the same ranges
- $K = (\log_{10}4)^2/2 = 0.181$: constant set by the width of each range
- Units: squared log10 units

An empirical variant integrates the measured $\log_{10}F(n)$ curve instead of the two fitted lines (`dS1_emp`, `dS2_emp`, `TdS_emp`).

### 4. References for interpretation

The parameters of a short series are compared with two references computed by the same procedure:

- **Shuffled surrogates.** Randomly reordered copies of the same series (40 by default). They keep the distribution of the values and remove their temporal order.
- **Gaussian white noise** of the same length. It gives the expected values and the sampling spread.

With the box sizes used here, DFA-1 returns $\alpha_1 \approx 0.59$ for white noise rather than the theoretical 0.5, whatever the series length. White-noise TdS is therefore about 0.32 in practice, whereas the theoretical value for $\alpha_1 = \alpha_2 = 0.5$ is $2K \approx 0.36$.

### 5. Time scale of the dependence

The autocorrelation of the exponent series is computed on the epoch grid with rejected epochs kept as gaps. It is averaged in lag bands (by default 1–4, 5–15 and 16–64 epochs). An exponential model can be fitted to an autocorrelation curve, usually a group mean:

$$r(k) = w\, e^{-kT/\tau}$$

- $r(k)$: autocorrelation at a lag of $k$ epochs
- $w$: amplitude of the slow component (dimensionless share of variance)
- $\tau$: time constant of the slow component (s)
- $T$: epoch length (s)

The model separates a larger slow component (higher $w$) from a longer-lasting one (higher $\tau$).

## Interpreting the direction of TdS

The complexity loss parameters were introduced for heart rate series. There, healthy dynamics are close to 1/f, and a higher TdS indicates a departure from it. An epoch-wise exponent series may instead sit close to white noise, so its reference point is different:

- TdS close to the white-noise and shuffled references: successive epochs are nearly independent.
- **TdS lower** than the references: the series has moved from independence towards 1/f, so deviations persist across epochs. This is greater temporal dependence. It is not an increase in complexity.
- **TdS higher** than the references: anti-persistent behaviour (α < 0.5) or, more rarely, scaling above 1/f.

Always interpret TdS together with $\alpha_1$, $\alpha_2$ and the shuffled reference.

## Installation

Requires Python 3.10 or later.

```bash
pip install git+https://github.com/diferansiyel1/aev-analysis.git
```

Dependencies: NumPy, SciPy and specparam. Spectral parameterization requires specparam 2.0 (pre-release at the time of writing). The linear estimator works without it.

## Quick start

```python
import numpy as np
import aev

# data: array (channels x samples) in microvolt, region-of-interest channels only,
#       already filtered and cleaned; fs: sampling rate in Hz
settings = aev.SpectralSettings(epoch_s=2.0, reject_uv=150.0, fit_range=(2.0, 40.0))
series, params = aev.analyse_recording(data, fs, settings, n_shuffle=40, seed=1)

series["exponent"]   # one aperiodic exponent per epoch (NaN = rejected)
params["alpha1"], params["alpha2"], params["TdS"], params["TdS_shuffled"]

# reference values for white noise of the same length
ref = aev.white_noise_reference(params["n_epochs"], n_runs=3000)
```

The parameters of an existing exponent series (for example produced by another spectral method) can be computed directly with `aev.analyse_series(exponent)`. A complete worked example on a synthetic signal with a known exponent series is in `examples/synthetic_example.py`.

## Parameters and defaults

| Parameter | Default | Meaning |
|---|---|---|
| `epoch_s` | 2.0 s | epoch length |
| `reject_uv` | 150 µV | amplitude limit for epoch rejection (any channel) |
| `fit_range` | 2–40 Hz | frequency range of the aperiodic fit |
| `estimator` | `"specparam"` | `"specparam"` or `"linear"` |
| `peak_width`, `max_peaks` | 1–8 Hz, 4 | specparam peak settings |
| `linear_exclude` | 7–14 Hz | band left out of the linear fit |
| box sizes | 4–64 epochs, 17 sizes | DFA boxes, split at 16 epochs |
| `min_epochs` | 256 | minimum number of valid epochs (largest box ≤ N/4) |
| `n_shuffle` | 40 | shuffled copies per series |

With 2-s epochs, the short- and long-range exponents correspond to 8–32 s and 32–128 s. At least 256 valid epochs (about 8.5 min of clean signal) are required.

## Practical notes

- The input should already be filtered and cleaned of artefacts. AEV applies only an amplitude criterion.
- Scalp power above about 20 Hz can contain muscle activity. Repeating the analysis with a lower upper fit limit (for example 2–25 Hz) is a useful sensitivity check.
- Epoch length, fit range and box sizes change the absolute values of the parameters. Compare parameters only across recordings analysed with identical settings.

## Testing

```bash
pip install pytest
pytest
```

The tests check the following:

- the closed-form areas against numerical integration
- the empirical areas on an exact two-segment curve
- the white-noise reference values
- the behaviour of a persistent series against its shuffled copies
- autocorrelation with gaps
- the exponential fit
- epoch rejection

## How to cite

Please cite the archived release of this software and the paper that defines the complexity loss parameters:

Özel HF. AEV: aperiodic exponent variability analysis (version 1.0.0). Zenodo; 2026. https://doi.org/10.5281/zenodo.25462195

The DOI https://doi.org/10.5281/zenodo.25462194 always resolves to the latest release.


Özel HF, Kazdağlı H. A simple approach to determine loss of physiological complexity in heart rate series. *Biomedical Physics & Engineering Express*. 2023;9:045015. https://doi.org/10.1088/2057-1976/acd254

## References

- Donoghue T, Haller M, Peterson EJ, et al. Parameterizing neural power spectra into periodic and aperiodic components. *Nature Neuroscience*. 2020;23:1655–1665. https://doi.org/10.1038/s41593-020-00744-x
- Özel HF, Kazdağlı H. A simple approach to determine loss of physiological complexity in heart rate series. *Biomedical Physics & Engineering Express*. 2023;9:045015. https://doi.org/10.1088/2057-1976/acd254
- Peng CK, Havlin S, Stanley HE, Goldberger AL. Quantification of scaling exponents and crossover phenomena in nonstationary heartbeat time series. *Chaos*. 1995;5:82–87. https://doi.org/10.1063/1.166141

## License

MIT License, see `LICENSE`.
