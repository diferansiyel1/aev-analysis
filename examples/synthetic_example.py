"""Worked example on a synthetic recording (no real data are needed).

A five-channel signal is generated whose aperiodic exponent changes from epoch to epoch according
to a known series: white noise in the first half of the recording and a persistent first-order
autoregressive process in the second half. The AEV pipeline recovers the exponent series and its
temporal structure.

Run:  python examples/synthetic_example.py
"""
import numpy as np

import aev

FS = 250.0           # sampling rate (Hz)
EPOCH_S = 2.0        # epoch length (s)
N_EPOCHS = 600
N_CHANNELS = 5
rng = np.random.default_rng(7)


def colored_noise(n_samples: int, exponent: float) -> np.ndarray:
    """Gaussian noise whose power spectrum falls as 1/f**exponent, plus a 10 Hz rhythm."""
    spectrum = rng.standard_normal(n_samples // 2 + 1) + 1j * rng.standard_normal(n_samples // 2 + 1)
    f = np.fft.rfftfreq(n_samples, 1 / FS)
    f[0] = f[1]
    x = np.fft.irfft(spectrum * f ** (-exponent / 2), n_samples)
    t = np.arange(n_samples) / FS
    return x / x.std() * 10 + 3 * np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi))


def true_exponent_series() -> np.ndarray:
    """Epoch-wise target exponent: independent values, then an AR(1) process with time constant 5 epochs."""
    half = N_EPOCHS // 2
    independent = rng.standard_normal(half)
    phi = np.exp(-1 / 5)
    ar = np.zeros(half)
    for i in range(1, half):
        ar[i] = phi * ar[i - 1] + np.sqrt(1 - phi ** 2) * rng.standard_normal()
    return 1.8 + 0.3 * np.concatenate([independent, ar])


if __name__ == "__main__":
    target = true_exponent_series()
    n_ep = int(EPOCH_S * FS)
    data = np.hstack([np.vstack([colored_noise(n_ep, c) for _ in range(N_CHANNELS)]) for c in target])

    series = aev.exponent_series(data, FS, aev.SpectralSettings(epoch_s=EPOCH_S))
    est = series["exponent"]
    print(f"correlation between target and estimated exponent: {np.corrcoef(target, est)[0, 1]:.2f}")

    half = N_EPOCHS // 2
    for label, part in (("independent half", est[:half]), ("persistent half", est[half:])):
        r = aev.analyse_series(part, n_shuffle=20, seed=1)
        print(f"{label:17s} alpha1 {r['alpha1']:.2f} (shuffled {r['alpha1_shuffled']:.2f})  "
              f"TdS {r['TdS']:.3f} (shuffled {r['TdS_shuffled']:.3f})  lag 1-4 ACF {r['acf_lags 1-4']:.2f}")
