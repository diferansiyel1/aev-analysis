"""Tests of the analytical identities and of the reference behaviour. Run with: pytest"""
import numpy as np
import pytest
from scipy import integrate

import aev

L4, L16, L64 = np.log10([4, 16, 64])


def numeric_areas(a1, a2):
    """dS1 and dS2 by numerical integration of the line definitions."""
    ss1 = integrate.quad(lambda x: a1 * x + (1 - a1) * L4, L4, L16)[0]
    ss2 = integrate.quad(lambda x: a2 * x + (a1 - 2 * a2 + 1) * L4, L16, L64)[0]
    se1 = integrate.quad(lambda x: x, L4, L16)[0]
    se2 = integrate.quad(lambda x: x, L16, L64)[0]
    return abs(se1 - ss1), abs(se2 - ss2)


@pytest.mark.parametrize("a1,a2", [(0.5, 0.5), (0.6, 0.8), (1.2, 1.4), (0.7, 1.3)])
def test_closed_form_equals_integral(a1, a2):
    c = aev.closed_form(a1, a2)
    assert np.allclose([c["dS1"], c["dS2"]], numeric_areas(a1, a2))


def test_constant_K():
    assert np.isclose(aev.K, 0.5 * np.log10(4) ** 2)


def test_boxes():
    assert len(aev.BOXES) == 17 and aev.BOXES[0] == 4 and aev.BOXES[-1] == 64
    assert {4, 8, 16, 32, 64} <= set(aev.BOXES.tolist())


def test_empirical_matches_closed_form_on_exact_curve():
    a1, a2 = 0.6, 0.8
    b = aev.BOXES.astype(float)
    logF = np.where(b <= 16, a1 * np.log10(b / 4), a1 * L4 + a2 * np.log10(b / 16))
    e = aev.empirical(b, 10 ** logF)
    c = aev.closed_form(a1, a2)
    assert abs(e["dS1_emp"] - c["dS1"]) < 0.01 and abs(e["dS2_emp"] - c["dS2"]) < 0.02


def test_white_noise_reference():
    ref = aev.white_noise_reference(400, n_runs=200, rng=np.random.default_rng(0))
    assert 0.55 < ref["alpha1_mean"] < 0.62          # small-box bias of DFA-1
    assert 0.45 < ref["alpha2_mean"] < 0.55
    assert 0.29 < ref["TdS_mean"] < 0.34


def test_persistent_series_has_lower_tds_than_its_shuffle():
    rng = np.random.default_rng(1)
    phi, x = np.exp(-1 / 5), np.zeros(600)
    for i in range(1, 600):
        x[i] = phi * x[i - 1] + rng.standard_normal()
    r = aev.analyse_series(x, n_shuffle=20, seed=2)
    assert r["TdS"] < r["TdS_shuffled"] and r["alpha1"] > r["alpha1_shuffled"]


def test_too_short_series_rejected():
    with pytest.raises(ValueError):
        aev.analyse_series(np.random.default_rng(0).standard_normal(100))


def test_autocorrelation_with_gaps():
    x = np.random.default_rng(3).standard_normal(500)
    x[::7] = np.nan
    acf = aev.autocorrelation(x, max_lag=10)
    assert acf.shape == (10,) and np.all(np.abs(acf) < 0.2)


def test_exponential_fit_recovers_parameters():
    k = np.arange(1, 16)
    acf = 0.06 * np.exp(-k * 2.0 / 20.0)
    fit = aev.fit_exponential(acf, epoch_s=2.0)
    assert np.isclose(fit["w"], 0.06, atol=1e-3) and np.isclose(fit["tau_s"], 20.0, rtol=0.02)


def test_linear_exponent_on_power_law():
    f = np.arange(0.5, 50, 0.5)
    assert np.isclose(aev.linear_exponent(f, f ** -2.0), 2.0)


def test_epoch_rejection():
    fs, data = 100.0, np.random.default_rng(4).standard_normal((3, 1000))
    data[1, 250] = 500.0                                 # artefact in the second epoch
    s = aev.exponent_series(data, fs, aev.SpectralSettings(estimator="linear"))
    assert s["accepted"].tolist() == [True, False, True, True, True]
    assert np.isnan(s["exponent"][1]) and np.isfinite(s["exponent"][0])
