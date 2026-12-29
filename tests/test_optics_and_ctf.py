"""Tests for relativistic CTF wave optics, dose weighting, and Thon-ring fitting."""

from __future__ import annotations

import numpy as np
import pytest

from vitro_map.models import CTFParameters, DoseSeriesConfig, MicroscopeOptics
from vitro_map.optics import (
    add_cryoem_noise,
    apply_ctf_to_image,
    compute_power_spectrum,
    dose_weight_filters,
    estimate_ctf_astigmatic,
    evaluate_ctf_2d,
    grant_grigorieff_critical_dose,
    phase_flip_image,
    radial_profile,
    wiener_filter_image,
)


def test_ctf_dc_value_equals_negative_amplitude_contrast(optics_300kv: MicroscopeOptics) -> None:
    ctf = CTFParameters(defocus_u_a=15000.0, defocus_v_a=15000.0, b_envelope_a2=40.0)
    grid = evaluate_ctf_2d(32, optics_300kv, ctf, include_envelope=True)
    c = 16
    assert abs(grid[c, c] - (-optics_300kv.amplitude_contrast)) < 1e-10
    assert float(np.min(grid)) >= -1.0001
    assert float(np.max(grid)) <= 1.0001


def test_ctf_phase_astigmatism_anisotropy(optics_300kv: MicroscopeOptics) -> None:
    ctf_iso = CTFParameters(15000.0, 15000.0, 0.0, 30.0)
    ctf_ast = CTFParameters(18000.0, 12000.0, 0.0, 30.0)
    g_iso = evaluate_ctf_2d(48, optics_300kv, ctf_iso, include_envelope=False)
    g_ast = evaluate_ctf_2d(48, optics_300kv, ctf_ast, include_envelope=False)
    # Isotropic CTF matches under 90-degree rotation; astigmatic differs
    assert np.allclose(g_iso[1:, 1:], np.rot90(g_iso[1:, 1:]), atol=1e-10)
    assert not np.allclose(g_ast[1:, 1:], np.rot90(g_ast[1:, 1:]), atol=1e-2)


def test_dose_weight_filters_preserve_unit_l2_norm() -> None:
    dose = DoseSeriesConfig(n_frames=10, total_dose_e_per_a2=45.0)
    w = dose_weight_filters(32, 1.0, dose)
    assert w.shape == (10, 32, 32)
    l2_sq = np.sum(w * w, axis=0)
    assert np.allclose(l2_sq, 1.0, atol=1e-10)
    # Critical dose strictly decreases at higher spatial frequencies
    k = np.array([0.05, 0.15, 0.30, 0.45])
    ne = grant_grigorieff_critical_dose(k)
    assert np.all(np.diff(ne) < 0.0)


def test_phase_flip_and_wiener_restore_correlation(optics_300kv: MicroscopeOptics) -> None:
    yy, xx = np.meshgrid(np.linspace(-10, 10, 48), np.linspace(-10, 10, 48), indexing="ij")
    clean = np.exp(-0.15 * (xx**2 + yy**2)) + 0.6 * np.exp(-0.3 * ((xx - 3) ** 2 + (yy + 2) ** 2))
    ctf = CTFParameters(22000.0, 22000.0, 0.0, 25.0)
    blurred = apply_ctf_to_image(clean, optics_300kv, ctf, include_envelope=True)
    flipped = phase_flip_image(blurred, optics_300kv, ctf)
    restored = wiener_filter_image(blurred, optics_300kv, ctf, snr=8.0)

    c_blur = float(np.corrcoef(clean.ravel(), blurred.ravel())[0, 1])
    c_flip = float(np.corrcoef(clean.ravel(), flipped.ravel())[0, 1])
    c_wien = float(np.corrcoef(clean.ravel(), restored.ravel())[0, 1])
    assert c_wien > max(c_blur, c_flip)
    assert c_wien > 0.90


def test_astigmatic_ctf_estimator_recovers_defocus(optics_300kv: MicroscopeOptics) -> None:
    rng = np.random.default_rng(12)
    true_ctf = CTFParameters(
        defocus_u_a=17000.0, defocus_v_a=14800.0, astigmatism_angle_rad=0.45, b_envelope_a2=35.0
    )
    # Build synthetic micrograph with broad white signal modulated by true CTF
    signal = rng.normal(0.0, 1.0, size=(128, 128))
    modulated = apply_ctf_to_image(signal, optics_300kv, true_ctf, include_envelope=True)
    noisy = add_cryoem_noise(modulated, snr=5.0, rng=rng, ice_pink_alpha=0.1)
    ps = compute_power_spectrum(noisy)
    res = estimate_ctf_astigmatic(
        ps, optics_300kv, defocus_min_a=8000.0, defocus_max_a=26000.0, n_defocus_steps=32
    )
    assert abs(res.fitted.defocus_mean_a - true_ctf.defocus_mean_a) < 500.0
    assert abs(res.fitted.astigmatism_a - true_ctf.astigmatism_a) < 500.0
    assert abs(res.fitted.astigmatism_angle_rad - true_ctf.astigmatism_angle_rad) < 0.15
    assert res.score_r2 > 0.04


def test_radial_profile_and_invalid_snr(optics_300kv: MicroscopeOptics) -> None:
    arr = np.ones((24, 24), dtype=np.float64)
    freqs, prof = radial_profile(arr, 1.5)
    assert len(freqs) == len(prof) == 12
    assert np.allclose(prof, 1.0, atol=1e-10)
    with pytest.raises(ValueError):
        wiener_filter_image(arr, optics_300kv, CTFParameters(10000.0, 10000.0), snr=0.0)
