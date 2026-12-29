"""Tests for SO(3) algebra, central-slice vs Radon projection, and Friedel symmetry."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vitro_map.models import CTFParameters, EulerPose, MicroscopeOptics
from vitro_map.optics import evaluate_ctf_2d
from vitro_map.projection import (
    backproject_weighted_fourier,
    centered_fft2,
    centered_fftn,
    centered_ifftn,
    enforce_friedel_symmetry,
    euler_zyz_to_matrix,
    friedel_symmetry_residual,
    generate_so3_grid,
    geodesic_angular_distance_deg,
    kaiser_bessel_kernel,
    matrix_to_euler_zyz,
    project_volume_fourier,
    project_volume_radon,
    sample_random_poses,
)


def test_euler_round_trip_and_geodesic_symmetry() -> None:
    rng = np.random.default_rng(7)
    for _ in range(10):
        rot = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt = float(rng.uniform(0.2, math.pi - 0.2))
        psi = float(rng.uniform(0.0, 2.0 * math.pi))
        m = euler_zyz_to_matrix(rot, tilt, psi)
        r2, t2, p2 = matrix_to_euler_zyz(m)
        m2 = euler_zyz_to_matrix(r2, t2, p2)
        assert np.allclose(m, m2, atol=1e-10)
        assert geodesic_angular_distance_deg(m, m2, "C1") < 1e-4

    # 90-degree Z rotation has zero distance under C4 symmetry
    m0 = euler_zyz_to_matrix(0.2, 1.0, 0.5)
    m90 = euler_zyz_to_matrix(0.2 + 0.5 * math.pi, 1.0, 0.5)
    assert geodesic_angular_distance_deg(m0, m90, "C4") < 1e-3
    assert abs(geodesic_angular_distance_deg(m0, m90, "C1") - 90.0) < 0.2


def test_so3_asymmetric_unit_reduction() -> None:
    g_c1 = generate_so3_grid(n_views=48, n_psi=4, symmetry="C1")
    g_c4 = generate_so3_grid(n_views=48, n_psi=4, symmetry="C4")
    assert all(0.0 <= p.rot_rad < 0.5 * math.pi + 1e-12 for p in g_c4)
    assert len(g_c1) > 100
    assert len(g_c4) > 100


def test_parseval_and_friedel_symmetry_conservation(gpcr_volume_24: np.ndarray) -> None:
    f_vol = centered_fftn(gpcr_volume_24)
    e_real = float(np.sum(gpcr_volume_24**2))
    e_four = float(np.sum(f_vol.real**2 + f_vol.imag**2)) / float(gpcr_volume_24.size)
    assert abs(e_real - e_four) / e_real < 1e-12
    assert friedel_symmetry_residual(f_vol) < 1e-12

    rng = np.random.default_rng(1)
    noisy_f = rng.normal(size=f_vol.shape) + 1j * rng.normal(size=f_vol.shape)
    sym_f = enforce_friedel_symmetry(noisy_f)
    assert friedel_symmetry_residual(sym_f) < 1e-12


@pytest.mark.parametrize("interp", ["trilinear", "kaiser_bessel"])
def test_fourier_slice_matches_radon_projection(gpcr_volume_24: np.ndarray, interp: str) -> None:
    pose = EulerPose(rot_rad=0.8, tilt_rad=1.1, psi_rad=2.0)
    pf = project_volume_fourier(gpcr_volume_24, pose, pixel_size_a=1.5, interpolation=interp)
    pr = project_volume_radon(gpcr_volume_24, pose, pixel_size_a=1.5)
    corr = float(np.corrcoef(pf.ravel(), pr.ravel())[0, 1])
    assert corr > 0.985


def test_kaiser_bessel_kernel_compact_support() -> None:
    d = np.array([0.0, 0.5, 1.49, 1.5, 2.5])
    vals = kaiser_bessel_kernel(d, radius=1.5, beta=4.2)
    assert vals[0] == pytest.approx(1.0, rel=1e-10)
    assert vals[1] > vals[2] > 0.0
    assert vals[3] == 0.0 and vals[4] == 0.0


def test_backprojection_recovers_clean_volume(
    gpcr_volume_24: np.ndarray, optics_300kv: MicroscopeOptics
) -> None:
    rng = np.random.default_rng(33)
    poses = sample_random_poses(120, rng, max_shift_a=0.0)
    projs = np.stack([project_volume_fourier(gpcr_volume_24, p, 1.5) for p in poses], axis=0)
    ffts = np.stack([centered_fft2(im) for im in projs], axis=0)
    ctf_ones = np.ones_like(projs)
    f_rec, _den = backproject_weighted_fourier(ffts, ctf_ones, poses, pixel_size_a=1.5, tau_reg=1e-3)
    assert friedel_symmetry_residual(f_rec) < 1e-12
    rec_vol = centered_ifftn(f_rec)
    corr = float(np.corrcoef(gpcr_volume_24.ravel(), rec_vol.ravel())[0, 1])
    assert corr > 0.95
    # Verify optics fixture used seamlessly
    ctf_2d = evaluate_ctf_2d(24, optics_300kv, CTFParameters(12000.0, 12000.0))
    assert ctf_2d.shape == (24, 24)
