"""Tests for gold-standard Bayesian E-M reconstruction, FSC, sharpening, and 3D classification."""

from __future__ import annotations

import numpy as np

from vitro_map.models import MicroscopeOptics, ReconstructionConfig
from vitro_map.pipeline import simulate_continuous_heterogeneity_stack
from vitro_map.refinement import (
    classify_3d_em,
    reconstruct_gold_standard_em,
    simulate_particle_stack,
)
from vitro_map.resolution import (
    compute_atom_resolvability,
    compute_directional_fsc,
    compute_fsc_curve,
    compute_fsc_report,
    compute_local_resolution,
    phase_randomize_beyond,
)


def test_identical_maps_yield_unit_fsc_and_noisy_maps_drop() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=(24, 24, 24))
    _freqs, fsc_id = compute_fsc_curve(a, a, 1.5)
    assert np.allclose(fsc_id, 1.0, atol=1e-10)

    b = rng.normal(size=(24, 24, 24))
    _freqs, fsc_rand = compute_fsc_curve(a, b, 1.5)
    assert float(np.mean(np.abs(fsc_rand))) < 0.25


def test_phase_randomization_preserves_amplitudes(gpcr_volume_24: np.ndarray) -> None:
    rand_v = phase_randomize_beyond(gpcr_volume_24, 1.5, cutoff_inv_a=0.15, seed=7)
    assert rand_v.shape == gpcr_volume_24.shape
    f_orig = np.fft.fftn(gpcr_volume_24)
    f_rand = np.fft.fftn(rand_v)
    rel = abs(float(np.linalg.norm(f_orig)) - float(np.linalg.norm(f_rand))) / float(np.linalg.norm(f_orig))
    assert rel < 1e-10


def test_gold_standard_c1_reconstruction_converges(
    gpcr_volume_24: np.ndarray,
    optics_300kv: MicroscopeOptics,
) -> None:
    stack = simulate_particle_stack(gpcr_volume_24, 56, optics_300kv, snr=2.2, max_shift_a=0.0, seed=42)
    cfg = ReconstructionConfig(
        symmetry="C1",
        n_iterations=3,
        n_views_initial=40,
        n_psi_initial=8,
        shift_range_px=0,
        gold_standard=True,
        seed=42,
    )
    rec = reconstruct_gold_standard_em(stack, cfg, initial_volume=gpcr_volume_24, compute_local_res=True)
    corr = float(np.corrcoef(gpcr_volume_24.ravel(), rec.volume.ravel())[0, 1])
    assert corr > 0.60
    assert rec.friedel_residual < 1e-10
    assert rec.fsc.res_0143_a < 10.0
    assert 0.0 < rec.fsc.sphericity_ratio <= 1.0
    assert rec.local_resolution is not None and rec.local_resolution.valid_voxel_count > 0
    assert rec.angular_error_median_deg is not None and rec.angular_error_median_deg < 30.0


def test_c4_symmetry_reconstruction_and_directional_fsc(
    c4_volume_24: np.ndarray,
    optics_300kv: MicroscopeOptics,
) -> None:
    stack = simulate_particle_stack(c4_volume_24, 48, optics_300kv, snr=2.0, max_shift_a=0.0, seed=99)
    cfg = ReconstructionConfig(
        symmetry="C4", n_iterations=3, n_views_initial=30, n_psi_initial=6, shift_range_px=0, seed=99
    )
    rec = reconstruct_gold_standard_em(stack, cfg, initial_volume=c4_volume_24, compute_local_res=False)
    corr = float(np.corrcoef(c4_volume_24.ravel(), rec.volume.ravel())[0, 1])
    assert corr > 0.75
    r_min, r_max, sph = compute_directional_fsc(rec.half_map_a, rec.half_map_b, 1.5)
    assert r_min <= r_max
    assert 0.0 < sph <= 1.0


def test_fsc_report_local_res_and_atom_resolvability(gpcr_and_pocket, gpcr_volume_24: np.ndarray) -> None:
    receptor, _ = gpcr_and_pocket
    rng = np.random.default_rng(3)
    ha = gpcr_volume_24 + rng.normal(0.0, 0.01, size=gpcr_volume_24.shape)
    hb = gpcr_volume_24 + rng.normal(0.0, 0.01, size=gpcr_volume_24.shape)
    rep = compute_fsc_report(ha, hb, 1.5)
    assert rep.res_0143_a <= rep.res_0500_a + 1e-6
    loc = compute_local_resolution(ha, hb, 1.5)
    assert loc.p10_a <= loc.median_a <= loc.p90_a
    q_scores = compute_atom_resolvability(gpcr_volume_24, receptor, 1.5)
    assert q_scores.shape == (receptor.n_atoms,)
    assert float(np.mean(q_scores)) > 0.4


def test_discrete_3d_classification_separates_hinge_states(optics_300kv: MicroscopeOptics) -> None:
    stack, _consensus = simulate_continuous_heterogeneity_stack(
        n_particles=36, box_size=24, pixel_size_a=1.5, optics=optics_300kv, snr=1.8, bimodal=True, seed=55
    )
    cls_res = classify_3d_em(stack, n_classes=2, poses=stack.true_poses, n_iterations=4, seed=55)
    assert len(cls_res.class_volumes) == 2
    assert abs(sum(cls_res.occupancies) - 1.0) < 1e-9
    assert cls_res.purity is not None and cls_res.purity >= 0.70
