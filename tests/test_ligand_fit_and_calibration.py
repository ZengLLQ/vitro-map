"""Tests for Fo-Fc difference maps, ligand fitting, restraints, RH scaling, and Sobol UQ."""

from __future__ import annotations

import math

import numpy as np

from vitro_map.calibration import (
    bootstrap_fsc_ci,
    fit_rosenthal_henderson,
    run_full_calibration_suite,
    run_sobol_sensitivity_analysis,
)
from vitro_map.ligand_fit import (
    compute_difference_map,
    detect_difference_blobs,
    fit_ligand_into_difference_map,
    stereochemical_restraint_energy,
)
from vitro_map.scattering import build_quinazoline_ligand


def test_difference_map_localizes_bound_ligand(gpcr_holo_24) -> None:
    receptor, true_lig, vol_holo = gpcr_holo_24
    diff_sigma, _fc, _sig = compute_difference_map(vol_holo, receptor, pixel_size_a=1.5, extra_b_factor=42.0)
    blobs = detect_difference_blobs(diff_sigma, pixel_size_a=1.5, min_sigma=2.5)
    assert len(blobs) >= 1
    top = blobs[0]
    true_center = np.mean(true_lig.coordinates(), axis=0)
    dist = float(np.linalg.norm(np.asarray(top.centroid_a) - true_center))
    assert dist < 2.2
    assert top.peak_sigma > 3.0


def test_ligand_fitting_refines_pose_and_preserves_geometry(gpcr_holo_24) -> None:
    receptor, true_lig, vol_holo = gpcr_holo_24
    template = build_quinazoline_ligand(center=(0.0, 0.0, 0.0), torsion_angle_rad=0.9)
    res = fit_ligand_into_difference_map(
        vol_holo, receptor, template, pixel_size_a=1.5, n_orientations=48,
        extra_b_factor=42.0, true_ligand=true_lig, min_blob_sigma=2.0,
    )
    assert res.rscc > 0.70
    assert res.rsr < 0.55
    assert res.bond_rmsz < 1.5
    assert res.angle_rmsz < 2.5
    assert res.n_torsions_refined >= 1
    assert res.rmsd_to_truth_a is not None and res.rmsd_to_truth_a < 2.5


def test_stereochemical_restraint_penalizes_stretched_bond() -> None:
    lig = build_quinazoline_ligand()
    coords = lig.coordinates()
    e_tot0, e_b0, e_a0, _ = stereochemical_restraint_energy(coords, lig)
    assert e_b0 < 1e-3 and e_a0 < 1e-3 and e_tot0 < 1e-3
    stretched = coords.copy()
    stretched[0, 0] += 0.5
    e_tot1, e_b1, _e_a1, _ = stereochemical_restraint_energy(stretched, lig)
    assert e_b1 > 10.0 and e_tot1 > e_tot0


def test_rosenthal_henderson_recovers_exact_b_factor() -> None:
    b_true = 80.0
    n0 = 15.0
    resolutions = [6.0, 4.5, 3.8, 3.2]
    counts = [int(round(n0 * math.exp(0.5 * b_true / (d * d)))) for d in resolutions]
    rh = fit_rosenthal_henderson(counts, resolutions)
    assert abs(rh.overall_b_factor_a2 - b_true) < 4.0
    assert rh.r_squared > 0.99
    assert rh.projected_particles_for_25a > rh.projected_particles_for_3a


def test_sobol_sensitivity_and_bootstrap_ci() -> None:
    rep = run_sobol_sensitivity_analysis(n_base_samples=256, seed=42)
    assert len(rep.parameter_names) == 5
    for name in rep.parameter_names:
        assert 0.0 <= rep.sobol_s1[name] <= 1.0
        assert 0.0 <= rep.sobol_st[name] <= 1.0
        # Total effect must exceed or match first-order effect (within MC tolerance)
        assert rep.sobol_st[name] + 0.08 >= rep.sobol_s1[name]
    assert sum(rep.sobol_s1.values()) <= 1.15
    assert rep.ci95_resolution_a[0] <= rep.mean_resolution_a <= rep.ci95_resolution_a[1]

    mu, lo, hi = bootstrap_fsc_ci(32, [4.2, 4.4, 4.1, 4.5, 4.3], n_boot=100, seed=5)
    assert lo <= mu <= hi


def test_full_calibration_suite_smoke() -> None:
    rep = run_full_calibration_suite(box_size=24, pixel_size_a=1.5, seed=19)
    assert rep.slice_vs_radon_corr > 0.98
    assert rep.ligand_rscc > 0.65
    assert rep.rosenthal_henderson.overall_b_factor_a2 >= 0.0
