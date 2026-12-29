"""Calibration, Rosenthal-Henderson B-factor scaling, and Saltelli-Sobol UQ.

Provides end-to-end parameter recovery experiments (CTF defocus/astigmatism,
movie motion drift, particle-picking F1, Fourier-slice vs Radon projection
agreement, E-M orientation error, and ligand RMSD), Rosenthal & Henderson (2003)
empirical particle-count resolution scaling, bootstrap uncertainty bounds, and
Jansen (1999) Saltelli-Sobol global sensitivity analysis.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.stats import qmc

from .constants import FloatArray
from .ligand_fit import fit_ligand_into_difference_map
from .micrograph import align_movie_frames, pick_particles, simulate_micrograph_movie
from .models import (
    CTFParameters,
    CalibrationReport,
    DoseSeriesConfig,
    EulerPose,
    MicroscopeOptics,
    ReconstructionConfig,
    RosenthalHendersonResult,
    SensitivityReport,
)
from .optics import compute_power_spectrum, estimate_ctf_astigmatic
from .projection import project_volume_fourier, project_volume_radon
from .refinement import reconstruct_gold_standard_em, simulate_particle_stack
from .scattering import (
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    merge_structures,
    synthesize_potential_map,
)


def fit_rosenthal_henderson(
    particle_counts: Sequence[int],
    resolutions_a: Sequence[float],
) -> RosenthalHendersonResult:
    """Fit the Rosenthal-Henderson relation ``ln(N) = ln(N0) + B / (2 * d^2)``.

    Returns dataset B-factor (A^2), goodness-of-fit ``R^2``, and projected
    particle requirements for 3.0 A and 2.5 A resolution.
    """
    n_arr = np.asarray(particle_counts, dtype=np.float64)
    d_arr = np.asarray(resolutions_a, dtype=np.float64)
    if len(n_arr) < 2 or len(n_arr) != len(d_arr):
        raise ValueError("Provide at least 2 matched (particle_count, resolution_a) pairs.")
    x = 1.0 / np.maximum(d_arr * d_arr, 1e-6)
    y = np.log(np.maximum(n_arr, 1.0))

    if float(np.std(x)) < 1e-10:
        slope, intercept, r2 = 0.0, float(np.mean(y)), 0.0
    else:
        slope, intercept = np.polyfit(x, y, 1)
        y_pred = slope * x + intercept
        ss_res = float(np.sum((y - y_pred) ** 2))
        ss_tot = max(float(np.sum((y - float(np.mean(y))) ** 2)), 1e-12)
        r2 = max(0.0, 1.0 - ss_res / ss_tot)

    b_overall = float(max(0.0, 2.0 * slope))
    # Cap extrapolation exponent safely to avoid overflow on noisy synthetic subsets
    n_3a = float(math.exp(min(30.0, intercept + 0.5 * b_overall / (3.0**2))))
    n_25a = float(math.exp(min(30.0, intercept + 0.5 * b_overall / (2.5**2))))
    return RosenthalHendersonResult(
        particle_counts=[int(c) for c in particle_counts],
        resolutions_a=[float(r) for r in resolutions_a],
        overall_b_factor_a2=b_overall,
        intercept_ln_n0=float(intercept),
        r_squared=r2,
        projected_particles_for_3a=n_3a,
        projected_particles_for_25a=n_25a,
    )


def run_rosenthal_henderson_experiment(
    volume: FloatArray,
    optics: MicroscopeOptics,
    particle_counts: Sequence[int] = (12, 24, 40),
    snr: float = 0.45,
    seed: int = 19,
) -> RosenthalHendersonResult:
    """Reconstruct across growing particle counts and fit dataset B-factor."""
    max_n = int(max(particle_counts))
    full_stack = simulate_particle_stack(volume, max_n, optics, snr=snr, max_shift_a=0.5, seed=seed)
    res_list: List[float] = []
    for n_sub in particle_counts:
        sub = full_stack.subset(list(range(int(n_sub))))
        cfg = ReconstructionConfig(
            n_iterations=2, n_views_initial=30, n_psi_initial=6, shift_range_px=0, seed=seed
        )
        rec = reconstruct_gold_standard_em(sub, cfg, initial_volume=volume, compute_local_res=False)
        res_list.append(rec.fsc.res_0143_a)
    return fit_rosenthal_henderson(particle_counts, res_list)


def _resolution_surrogate_model(params: FloatArray) -> FloatArray:
    """Analytic cryo-EM attainable resolution model for Sobol sensitivity analysis.

    Parameters columns:
    0: ``log10_particles`` in [3.5, 6.0]
    1: ``b_overall_a2`` in [40, 180]
    2: ``ice_thickness_nm`` in [15, 90]
    3: ``defocus_um`` in [0.5, 3.0]
    4: ``dose_e_a2`` in [15, 80]

    Derived from the Rosenthal-Henderson signal-attenuation equation combined
    with inelastic ice scattering attenuation ``exp(-t / lambda_inelastic)``,
    radiation-damage optimal-exposure penalty, and envelope dampening.
    """
    n_part = 10.0 ** params[:, 0]
    b_tot = params[:, 1]
    ice_nm = params[:, 2]
    df_um = params[:, 3]
    dose = params[:, 4]

    # Effective B-factor inflated by inelastic scattering in thicker ice and spatial coherence at high defocus
    b_eff = b_tot + 0.55 * ice_nm + 14.0 * (df_um - 1.0) ** 2
    # Radiation-damage efficiency peaked near 35 e-/A^2
    dose_eff = np.exp(-0.5 * ((np.log(np.maximum(dose, 1.0)) - math.log(35.0)) / 0.85) ** 2)
    ice_trans = np.exp(-ice_nm / 310.0)
    n_eff = np.maximum(n_part * dose_eff * ice_trans, 10.0)
    # Solve d = sqrt(B_eff / (2 * ln(N_eff / N0))) with reference N0 = 12
    log_gain = np.maximum(np.log(n_eff / 12.0), 0.35)
    d_min = np.sqrt(b_eff / (2.0 * log_gain))
    return np.clip(d_min, 1.2, 12.0)


def run_sobol_sensitivity_analysis(
    n_base_samples: int = 256,
    seed: int = 42,
) -> SensitivityReport:
    """Compute Jansen (1999) first-order ``S_i`` and total-order ``S_Ti`` indices.

    Uses scrambled quasi-random Sobol sequences over five acquisition parameters:
    particle count, overall B-factor, vitreous ice thickness, defocus, and
    total electron exposure.
    """
    names = ["log10_particles", "b_overall_a2", "ice_thickness_nm", "defocus_um", "dose_e_a2"]
    lb = np.array([3.5, 40.0, 15.0, 0.5, 15.0], dtype=np.float64)
    ub = np.array([6.0, 180.0, 90.0, 3.0, 80.0], dtype=np.float64)
    d = len(names)

    # Round sample size to power of 2 for optimal Sobol balance properties
    m = 1 << max(6, int(math.ceil(math.log2(max(64, n_base_samples)))))
    sampler = qmc.Sobol(d=2 * d, scramble=True, seed=seed)
    unit = sampler.random(m)
    a_mat = qmc.scale(unit[:, :d], lb, ub)
    b_mat = qmc.scale(unit[:, d:], lb, ub)

    y_a = _resolution_surrogate_model(a_mat)
    y_b = _resolution_surrogate_model(b_mat)
    y_all = np.concatenate([y_a, y_b])
    var_y = max(float(np.var(y_all)), 1e-12)

    s1: Dict[str, float] = {}
    st: Dict[str, float] = {}
    for j, name in enumerate(names):
        ab = a_mat.copy()
        ab[:, j] = b_mat[:, j]
        y_ab = _resolution_surrogate_model(ab)
        # Jansen (1999) estimators: guaranteed unbiased and numerically stable
        v_j = var_y - 0.5 * float(np.mean((y_b - y_ab) ** 2))
        vt_j = 0.5 * float(np.mean((y_a - y_ab) ** 2))
        s1[name] = float(np.clip(v_j / var_y, 0.0, 1.0))
        st[name] = float(np.clip(vt_j / var_y, 0.0, 1.0))

    ci95 = (float(np.percentile(y_all, 2.5)), float(np.percentile(y_all, 97.5)))
    return SensitivityReport(
        parameter_names=names,
        sobol_s1=s1,
        sobol_st=st,
        mean_resolution_a=float(np.mean(y_all)),
        ci95_resolution_a=ci95,
        n_base_samples=m,
    )


def bootstrap_fsc_ci(
    particle_counts: int,
    resolutions_samples: Sequence[float],
    n_boot: int = 200,
    seed: int = 7,
) -> Tuple[float, float, float]:
    """Compute bootstrap mean and 95% confidence interval for resolution samples."""
    arr = np.asarray(list(resolutions_samples), dtype=np.float64)
    if arr.size == 0 or particle_counts <= 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        draw = rng.choice(arr, size=arr.size, replace=True)
        means[i] = float(np.mean(draw))
    return float(np.mean(arr)), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def run_full_calibration_suite(
    box_size: int = 24,
    pixel_size_a: float = 1.5,
    seed: int = 19,
) -> CalibrationReport:
    """Execute synthetic ground-truth recovery across every VitroMap subsystem."""
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    receptor, pocket = build_gpcr_receptor_phantom(hinge_state=0.0, scale=1.0)
    ligand_true = build_quinazoline_ligand(center=pocket, scale=1.0)
    holo = merge_structures([receptor, ligand_true], name="gpcr_holo")
    vol_apo = synthesize_potential_map(receptor, box_size, pixel_size_a, extra_b_factor=45.0)
    vol_holo = synthesize_potential_map(holo, box_size, pixel_size_a, extra_b_factor=45.0)

    # 1. Fourier-slice vs real-space Radon agreement
    probe_pose = EulerPose(rot_rad=0.7, tilt_rad=1.05, psi_rad=2.1)
    p_four = project_volume_fourier(vol_apo, probe_pose, pixel_size_a=pixel_size_a)
    p_radon = project_volume_radon(vol_apo, probe_pose, pixel_size_a=pixel_size_a)
    slice_corr = float(np.corrcoef(p_four.ravel(), p_radon.ravel())[0, 1])

    # 2. Motion correction, CTF fitting, and particle picking
    ctf_true = CTFParameters(
        defocus_u_a=16500.0, defocus_v_a=14800.0, astigmatism_angle_rad=0.65, b_envelope_a2=40.0
    )
    dose_cfg = DoseSeriesConfig(n_frames=6, total_dose_e_per_a2=36.0)
    tpl = project_volume_fourier(vol_apo, EulerPose(0.0, math.pi * 0.5, 0.0), pixel_size_a=pixel_size_a)
    frames, true_shifts, true_coords, _clean = simulate_micrograph_movie(
        tpl, micrograph_size=max(96, box_size * 4), n_particles=8, optics=optics,
        ctf=ctf_true, dose_cfg=dose_cfg, snr_per_frame=0.8, max_drift_px=2.5, seed=seed,
    )
    motion = align_movie_frames(frames, pixel_size_a, dose_cfg=dose_cfg, true_shifts_px=true_shifts)
    ps = compute_power_spectrum(motion.aligned_micrograph)
    ctf_res = estimate_ctf_astigmatic(
        ps, optics, defocus_min_a=8000.0, defocus_max_a=26000.0, n_defocus_steps=20
    )
    ctf_err = abs(ctf_res.fitted.defocus_mean_a - ctf_true.defocus_mean_a)
    pick = pick_particles(
        motion.aligned_micrograph, box_size, template=tpl, true_coords_px=true_coords, score_threshold_z=1.8
    )

    # 3. Gold-standard 3D reconstruction
    stack = simulate_particle_stack(vol_apo, 24, optics, snr=0.9, max_shift_a=0.5, seed=seed)
    rec = reconstruct_gold_standard_em(
        stack,
        ReconstructionConfig(
            n_iterations=3, n_views_initial=36, n_psi_initial=6, shift_range_px=0, seed=seed
        ),
        initial_volume=vol_apo,
        compute_local_res=False,
    )

    # 4. Difference-density ligand fitting
    tpl_lig = build_quinazoline_ligand(center=(0.0, 0.0, 0.0), torsion_angle_rad=0.6, scale=1.0)
    lig_res = fit_ligand_into_difference_map(
        vol_holo, receptor, tpl_lig, pixel_size_a=pixel_size_a, n_orientations=32,
        extra_b_factor=45.0, true_ligand=ligand_true, min_blob_sigma=2.0,
    )

    # 5. Rosenthal-Henderson scaling & Sobol global sensitivity
    rh = run_rosenthal_henderson_experiment(
        vol_apo, optics, particle_counts=(10, 18, 28), snr=0.55, seed=seed
    )
    sobol = run_sobol_sensitivity_analysis(n_base_samples=128, seed=seed)

    return CalibrationReport(
        ctf_defocus_err_a=float(ctf_err),
        ctf_r2=ctf_res.score_r2,
        motion_rmse_px=float(motion.drift_rmse_px or 0.0),
        picker_f1=float(pick.f1 or 0.0),
        slice_vs_radon_corr=slice_corr,
        reconstruction_res_a=rec.fsc.res_0143_a,
        pose_median_err_deg=float(rec.angular_error_median_deg or 0.0),
        ligand_rmsd_a=float(lig_res.rmsd_to_truth_a or 0.0),
        ligand_rscc=lig_res.rscc,
        rosenthal_henderson=rh,
        sensitivity=sobol,
    )
