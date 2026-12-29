"""Bayesian marginalized Expectation-Maximization 3D refinement and classification.

Implements synthetic single-particle dataset generation from atomic phantoms,
low-pass annealed ab-initio model generation, RELION-style regularized
likelihood E-M 3D orientation/shift refinement with BLAS-accelerated Hermitian
inner products, gold-standard independent half-map splitting, discrete K-class
3D classification, and pose/angular-occupancy accuracy diagnostics.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.special import logsumexp

from .constants import ComplexArray, FloatArray
from .models import (
    CTFParameters,
    ClassificationResult,
    EulerPose,
    MicroscopeOptics,
    ParticleStack,
    ReconstructionConfig,
    ReconstructionResult,
)
from .optics import add_cryoem_noise, evaluate_ctf_2d, frequency_grid_2d
from .projection import (
    apply_lowpass_filter_3d,
    backproject_weighted_fourier,
    batch_extract_slices,
    centered_fft2,
    centered_fftn,
    centered_ifft2,
    centered_ifftn,
    euler_zyz_to_matrix,
    friedel_symmetry_residual,
    generate_so3_grid,
    geodesic_angular_distance_deg,
    sample_random_poses,
)
from .resolution import compute_fsc_report, compute_local_resolution, sharpen_map_guinier
from .scattering import apply_point_group_symmetry, soft_spherical_mask


def simulate_particle_stack(
    volume: FloatArray,
    n_particles: int,
    optics: MicroscopeOptics,
    snr: float = 0.8,
    defocus_range_a: Tuple[float, float] = (10000.0, 22000.0),
    astigmatism_max_a: float = 1200.0,
    max_shift_a: float = 1.0,
    seed: int = 42,
    true_poses: Optional[List[EulerPose]] = None,
    ice_pink_alpha: float = 0.35,
) -> ParticleStack:
    """Project a 3D Coulomb potential map into noisy, CTF-modulated 2D particles."""
    rng = np.random.default_rng(seed)
    n = volume.shape[0]
    f_vol = centered_fftn(volume)
    poses = (
        true_poses
        if true_poses is not None
        else sample_random_poses(n_particles, rng, max_shift_a=max_shift_a)
    )
    slices = batch_extract_slices(f_vol, poses)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=optics.pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")

    images = np.zeros((len(poses), n, n), dtype=np.float64)
    ctfs: List[CTFParameters] = []
    for i, pose in enumerate(poses):
        df_m = float(rng.uniform(defocus_range_a[0], defocus_range_a[1]))
        ast = float(rng.uniform(0.0, astigmatism_max_a))
        ang = float(rng.uniform(0.0, math.pi))
        ctf = CTFParameters(
            defocus_u_a=df_m + 0.5 * ast,
            defocus_v_a=max(1000.0, df_m - 0.5 * ast),
            astigmatism_angle_rad=ang,
            b_envelope_a2=35.0,
        )
        ctf_2d = evaluate_ctf_2d(n, optics, ctf, include_envelope=True)
        shift_phase = np.exp(-2.0j * math.pi * (kx * pose.shift_x_a + ky * pose.shift_y_a))
        clean = centered_ifft2(slices[i] * shift_phase * ctf_2d)
        images[i] = add_cryoem_noise(clean, snr=snr, rng=rng, ice_pink_alpha=ice_pink_alpha)
        ctfs.append(ctf)

    return ParticleStack(
        images=images,
        pixel_size_a=optics.pixel_size_a,
        optics=optics,
        ctfs=ctfs,
        true_poses=list(poses),
    )


def _precompute_particle_ffts_and_ctfs(stack: ParticleStack) -> Tuple[ComplexArray, FloatArray]:
    n_p = stack.n_particles
    n = stack.box_size
    p_ffts = np.stack([centered_fft2(stack.images[i]) for i in range(n_p)], axis=0)
    ctf_grids = np.stack(
        [evaluate_ctf_2d(n, stack.optics, stack.ctfs[i], include_envelope=True) for i in range(n_p)],
        axis=0,
    )
    return p_ffts, ctf_grids


def _build_shift_candidates(
    shift_range_px: int, shift_step_px: float, pixel_size_a: float
) -> List[Tuple[float, float]]:
    if shift_range_px <= 0:
        return [(0.0, 0.0)]
    out: List[Tuple[float, float]] = []
    for sy in range(-shift_range_px, shift_range_px + 1):
        for sx in range(-shift_range_px, shift_range_px + 1):
            out.append((sx * shift_step_px * pixel_size_a, sy * shift_step_px * pixel_size_a))
    return out


def _estimate_noise_variance_scalar(
    particle_ffts: ComplexArray,
    ctf_grids: FloatArray,
    slices_f: ComplexArray,
    best_idx: np.ndarray,
    k_mask: np.ndarray,
) -> float:
    """Estimate mean spectral noise variance ``sigma^2`` from MAP residuals."""
    res_sq = 0.0
    count = 0
    for i in range(particle_ffts.shape[0]):
        diff = particle_ffts[i][k_mask] - ctf_grids[i][k_mask] * slices_f[int(best_idx[i])][k_mask]
        res_sq += float(np.sum(diff.real * diff.real + diff.imag * diff.imag))
        count += diff.size
    return max(res_sq / max(2.0 * count, 1.0), 1e-6)


def _compute_log_likelihood_matrix(
    particle_ffts: ComplexArray,
    ctf_grids: FloatArray,
    slices_f: ComplexArray,
    shifts_a: Sequence[Tuple[float, float]],
    pixel_size_a: float,
    k_mask: np.ndarray,
    sigma2: float,
) -> Tuple[FloatArray, FloatArray]:
    """Compute vectorized E-step log-likelihoods ``(N_p, M_orient, N_shifts)``.

    Uses the Hermitian identity:
    ``||Y_i(s) - C_i P_w V||^2 = ||Y_i||^2 - 2 Re<C_i Y_i(s), P_w V> + <|C_i|^2, |P_w V|^2>``
    executed as dense matrix products for fast pure-NumPy performance.
    """
    n_p, n, _ = particle_ffts.shape
    m_o = slices_f.shape[0]
    n_s = len(shifts_a)
    _kx, _ky, _km, _th = frequency_grid_2d(n, pixel_size_a)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
    kx_m = kx[k_mask]
    ky_m = ky[k_mask]

    p_mat = slices_f[:, k_mask]  # (M, K)
    p_abs2 = (p_mat.real * p_mat.real + p_mat.imag * p_mat.imag).T  # (K, M)
    p_re = p_mat.real.T  # (K, M)
    p_im = p_mat.imag.T  # (K, M)

    c_mat = ctf_grids[:, k_mask]  # (N_p, K)
    c2_mat = c_mat * c_mat
    ctf_term = c2_mat @ p_abs2  # (N_p, M)

    y_base = particle_ffts[:, k_mask]  # (N_p, K)
    y_norm2 = np.sum(y_base.real * y_base.real + y_base.imag * y_base.imag, axis=1)  # (N_p,)

    ll = np.empty((n_p, m_o, n_s), dtype=np.float64)
    inv_2sig = -0.5 / max(sigma2, 1e-8)

    for si, (sx, sy) in enumerate(shifts_a):
        if abs(sx) > 1e-12 or abs(sy) > 1e-12:
            # Shift particle back toward reference (+2*pi*i*(kx*sx + ky*sy))
            ph = np.exp(2.0j * math.pi * (kx_m * sx + ky_m * sy))
            ys = y_base * ph[None, :]
        else:
            ys = y_base
        cy = c_mat * ys
        cross = cy.real @ p_re + cy.imag @ p_im  # (N_p, M)
        dist2 = y_norm2[:, None] - 2.0 * cross + ctf_term
        ll[:, :, si] = inv_2sig * np.maximum(dist2, 0.0)

    return ll, ctf_term


def _angular_occupancy_entropy(
    poses: Sequence[EulerPose], n_theta_bins: int = 6, n_phi_bins: int = 12
) -> float:
    """Compute normalized Shannon entropy of viewing directions across SO(3)."""
    if not poses:
        return 0.0
    hist = np.zeros((n_theta_bins, n_phi_bins), dtype=np.float64)
    for p in poses:
        ti = min(n_theta_bins - 1, max(0, int((p.tilt_rad / math.pi) * n_theta_bins)))
        pi = min(n_phi_bins - 1, max(0, int(((p.rot_rad % (2.0 * math.pi)) / (2.0 * math.pi)) * n_phi_bins)))
        hist[ti, pi] += 1.0
    probs = hist.ravel() / float(np.sum(hist))
    nz = probs[probs > 0.0]
    ent = -float(np.sum(nz * np.log(nz)))
    return ent / max(math.log(float(n_theta_bins * n_phi_bins)), 1e-12)


def _local_refine_particle_pose(
    particle_fft: ComplexArray,
    ctf_grid: FloatArray,
    f_vol: ComplexArray,
    coarse_pose: EulerPose,
    k_mask: np.ndarray,
    k_max_px: float,
    half_span_deg: float = 12.0,
) -> EulerPose:
    """Refine a particle's coarse MAP pose on a compact local angular grid."""
    step = math.radians(half_span_deg)
    best_pose = coarse_pose
    best_dist = float("inf")
    c_y = ctf_grid[k_mask] * particle_fft[k_mask]
    y_norm = float(np.sum(particle_fft[k_mask].real**2 + particle_fft[k_mask].imag**2))
    c2 = ctf_grid[k_mask] * ctf_grid[k_mask]
    for dr in (-step, 0.0, step):
        for dt in (-step, 0.0, step):
            for dp in (-step, 0.0, step):
                if dr == 0.0 and dt == 0.0 and dp == 0.0:
                    cand = coarse_pose
                else:
                    tilt_c = float(np.clip(coarse_pose.tilt_rad + dt, 0.0, math.pi))
                    cand = EulerPose(
                        coarse_pose.rot_rad + dr,
                        tilt_c,
                        coarse_pose.psi_rad + dp,
                        shift_x_a=coarse_pose.shift_x_a,
                        shift_y_a=coarse_pose.shift_y_a,
                    )
                slc = batch_extract_slices(f_vol, [cand], k_max_px=k_max_px)[0][k_mask]
                cross = float(np.sum(c_y.real * slc.real + c_y.imag * slc.imag))
                p_term = float(np.sum(c2 * (slc.real**2 + slc.imag**2)))
                dist = y_norm - 2.0 * cross + p_term
                if dist < best_dist:
                    best_dist = dist
                    best_pose = cand
    return best_pose


def _refine_subset_em(
    particle_ffts: ComplexArray,
    ctf_grids: FloatArray,
    initial_vol: FloatArray,
    orientation_grid: List[EulerPose],
    shifts_a: Sequence[Tuple[float, float]],
    pixel_size_a: float,
    symmetry: str,
    n_iterations: int,
    mask: FloatArray,
    tau2_fudge: float = 1.0,
) -> Tuple[FloatArray, List[EulerPose], List[float], List[float]]:
    """Run iterative MAP/marginalized E-M on a particle subset."""
    n_p, n, _ = particle_ffts.shape
    c = n // 2
    m_o = len(orientation_grid)
    n_s = len(shifts_a)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky)
    nyq = 0.5 / pixel_size_a
    # Exclude DC and high-frequency corner aliases
    vol = initial_vol.copy()
    ent_hist: List[float] = []
    ll_hist: List[float] = []
    map_poses: List[EulerPose] = [EulerPose(0.0, 0.0, 0.0) for _ in range(n_p)]
    prev_best_o = np.zeros(n_p, dtype=np.int64)

    for it in range(n_iterations):
        # Progressive frequency curriculum: start low-res, expand toward Nyquist
        frac = min(0.92, 0.52 + 0.40 * ((it + 1) / max(1, n_iterations)))
        k_mask = (k_mag >= (1.0 / (n * pixel_size_a))) & (k_mag <= frac * nyq)
        k_max_px = frac * c

        f_vol = centered_fftn(vol * mask)
        slices_f = batch_extract_slices(f_vol, orientation_grid, k_max_px=k_max_px)

        if it == 0:
            # Estimate initial noise variance from particle energy
            p_power = float(np.mean(np.abs(particle_ffts[:, k_mask]) ** 2))
            sigma2 = max(0.35 * p_power, 1e-4)
        else:
            sigma2 = _estimate_noise_variance_scalar(
                particle_ffts, ctf_grids, slices_f, prev_best_o, k_mask
            )

        ll_3d, _ = _compute_log_likelihood_matrix(
            particle_ffts, ctf_grids, slices_f, shifts_a, pixel_size_a, k_mask, sigma2
        )
        ll_flat = ll_3d.reshape((n_p, m_o * n_s))
        log_z = logsumexp(ll_flat, axis=1)
        log_w = ll_flat - log_z[:, None]
        w_flat = np.exp(log_w)

        mean_ll = float(np.mean(log_z))
        ent = -float(np.mean(np.sum(w_flat * log_w, axis=1)))
        ll_hist.append(mean_ll)
        ent_hist.append(ent)

        # Assign top orientation+shift and apply hierarchical local angular polish
        best_flat = np.argmax(w_flat, axis=1)
        prev_best_o = best_flat // n_s
        best_s = best_flat % n_s
        map_poses = []
        for i in range(n_p):
            op = orientation_grid[int(prev_best_o[i])]
            sx, sy = shifts_a[int(best_s[i])]
            coarse = EulerPose(op.rot_rad, op.tilt_rad, op.psi_rad, shift_x_a=sx, shift_y_a=sy)
            if it >= n_iterations - 2:
                coarse = _local_refine_particle_pose(
                    particle_ffts[i], ctf_grids[i], f_vol, coarse, k_mask, k_max_px, half_span_deg=11.0
                )
            map_poses.append(coarse)

        # Empirical regularized Wiener damping matched to actual projection coverage
        tau_reg = max(0.05, 0.20 * tau2_fudge * (n_p / 24.0))

        # On the final iteration, reconstruct using locally polished MAP poses;
        # earlier iterations marginalize over top-4 posterior hypotheses.
        bp_ffts: List[ComplexArray] = []
        bp_ctfs: List[FloatArray] = []
        bp_poses: List[EulerPose] = []
        bp_weights: List[float] = []
        if it >= n_iterations - 2:
            for i in range(n_p):
                bp_ffts.append(particle_ffts[i])
                bp_ctfs.append(ctf_grids[i])
                bp_poses.append(map_poses[i])
                bp_weights.append(1.0)
        else:
            for i in range(n_p):
                row = w_flat[i]
                top_k = np.argsort(row)[-min(4, len(row)):]
                top_sum = float(np.sum(row[top_k]))
                if top_sum <= 1e-12:
                    continue
                for idx_k in top_k:
                    wk = float(row[idx_k] / top_sum)
                    if wk < 0.02:
                        continue
                    oi = int(idx_k) // n_s
                    si = int(idx_k) % n_s
                    op = orientation_grid[oi]
                    sx, sy = shifts_a[si]
                    bp_ffts.append(particle_ffts[i])
                    bp_ctfs.append(ctf_grids[i])
                    bp_poses.append(
                        EulerPose(op.rot_rad, op.tilt_rad, op.psi_rad, shift_x_a=sx, shift_y_a=sy)
                    )
                    bp_weights.append(wk)

        f_new, den_new = backproject_weighted_fourier(
            np.stack(bp_ffts, axis=0),
            np.stack(bp_ctfs, axis=0),
            bp_poses,
            weights=np.asarray(bp_weights, dtype=np.float64),
            symmetry=symmetry,
            pixel_size_a=pixel_size_a,
            tau_reg=tau_reg,
        )
        # Recompute soft-regularized map scaled to observed low-res energy
        vol_new = centered_ifftn(f_new) * mask
        # Progressive low-pass guard reduces overfitting in early iterations
        lp_res = max(2.2 * pixel_size_a, (4.8 - 2.6 * ((it + 1) / max(1, n_iterations))) * pixel_size_a)
        vol = apply_lowpass_filter_3d(vol_new, pixel_size_a, lp_res)
        # Restore true overall amplitude scale against masked projection power (prevents shrinkage)
        if np.std(vol) > 1e-8 and np.std(initial_vol) > 1e-8:
            vol_pow_new = float(np.sum(vol * vol))
            vol_pow_ref = float(np.sum((initial_vol * mask) ** 2))
            if vol_pow_new > 1e-12 and vol_pow_ref > 1e-12:
                ratio = math.sqrt(vol_pow_ref / vol_pow_new)
                vol = vol * float(np.clip(ratio, 0.5, 2.5))
        if symmetry.strip().upper() != "C1":
            vol = apply_point_group_symmetry(vol, symmetry)
        _ = den_new

    return vol, map_poses, ent_hist, ll_hist


def generate_ab_initio_model(
    stack: ParticleStack,
    symmetry: str = "C1",
    n_starts: int = 2,
    n_views: int = 24,
    n_psi: int = 6,
    seed: int = 101,
) -> FloatArray:
    """Build an initial low-resolution reference via multi-start annealed random E-M."""
    rng = np.random.default_rng(seed)
    n = stack.box_size
    mask = soft_spherical_mask(n, radius_fraction=0.44, soft_edge_px=2.5)
    p_ffts, ctf_grids = _precompute_particle_ffts_and_ctfs(stack)
    grid = generate_so3_grid(n_views=n_views, n_psi=n_psi, symmetry=symmetry)
    shifts = [(0.0, 0.0)]

    best_ll = -np.inf
    best_vol = np.zeros((n, n, n), dtype=np.float64)
    for _ in range(max(1, n_starts)):
        rand_poses = sample_random_poses(stack.n_particles, rng)
        f_init, _ = backproject_weighted_fourier(
            p_ffts, ctf_grids, rand_poses, symmetry=symmetry, pixel_size_a=stack.pixel_size_a, tau_reg=0.1
        )
        init_v = apply_lowpass_filter_3d(
            centered_ifftn(f_init) * mask, stack.pixel_size_a, 7.0 * stack.pixel_size_a
        )
        cand_v, _poses, _ent, ll_h = _refine_subset_em(
            p_ffts, ctf_grids, init_v, grid, shifts, stack.pixel_size_a, symmetry, 2, mask, tau2_fudge=1.5
        )
        score = ll_h[-1] if ll_h else -np.inf
        if score > best_ll:
            best_ll = score
            best_vol = cand_v
    return best_vol


def evaluate_pose_accuracy(
    estimated_poses: Sequence[EulerPose],
    true_poses: Sequence[EulerPose],
    symmetry: str = "C1",
) -> Tuple[float, float]:
    """Compute median symmetry-equivalent angular error (deg) and shift RMSE (A)."""
    if not estimated_poses or len(estimated_poses) != len(true_poses):
        return 180.0, 0.0
    ang_errs: List[float] = []
    shift_sq: List[float] = []
    for est, tru in zip(estimated_poses, true_poses):
        r_est = euler_zyz_to_matrix(est.rot_rad, est.tilt_rad, est.psi_rad)
        r_tru = euler_zyz_to_matrix(tru.rot_rad, tru.tilt_rad, tru.psi_rad)
        ang_errs.append(geodesic_angular_distance_deg(r_est, r_tru, symmetry=symmetry))
        shift_sq.append((est.shift_x_a - tru.shift_x_a) ** 2 + (est.shift_y_a - tru.shift_y_a) ** 2)
    return float(np.median(ang_errs)), float(math.sqrt(sum(shift_sq) / max(1, len(shift_sq))))


def reconstruct_gold_standard_em(
    stack: ParticleStack,
    config: ReconstructionConfig,
    initial_volume: Optional[FloatArray] = None,
    compute_local_res: bool = True,
) -> ReconstructionResult:
    """Run gold-standard half-map Bayesian E-M reconstruction and resolution validation.

    Splits particles into independent Half-A and Half-B sets, refines each
    half-map independently with identical low-pass initialization to prevent
    high-frequency noise overfitting, computes raw/masked/noise-substituted
    true FSC, directional cFSC, local resolution, and Guinier sharpening.
    """
    n = stack.box_size
    n_p = stack.n_particles
    mask = soft_spherical_mask(n, config.mask_radius_fraction, config.mask_soft_edge_px)
    grid = generate_so3_grid(config.n_views_initial, config.n_psi_initial, symmetry=config.symmetry)
    shifts = _build_shift_candidates(config.shift_range_px, config.shift_step_px, stack.pixel_size_a)

    p_ffts, ctf_grids = _precompute_particle_ffts_and_ctfs(stack)
    if initial_volume is None:
        init_vol = generate_ab_initio_model(
            stack, symmetry=config.symmetry, n_starts=2, n_views=min(24, config.n_views_initial),
            n_psi=min(6, config.n_psi_initial), seed=config.seed,
        )
    else:
        init_vol = apply_lowpass_filter_3d(
            initial_volume * mask, stack.pixel_size_a, max(4.5 * stack.pixel_size_a, 5.0)
        )

    if config.gold_standard and n_p >= 4:
        rng = np.random.default_rng(config.seed)
        perm = rng.permutation(n_p)
        mid = n_p // 2
        idx_a = perm[:mid]
        idx_b = perm[mid:]

        half_a, poses_a, ent_a, ll_a = _refine_subset_em(
            p_ffts[idx_a], ctf_grids[idx_a], init_vol, grid, shifts,
            stack.pixel_size_a, config.symmetry, config.n_iterations, mask, config.tau2_fudge,
        )
        half_b, poses_b, ent_b, ll_b = _refine_subset_em(
            p_ffts[idx_b], ctf_grids[idx_b], init_vol, grid, shifts,
            stack.pixel_size_a, config.symmetry, config.n_iterations, mask, config.tau2_fudge,
        )

        estimated_poses: List[EulerPose] = [EulerPose(0.0, 0.0, 0.0) for _ in range(n_p)]
        for k, gi in enumerate(idx_a):
            estimated_poses[int(gi)] = poses_a[k]
        for k, gi in enumerate(idx_b):
            estimated_poses[int(gi)] = poses_b[k]

        ent_hist = [0.5 * (a + b) for a, b in zip(ent_a, ent_b)]
        ll_hist = [0.5 * (a + b) for a, b in zip(ll_a, ll_b)]
    else:
        full_v, estimated_poses, ent_hist, ll_hist = _refine_subset_em(
            p_ffts, ctf_grids, init_vol, grid, shifts,
            stack.pixel_size_a, config.symmetry, config.n_iterations, mask, config.tau2_fudge,
        )
        half_a = full_v.copy()
        half_b = full_v.copy()

    consensus = 0.5 * (half_a + half_b)
    f_cons = centered_fftn(consensus)
    friedel_res = friedel_symmetry_residual(f_cons)

    fsc = compute_fsc_report(half_a, half_b, stack.pixel_size_a, mask=mask)
    sharpened = sharpen_map_guinier(consensus, stack.pixel_size_a, fsc)
    local_res = (
        compute_local_resolution(half_a, half_b, stack.pixel_size_a, mask=mask)
        if compute_local_res
        else None
    )

    ang_err: Optional[float] = None
    shift_rmse: Optional[float] = None
    if stack.true_poses is not None:
        ang_err, shift_rmse = evaluate_pose_accuracy(
            estimated_poses, stack.true_poses, symmetry=config.symmetry
        )

    occ_ent = _angular_occupancy_entropy(estimated_poses)
    return ReconstructionResult(
        volume=consensus,
        half_map_a=half_a,
        half_map_b=half_b,
        sharpened_volume=sharpened,
        pixel_size_a=stack.pixel_size_a,
        symmetry=config.symmetry.upper(),
        estimated_poses=estimated_poses,
        posterior_entropy_history=ent_hist,
        log_likelihood_history=ll_hist,
        fsc=fsc,
        local_resolution=local_res,
        angular_error_median_deg=ang_err,
        shift_rmse_a=shift_rmse,
        occupancy_entropy_ratio=occ_ent,
        friedel_residual=friedel_res,
    )


def _classification_purity(assignments: Sequence[int], true_classes: Sequence[int]) -> float:
    """Compute clustering purity across predicted 3D classes vs truth."""
    if not assignments or len(assignments) != len(true_classes):
        return 0.0
    groups: Dict[int, Dict[int, int]] = {}
    for pred, tru in zip(assignments, true_classes):
        groups.setdefault(int(pred), {})
        groups[int(pred)][int(tru)] = groups[int(pred)].get(int(tru), 0) + 1
    correct = sum(max(counts.values()) for counts in groups.values())
    return correct / float(len(assignments))


def classify_3d_em(
    stack: ParticleStack,
    n_classes: int = 2,
    poses: Optional[Sequence[EulerPose]] = None,
    n_iterations: int = 5,
    symmetry: str = "C1",
    seed: int = 42,
) -> ClassificationResult:
    """Perform discrete K-class 3D expectation-maximization classification.

    Assumes particle orientations are approximately known (from consensus
    refinement) or falls back to ``stack.true_poses``; updates class volumes
    and mixture weights iteratively to separate distinct conformational states.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2.")
    rng = np.random.default_rng(seed)
    n_p = stack.n_particles
    n = stack.box_size
    mask = soft_spherical_mask(n, 0.44, 2.5)
    p_ffts, ctf_grids = _precompute_particle_ffts_and_ctfs(stack)

    use_poses = list(poses) if poses is not None else (
        list(stack.true_poses) if stack.true_poses is not None else sample_random_poses(n_p, rng)
    )

    # Initialize K-class responsibilities with crisp random half-split + Dirichlet jitter
    # and reconstruct smoothed class volumes focused on conformational domain motions
    class_vols: List[FloatArray] = []
    init_labels = rng.integers(0, n_classes, size=n_p)
    resp = np.full((n_p, n_classes), 0.15 / max(1, n_classes - 1), dtype=np.float64)
    for i, lab in enumerate(init_labels):
        resp[i, int(lab)] = 0.85
    class_priors = np.full(n_classes, 1.0 / n_classes, dtype=np.float64)
    ll_hist: List[float] = []

    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=stack.pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky)
    k_mask = (k_mag >= (1.0 / (n * stack.pixel_size_a))) & (k_mag <= 0.65 * stack.optics.nyquist_inv_a)

    for _it in range(n_iterations):
        # M-step: weighted smoothed 3D reconstruction for each class
        class_vols = []
        for k in range(n_classes):
            wk = resp[:, k]
            fk, _ = backproject_weighted_fourier(
                p_ffts, ctf_grids, use_poses, weights=wk, symmetry=symmetry,
                pixel_size_a=stack.pixel_size_a, tau_reg=0.35,
            )
            vk = apply_lowpass_filter_3d(
                centered_ifftn(fk) * mask, stack.pixel_size_a, max(4.2 * stack.pixel_size_a, 5.5)
            )
            class_vols.append(vk)

        # E-step: per-particle log-likelihood under each class map
        ll_mat = np.zeros((n_p, n_classes), dtype=np.float64)
        diff_all = np.zeros((n_p, n_classes), dtype=np.float64)
        for k in range(n_classes):
            fk = centered_fftn(class_vols[k])
            slices_k = batch_extract_slices(fk, use_poses)
            for i in range(n_p):
                pose = use_poses[i]
                ph = np.exp(-2.0j * math.pi * (kx * pose.shift_x_a + ky * pose.shift_y_a))
                pred = slices_k[i] * ph * ctf_grids[i]
                diff_all[i, k] = particle_diff(p_ffts[i], pred, k_mask)
        # Shared noise variance across classes prevents variance collapse
        sigma2 = max(float(np.mean(diff_all)) / max(1.0, float(np.sum(k_mask))), 1e-6)
        for k in range(n_classes):
            ll_mat[:, k] = -0.5 * diff_all[:, k] / sigma2 + math.log(max(float(class_priors[k]), 1e-6))

        log_z = logsumexp(ll_mat, axis=1)
        resp = np.exp(ll_mat - log_z[:, None])
        class_priors = np.maximum(np.mean(resp, axis=0), 0.02)
        class_priors /= float(np.sum(class_priors))
        ll_hist.append(float(np.mean(log_z)))

    assignments = [int(i) for i in np.argmax(resp, axis=1)]
    occupancies = [float(np.mean(np.asarray(assignments) == k)) for k in range(n_classes)]
    purity = (
        _classification_purity(assignments, stack.true_classes)
        if stack.true_classes is not None
        else None
    )
    return ClassificationResult(
        class_volumes=class_vols,
        class_probabilities=resp,
        assignments=assignments,
        occupancies=occupancies,
        purity=purity,
        log_likelihood_history=ll_hist,
    )


def particle_diff(obs_fft: ComplexArray, pred_fft: ComplexArray, k_mask: np.ndarray) -> float:
    """Return squared Fourier residual norm inside ``k_mask``."""
    d = obs_fft[k_mask] - pred_fft[k_mask]
    return float(np.sum(d.real * d.real + d.imag * d.imag))
