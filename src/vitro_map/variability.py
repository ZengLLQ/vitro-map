"""Continuous 3D Variability Analysis (3DVA) and Boltzmann free-energy landscapes.

Implements a CTF-aware alternating regularized least-squares probabilistic PCA
solver (inspired by Punjani & Fleet, 2021) decomposing particle residuals around
a consensus reconstruction into orthogonal 3D conformational eigen-volumes and
per-particle latent reaction coordinates, plus volume morphing and 1D/2D
Gaussian-KDE Boltzmann inversion free-energy landscapes with minimax saddle
barrier detection.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .constants import ComplexArray, FloatArray, GAS_CONSTANT_KCAL_PER_MOL_K
from .models import EulerPose, ParticleStack, VariabilityResult
from .optics import evaluate_ctf_2d
from .projection import (
    apply_lowpass_filter_3d,
    batch_extract_slices,
    centered_fft2,
    centered_fftn,
    centered_ifftn,
    enforce_friedel_symmetry,
    euler_zyz_to_matrix,
)
from .scattering import soft_spherical_mask


def _backproject_component(
    residuals_f: ComplexArray,
    ctf_grids: FloatArray,
    poses: Sequence[EulerPose],
    coeffs: FloatArray,
    pixel_size_a: float,
    reg_lambda: float = 0.05,
) -> FloatArray:
    """Solve normal equations for one 3D variability mode ``V_k``."""
    n_p, n, _ = residuals_f.shape
    c = float(n // 2)
    idx = np.arange(n, dtype=np.float64) - c
    ky, kx = np.meshgrid(idx, idx, indexing="ij")
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    fky, fkx = np.meshgrid(freqs, freqs, indexing="ij")
    r_mask = (kx * kx + ky * ky) <= (c * c)
    kx_m = kx[r_mask]
    ky_m = ky[r_mask]

    n_vox = n * n * n
    num_re = np.zeros(n_vox, dtype=np.float64)
    num_im = np.zeros(n_vox, dtype=np.float64)
    den = np.zeros(n_vox, dtype=np.float64)

    for i in range(n_p):
        zi = float(coeffs[i])
        if abs(zi) < 1e-6:
            continue
        pose = poses[i]
        rot = euler_zyz_to_matrix(pose.rot_rad, pose.tilt_rad, pose.psi_rad)
        ox = rot[0, 0] * kx_m + rot[1, 0] * ky_m + c
        oy = rot[0, 1] * kx_m + rot[1, 1] * ky_m + c
        oz = rot[0, 2] * kx_m + rot[1, 2] * ky_m + c
        inb = (
            (ox >= 0.0) & (ox <= n - 1.0001)
            & (oy >= 0.0) & (oy <= n - 1.0001)
            & (oz >= 0.0) & (oz <= n - 1.0001)
        )
        if not np.any(inb):
            continue
        fx, fy, fz = ox[inb], oy[inb], oz[inb]
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        z0 = np.floor(fz).astype(np.int64)
        dx, dy, dz = fx - x0, fy - y0, fz - z0

        r_img = residuals_f[i]
        if abs(pose.shift_x_a) > 1e-12 or abs(pose.shift_y_a) > 1e-12:
            r_img = r_img * np.exp(2.0j * math.pi * (fkx * pose.shift_x_a + fky * pose.shift_y_a))
        ctf_m = ctf_grids[i][r_mask][inb]
        data_m = (zi * ctf_m) * r_img[r_mask][inb]
        w_m = (zi * zi) * (ctf_m * ctf_m)

        sz = n * n
        for cz, cy, cx, cw in (
            (z0, y0, x0, (1.0 - dz) * (1.0 - dy) * (1.0 - dx)),
            (z0, y0, x0 + 1, (1.0 - dz) * (1.0 - dy) * dx),
            (z0, y0 + 1, x0, (1.0 - dz) * dy * (1.0 - dx)),
            (z0, y0 + 1, x0 + 1, (1.0 - dz) * dy * dx),
            (z0 + 1, y0, x0, dz * (1.0 - dy) * (1.0 - dx)),
            (z0 + 1, y0, x0 + 1, dz * (1.0 - dy) * dx),
            (z0 + 1, y0 + 1, x0, dz * dy * (1.0 - dx)),
            (z0 + 1, y0 + 1, x0 + 1, dz * dy * dx),
        ):
            flat = cz * sz + cy * n + cx
            num_re += np.bincount(flat, weights=cw * data_m.real, minlength=n_vox)
            num_im += np.bincount(flat, weights=cw * data_m.imag, minlength=n_vox)
            den += np.bincount(flat, weights=cw * w_m, minlength=n_vox)

    # Laplacian-like frequency smoothness penalty lambda * (1 + 35 * (k / nyq)^2)
    k3 = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    kz3, ky3, kx3 = np.meshgrid(k3, k3, k3, indexing="ij")
    k_rel2 = (kx3 * kx3 + ky3 * ky3 + kz3 * kz3) / max((0.5 / pixel_size_a) ** 2, 1e-9)

    num_3d = enforce_friedel_symmetry((num_re + 1j * num_im).reshape((n, n, n)))
    den_3d = np.maximum(enforce_friedel_symmetry(den.reshape((n, n, n)).astype(np.complex128)).real, 0.0)
    mean_den = max(float(np.mean(den_3d)), 1e-6)
    reg = reg_lambda * mean_den * (1.0 + 35.0 * k_rel2)
    return centered_ifftn(num_3d / (den_3d + reg))


def _orthonormalize_modes_and_latents(
    components: List[FloatArray],
    latents: FloatArray,
) -> Tuple[List[FloatArray], FloatArray, FloatArray]:
    """Orthonormalize spatial variability modes via economy SVD of ``Z @ V^T``."""
    k = len(components)
    shape = components[0].shape
    v_mat = np.stack([c.ravel() for c in components], axis=0)  # (K, Nvox)
    z_centered = latents - np.mean(latents, axis=0, keepdims=True)
    # QR on V^T keeps mode orthogonality without building huge matrices
    q_v, r_v = np.linalg.qr(v_mat.T, mode="reduced")  # q_v: (Nvox, K), r_v: (K, K)
    proj = z_centered @ r_v.T  # (N_p, K)
    u_p, s_p, vt_p = np.linalg.svd(proj, full_matrices=False)
    z_new = u_p * s_p[None, :]
    v_new = (q_v @ vt_p.T).T
    var = (s_p * s_p) / max(1, z_centered.shape[0] - 1)
    # Canonical deterministic sign per mode (largest magnitude voxel positive)
    modes_out: List[FloatArray] = []
    for i in range(k):
        vec = v_new[i]
        piv = int(np.argmax(np.abs(vec)))
        if vec[piv] < 0.0:
            vec = -vec
            z_new[:, i] = -z_new[:, i]
        modes_out.append(vec.reshape(shape))
    return modes_out, z_new, var


def _kde_1d(samples: FloatArray, grid: FloatArray) -> FloatArray:
    """Evaluate 1D Gaussian KDE with Silverman bandwidth."""
    n = max(1, len(samples))
    sd = max(float(np.std(samples)), 1e-4)
    bw = max(1.06 * sd * (n ** -0.2), 0.15 * sd)
    diff = (grid[:, None] - samples[None, :]) / bw
    dens = np.mean(np.exp(-0.5 * diff * diff), axis=1) / (bw * math.sqrt(2.0 * math.pi))
    return np.asarray(np.maximum(dens, 1e-12), dtype=np.float64)


def _kde_2d(xs: FloatArray, ys: FloatArray, gx: FloatArray, gy: FloatArray) -> FloatArray:
    """Evaluate 2D separable Gaussian KDE on grid ``(len(gy), len(gx))``."""
    n = max(1, len(xs))
    sx = max(float(np.std(xs)), 1e-4)
    sy = max(float(np.std(ys)), 1e-4)
    hx = max(1.06 * sx * (n ** -1.0 / 6.0), 0.20 * sx)
    hy = max(1.06 * sy * (n ** -1.0 / 6.0), 0.20 * sy)
    kx = np.exp(-0.5 * ((gx[:, None] - xs[None, :]) / hx) ** 2)
    ky = np.exp(-0.5 * ((gy[:, None] - ys[None, :]) / hy) ** 2)
    dens = (ky @ kx.T) / (float(n) * 2.0 * math.pi * hx * hy)
    return np.asarray(np.maximum(dens, 1e-12), dtype=np.float64)


def _find_basins_and_barrier_1d(
    grid: FloatArray, dg: FloatArray
) -> Tuple[List[Tuple[float, float, float]], float]:
    """Identify local minima on a 1D free-energy curve and saddle barrier height."""
    minima: List[Tuple[float, float, float]] = []
    for i in range(1, len(dg) - 1):
        if dg[i] <= dg[i - 1] and dg[i] <= dg[i + 1]:
            minima.append((float(grid[i]), 0.0, float(dg[i])))
    if not minima:
        idx = int(np.argmin(dg))
        minima.append((float(grid[idx]), 0.0, float(dg[idx])))
    minima.sort(key=lambda t: t[2])
    if len(minima) < 2:
        return minima, 0.0
    i0 = int(np.argmin(np.abs(grid - minima[0][0])))
    i1 = int(np.argmin(np.abs(grid - minima[1][0])))
    lo, hi = (i0, i1) if i0 < i1 else (i1, i0)
    saddle = float(np.max(dg[lo:hi + 1]))
    barrier = max(0.0, saddle - max(minima[0][2], minima[1][2]))
    return minima[:4], barrier


def _minimax_barrier_2d(
    dg_2d: FloatArray,
    gx: FloatArray,
    gy: FloatArray,
) -> Tuple[List[Tuple[float, float, float]], float]:
    """Find metastable 2D basins and exact minimax saddle barrier via Dijkstra."""
    ny, nx = dg_2d.shape
    minima: List[Tuple[int, int, float]] = []
    for y in range(1, ny - 1):
        for x in range(1, nx - 1):
            val = float(dg_2d[y, x])
            patch = dg_2d[y - 1:y + 2, x - 1:x + 2]
            if val <= float(np.min(patch)) + 1e-12:
                minima.append((y, x, val))
    minima.sort(key=lambda t: t[2])
    basins = [(float(gx[x]), float(gy[y]), val) for y, x, val in minima[:4]]
    if len(minima) < 2:
        return basins, 0.0

    # Minimax path cost from global minimum to second-deepest well-separated basin
    start = (minima[0][0], minima[0][1])
    goal = None
    for cand in minima[1:]:
        if abs(cand[0] - start[0]) + abs(cand[1] - start[1]) >= 3:
            goal = cand
            break
    if goal is None:
        return basins, 0.0

    best = np.full((ny, nx), np.inf, dtype=np.float64)
    best[start[0], start[1]] = float(dg_2d[start[0], start[1]])
    pq: List[Tuple[float, int, int]] = [(best[start[0], start[1]], start[0], start[1])]
    while pq:
        cost, cy, cx = heapq.heappop(pq)
        if (cy, cx) == (goal[0], goal[1]):
            return basins, max(0.0, cost - max(minima[0][2], goal[2]))
        if cost > best[cy, cx] + 1e-12:
            continue
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ny_i, nx_i = cy + dy, cx + dx
            if 0 <= ny_i < ny and 0 <= nx_i < nx:
                nc = max(cost, float(dg_2d[ny_i, nx_i]))
                if nc < best[ny_i, nx_i]:
                    best[ny_i, nx_i] = nc
                    heapq.heappush(pq, (nc, ny_i, nx_i))
    return basins, 0.0


def run_3d_variability_analysis(
    stack: ParticleStack,
    consensus_volume: FloatArray,
    poses: Optional[Sequence[EulerPose]] = None,
    n_modes: int = 2,
    n_iterations: int = 6,
    temperature_k: float = 298.15,
    reg_lambda_v: float = 0.08,
    reg_lambda_z: float = 1e-2,
    seed: int = 42,
) -> VariabilityResult:
    """Decompose continuous conformational heterogeneity via CTF-aware 3DVA.

    Computes particle residual images ``R_i = Y_i - CTF_i * P_{w_i} V_0``,
    alternates ridge-regularized latent solves ``z_i`` and Laplacian-smoothed
    mode reconstructions ``V_k``, orthonormalizes components via QR+SVD, and
    maps populations onto a Boltzmann free-energy surface in kcal/mol.
    """
    if n_modes < 1:
        raise ValueError("n_modes must be >= 1.")
    rng = np.random.default_rng(seed)
    n_p = stack.n_particles
    n = stack.box_size
    mask = soft_spherical_mask(n, 0.44, 2.5)
    use_poses = list(poses) if poses is not None else (
        list(stack.true_poses)
        if stack.true_poses is not None
        else [EulerPose(0.0, 0.0, 0.0) for _ in range(n_p)]
    )

    p_ffts = np.stack([centered_fft2(stack.images[i]) for i in range(n_p)], axis=0)
    ctf_grids = np.stack(
        [evaluate_ctf_2d(n, stack.optics, stack.ctfs[i], include_envelope=True) for i in range(n_p)],
        axis=0,
    )
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=stack.pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky)
    k_mask = (k_mag >= (1.0 / (n * stack.pixel_size_a))) & (k_mag <= 0.62 * stack.optics.nyquist_inv_a)

    # Subtract consensus projection from every particle to isolate conformational residuals
    f_cons = centered_fftn(consensus_volume * mask)
    cons_slices = batch_extract_slices(f_cons, use_poses)
    residuals = np.zeros_like(p_ffts)
    for i in range(n_p):
        p = use_poses[i]
        ph = np.exp(-2.0j * math.pi * (kx * p.shift_x_a + ky * p.shift_y_a))
        residuals[i] = p_ffts[i] - cons_slices[i] * ph * ctf_grids[i]

    # Initialize variability modes by smoothing residual backprojections from random latent signs
    # so initial modes lie inside the active conformational subspace rather than isotropic noise.
    components: List[FloatArray] = []
    latents = rng.normal(0.0, 1.0, size=(n_p, n_modes))
    for m in range(n_modes):
        init_m = _backproject_component(
            residuals, ctf_grids, use_poses, latents[:, m], stack.pixel_size_a, reg_lambda=0.5
        )
        smooth = apply_lowpass_filter_3d(
            init_m * mask, stack.pixel_size_a, max(4.2 * stack.pixel_size_a, 6.0)
        )
        norm = max(float(np.linalg.norm(smooth)), 1e-8)
        components.append(smooth / norm)
    n_iter_eff = max(n_iterations, 7)

    # Alternating weighted least-squares (E-step latent solve, M-step mode backprojection)
    for _it in range(n_iter_eff):
        # Project current variability modes into particle frames
        basis_slices: List[ComplexArray] = []
        for k in range(n_modes):
            fk = centered_fftn(components[k] * mask)
            sl = batch_extract_slices(fk, use_poses)
            shifted_ctf = np.zeros_like(sl)
            for i in range(n_p):
                p = use_poses[i]
                ph = np.exp(-2.0j * math.pi * (kx * p.shift_x_a + ky * p.shift_y_a))
                shifted_ctf[i] = sl[i] * ph * ctf_grids[i]
            basis_slices.append(shifted_ctf)

        # E-step: closed-form K x K ridge solve per particle
        for i in range(n_p):
            b_mat = np.stack([basis_slices[k][i][k_mask] for k in range(n_modes)], axis=0)  # (K, M)
            r_vec = residuals[i][k_mask]
            gram = (b_mat.real @ b_mat.real.T + b_mat.imag @ b_mat.imag.T)
            diag_scale = max(float(np.mean(np.diag(gram))), 1e-6)
            gram += (reg_lambda_z * diag_scale) * np.eye(n_modes)
            rhs = b_mat.real @ r_vec.real + b_mat.imag @ r_vec.imag
            latents[i] = np.linalg.solve(gram, rhs)

        # Zero-mean latent coordinates before M-step
        latents -= np.mean(latents, axis=0, keepdims=True)

        # M-step: Gauss-Seidel mode updates
        for k in range(n_modes):
            part_res = residuals.copy()
            for j in range(n_modes):
                if j == k:
                    continue
                part_res -= latents[:, j, None, None] * basis_slices[j]
            mode_k = _backproject_component(
                part_res, ctf_grids, use_poses, latents[:, k], stack.pixel_size_a,
                reg_lambda=max(0.4, reg_lambda_v),
            )
            mode_k = apply_lowpass_filter_3d(
                mode_k * mask, stack.pixel_size_a, max(4.0 * stack.pixel_size_a, 5.5)
            )
            components[k] = mode_k

        components, latents, _var = _orthonormalize_modes_and_latents(components, latents)

    components, latents, exp_var = _orthonormalize_modes_and_latents(components, latents)
    total_v = max(float(np.sum(exp_var)), 1e-12)
    exp_ratio = exp_var / total_v

    # Boltzmann inversion free-energy landscape Delta G = -kB * T * ln(p / p_max)
    kbt = GAS_CONSTANT_KCAL_PER_MOL_K * temperature_k
    z0 = latents[:, 0]
    pad0 = max(0.3 * float(np.std(z0)), 0.1)
    grid_1d = np.linspace(float(np.min(z0)) - pad0, float(np.max(z0)) + pad0, 41)
    p_1d = _kde_1d(z0, grid_1d)
    dg_1d = -kbt * np.log(p_1d / float(np.max(p_1d)))

    dg_2d: Optional[FloatArray] = None
    gx: Optional[FloatArray] = None
    gy: Optional[FloatArray] = None
    if n_modes >= 2:
        z1 = latents[:, 1]
        pad1 = max(0.3 * float(np.std(z1)), 0.1)
        gx = np.linspace(float(np.min(z0)) - pad0, float(np.max(z0)) + pad0, 25)
        gy = np.linspace(float(np.min(z1)) - pad1, float(np.max(z1)) + pad1, 25)
        p_2d = _kde_2d(z0, z1, gx, gy)
        dg_2d = -kbt * np.log(p_2d / float(np.max(p_2d)))
        basins, barrier = _minimax_barrier_2d(dg_2d, gx, gy)
    else:
        basins, barrier = _find_basins_and_barrier_1d(grid_1d, dg_1d)

    truth_corr: Optional[float] = None
    if stack.true_latents is not None and len(stack.true_latents) == n_p:
        tl = np.asarray(stack.true_latents, dtype=np.float64).ravel()
        if float(np.std(tl)) > 1e-9 and float(np.std(z0)) > 1e-9:
            # Maximum absolute correlation across recovered modes
            corrs = [
                abs(float(np.corrcoef(latents[:, m], tl)[0, 1]))
                for m in range(n_modes)
                if float(np.std(latents[:, m])) > 1e-9
            ]
            truth_corr = max(corrs) if corrs else 0.0

    return VariabilityResult(
        mean_volume=consensus_volume.copy(),
        components=components,
        latents=latents,
        explained_variance=exp_var,
        explained_variance_ratio=exp_ratio,
        latent_grid_1d=grid_1d,
        free_energy_1d_kcal=dg_1d,
        free_energy_2d_kcal=dg_2d,
        grid_edges_x=gx,
        grid_edges_y=gy,
        barrier_kcal=float(barrier),
        basins=basins,
        truth_correlation=truth_corr,
    )


def morph_along_mode(
    result: VariabilityResult,
    mode_index: int = 0,
    n_frames: int = 5,
    percentile_span: Tuple[float, float] = (5.0, 95.0),
) -> List[FloatArray]:
    """Synthesize smooth intermediate 3D volumes along a recovered 3DVA mode."""
    if not (0 <= mode_index < len(result.components)):
        raise ValueError(f"mode_index {mode_index} out of range [0, {len(result.components)}).")
    vals = result.latents[:, mode_index]
    lo = float(np.percentile(vals, percentile_span[0]))
    hi = float(np.percentile(vals, percentile_span[1]))
    alphas = np.linspace(lo, hi, max(2, n_frames))
    return [result.mean_volume + float(a) * result.components[mode_index] for a in alphas]
