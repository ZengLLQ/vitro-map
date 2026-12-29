"""Gold-standard FSC, noise-substitution true-FSC, local resolution, and sharpening.

Implements Fourier Shell Correlation (FSC), Chen et al. (2013) high-resolution
phase-randomization correction for mask-bias removal, conical/directional FSC
anisotropy diagnostics, sliding-window local resolution estimation, Rosenthal &
Henderson (2003) Guinier B-factor sharpening, and Pintilie-style local map
resolvability scores around atomic models.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np

from .constants import FloatArray
from .models import AtomicStructure, FSCReport, LocalResolutionReport
from .projection import centered_fftn, centered_ifftn
from .scattering import soft_spherical_mask


def _radial_freq_grid_3d(box_size: int, pixel_size_a: float) -> FloatArray:
    freqs = np.fft.fftshift(np.fft.fftfreq(box_size, d=pixel_size_a))
    kz, ky, kx = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    return np.asarray(np.sqrt(kx * kx + ky * ky + kz * kz), dtype=np.float64)


def compute_fsc_curve(
    map_a: FloatArray,
    map_b: FloatArray,
    pixel_size_a: float,
    n_shells: Optional[int] = None,
) -> Tuple[FloatArray, FloatArray]:
    """Compute radial Fourier Shell Correlation (FSC) between two 3D volumes."""
    if map_a.shape != map_b.shape:
        raise ValueError(f"Map shapes must match, got {map_a.shape} vs {map_b.shape}.")
    n = map_a.shape[0]
    if n_shells is None:
        n_shells = max(4, n // 2)
    fa = centered_fftn(map_a)
    fb = centered_fftn(map_b)
    k_mag = _radial_freq_grid_3d(n, pixel_size_a)
    nyq = 0.5 / pixel_size_a
    edges = np.linspace(0.0, nyq, n_shells + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    fsc = np.zeros(n_shells, dtype=np.float64)

    for s in range(n_shells):
        shell = (k_mag >= edges[s]) & (k_mag < edges[s + 1])
        if s == 0:
            # Avoid DC offset dominating shell 0
            shell = shell & (k_mag > 0.0)
        if not np.any(shell):
            fsc[s] = 1.0 if s == 0 else 0.0
            continue
        va = fa[shell]
        vb = fb[shell]
        num = float(np.sum((va * np.conj(vb)).real))
        den = math.sqrt(max(float(np.sum(np.abs(va) ** 2)) * float(np.sum(np.abs(vb) ** 2)), 0.0))
        fsc[s] = float(np.clip(num / den, -1.0, 1.0)) if den > 1e-12 else 0.0
    return centers, fsc


def interpolate_fsc_resolution(
    freqs_inv_a: FloatArray,
    fsc_values: FloatArray,
    threshold: float = 0.143,
    pixel_size_a: float = 1.0,
) -> float:
    """Find the first downward crossing resolution (A) of an FSC curve."""
    nyq_res = 2.0 * pixel_size_a
    for i in range(1, len(fsc_values)):
        y0 = float(fsc_values[i - 1])
        y1 = float(fsc_values[i])
        if y0 >= threshold and y1 < threshold:
            frac = (threshold - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.0
            k_cross = float(freqs_inv_a[i - 1] + frac * (freqs_inv_a[i] - freqs_inv_a[i - 1]))
            return 1.0 / max(k_cross, 1e-6)
    if len(fsc_values) > 0 and float(fsc_values[-1]) >= threshold:
        return nyq_res
    if len(freqs_inv_a) > 0:
        return 1.0 / max(float(freqs_inv_a[0]), 1e-6)
    return 99.0


def phase_randomize_beyond(
    volume: FloatArray,
    pixel_size_a: float,
    cutoff_inv_a: float,
    seed: int = 123,
) -> FloatArray:
    """Randomize Fourier phases above ``cutoff_inv_a`` while preserving amplitudes exactly.

    Extracts Hermitian-symmetric unit phasors from the FFT of a real Gaussian
    white-noise field so that ``|F_rand(k)| == |F_orig(k)|`` to machine precision
    while keeping the inverse transform strictly real.
    """
    rng = np.random.default_rng(seed)
    n = volume.shape[0]
    f_vol = centered_fftn(volume)
    k_mag = _radial_freq_grid_3d(n, pixel_size_a)
    high = k_mag >= cutoff_inv_a
    # Real Gaussian noise guarantees exact Friedel conjugate phase symmetry
    noise_field = rng.normal(0.0, 1.0, size=f_vol.shape)
    f_noise = centered_fftn(noise_field)
    mags = np.abs(f_noise)
    unit_phasor = np.where(mags > 1e-12, f_noise / np.maximum(mags, 1e-12), 1.0 + 0.0j)
    # Self-conjugate planes (DC/Nyquist) carry real +-1 signs; keep unit modulus
    out = f_vol.copy()
    out[high] = np.abs(f_vol[high]) * unit_phasor[high]
    return centered_ifftn(out)


def compute_directional_fsc(
    map_a: FloatArray,
    map_b: FloatArray,
    pixel_size_a: float,
    n_directions: int = 14,
    cone_half_angle_deg: float = 25.0,
) -> Tuple[float, float, float]:
    """Evaluate conical directional FSC (cFSC) anisotropy across the sphere.

    Returns
    -------
    tuple[float, float, float]
        ``(best_resolution_a, worst_resolution_a, sphericity_ratio)`` where
        ``sphericity_ratio = best_res / worst_res in (0, 1]``.
    """
    n = map_a.shape[0]
    fa = centered_fftn(map_a)
    fb = centered_fftn(map_b)
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    kz, ky, kx = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky + kz * kz)
    k_safe = np.maximum(k_mag, 1e-12)
    uz, uy, ux = kz / k_safe, ky / k_safe, kx / k_safe

    nyq = 0.5 / pixel_size_a
    n_shells = max(4, n // 2)
    edges = np.linspace(0.0, nyq, n_shells + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cos_cone = math.cos(math.radians(cone_half_angle_deg))

    # Fibonacci directions on hemisphere (Friedel symmetry covers opposite cone)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    res_list: List[float] = []
    for i in range(n_directions):
        dz = 1.0 - (i + 0.5) / float(n_directions)
        rad = math.sqrt(max(0.0, 1.0 - dz * dz))
        phi = golden * i
        dx = rad * math.cos(phi)
        dy = rad * math.sin(phi)
        align = np.abs(ux * dx + uy * dy + uz * dz)
        cone = align >= cos_cone

        vals = np.zeros(n_shells, dtype=np.float64)
        for s in range(n_shells):
            shell = cone & (k_mag >= edges[s]) & (k_mag < edges[s + 1]) & (k_mag > 0.0)
            if int(np.sum(shell)) < 3:
                vals[s] = vals[s - 1] if s > 0 else 1.0
                continue
            va, vb = fa[shell], fb[shell]
            num = float(np.sum((va * np.conj(vb)).real))
            den = math.sqrt(max(float(np.sum(np.abs(va) ** 2)) * float(np.sum(np.abs(vb) ** 2)), 0.0))
            vals[s] = num / den if den > 1e-12 else 0.0
        res_list.append(interpolate_fsc_resolution(centers, vals, threshold=0.143, pixel_size_a=pixel_size_a))

    r_min = float(min(res_list))
    r_max = float(max(res_list))
    sphericity = float(np.clip(r_min / max(r_max, 1e-6), 0.0, 1.0))
    return r_min, r_max, sphericity


def estimate_guinier_b_factor(
    volume: FloatArray,
    pixel_size_a: float,
    fsc_freqs: FloatArray,
    fsc_vals: FloatArray,
    low_res_a: float = 10.0,
) -> float:
    """Estimate global B-factor (A^2) from the Rosenthal-Henderson Guinier plot.

    Fits ``ln(|F(k)| / sqrt(C_ref(k))) = c - (B / 4) * k^2`` across valid
    shells between ``low_res_a`` and the FSC 0.143 limit.
    """
    n = volume.shape[0]
    f_vol = centered_fftn(volume)
    k_mag = _radial_freq_grid_3d(n, pixel_size_a)
    nyq = 0.5 / pixel_size_a
    edges = np.linspace(0.0, nyq, len(fsc_freqs) + 1)

    res_cut = interpolate_fsc_resolution(fsc_freqs, fsc_vals, threshold=0.143, pixel_size_a=pixel_size_a)
    k_hi = min(0.95 * nyq, 1.0 / max(res_cut, 2.0 * pixel_size_a))
    k_lo = max(fsc_freqs[0], 1.0 / max(low_res_a, 4.0 * pixel_size_a))

    xs: List[float] = []
    ys: List[float] = []
    for s, k_val in enumerate(fsc_freqs):
        if not (k_lo <= float(k_val) <= k_hi):
            continue
        f_s = float(fsc_vals[s])
        if f_s <= 0.143:
            continue
        shell = (k_mag >= edges[s]) & (k_mag < edges[s + 1])
        if not np.any(shell):
            continue
        amp = float(np.mean(np.abs(f_vol[shell])))
        c_ref = math.sqrt(max(2.0 * f_s / (1.0 + f_s), 1e-6))
        if amp <= 1e-12:
            continue
        xs.append(float(k_val) ** 2)
        ys.append(math.log(amp / c_ref))

    if len(xs) < 2:
        # Fallback fit across mid-to-high shells with non-zero amplitude
        xs, ys = [], []
        for s, k_val in enumerate(fsc_freqs):
            shell = (k_mag >= edges[s]) & (k_mag < edges[s + 1])
            if not np.any(shell):
                continue
            amp = float(np.mean(np.abs(f_vol[shell])))
            if amp > 1e-12 and float(k_val) >= 0.08:
                xs.append(float(k_val) ** 2)
                ys.append(math.log(amp))
    if len(xs) < 2:
        return 0.0

    x_arr = np.asarray(xs, dtype=np.float64)
    y_arr = np.asarray(ys, dtype=np.float64)
    slope, _intercept = np.polyfit(x_arr, y_arr, 1)
    # ln|F| = c - (B/4) * k^2  => sharpening B = 4 * slope (negative means dampen, positive sharpen)
    return float(np.clip(-4.0 * slope, -200.0, 200.0))


def compute_fsc_report(
    half_map_a: FloatArray,
    half_map_b: FloatArray,
    pixel_size_a: float,
    mask: Optional[FloatArray] = None,
) -> FSCReport:
    """Compute complete gold-standard FSC, Chen true-FSC, Guinier B, and cFSC report."""
    use_mask = mask if mask is not None else soft_spherical_mask(half_map_a.shape[0], 0.44, 2.5)
    freqs, fsc_raw = compute_fsc_curve(half_map_a, half_map_b, pixel_size_a)
    res_0143 = interpolate_fsc_resolution(freqs, fsc_raw, threshold=0.143, pixel_size_a=pixel_size_a)
    res_0500 = interpolate_fsc_resolution(freqs, fsc_raw, threshold=0.500, pixel_size_a=pixel_size_a)

    # Masked FSC
    _, fsc_masked = compute_fsc_curve(half_map_a * use_mask, half_map_b * use_mask, pixel_size_a)

    # Chen et al. (2013) high-resolution noise substitution beyond 0.8 * k_0.143
    k_rand = min(0.8 * (1.0 / max(res_0143, 2.0 * pixel_size_a)), 0.72 * (0.5 / pixel_size_a))
    rand_a = phase_randomize_beyond(half_map_a, pixel_size_a, k_rand, seed=101)
    rand_b = phase_randomize_beyond(half_map_b, pixel_size_a, k_rand, seed=202)
    _, fsc_rand = compute_fsc_curve(rand_a * use_mask, rand_b * use_mask, pixel_size_a)

    fsc_true = fsc_masked.copy()
    corr_band = freqs >= k_rand
    denom = np.maximum(1.0 - fsc_rand[corr_band], 1e-3)
    fsc_true[corr_band] = np.clip((fsc_masked[corr_band] - fsc_rand[corr_band]) / denom, -1.0, 1.0)
    res_true = interpolate_fsc_resolution(freqs, fsc_true, threshold=0.143, pixel_size_a=pixel_size_a)

    consensus = 0.5 * (half_map_a + half_map_b)
    b_est = estimate_guinier_b_factor(consensus, pixel_size_a, freqs, fsc_true)
    cfsc_min, cfsc_max, sphericity = compute_directional_fsc(half_map_a, half_map_b, pixel_size_a)

    return FSCReport(
        frequencies_inv_a=freqs,
        fsc_raw=fsc_raw,
        fsc_masked=fsc_masked,
        fsc_randomized=fsc_rand,
        fsc_true=fsc_true,
        res_0143_a=res_0143,
        res_0500_a=res_0500,
        res_true_0143_a=res_true,
        guinier_b_a2=b_est,
        cfsc_min_a=cfsc_min,
        cfsc_max_a=cfsc_max,
        sphericity_ratio=sphericity,
        mask_randomized_from_inv_a=float(k_rand),
    )


def sharpen_map_guinier(
    volume: FloatArray,
    pixel_size_a: float,
    fsc: FSCReport,
    b_sharpen_a2: Optional[float] = None,
) -> FloatArray:
    """Apply Rosenthal-Henderson inverse B-factor sharpening with FSC figure-of-merit."""
    n = volume.shape[0]
    f_vol = centered_fftn(volume)
    k_mag = _radial_freq_grid_3d(n, pixel_size_a)
    b_use = float(np.clip(fsc.guinier_b_a2 if b_sharpen_a2 is None else b_sharpen_a2, 0.0, 120.0))

    # Interpolate C_ref(k) = sqrt(2 * FSC / (1 + FSC))
    fsc_pos = np.clip(fsc.fsc_true, 0.0, 1.0)
    c_ref_1d = np.sqrt(2.0 * fsc_pos / (1.0 + fsc_pos))
    c_ref_3d = np.interp(k_mag, fsc.frequencies_inv_a, c_ref_1d, left=1.0, right=0.0)
    # Apply gentle exponential boost capped to avoid extreme Nyquist noise amplification
    boost = np.exp(np.minimum(0.25 * b_use * (k_mag * k_mag), 2.2))
    return centered_ifftn(f_vol * c_ref_3d * boost)


def compute_local_resolution(
    half_map_a: FloatArray,
    half_map_b: FloatArray,
    pixel_size_a: float,
    mask: Optional[FloatArray] = None,
    window_size: int = 12,
    stride: int = 4,
) -> LocalResolutionReport:
    """Estimate a 3D local resolution map via sliding-window half-map FSC."""
    n = half_map_a.shape[0]
    win = min(window_size, max(8, n // 2))
    if win % 2 == 1:
        win += 1
    half_w = win // 2
    use_mask = mask if mask is not None else soft_spherical_mask(n, 0.44, 2.0)
    hann1 = np.hanning(win)
    win3d = hann1[:, None, None] * hann1[None, :, None] * hann1[None, None, :]

    res_map = np.full((n, n, n), np.nan, dtype=np.float64)
    vals: List[float] = []
    step = max(2, stride)
    for cz in range(half_w, n - half_w + 1, step):
        for cy in range(half_w, n - half_w + 1, step):
            for cx in range(half_w, n - half_w + 1, step):
                if float(use_mask[cz, cy, cx]) < 0.35:
                    continue
                sub_a = half_map_a[
                    cz - half_w:cz + half_w, cy - half_w:cy + half_w, cx - half_w:cx + half_w
                ] * win3d
                sub_b = half_map_b[
                    cz - half_w:cz + half_w, cy - half_w:cy + half_w, cx - half_w:cx + half_w
                ] * win3d
                freqs, fsc = compute_fsc_curve(sub_a, sub_b, pixel_size_a, n_shells=max(4, win // 2))
                r_loc = interpolate_fsc_resolution(freqs, fsc, threshold=0.143, pixel_size_a=pixel_size_a)
                vals.append(r_loc)
                z1 = min(n, cz + step)
                y1 = min(n, cy + step)
                x1 = min(n, cx + step)
                res_map[cz:z1, cy:y1, cx:x1] = r_loc

    if not vals:
        fallback = 2.0 * pixel_size_a
        return LocalResolutionReport(res_map, fallback, fallback, fallback, 0)
    arr = np.asarray(vals, dtype=np.float64)
    return LocalResolutionReport(
        resolution_map_a=res_map,
        p10_a=float(np.percentile(arr, 10)),
        median_a=float(np.median(arr)),
        p90_a=float(np.percentile(arr, 90)),
        valid_voxel_count=len(vals),
    )


def compute_atom_resolvability(
    volume: FloatArray,
    structure: AtomicStructure,
    pixel_size_a: float,
    max_radius_a: float = 2.0,
) -> FloatArray:
    """Compute a Q-score-inspired local radial density resolvability per atom.

    Evaluates Pearson correlation between radial map values around each atom
    and an ideal reference Gaussian falloff ``exp(-r^2 / (2 * 0.6^2))`` in
    ``[-1, 1]``.
    """
    n = volume.shape[0]
    c = float(n // 2)
    offsets = np.linspace(-max_radius_a, max_radius_a, 5)
    dz, dy, dx = np.meshgrid(offsets, offsets, offsets, indexing="ij")
    rr2 = dx * dx + dy * dy + dz * dz
    sigma_ref = max(0.65, 0.70 * pixel_size_a)
    ref_g = np.exp(-rr2 / (2.0 * (sigma_ref**2))).ravel()
    ref_z = ref_g - float(np.mean(ref_g))
    ref_norm = max(float(np.linalg.norm(ref_z)), 1e-12)

    from scipy.ndimage import map_coordinates

    scores = np.zeros(structure.n_atoms, dtype=np.float64)
    for i, atom in enumerate(structure.atoms):
        ax, ay, az = atom.coords
        gx = (ax + dx.ravel()) / pixel_size_a + c
        gy = (ay + dy.ravel()) / pixel_size_a + c
        gz = (az + dz.ravel()) / pixel_size_a + c
        vals = map_coordinates(volume, [gz, gy, gx], order=1, mode="constant", cval=0.0)
        vz = vals - float(np.mean(vals))
        denom = float(np.linalg.norm(vz)) * ref_norm
        scores[i] = float(np.dot(vz, ref_z) / denom) if denom > 1e-12 else 0.0
    return scores
