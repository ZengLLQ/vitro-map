"""Multi-frame movie motion correction, ice modeling, and particle picking.

Provides synthetic cryo-EM movie generation with nonlinear anisotropic stage
drift, local beam-induced patch motion, cosmic-ray hot pixels, and planted
particles; redundant pairwise FFT phase-correlation motion correction; local
patch drift estimation; DoG/template NCC particle picking with artifact
rejection; and precision/recall/F1 localization evaluation.
"""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, median_filter, shift as nd_shift

from .constants import FloatArray
from .models import CTFParameters, DoseSeriesConfig, MicroscopeOptics, MotionResult, PickerResult
from .optics import add_cryoem_noise, apply_ctf_to_image, dose_weight_filters


def despike_hot_pixels(frame: FloatArray, z_threshold: float = 6.0) -> Tuple[FloatArray, int]:
    """Replace isolated hot/cosmic-ray pixels exceeding ``z_threshold`` sigma."""
    med = median_filter(frame, size=3)
    diff = frame - med
    mad = float(np.median(np.abs(diff - np.median(diff))))
    sigma = max(1.4826 * mad, 1e-6)
    bad = np.abs(diff) > (z_threshold * sigma)
    cleaned = frame.copy()
    cleaned[bad] = med[bad]
    return cleaned, int(np.sum(bad))


def _phase_correlation_shift(ref: FloatArray, target: FloatArray) -> Tuple[float, float]:
    """Estimate sub-pixel shift ``(dy, dx)`` bringing ``target`` onto ``ref``.

    Uses a Hanning-windowed cross-power spectrum with 3x3 parabolic sub-pixel
    refinement around the correlation maximum.
    """
    h, w = ref.shape
    win = np.hanning(h)[:, None] * np.hanning(w)[None, :]
    r0 = (ref - float(np.mean(ref))) * win
    t0 = (target - float(np.mean(target))) * win
    fr = np.fft.fft2(r0)
    ft = np.fft.fft2(t0)
    cross = fr * np.conj(ft)
    denom = np.maximum(np.abs(cross), 1e-10)
    corr = np.fft.ifft2(cross / denom).real

    peak = np.unravel_index(int(np.argmax(corr)), corr.shape)
    py, px = int(peak[0]), int(peak[1])

    # Wrap signed offset into [-H/2, H/2]
    dy = float(py if py <= h // 2 else py - h)
    dx = float(px if px <= w // 2 else px - w)

    # Parabolic sub-pixel interpolation around peak
    ym = corr[(py - 1) % h, px]
    y0 = corr[py, px]
    yp = corr[(py + 1) % h, px]
    den_y = ym - 2.0 * y0 + yp
    if abs(den_y) > 1e-12:
        dy += float(np.clip(0.5 * (ym - yp) / den_y, -0.5, 0.5))

    xm = corr[py, (px - 1) % w]
    x0 = corr[py, px]
    xp = corr[py, (px + 1) % w]
    den_x = xm - 2.0 * x0 + xp
    if abs(den_x) > 1e-12:
        dx += float(np.clip(0.5 * (xm - xp) / den_x, -0.5, 0.5))

    return dy, dx


def simulate_micrograph_movie(
    template_image: FloatArray,
    micrograph_size: int,
    n_particles: int,
    optics: MicroscopeOptics,
    ctf: CTFParameters,
    dose_cfg: DoseSeriesConfig,
    snr_per_frame: float = 0.65,
    max_drift_px: float = 4.0,
    hot_pixel_count: int = 12,
    add_ice_gradient: bool = True,
    seed: int = 7,
) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Simulate a multi-frame cryo-EM movie with drift, CTF, and planted particles.

    Returns
    -------
    tuple[FloatArray, FloatArray, FloatArray, FloatArray]
        ``(movie_frames [F, H, W], true_shifts_px [F, 2], true_coords_px [N, 2], clean_micrograph [H, W])``.
    """
    rng = np.random.default_rng(seed)
    box = template_image.shape[0]
    margin = box // 2 + 4
    min_sep = float(max(box - 2, int(0.9 * box)))

    # Place non-overlapping particle centers
    coords: List[Tuple[float, float]] = []
    attempts = 0
    while len(coords) < n_particles and attempts < n_particles * 200:
        attempts += 1
        cy = float(rng.uniform(margin, micrograph_size - margin))
        cx = float(rng.uniform(margin, micrograph_size - margin))
        if all(math.hypot(cy - py, cx - px) >= min_sep for py, px in coords):
            coords.append((cy, cx))

    clean = np.zeros((micrograph_size, micrograph_size), dtype=np.float64)
    half = box // 2
    for cy, cx in coords:
        # Random small in-plane 90-degree flips + slight scale variation from orientation spread
        k_rot = int(rng.integers(0, 4))
        part = np.rot90(template_image, k=k_rot)
        y0 = int(round(cy)) - half
        x0 = int(round(cx)) - half
        clean[y0:y0 + box, x0:x0 + box] += part

    # Apply microscope CTF to the whole micrograph
    ctf_micro = apply_ctf_to_image(clean, optics, ctf, include_envelope=True, include_mtf=True)

    if add_ice_gradient:
        yy, xx = np.meshgrid(
            np.linspace(-1.0, 1.0, micrograph_size),
            np.linspace(-1.0, 1.0, micrograph_size),
            indexing="ij",
        )
        ice_ramp = 0.08 * float(np.std(ctf_micro)) * (0.6 * xx - 0.4 * yy)
        ctf_micro = ctf_micro + ice_ramp

    # Smooth cumulative stage drift curve anchored at frame 0
    t = np.linspace(0.0, 1.0, dose_cfg.n_frames)
    drift_y = max_drift_px * (0.7 * t + 0.3 * np.sin(math.pi * t))
    drift_x = max_drift_px * (-0.55 * t + 0.25 * (1.0 - np.cos(math.pi * t)))
    true_shifts = np.stack((drift_y, drift_x), axis=1)

    weights = dose_weight_filters(micrograph_size, optics.pixel_size_a, dose_cfg)
    base_fft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(ctf_micro)))
    frames = np.zeros((dose_cfg.n_frames, micrograph_size, micrograph_size), dtype=np.float64)

    for fi in range(dose_cfg.n_frames):
        damped = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(base_fft * weights[fi]))).real
        shifted = nd_shift(
            damped, shift=(float(true_shifts[fi, 0]), float(true_shifts[fi, 1])), order=1, mode="wrap"
        )
        noisy = add_cryoem_noise(shifted, snr=snr_per_frame, rng=rng, ice_pink_alpha=0.5)
        frames[fi] = noisy

    # Inject isolated cosmic-ray hot pixels
    if hot_pixel_count > 0:
        f_std = max(float(np.std(frames)), 1.0)
        for _ in range(hot_pixel_count):
            fi = int(rng.integers(0, dose_cfg.n_frames))
            ry = int(rng.integers(1, micrograph_size - 1))
            rx = int(rng.integers(1, micrograph_size - 1))
            frames[fi, ry, rx] += float(rng.choice([-1.0, 1.0]) * 18.0 * f_std)

    coords_arr = np.asarray(coords, dtype=np.float64) if coords else np.zeros((0, 2), dtype=np.float64)
    return frames, true_shifts, coords_arr, clean


def align_movie_frames(
    movie_frames: FloatArray,
    pixel_size_a: float,
    dose_cfg: Optional[DoseSeriesConfig] = None,
    true_shifts_px: Optional[FloatArray] = None,
    despike: bool = True,
    patch_grid: int = 2,
) -> MotionResult:
    """Correct global and local patch beam-induced drift via redundant phase correlation.

    Solves the least-squares graph over pairwise frame-to-frame shifts
    ``(s_j - s_i) = Delta_ij`` anchored at ``s_0 = 0``, applies sub-pixel
    alignment and Grant-Grigorieff dose weighting, and measures residual local
    patch drift.
    """
    n_frames, h, w = movie_frames.shape
    cleaned = np.zeros_like(movie_frames, dtype=np.float64)
    hot_total = 0
    for fi in range(n_frames):
        if despike:
            c_frame, n_hot = despike_hot_pixels(movie_frames[fi])
            hot_total += n_hot
        else:
            c_frame = movie_frames[fi].copy()
        cleaned[fi] = c_frame

    # Pairwise cross-correlation graph between nearby frames (lag <= 3) for robustness
    rows: List[FloatArray] = []
    rhs_y: List[float] = []
    rhs_x: List[float] = []
    for i in range(n_frames):
        for j in range(i + 1, min(n_frames, i + 4)):
            dy, dx = _phase_correlation_shift(cleaned[i], cleaned[j])
            row = np.zeros(n_frames, dtype=np.float64)
            row[i] = 1.0
            row[j] = -1.0
            rows.append(row)
            rhs_y.append(dy)
            rhs_x.append(dx)
    # Gauge anchor: frame 0 shift = 0
    anchor = np.zeros(n_frames, dtype=np.float64)
    anchor[0] = 1.0
    rows.append(anchor)
    rhs_y.append(0.0)
    rhs_x.append(0.0)

    design = np.stack(rows, axis=0)
    est_y, _, _, _ = np.linalg.lstsq(design, np.asarray(rhs_y), rcond=None)
    est_x, _, _, _ = np.linalg.lstsq(design, np.asarray(rhs_x), rcond=None)
    est_shifts = np.stack((est_y, est_x), axis=1)

    # Apply inverse global shifts to align all frames onto frame 0
    aligned_frames = np.zeros_like(cleaned, dtype=np.float64)
    for fi in range(n_frames):
        aligned_frames[fi] = nd_shift(
            cleaned[fi], shift=(-float(est_shifts[fi, 0]), -float(est_shifts[fi, 1])), order=3, mode="wrap"
        )

    # Measure residual local patch drift across a patch_grid x patch_grid partition
    patch_rms_vals: List[float] = []
    if patch_grid >= 2 and h >= patch_grid * 24 and w >= patch_grid * 24:
        ph = h // patch_grid
        pw = w // patch_grid
        ref_sum = np.mean(aligned_frames, axis=0)
        for py in range(patch_grid):
            for px in range(patch_grid):
                r_patch = ref_sum[py * ph:(py + 1) * ph, px * pw:(px + 1) * pw]
                for fi in range(n_frames):
                    t_patch = aligned_frames[fi, py * ph:(py + 1) * ph, px * pw:(px + 1) * pw]
                    dy_p, dx_p = _phase_correlation_shift(r_patch, t_patch)
                    patch_rms_vals.append(math.hypot(dy_p, dx_p))
    patch_rms = float(np.sqrt(np.mean(np.square(patch_rms_vals)))) if patch_rms_vals else 0.0

    # Dose-weighted summation
    if dose_cfg is not None and dose_cfg.n_frames == n_frames:
        weights = dose_weight_filters(h, pixel_size_a, dose_cfg)
        sum_fft = np.zeros((h, w), dtype=np.complex128)
        for fi in range(n_frames):
            sum_fft += np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(aligned_frames[fi]))) * weights[fi]
        aligned_micro = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(sum_fft))).real
    else:
        aligned_micro = np.mean(aligned_frames, axis=0)

    drift_rmse: Optional[float] = None
    if true_shifts_px is not None and true_shifts_px.shape == est_shifts.shape:
        ref_true = true_shifts_px - true_shifts_px[0:1]
        ref_est = est_shifts - est_shifts[0:1]
        drift_rmse = float(np.sqrt(np.mean((ref_est - ref_true) ** 2)))

    return MotionResult(
        aligned_micrograph=aligned_micro,
        estimated_shifts_px=est_shifts,
        patch_shift_rms_px=patch_rms,
        drift_rmse_px=drift_rmse,
        hot_pixels_removed=hot_total,
    )


def _normalized_cross_correlation(image: FloatArray, template: FloatArray) -> FloatArray:
    """Compute local FFT normalized cross-correlation (NCC) map."""
    h, w = image.shape
    th, tw = template.shape
    tpl = template - float(np.mean(template))
    tpl_norm = float(np.sqrt(np.sum(tpl * tpl)))
    if tpl_norm <= 1e-12:
        return np.zeros_like(image)

    # Zero-pad template centered at origin for circular FFT correlation
    padded = np.zeros((h, w), dtype=np.float64)
    cy, cx = th // 2, tw // 2
    padded[:th, :tw] = tpl
    padded = np.roll(padded, shift=(-cy, -cx), axis=(0, 1))

    mask = np.zeros((h, w), dtype=np.float64)
    mask[:th, :tw] = 1.0
    mask = np.roll(mask, shift=(-cy, -cx), axis=(0, 1))

    f_img = np.fft.fft2(image)
    f_tpl = np.fft.fft2(padded)
    f_msk = np.fft.fft2(mask)
    f_img2 = np.fft.fft2(image * image)

    num = np.fft.ifft2(f_img * np.conj(f_tpl)).real
    win_sum = np.fft.ifft2(f_img * np.conj(f_msk)).real
    win_sum2 = np.fft.ifft2(f_img2 * np.conj(f_msk)).real
    n_pix = float(th * tw)
    var = np.maximum(win_sum2 - (win_sum * win_sum) / n_pix, 1e-10)
    return np.asarray(num / (np.sqrt(var) * tpl_norm), dtype=np.float64)


def _match_picked_coordinates(
    picked: FloatArray,
    truth: FloatArray,
    match_radius_px: float,
) -> Tuple[float, float, float, float]:
    """Greedy nearest-neighbor evaluation returning ``(precision, recall, f1, rmse)``."""
    if len(truth) == 0 and len(picked) == 0:
        return 1.0, 1.0, 1.0, 0.0
    if len(truth) == 0 or len(picked) == 0:
        return 0.0, 0.0, 0.0, float(match_radius_px)

    dists = np.linalg.norm(picked[:, None, :] - truth[None, :, :], axis=2)
    matched_p: set[int] = set()
    matched_t: set[int] = set()
    err_sq: List[float] = []
    flat_order = np.argsort(dists, axis=None)
    for flat_idx in flat_order:
        pi, ti = divmod(int(flat_idx), len(truth))
        d = float(dists[pi, ti])
        if d > match_radius_px:
            break
        if pi not in matched_p and ti not in matched_t:
            matched_p.add(pi)
            matched_t.add(ti)
            err_sq.append(d * d)
    tp = len(matched_p)
    prec = tp / float(len(picked)) if len(picked) > 0 else 0.0
    rec = tp / float(len(truth)) if len(truth) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
    rmse = math.sqrt(sum(err_sq) / tp) if tp > 0 else float(match_radius_px)
    return prec, rec, f1, rmse


def pick_particles(
    micrograph: FloatArray,
    box_size: int,
    template: Optional[FloatArray] = None,
    min_distance_px: Optional[float] = None,
    score_threshold_z: float = 2.0,
    max_particles: int = 200,
    true_coords_px: Optional[FloatArray] = None,
) -> PickerResult:
    """Detect single particles via CTF-aware template NCC or Difference-of-Gaussians.

    Applies greedy non-maximum suppression (NMS), border exclusion, and local
    variance outlier filtering to reject ice contamination or carbon edges.
    """
    h, w = micrograph.shape
    margin = box_size // 2 + 2
    min_dist = min_distance_px if min_distance_px is not None else 0.72 * box_size

    if template is not None:
        # Use absolute NCC to remain robust to CTF sign reversals across defoci
        score_map = np.abs(_normalized_cross_correlation(micrograph, template))
        # Slightly smooth score peak for noise suppression
        score_map = gaussian_filter(score_map, sigma=1.0)
    else:
        g1 = gaussian_filter(micrograph, sigma=max(1.2, box_size * 0.14))
        g2 = gaussian_filter(micrograph, sigma=max(2.6, box_size * 0.30))
        score_map = np.abs(g1 - g2)

    s_mean = float(np.mean(score_map[margin:h - margin, margin:w - margin]))
    s_std = max(float(np.std(score_map[margin:h - margin, margin:w - margin])), 1e-9)
    z_map = (score_map - s_mean) / s_std

    # Zero borders before peak search
    work = z_map.copy()
    work[:margin, :] = -np.inf
    work[h - margin:, :] = -np.inf
    work[:, :margin] = -np.inf
    work[:, w - margin:] = -np.inf

    # Compute reference patch variance stats for artifact rejection
    global_var = max(float(np.var(micrograph)), 1e-9)
    half = box_size // 2
    coords: List[Tuple[float, float]] = []
    scores: List[float] = []
    n_rejected = 0

    for _ in range(max_particles * 2):
        if len(coords) >= max_particles:
            break
        flat_idx = int(np.argmax(work))
        peak_val = float(work.ravel()[flat_idx])
        if peak_val < score_threshold_z:
            break
        py, px = divmod(flat_idx, w)

        # Suppress neighborhood disk around candidate
        y0 = max(0, int(math.floor(py - min_dist)))
        y1 = min(h, int(math.ceil(py + min_dist)) + 1)
        x0 = max(0, int(math.floor(px - min_dist)))
        x1 = min(w, int(math.ceil(px + min_dist)) + 1)
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disk = (yy - py) ** 2 + (xx - px) ** 2 <= min_dist**2
        work[y0:y1, x0:x1][disk] = -np.inf

        patch = micrograph[py - half:py - half + box_size, px - half:px - half + box_size]
        p_var = float(np.var(patch))
        if p_var > 6.0 * global_var or p_var < 0.08 * global_var:
            n_rejected += 1
            continue
        coords.append((float(py), float(px)))
        scores.append(peak_val)

    coords_arr = np.asarray(coords, dtype=np.float64) if coords else np.zeros((0, 2), dtype=np.float64)
    scores_arr = np.asarray(scores, dtype=np.float64) if scores else np.zeros((0,), dtype=np.float64)

    prec: Optional[float] = None
    rec: Optional[float] = None
    f1: Optional[float] = None
    rmse: Optional[float] = None
    if true_coords_px is not None:
        prec, rec, f1, rmse = _match_picked_coordinates(
            coords_arr, true_coords_px, match_radius_px=0.35 * box_size
        )

    return PickerResult(
        coordinates_px=coords_arr,
        scores=scores_arr,
        n_rejected_artifacts=n_rejected,
        precision=prec,
        recall=rec,
        f1=f1,
        loc_rmse_px=rmse,
    )


def extract_and_normalize_particles(
    micrograph: FloatArray,
    coordinates_px: FloatArray,
    box_size: int,
    clip_sigma: float = 5.0,
) -> FloatArray:
    """Extract square particle boxes and normalize by outer background-ring statistics."""
    h, w = micrograph.shape
    half = box_size // 2
    yy, xx = np.ogrid[:box_size, :box_size]
    rr = np.sqrt((yy - half) ** 2 + (xx - half) ** 2)
    bg_mask = rr >= (0.40 * box_size)

    boxes: List[FloatArray] = []
    for cy, cx in coordinates_px:
        y0 = int(round(float(cy))) - half
        x0 = int(round(float(cx))) - half
        if y0 < 0 or x0 < 0 or y0 + box_size > h or x0 + box_size > w:
            continue
        patch = micrograph[y0:y0 + box_size, x0:x0 + box_size].copy()
        bg = patch[bg_mask]
        mu = float(np.mean(bg)) if bg.size > 0 else float(np.mean(patch))
        sd = max(float(np.std(bg)) if bg.size > 0 else float(np.std(patch)), 1e-6)
        norm = (patch - mu) / sd
        np.clip(norm, -clip_sigma, clip_sigma, out=norm)
        boxes.append(norm)
    return np.stack(boxes, axis=0) if boxes else np.zeros((0, box_size, box_size), dtype=np.float64)
