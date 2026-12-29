"""Wave-optics CTF aberration physics, dose weighting, and Thon-ring fitting.

Implements the relativistic Contrast Transfer Function (CTF) with astigmatism,
spatial/temporal coherence envelopes, Grant & Grigorieff (2015) radiation-damage
exposure weighting, CMOS/DED detector MTF modulation, shot/ice noise synthesis,
phase-flipping, Wiener deconvolution, and bounded least-squares CTF estimation.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from .constants import (
    DOSE_WEIGHT_A,
    DOSE_WEIGHT_B,
    DOSE_WEIGHT_C,
    FloatArray,
)
from .models import CTFFitResult, CTFParameters, DoseSeriesConfig, MicroscopeOptics


def frequency_grid_2d(
    box_size: int, pixel_size_a: float
) -> Tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return centered 2D spatial-frequency grids ``(kx, ky, k_mag, theta)``."""
    freqs = np.fft.fftshift(np.fft.fftfreq(box_size, d=pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky)
    theta = np.arctan2(ky, kx)
    return kx, ky, k_mag, theta


def evaluate_ctf_2d(
    box_size: int,
    optics: MicroscopeOptics,
    ctf: CTFParameters,
    include_envelope: bool = True,
    include_mtf: bool = False,
) -> FloatArray:
    """Evaluate the 2D astigmatic Contrast Transfer Function on a centered FFT grid.

    Follows the standard cryo-EM phase-aberration sign convention (underfocus > 0):

    ``chi(k) = pi * lambda * df(theta) * k^2 - 0.5 * pi * Cs * lambda^3 * k^4 - phi_shift``
    ``CTF(k) = -(sqrt(1 - Q0^2) * sin(chi) + Q0 * cos(chi)) * E_env(k)``
    """
    _kx, _ky, k_mag, theta = frequency_grid_2d(box_size, optics.pixel_size_a)
    k2 = k_mag * k_mag
    lam = optics.wavelength_a
    df_mean = 0.5 * (ctf.defocus_u_a + ctf.defocus_v_a)
    df_diff = 0.5 * (ctf.defocus_u_a - ctf.defocus_v_a)
    df_theta = df_mean + df_diff * np.cos(2.0 * (theta - ctf.astigmatism_angle_rad))

    chi = (
        math.pi * lam * df_theta * k2
        - 0.5 * math.pi * optics.cs_a * (lam**3) * (k2 * k2)
        - ctf.phase_shift_rad
    )
    q0 = optics.amplitude_contrast
    ctf_arr = -(math.sqrt(max(0.0, 1.0 - q0 * q0)) * np.sin(chi) + q0 * np.cos(chi))

    if include_envelope:
        env = np.exp(-0.25 * ctf.b_envelope_a2 * k2)
        # Spatial coherence envelope driven by beam convergence semi-angle alpha_i
        alpha_i = optics.convergence_mrad * 1e-3
        if alpha_i > 0.0:
            grad_chi = lam * df_theta * k_mag - optics.cs_a * (lam**3) * (k2 * k_mag)
            env *= np.exp(-((math.pi * alpha_i * grad_chi) ** 2))
        # Temporal coherence envelope from energy spread delta_E / E
        if optics.energy_spread_ev > 0.0 and optics.cc_mm > 0.0:
            cc_a = optics.cc_mm * 1e7
            delta_z = cc_a * (optics.energy_spread_ev / (optics.voltage_kv * 1000.0))
            env *= np.exp(-0.5 * (math.pi * lam * delta_z * k2) ** 2)
        ctf_arr = ctf_arr * env

    if include_mtf:
        ctf_arr = ctf_arr * detector_mtf(k_mag, optics.nyquist_inv_a, optics.mtf_nyquist)
    return ctf_arr


def detector_mtf(k_mag: FloatArray, nyquist_inv_a: float, mtf_nyquist: float = 0.55) -> FloatArray:
    """Evaluate a smooth sinc-Gaussian camera Modulation Transfer Function (MTF)."""
    ratio = np.clip(k_mag / max(nyquist_inv_a, 1e-9), 0.0, 2.0)
    mtf = np.sinc(0.5 * ratio) * np.exp(-ratio * ratio * max(0.0, -math.log(max(mtf_nyquist, 0.05)) - 0.1))
    return np.asarray(np.clip(mtf, 0.01, 1.0), dtype=np.float64)


def grant_grigorieff_critical_dose(freq_inv_a: FloatArray) -> FloatArray:
    """Compute critical electron exposure ``N_e(k)`` (e-/A^2) per Grant & Grigorieff (2015)."""
    k_safe = np.maximum(np.asarray(freq_inv_a, dtype=np.float64), 1e-4)
    return np.asarray(DOSE_WEIGHT_A * (k_safe**DOSE_WEIGHT_B) + DOSE_WEIGHT_C, dtype=np.float64)


def dose_weight_filters(
    box_size: int,
    pixel_size_a: float,
    dose_cfg: DoseSeriesConfig,
) -> FloatArray:
    """Compute normalized per-frame radiation-damage frequency filters ``(F, H, W)``.

    Follows ``q_n(k) = exp(-D_n / (2 * N_e(k)))`` normalized so that frame
    weights satisfy ``sqrt(sum_n q_n(k)^2) = 1`` at every spatial frequency.
    """
    _kx, _ky, k_mag, _theta = frequency_grid_2d(box_size, pixel_size_a)
    n_e = grant_grigorieff_critical_dose(k_mag)
    doses = dose_cfg.cumulative_doses()
    raw = np.stack([np.exp(-0.5 * d / n_e) for d in doses], axis=0)
    denom = np.sqrt(np.maximum(np.sum(raw * raw, axis=0), 1e-12))
    return np.asarray(raw / denom[None, :, :], dtype=np.float64)


def apply_ctf_to_image(
    image: FloatArray,
    optics: MicroscopeOptics,
    ctf: CTFParameters,
    include_envelope: bool = True,
    include_mtf: bool = False,
) -> FloatArray:
    """Convolve a 2D projection image with the microscope CTF via centered FFT."""
    ctf_grid = evaluate_ctf_2d(
        image.shape[0], optics, ctf, include_envelope=include_envelope, include_mtf=include_mtf
    )
    fft_img = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image)))
    convolved = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(fft_img * ctf_grid))).real
    return convolved


def phase_flip_image(image: FloatArray, optics: MicroscopeOptics, ctf: CTFParameters) -> FloatArray:
    """Correct CTF phase reversals by multiplying Fourier modes by ``sign(CTF)``."""
    ctf_grid = evaluate_ctf_2d(image.shape[0], optics, ctf, include_envelope=False)
    sign_grid = np.where(ctf_grid >= 0.0, 1.0, -1.0)
    fft_img = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image)))
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(fft_img * sign_grid))).real


def wiener_filter_image(
    image: FloatArray,
    optics: MicroscopeOptics,
    ctf: CTFParameters,
    snr: float = 1.0,
) -> FloatArray:
    """Restore a CTF-modulated image via regularized Wiener deconvolution."""
    if snr <= 0.0:
        raise ValueError(f"snr must be positive, got {snr}.")
    ctf_grid = evaluate_ctf_2d(image.shape[0], optics, ctf, include_envelope=True)
    reg = 1.0 / snr
    w_filt = ctf_grid / (ctf_grid * ctf_grid + reg)
    fft_img = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image)))
    return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(fft_img * w_filt))).real


def add_cryoem_noise(
    clean_image: FloatArray,
    snr: float,
    rng: np.random.Generator,
    ice_pink_alpha: float = 0.65,
    poisson_electrons_per_px: Optional[float] = None,
) -> FloatArray:
    """Add colored amorphous-ice background noise and optional Poisson shot noise."""
    sig_std = float(np.std(clean_image))
    if sig_std <= 1e-12:
        sig_std = 1.0
    noise_std = sig_std / math.sqrt(max(snr, 1e-4))

    white = rng.normal(0.0, 1.0, size=clean_image.shape)
    if ice_pink_alpha > 0.0:
        n = clean_image.shape[0]
        freqs = np.fft.fftshift(np.fft.fftfreq(n))
        ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
        k_r = np.sqrt(kx * kx + ky * ky)
        shape_filt = 1.0 / np.maximum(k_r, 0.03) ** (0.5 * ice_pink_alpha)
        f_noise = np.fft.fftshift(np.fft.fft2(white)) * shape_filt
        colored = np.fft.ifft2(np.fft.ifftshift(f_noise)).real
        colored = (colored - np.mean(colored)) / max(float(np.std(colored)), 1e-12)
        noise = 0.6 * white + 0.8 * colored
        noise = noise / max(float(np.std(noise)), 1e-12)
    else:
        noise = white

    noisy = clean_image + noise_std * noise
    if poisson_electrons_per_px is not None and poisson_electrons_per_px > 0.0:
        base = float(poisson_electrons_per_px)
        scaled = np.maximum(base + noisy * math.sqrt(base) * 0.25, 0.1)
        shot = rng.poisson(scaled).astype(np.float64) - base
        noisy = noisy + 0.15 * noise_std * (shot / max(float(np.std(shot)), 1e-12))
    return noisy


def compute_power_spectrum(image: FloatArray, apply_window: bool = True) -> FloatArray:
    """Compute centered 2D power spectrum (periodogram) of an image or micrograph."""
    arr = np.asarray(image, dtype=np.float64) - float(np.mean(image))
    if apply_window:
        wy = np.hanning(arr.shape[0])
        wx = np.hanning(arr.shape[1])
        arr = arr * (wy[:, None] * wx[None, :])
    fft = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(arr)))
    return (fft.real * fft.real + fft.imag * fft.imag) / float(arr.size)


def radial_profile(
    array_2d: FloatArray,
    pixel_size_a: float,
    n_bins: Optional[int] = None,
) -> Tuple[FloatArray, FloatArray]:
    """Compute radially averaged 1D profile vs spatial frequency (A^-1)."""
    n = array_2d.shape[0]
    if n_bins is None:
        n_bins = n // 2
    _kx, _ky, k_mag, _theta = frequency_grid_2d(n, pixel_size_a)
    nyq = 0.5 / pixel_size_a
    edges = np.linspace(0.0, nyq, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    prof = np.zeros(n_bins, dtype=np.float64)
    for b in range(n_bins):
        mask = (k_mag >= edges[b]) & (k_mag < edges[b + 1])
        if np.any(mask):
            prof[b] = float(np.mean(array_2d[mask]))
    return centers, prof


def _background_subtract_log_ps(power_2d: FloatArray) -> FloatArray:
    """Isolate oscillatory Thon rings by subtracting a smooth Gaussian baseline."""
    log_ps = np.log(np.maximum(power_2d, 1e-12))
    baseline = gaussian_filter(log_ps, sigma=max(2.0, power_2d.shape[0] / 14.0))
    return np.asarray(log_ps - baseline, dtype=np.float64)


def _pearson_corr(a: FloatArray, b: FloatArray) -> float:
    a0 = a - float(np.mean(a))
    b0 = b - float(np.mean(b))
    denom = float(np.sqrt(np.sum(a0 * a0) * np.sum(b0 * b0)))
    if denom <= 1e-12:
        return 0.0
    return float(np.sum(a0 * b0) / denom)


def estimate_ctf_astigmatic(
    power_spectrum: FloatArray,
    optics: MicroscopeOptics,
    defocus_min_a: float = 4000.0,
    defocus_max_a: float = 35000.0,
    n_defocus_steps: int = 36,
    n_astig_steps: int = 5,
    n_angle_steps: int = 6,
    min_freq_inv_a: float = 0.03,
    max_freq_fraction: float = 0.90,
) -> CTFFitResult:
    """Estimate astigmatic CTF parameters from a 2D micrograph power spectrum.

    Performs a two-stage search:
    1. Coarse grid search over ``(defocus_mean, astigmatism, angle)`` maximizing
       band-limited Pearson correlation between background-subtracted log power
       and ``CTF^2``.
    2. Bounded trust-region reflective (``trf``) nonlinear least-squares
       refinement of ``(defocus_u, defocus_v, angle, b_envelope)``.
    """
    n = power_spectrum.shape[0]
    _kx, _ky, k_mag, _theta = frequency_grid_2d(n, optics.pixel_size_a)
    nyq = optics.nyquist_inv_a
    band = (k_mag >= min_freq_inv_a) & (k_mag <= max_freq_fraction * nyq)
    if int(np.sum(band)) < 16:
        raise ValueError("Frequency band too narrow for CTF estimation.")

    obs_raw = _background_subtract_log_ps(power_spectrum)
    obs = obs_raw[band]
    obs_z = (obs - float(np.mean(obs))) / max(float(np.std(obs)), 1e-12)

    df_grid = np.linspace(defocus_min_a, defocus_max_a, n_defocus_steps)
    astig_grid = np.linspace(0.0, min(6000.0, 0.35 * (defocus_max_a - defocus_min_a)), n_astig_steps)
    angle_grid = np.linspace(0.0, math.pi, n_angle_steps, endpoint=False)

    # First screen isotropic defocus rapidly, then refine astigmatism locally
    best_iso = float(df_grid[0])
    best_corr = -2.0
    for df in df_grid:
        cand = evaluate_ctf_2d(
            n, optics, CTFParameters(float(df), float(df), 0.0, 40.0), include_envelope=True
        )
        corr = _pearson_corr(obs_z, (cand[band] ** 2))
        if corr > best_corr:
            best_corr = corr
            best_iso = float(df)

    # Fine astigmatic search centered around the best isotropic defocus
    local_dfs = np.linspace(
        max(defocus_min_a, best_iso - 3500.0),
        min(defocus_max_a, best_iso + 3500.0),
        9,
    )
    best_params = (best_iso, best_iso, 0.0)
    for df in local_dfs:
        for ast in astig_grid:
            angs = (0.0,) if ast == 0.0 else tuple(float(a) for a in angle_grid)
            for ang in angs:
                du = float(df + 0.5 * ast)
                dv = float(max(defocus_min_a * 0.5, df - 0.5 * ast))
                cand = evaluate_ctf_2d(
                    n, optics, CTFParameters(du, dv, float(ang), 40.0), include_envelope=True
                )
                corr = _pearson_corr(obs_z, (cand[band] ** 2))
                if corr > best_corr:
                    best_corr = corr
                    best_params = (du, dv, float(ang))

    # Bounded nonlinear least-squares polish
    def residuals(vec: FloatArray) -> FloatArray:
        du, dv, ang, b_env = float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3])
        model = evaluate_ctf_2d(
            n, optics, CTFParameters(du, dv, ang, b_env), include_envelope=True
        )[band] ** 2
        m_std = float(np.std(model))
        if m_std <= 1e-12:
            return obs_z
        model_z = (model - float(np.mean(model))) / m_std
        return obs_z - model_z

    x0 = np.array([best_params[0], best_params[1], best_params[2], 45.0], dtype=np.float64)
    lb = np.array([defocus_min_a * 0.5, defocus_min_a * 0.5, -math.pi, 0.0], dtype=np.float64)
    ub = np.array([defocus_max_a * 1.25, defocus_max_a * 1.25, math.pi, 300.0], dtype=np.float64)
    x0 = np.clip(x0, lb + 1e-3, ub - 1e-3)
    sol = least_squares(residuals, x0, bounds=(lb, ub), max_nfev=80)

    du_f, dv_f, ang_f, b_f = float(sol.x[0]), float(sol.x[1]), float(sol.x[2]), float(sol.x[3])
    if du_f < dv_f:
        du_f, dv_f = dv_f, du_f
        ang_f = (ang_f + 0.5 * math.pi) % math.pi
    else:
        ang_f = ang_f % math.pi

    # Evaluate Thon-ring goodness-of-fit after mild smoothing to suppress Rayleigh speckle
    obs_smooth = gaussian_filter(obs_raw, sigma=1.2)[band]
    model_2d = evaluate_ctf_2d(
        n, optics, CTFParameters(du_f, dv_f, ang_f, b_f), include_envelope=True
    ) ** 2
    model_smooth = gaussian_filter(model_2d, sigma=1.2)[band]
    final_corr = max(best_corr, _pearson_corr(obs_smooth, model_smooth))
    r2 = float(max(0.0, final_corr * final_corr))
    return CTFFitResult(
        fitted=CTFParameters(
            defocus_u_a=du_f, defocus_v_a=dv_f, astigmatism_angle_rad=ang_f, b_envelope_a2=b_f
        ),
        score_r2=r2,
    )
