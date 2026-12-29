"""Example 01: Multi-frame movie drift correction, astigmatic CTF fitting, and particle picking.

Demonstrates VitroMap's wave-optics forward model (relativistic CTF, spatial and
temporal envelopes, Grant-Grigorieff radiation-damage exposure weights, and
cosmic-ray hot pixels), redundant pairwise FFT phase-correlation alignment,
bounded least-squares Thon-ring fitting, and normalized cross-correlation
particle picking.
"""

from __future__ import annotations

import math

import numpy as np

from vitro_map.ascii_viz import render_heatmap_ascii, render_summary_table
from vitro_map.micrograph import (
    align_movie_frames,
    extract_and_normalize_particles,
    pick_particles,
    simulate_micrograph_movie,
)
from vitro_map.models import CTFParameters, DoseSeriesConfig, EulerPose, MicroscopeOptics
from vitro_map.optics import compute_power_spectrum, estimate_ctf_astigmatic
from vitro_map.projection import project_volume_fourier
from vitro_map.scattering import build_gpcr_receptor_phantom, synthesize_potential_map


def main() -> None:
    box_size = 24
    pixel_size_a = 1.5
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, amplitude_contrast=0.10, pixel_size_a=pixel_size_a)
    receptor, _pocket = build_gpcr_receptor_phantom(hinge_state=0.0)
    volume = synthesize_potential_map(receptor, box_size, pixel_size_a, extra_b_factor=45.0)
    template = project_volume_fourier(volume, EulerPose(0.0, 0.5 * math.pi, 0.0), pixel_size_a=pixel_size_a)

    true_ctf = CTFParameters(
        defocus_u_a=17500.0,
        defocus_v_a=15200.0,
        astigmatism_angle_rad=0.62,
        b_envelope_a2=42.0,
    )
    dose_cfg = DoseSeriesConfig(n_frames=8, total_dose_e_per_a2=40.0)

    frames, true_shifts, true_coords, _clean = simulate_micrograph_movie(
        template_image=template,
        micrograph_size=144,
        n_particles=12,
        optics=optics,
        ctf=true_ctf,
        dose_cfg=dose_cfg,
        snr_per_frame=0.85,
        max_drift_px=3.2,
        hot_pixel_count=16,
        seed=101,
    )

    motion = align_movie_frames(frames, pixel_size_a, dose_cfg=dose_cfg, true_shifts_px=true_shifts)
    ps = compute_power_spectrum(motion.aligned_micrograph)
    ctf_fit = estimate_ctf_astigmatic(
        ps, optics, defocus_min_a=8000.0, defocus_max_a=28000.0, n_defocus_steps=28
    )
    picker = pick_particles(
        motion.aligned_micrograph,
        box_size,
        template=template,
        true_coords_px=true_coords,
        score_threshold_z=1.8,
    )
    boxes = extract_and_normalize_particles(motion.aligned_micrograph, picker.coordinates_px, box_size)

    print("Example 01 :: Cryo-EM Movie Motion Correction, CTF Fitting & Particle Picking")
    print(
        render_summary_table(
            ["Stage / Metric", "Ground Truth", "Estimated / Result"],
            [
                ["Relativistic wavelength (300 kV)", "0.019687 A", f"{optics.wavelength_a:.6f} A"],
                [
                    "Mean defocus (A)",
                    f"{true_ctf.defocus_mean_a:.1f}",
                    f"{ctf_fit.fitted.defocus_mean_a:.1f}",
                ],
                ["Astigmatism (A)", f"{true_ctf.astigmatism_a:.1f}", f"{ctf_fit.fitted.astigmatism_a:.1f}"],
                ["Thon-ring correlation R^2", "-", f"{ctf_fit.score_r2:.4f}"],
                ["Global drift RMSE (px)", "0.000", f"{(motion.drift_rmse_px or 0.0):.3f}"],
                ["Local patch residual RMS (px)", "0.000", f"{motion.patch_shift_rms_px:.3f}"],
                ["Hot pixels despiked", "16 injected", f"{motion.hot_pixels_removed} removed"],
                [
                    "Extracted particle stack",
                    f"{len(true_coords)} planted",
                    f"{len(boxes)} boxes (F1={(picker.f1 or 0.0):.3f})",
                ],
            ],
        )
    )
    print()
    log_ps = np.log(np.maximum(ps, 1e-12))
    print(render_heatmap_ascii(log_ps, "Aligned Log Power Spectrum (Thon Rings)", height=12, width=36))


if __name__ == "__main__":
    main()
