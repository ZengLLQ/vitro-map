"""Tests for movie simulation, despiking, drift alignment, and particle picking."""

from __future__ import annotations

import math

import numpy as np

from vitro_map.micrograph import (
    align_movie_frames,
    despike_hot_pixels,
    extract_and_normalize_particles,
    pick_particles,
    simulate_micrograph_movie,
)
from vitro_map.models import CTFParameters, DoseSeriesConfig, EulerPose, MicroscopeOptics
from vitro_map.projection import project_volume_fourier


def test_despike_hot_pixels_removes_outliers() -> None:
    rng = np.random.default_rng(5)
    frame = rng.normal(0.0, 1.0, size=(64, 64))
    frame[10, 12] = 50.0
    frame[40, 22] = -45.0
    cleaned, count = despike_hot_pixels(frame, z_threshold=6.0)
    assert count >= 2
    assert abs(cleaned[10, 12]) < 5.0
    assert abs(cleaned[40, 22]) < 5.0


def test_motion_correction_recovers_subpixel_drift(
    gpcr_volume_24: np.ndarray,
    optics_300kv: MicroscopeOptics,
) -> None:
    tpl = project_volume_fourier(gpcr_volume_24, EulerPose(0.0, 0.5 * math.pi, 0.0), pixel_size_a=1.5)
    ctf = CTFParameters(15000.0, 14000.0, 0.3, 40.0)
    dose = DoseSeriesConfig(n_frames=6, total_dose_e_per_a2=30.0)
    frames, true_shifts, _true_coords, _clean = simulate_micrograph_movie(
        tpl, 128, 10, optics_300kv, ctf, dose, snr_per_frame=1.2, max_drift_px=3.0, hot_pixel_count=8, seed=17
    )
    res = align_movie_frames(frames, 1.5, dose_cfg=dose, true_shifts_px=true_shifts, patch_grid=2)
    assert res.drift_rmse_px is not None
    assert res.drift_rmse_px < 0.75
    assert res.hot_pixels_removed >= 6
    assert res.aligned_micrograph.shape == (128, 128)


def test_particle_picker_detects_planted_particles_and_normalizes(
    gpcr_volume_24: np.ndarray,
    optics_300kv: MicroscopeOptics,
) -> None:
    tpl = project_volume_fourier(gpcr_volume_24, EulerPose(0.0, 0.5 * math.pi, 0.0), pixel_size_a=1.5)
    ctf = CTFParameters(14000.0, 14000.0, 0.0, 35.0)
    dose = DoseSeriesConfig(n_frames=6, total_dose_e_per_a2=32.0)
    frames, true_shifts, true_coords, _clean = simulate_micrograph_movie(
        tpl, 144, 10, optics_300kv, ctf, dose, snr_per_frame=1.5, max_drift_px=2.0, hot_pixel_count=4, seed=29
    )
    motion = align_movie_frames(frames, 1.5, dose_cfg=dose, true_shifts_px=true_shifts)
    pick = pick_particles(
        motion.aligned_micrograph, 24, template=tpl, true_coords_px=true_coords, score_threshold_z=1.7
    )
    assert pick.f1 is not None and pick.f1 >= 0.45
    assert len(pick.coordinates_px) > 0

    boxes = extract_and_normalize_particles(motion.aligned_micrograph, pick.coordinates_px, 24)
    assert boxes.shape[1:] == (24, 24)
    assert float(np.max(np.abs(boxes))) <= 5.0001
