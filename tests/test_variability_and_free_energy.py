"""Tests for 3D Variability Analysis (3DVA), mode morphing, and free-energy landscapes."""

from __future__ import annotations

import numpy as np
import pytest

from vitro_map.models import MicroscopeOptics
from vitro_map.pipeline import simulate_continuous_heterogeneity_stack
from vitro_map.variability import (
    _find_basins_and_barrier_1d,
    _minimax_barrier_2d,
    morph_along_mode,
    run_3d_variability_analysis,
)


def test_3dva_recovers_hinge_reaction_coordinate_and_orthogonality(optics_300kv: MicroscopeOptics) -> None:
    stack, consensus = simulate_continuous_heterogeneity_stack(
        n_particles=40, box_size=24, pixel_size_a=1.5, optics=optics_300kv, snr=1.6, bimodal=True, seed=71
    )
    res = run_3d_variability_analysis(
        stack, consensus, poses=stack.true_poses, n_modes=2, n_iterations=5, temperature_k=298.15, seed=71
    )
    assert len(res.components) == 2
    assert res.latents.shape == (40, 2)
    assert abs(float(np.sum(res.explained_variance_ratio)) - 1.0) < 1e-6

    # Check spatial orthogonality between recovered modes
    dot = float(np.dot(res.components[0].ravel(), res.components[1].ravel()))
    assert abs(dot) < 1e-6
    assert res.truth_correlation is not None and res.truth_correlation > 0.65
    assert float(np.min(res.free_energy_1d_kcal)) == pytest.approx(0.0, abs=1e-9)
    assert res.free_energy_2d_kcal is not None
    assert res.barrier_kcal >= 0.0

    frames = morph_along_mode(res, mode_index=0, n_frames=5)
    assert len(frames) == 5
    assert frames[0].shape == (24, 24, 24)
    # Endpoints of morph must be visibly distinct
    assert float(np.linalg.norm(frames[-1] - frames[0])) > 1e-3


def test_free_energy_barrier_detectors_exact_double_well() -> None:
    gx = np.linspace(-2.0, 2.0, 41)
    # Double well V(x) = (x^2 - 1)^2 has minima at +-1 (V=0) and saddle at 0 (V=1)
    dg_1d = (gx**2 - 1.0) ** 2
    basins_1d, bar_1d = _find_basins_and_barrier_1d(gx, dg_1d)
    assert len(basins_1d) >= 2
    assert abs(bar_1d - 1.0) < 0.05

    gy = np.linspace(-1.0, 1.0, 21)
    xx, yy = np.meshgrid(gx, gy)
    dg_2d = (xx**2 - 1.0) ** 2 + 2.0 * (yy**2)
    basins_2d, bar_2d = _minimax_barrier_2d(dg_2d, gx, gy)
    assert len(basins_2d) >= 2
    assert abs(bar_2d - 1.0) < 0.08


def test_morph_along_mode_invalid_index_raises(optics_300kv: MicroscopeOptics) -> None:
    stack, consensus = simulate_continuous_heterogeneity_stack(
        n_particles=12, box_size=24, pixel_size_a=1.5, optics=optics_300kv, snr=1.5, seed=9
    )
    res = run_3d_variability_analysis(
        stack, consensus, poses=stack.true_poses, n_modes=1, n_iterations=2, seed=9
    )
    with pytest.raises(ValueError):
        morph_along_mode(res, mode_index=3)
