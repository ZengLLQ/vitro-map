"""Tests for physical constants, MRC2014 serialization, and atomic scattering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vitro_map.constants import (
    electron_wavelength_angstrom,
    get_scattering_params,
    interaction_parameter,
    point_group_matrices,
    point_group_order,
)
from vitro_map.models import Atom, AtomicStructure, MRCVolume
from vitro_map.projection import centered_fftn
from vitro_map.scattering import (
    apply_point_group_symmetry,
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    build_symmetric_oligomer,
    compute_structure_factors,
    electron_scattering_factor,
    soft_spherical_mask,
    synthesize_potential_map,
)


def test_relativistic_wavelengths_match_textbook_values() -> None:
    assert abs(electron_wavelength_angstrom(300.0) - 0.019687) < 5e-5
    assert abs(electron_wavelength_angstrom(200.0) - 0.025079) < 5e-5
    assert abs(electron_wavelength_angstrom(120.0) - 0.033492) < 5e-5
    with pytest.raises(ValueError):
        electron_wavelength_angstrom(0.0)


def test_interaction_parameter_decreases_with_voltage() -> None:
    s120 = interaction_parameter(120.0)
    s200 = interaction_parameter(200.0)
    s300 = interaction_parameter(300.0)
    assert s120 > s200 > s300 > 0.0


@pytest.mark.parametrize(
    "sym,expected_order",
    [("C1", 1), ("C2", 2), ("C3", 3), ("C4", 4), ("D2", 4), ("D3", 6), ("D4", 8)],
)
def test_point_group_matrices_are_proper_rotations(sym: str, expected_order: int) -> None:
    mats = point_group_matrices(sym)
    assert len(mats) == expected_order
    assert point_group_order(sym) == expected_order
    for m in mats:
        assert np.allclose(m.T @ m, np.eye(3), atol=1e-12)
        assert abs(np.linalg.det(m) - 1.0) < 1e-12


def test_peng_scattering_mass_integral_conservation() -> None:
    carbon = AtomicStructure(
        name="single_C",
        atoms=[Atom(0, "C", "C1", "LIG", 1, "A", (0.0, 0.0, 0.0), b_factor=40.0)],
    )
    a_coeffs, _ = get_scattering_params("C")
    expected_f0 = sum(a_coeffs)
    f0_eval = float(electron_scattering_factor("C", np.array([0.0]), b_factor=40.0)[0])
    assert abs(f0_eval - expected_f0) < 1e-12

    apix = 0.75
    vol = synthesize_potential_map(
        carbon, box_size=32, pixel_size_a=apix, extra_b_factor=40.0, cutoff_sigma=5.0
    )
    integral = float(np.sum(vol)) * (apix**3)
    assert abs(integral - expected_f0) / expected_f0 < 0.01


def test_real_space_splat_matches_fourier_structure_factors() -> None:
    mol = AtomicStructure(
        name="diatomic",
        atoms=[
            Atom(0, "C", "C1", "LIG", 1, "A", (-1.5, 0.5, 0.0), b_factor=60.0),
            Atom(1, "O", "O1", "LIG", 1, "A", (1.2, -0.4, 0.8), b_factor=60.0),
        ],
    )
    apix = 1.0
    box = 24
    vol = synthesize_potential_map(mol, box, apix, extra_b_factor=60.0, cutoff_sigma=5.0)
    f_from_real = centered_fftn(vol) * (apix**3)
    f_exact = compute_structure_factors(mol, box, apix, extra_b_factor=60.0)
    corr = float(np.corrcoef(f_from_real.real.ravel(), f_exact.real.ravel())[0, 1])
    assert corr > 0.995


def test_mrc2014_round_trip(tmp_path: Path) -> None:
    data = np.linspace(-2.0, 5.0, 16**3, dtype=np.float64).reshape((16, 16, 16))
    mrc_path = tmp_path / "volume.mrc"
    orig = MRCVolume(data=data, pixel_size_a=1.25, origin_a=(-10.0, -10.0, -10.0), label="VitroMap test")
    orig.save_mrc(mrc_path)
    loaded = MRCVolume.load_mrc(mrc_path)
    assert loaded.shape == (16, 16, 16)
    assert abs(loaded.pixel_size_a - 1.25) < 1e-5
    assert np.allclose(loaded.origin_a, (-10.0, -10.0, -10.0), atol=1e-4)
    assert np.allclose(loaded.data, data, atol=1e-5)


def test_soft_mask_bounds_and_symmetry_idempotence() -> None:
    mask = soft_spherical_mask(24, radius_fraction=0.35, soft_edge_px=3.0)
    assert float(np.min(mask)) == 0.0
    assert float(np.max(mask)) == 1.0
    olig = build_symmetric_oligomer("D2")
    vol = synthesize_potential_map(olig, 24, 1.5, extra_b_factor=40.0)
    sym_v = apply_point_group_symmetry(vol, "D2")
    corr = float(np.corrcoef(vol.ravel(), sym_v.ravel())[0, 1])
    assert corr > 0.99


def test_receptor_and_ligand_phantoms_valid() -> None:
    rec, pocket = build_gpcr_receptor_phantom(hinge_state=-0.5)
    assert rec.n_atoms > 80
    assert len(pocket) == 3
    lig = build_quinazoline_ligand(center=pocket)
    assert lig.n_atoms == 16
    assert any(b.rotatable for b in lig.bonds)
    assert lig.molecular_weight_da() > 180.0
