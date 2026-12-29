"""Shared pytest fixtures for VitroMap unit and integration tests."""

from __future__ import annotations

import numpy as np
import pytest

from vitro_map.models import MicroscopeOptics
from vitro_map.scattering import (
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    build_symmetric_oligomer,
    merge_structures,
    synthesize_potential_map,
)


@pytest.fixture(scope="session")
def optics_300kv() -> MicroscopeOptics:
    return MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, amplitude_contrast=0.10, pixel_size_a=1.5)


@pytest.fixture(scope="session")
def gpcr_and_pocket():
    return build_gpcr_receptor_phantom(hinge_state=0.0, scale=1.0)


@pytest.fixture(scope="session")
def gpcr_volume_24(gpcr_and_pocket) -> np.ndarray:
    receptor, _ = gpcr_and_pocket
    return synthesize_potential_map(receptor, 24, 1.5, extra_b_factor=45.0)


@pytest.fixture(scope="session")
def gpcr_holo_24(gpcr_and_pocket):
    receptor, pocket = gpcr_and_pocket
    ligand = build_quinazoline_ligand(center=pocket, torsion_angle_rad=0.25)
    holo = merge_structures([receptor, ligand], name="holo_test")
    vol_holo = synthesize_potential_map(holo, 24, 1.5, extra_b_factor=42.0)
    return receptor, ligand, vol_holo


@pytest.fixture(scope="session")
def c4_volume_24() -> np.ndarray:
    olig = build_symmetric_oligomer(symmetry="C4")
    return synthesize_potential_map(olig, 24, 1.5, extra_b_factor=45.0)
