"""Physical constants, scattering tables, and symmetry operators for VitroMap.

All lengths are in Angstroms (A), spatial frequencies in A^-1, accelerating
voltages in Volts (V) unless suffixed ``_kv`` (kilovolts), temperatures in
Kelvin (K), energies in kcal/mol, and radiation doses in e-/A^2.

References
----------
- Peng, L.-M., Ren, G., Dudarev, S. L., & Whelan, M. J. (1996). Robust
  parameterization of elastic and absorptive electron atomic scattering
  factors. Acta Crystallographica Section A, 52(2), 257-276.
- Grant, T., & Grigorieff, N. (2015). Measuring the optimal exposure for
  single particle cryo-EM using a 2.6 A reconstruction of rotavirus VP6.
  eLife, 4, e06980.
"""

from __future__ import annotations

import math
from typing import Dict, Final, Tuple

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

# SI fundamental constants (CODATA 2018 exact definitions where applicable)
ELECTRON_MASS_KG: Final[float] = 9.1093837015e-31
ELEMENTARY_CHARGE_C: Final[float] = 1.602176634e-19
PLANCK_CONSTANT_JS: Final[float] = 6.62607015e-34
SPEED_OF_LIGHT_MS: Final[float] = 2.99792458e8
BOHR_RADIUS_A: Final[float] = 0.529177210903
BOLTZMANN_J_PER_K: Final[float] = 1.380649e-23
AVOGADRO: Final[float] = 6.02214076e23
JOULE_PER_KCAL: Final[float] = 4184.0
GAS_CONSTANT_KCAL_PER_MOL_K: Final[float] = (
    BOLTZMANN_J_PER_K * AVOGADRO / JOULE_PER_KCAL
)
ELECTRON_REST_ENERGY_EV: Final[float] = (
    ELECTRON_MASS_KG * SPEED_OF_LIGHT_MS**2 / ELEMENTARY_CHARGE_C
)

# Grant & Grigorieff (2015) empirical critical-dose parameters for N_e(k) = a * k^b + c
# where k is spatial frequency in A^-1 and N_e is in e-/A^2.
DOSE_WEIGHT_A: Final[float] = 0.245
DOSE_WEIGHT_B: Final[float] = -1.665
DOSE_WEIGHT_C: Final[float] = 2.81

# Five-Gaussian neutral electron atomic scattering factor parameters
# (a_1..a_5 [A], b_1..b_5 [A^2]) following Peng et al. (1996) parameterization,
# where f_e(s) = sum_j a_j * exp(-b_j * s^2) with s = sin(theta)/lambda = |k|/2.
PENG_SCATTERING_PARAMS: Final[Dict[str, Tuple[Tuple[float, ...], Tuple[float, ...]]]] = {
    "H": (
        (0.0088, 0.0449, 0.1481, 0.2356, 0.0914),
        (0.1152, 1.0867, 4.9755, 16.5591, 43.2743),
    ),
    "C": (
        (0.0893, 0.2563, 0.7570, 1.0487, 0.3575),
        (0.2465, 1.7100, 6.4094, 18.6113, 50.2523),
    ),
    "N": (
        (0.1022, 0.3219, 0.7982, 0.8197, 0.1715),
        (0.2451, 1.5528, 5.2845, 14.3318, 37.9023),
    ),
    "O": (
        (0.0974, 0.2921, 0.6910, 0.6990, 0.2039),
        (0.2067, 1.3815, 4.6943, 12.7105, 32.4726),
    ),
    "F": (
        (0.1083, 0.3175, 0.6487, 0.5846, 0.1421),
        (0.2057, 1.3439, 4.2788, 11.3932, 28.7881),
    ),
    "Na": (
        (0.2142, 0.6853, 0.7692, 1.6589, 1.4482),
        (0.3334, 2.3446, 10.0830, 48.3037, 138.2700),
    ),
    "Mg": (
        (0.2314, 0.6866, 0.9677, 2.1882, 1.1339),
        (0.3278, 2.2720, 10.9241, 39.2898, 101.9748),
    ),
    "P": (
        (0.2549, 0.7109, 1.4460, 1.7871, 0.6143),
        (0.2908, 1.8740, 8.5176, 26.3475, 65.1743),
    ),
    "S": (
        (0.2497, 0.5628, 1.3899, 2.1865, 0.7715),
        (0.2491, 1.5600, 6.7478, 21.8056, 55.6431),
    ),
    "Cl": (
        (0.2443, 0.5397, 1.3919, 2.0197, 0.6621),
        (0.2206, 1.4126, 6.0867, 19.3834, 48.5567),
    ),
    "Zn": (
        (0.4220, 1.1060, 2.1640, 1.5940, 0.6300),
        (0.1840, 1.2580, 5.2100, 18.4300, 54.1200),
    ),
}

# Atomic numbers (Z) for mass-free electron density weighting checks
ATOMIC_NUMBERS: Final[Dict[str, int]] = {
    "H": 1,
    "C": 6,
    "N": 7,
    "O": 8,
    "F": 9,
    "Na": 11,
    "Mg": 12,
    "P": 15,
    "S": 16,
    "Cl": 17,
    "Zn": 30,
}

# Bondi van der Waals radii (Angstroms) for steric clash detection
VDW_RADII_A: Final[Dict[str, float]] = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "Na": 2.27,
    "Mg": 1.73,
    "P": 1.80,
    "S": 1.80,
    "Cl": 1.75,
    "Zn": 1.39,
}

# Atomic masses (Da) for center-of-mass and molecular-weight calculations
ATOMIC_MASS_DA: Final[Dict[str, float]] = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "Na": 22.990,
    "Mg": 24.305,
    "P": 30.974,
    "S": 32.060,
    "Cl": 35.450,
    "Zn": 65.380,
}

# Ideal covalent single/aromatic bond lengths (A) for stereochemical restraints
IDEAL_BOND_LENGTHS_A: Final[Dict[Tuple[str, str], float]] = {
    ("C", "C"): 1.46,
    ("C", "N"): 1.39,
    ("C", "O"): 1.36,
    ("C", "F"): 1.35,
    ("C", "S"): 1.78,
    ("C", "Cl"): 1.74,
    ("N", "N"): 1.38,
    ("N", "O"): 1.36,
    ("O", "P"): 1.60,
}

SUPPORTED_POINT_GROUPS: Final[Tuple[str, ...]] = ("C1", "C2", "C3", "C4", "D2", "D3", "D4")


def electron_wavelength_angstrom(voltage_kv: float) -> float:
    """Compute the relativistic de Broglie wavelength of an electron.

    Uses the exact special-relativistic dispersion relation:

    ``lambda = h / sqrt(2 * m_e * e * V * (1 + e * V / (2 * m_e * c^2)))``

    Parameters
    ----------
    voltage_kv:
        Accelerating voltage in kilovolts. Must be strictly positive.

    Returns
    -------
    float
        Relativistic electron wavelength in Angstroms.
    """
    if voltage_kv <= 0.0:
        raise ValueError(f"Accelerating voltage must be positive, got {voltage_kv} kV.")
    energy_j = voltage_kv * 1000.0 * ELEMENTARY_CHARGE_C
    rel_factor = 1.0 + energy_j / (2.0 * ELECTRON_MASS_KG * SPEED_OF_LIGHT_MS**2)
    momentum = math.sqrt(2.0 * ELECTRON_MASS_KG * energy_j * rel_factor)
    return (PLANCK_CONSTANT_JS / momentum) * 1e10


def interaction_parameter(voltage_kv: float) -> float:
    """Compute the weak-phase-object electron interaction parameter sigma_E.

    Parameters
    ----------
    voltage_kv:
        Accelerating voltage in kilovolts.

    Returns
    -------
    float
        Interaction parameter in rad / (V * A).
    """
    lam_a = electron_wavelength_angstrom(voltage_kv)
    gamma = 1.0 + (voltage_kv * 1000.0) / ELECTRON_REST_ENERGY_EV
    lam_m = lam_a * 1e-10
    hbar = PLANCK_CONSTANT_JS / (2.0 * math.pi)
    sigma_si = (2.0 * math.pi * gamma * ELECTRON_MASS_KG * ELEMENTARY_CHARGE_C * lam_m) / (
        (2.0 * math.pi * hbar) ** 2
    )
    return sigma_si * 1e-10


def get_scattering_params(element: str) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
    """Return Peng 5-Gaussian ``(a_coeffs, b_coeffs)`` for an element symbol.

    Falls back to uppercase-normalized lookup and raises ``ValueError`` for
    unsupported elements to prevent silent zero-density artifacts.
    """
    normalized = element.strip().capitalize()
    if normalized not in PENG_SCATTERING_PARAMS:
        supported = ", ".join(sorted(PENG_SCATTERING_PARAMS))
        raise ValueError(f"Unsupported element '{element}'. Supported: {supported}.")
    return PENG_SCATTERING_PARAMS[normalized]


def get_vdw_radius(element: str) -> float:
    """Return the Bondi van der Waals radius in Angstroms for an element."""
    normalized = element.strip().capitalize()
    if normalized not in VDW_RADII_A:
        raise ValueError(f"No van der Waals radius defined for element '{element}'.")
    return VDW_RADII_A[normalized]


def get_atomic_mass(element: str) -> float:
    """Return standard atomic mass in Daltons for an element."""
    normalized = element.strip().capitalize()
    if normalized not in ATOMIC_MASS_DA:
        raise ValueError(f"No atomic mass defined for element '{element}'.")
    return ATOMIC_MASS_DA[normalized]


def ideal_bond_length(elem_a: str, elem_b: str) -> float:
    """Lookup symmetric covalent bond length (A) for a pair of elements."""
    a = elem_a.strip().capitalize()
    b = elem_b.strip().capitalize()
    key = (a, b) if (a, b) in IDEAL_BOND_LENGTHS_A else (b, a)
    return IDEAL_BOND_LENGTHS_A.get(key, 1.45)


def _rot_z(angle_rad: float) -> FloatArray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _rot_x(angle_rad: float) -> FloatArray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def point_group_matrices(symmetry: str) -> list[FloatArray]:
    """Generate proper 3x3 rotation matrices for cyclic and dihedral groups.

    Supports ``C1``, ``C2``, ``C3``, ``C4``, ``D2``, ``D3``, and ``D4`` with
    the principal rotation axis aligned along ``+z``.

    Parameters
    ----------
    symmetry:
        Point-group label (case-insensitive).

    Returns
    -------
    list[FloatArray]
        Exact orthonormal determinant-+1 symmetry group operators.
    """
    label = symmetry.strip().upper()
    if label not in SUPPORTED_POINT_GROUPS:
        raise ValueError(
            f"Unsupported point group '{symmetry}'. Supported: {SUPPORTED_POINT_GROUPS}."
        )
    order = int(label[1:])
    cyclic = [_rot_z(2.0 * math.pi * k / order) for k in range(order)]
    if label.startswith("C"):
        return cyclic
    flip = _rot_x(math.pi)
    return cyclic + [rot @ flip for rot in cyclic]


def point_group_order(symmetry: str) -> int:
    """Return the cardinality of a supported cyclic or dihedral point group."""
    label = symmetry.strip().upper()
    if label not in SUPPORTED_POINT_GROUPS:
        raise ValueError(f"Unsupported point group '{symmetry}'.")
    n = int(label[1:])
    return n if label.startswith("C") else 2 * n
