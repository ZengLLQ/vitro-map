"""Typed domain models, validation guards, and MRC2014 volume I/O for VitroMap.

Provides immutable/validated dataclasses spanning atomic structures,
small-molecule ligands, electron microscope optics, particle stacks,
reconstruction outputs, FSC resolution reports, 3D variability results,
ligand-fitting metrics, calibration experiments, and pure-Python CCP4/MRC2014
binary volume serialization.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .constants import (
    FloatArray,
    SUPPORTED_POINT_GROUPS,
    electron_wavelength_angstrom,
    get_atomic_mass,
    get_scattering_params,
)


@dataclass(frozen=True)
class Atom:
    """Single atom entry in Cartesian Angstrom coordinates."""

    index: int
    element: str
    name: str
    residue: str
    res_id: int
    chain: str
    coords: Tuple[float, float, float]
    b_factor: float = 20.0
    occupancy: float = 1.0

    def __post_init__(self) -> None:
        get_scattering_params(self.element)
        if self.b_factor < 0.0:
            raise ValueError(f"B-factor must be non-negative, got {self.b_factor}.")
        if not (0.0 <= self.occupancy <= 1.0):
            raise ValueError(f"Occupancy must lie in [0, 1], got {self.occupancy}.")


@dataclass(frozen=True)
class Bond:
    """Covalent bond connecting two atoms with optional rotatable torsion flag."""

    atom_a: int
    atom_b: int
    order: float = 1.0
    target_length: float = 1.45
    rotatable: bool = False


@dataclass(frozen=True)
class AngleRestraint:
    """Harmonic bond-angle restraint triplet ``a - b - c`` (vertex ``b``)."""

    atom_a: int
    atom_b: int
    atom_c: int
    target_rad: float
    weight: float = 25.0


@dataclass
class AtomicStructure:
    """Container for receptor or small-molecule atomic models."""

    name: str
    atoms: List[Atom]
    bonds: List[Bond] = field(default_factory=list)
    angles: List[AngleRestraint] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.atoms:
            raise ValueError("AtomicStructure must contain at least one atom.")

    @property
    def n_atoms(self) -> int:
        return len(self.atoms)

    def coordinates(self) -> FloatArray:
        """Return ``(N, 3)`` array of Cartesian atomic coordinates (A)."""
        return np.asarray([a.coords for a in self.atoms], dtype=np.float64)

    def elements(self) -> List[str]:
        """Return normalized element symbols for every atom."""
        return [a.element.strip().capitalize() for a in self.atoms]

    def b_factors(self) -> FloatArray:
        """Return ``(N,)`` Debye-Waller B-factors (A^2)."""
        return np.asarray([a.b_factor for a in self.atoms], dtype=np.float64)

    def occupancies(self) -> FloatArray:
        """Return ``(N,)`` atomic occupancies."""
        return np.asarray([a.occupancy for a in self.atoms], dtype=np.float64)

    def center_of_mass(self) -> FloatArray:
        """Return mass-weighted centroid in Angstroms."""
        coords = self.coordinates()
        masses = np.asarray([get_atomic_mass(a.element) for a in self.atoms], dtype=np.float64)
        total = float(np.sum(masses))
        if total <= 0.0:
            return np.asarray(np.mean(coords, axis=0), dtype=np.float64)
        return np.asarray(np.sum(coords * masses[:, None], axis=0) / total, dtype=np.float64)

    def molecular_weight_da(self) -> float:
        """Return total molecular weight in Daltons."""
        return float(sum(get_atomic_mass(a.element) * a.occupancy for a in self.atoms))

    def with_coordinates(self, new_coords: FloatArray, name: Optional[str] = None) -> "AtomicStructure":
        """Return a copy with replaced atomic coordinates."""
        arr = np.asarray(new_coords, dtype=np.float64)
        if arr.shape != (len(self.atoms), 3):
            raise ValueError(f"Expected shape ({len(self.atoms)}, 3), got {arr.shape}.")
        updated = [
            Atom(
                index=a.index,
                element=a.element,
                name=a.name,
                residue=a.residue,
                res_id=a.res_id,
                chain=a.chain,
                coords=(float(arr[i, 0]), float(arr[i, 1]), float(arr[i, 2])),
                b_factor=a.b_factor,
                occupancy=a.occupancy,
            )
            for i, a in enumerate(self.atoms)
        ]
        return AtomicStructure(
            name=name or self.name,
            atoms=updated,
            bonds=list(self.bonds),
            angles=list(self.angles),
        )

    def subset_by_chain(self, chain: str) -> "AtomicStructure":
        """Extract atoms and internal bonds belonging to a given chain ID."""
        keep = [a for a in self.atoms if a.chain == chain]
        if not keep:
            raise ValueError(f"No atoms found for chain '{chain}' in '{self.name}'.")
        remap = {a.index: idx for idx, a in enumerate(keep)}
        reindexed = [
            Atom(
                index=remap[a.index],
                element=a.element,
                name=a.name,
                residue=a.residue,
                res_id=a.res_id,
                chain=a.chain,
                coords=a.coords,
                b_factor=a.b_factor,
                occupancy=a.occupancy,
            )
            for a in keep
        ]
        sub_bonds = [
            Bond(remap[b.atom_a], remap[b.atom_b], b.order, b.target_length, b.rotatable)
            for b in self.bonds
            if b.atom_a in remap and b.atom_b in remap
        ]
        sub_angles = [
            AngleRestraint(
                remap[ang.atom_a], remap[ang.atom_b], remap[ang.atom_c], ang.target_rad, ang.weight
            )
            for ang in self.angles
            if ang.atom_a in remap and ang.atom_b in remap and ang.atom_c in remap
        ]
        return AtomicStructure(
            name=f"{self.name}_{chain}",
            atoms=reindexed,
            bonds=sub_bonds,
            angles=sub_angles,
        )


@dataclass(frozen=True)
class MicroscopeOptics:
    """Transmission electron microscope optical configuration."""

    voltage_kv: float = 300.0
    cs_mm: float = 2.7
    cc_mm: float = 2.7
    amplitude_contrast: float = 0.10
    energy_spread_ev: float = 0.7
    convergence_mrad: float = 0.05
    pixel_size_a: float = 1.0
    mtf_nyquist: float = 0.55

    def __post_init__(self) -> None:
        if self.voltage_kv <= 0.0:
            raise ValueError("voltage_kv must be positive.")
        if self.pixel_size_a <= 0.0:
            raise ValueError("pixel_size_a must be positive.")
        if not (0.0 <= self.amplitude_contrast < 1.0):
            raise ValueError("amplitude_contrast must lie in [0, 1).")

    @property
    def wavelength_a(self) -> float:
        return electron_wavelength_angstrom(self.voltage_kv)

    @property
    def cs_a(self) -> float:
        return self.cs_mm * 1e7

    @property
    def nyquist_inv_a(self) -> float:
        return 0.5 / self.pixel_size_a


@dataclass(frozen=True)
class CTFParameters:
    """Astigmatic Contrast Transfer Function parameters for a micrograph or particle."""

    defocus_u_a: float
    defocus_v_a: float
    astigmatism_angle_rad: float = 0.0
    b_envelope_a2: float = 60.0
    phase_shift_rad: float = 0.0

    @property
    def defocus_mean_a(self) -> float:
        return 0.5 * (self.defocus_u_a + self.defocus_v_a)

    @property
    def astigmatism_a(self) -> float:
        return abs(self.defocus_u_a - self.defocus_v_a)


@dataclass(frozen=True)
class DoseSeriesConfig:
    """Multi-frame movie exposure parameters for radiation-damage weighting."""

    n_frames: int = 8
    total_dose_e_per_a2: float = 40.0
    pre_exposure_e_per_a2: float = 0.0

    def __post_init__(self) -> None:
        if self.n_frames < 1:
            raise ValueError("n_frames must be >= 1.")
        if self.total_dose_e_per_a2 <= 0.0:
            raise ValueError("total_dose_e_per_a2 must be positive.")

    def cumulative_doses(self) -> FloatArray:
        """Return cumulative dose (e-/A^2) at the end of each movie frame."""
        per_frame = self.total_dose_e_per_a2 / self.n_frames
        return self.pre_exposure_e_per_a2 + per_frame * np.arange(1, self.n_frames + 1, dtype=np.float64)


@dataclass(frozen=True)
class EulerPose:
    """Rigid orientation (ZYZ Euler radians) and in-plane shift (Angstroms)."""

    rot_rad: float
    tilt_rad: float
    psi_rad: float
    shift_x_a: float = 0.0
    shift_y_a: float = 0.0

    def as_tuple(self) -> Tuple[float, float, float]:
        return (self.rot_rad, self.tilt_rad, self.psi_rad)


@dataclass
class ParticleStack:
    """Collection of aligned particle images with per-particle CTF and optional truth."""

    images: FloatArray
    pixel_size_a: float
    optics: MicroscopeOptics
    ctfs: List[CTFParameters]
    true_poses: Optional[List[EulerPose]] = None
    true_classes: Optional[List[int]] = None
    true_latents: Optional[FloatArray] = None
    particle_coords_px: Optional[FloatArray] = None

    def __post_init__(self) -> None:
        if self.images.ndim != 3:
            raise ValueError(f"Expected 3D images array (N, H, W), got shape {self.images.shape}.")
        if self.images.shape[1] != self.images.shape[2]:
            raise ValueError(f"Particle boxes must be square, got {self.images.shape[1:]}.")
        if len(self.ctfs) != self.images.shape[0]:
            raise ValueError(f"CTF count {len(self.ctfs)} != particle count {self.images.shape[0]}.")

    @property
    def n_particles(self) -> int:
        return int(self.images.shape[0])

    @property
    def box_size(self) -> int:
        return int(self.images.shape[1])

    def subset(self, indices: Sequence[int]) -> "ParticleStack":
        """Slice a deterministic subset of particles preserving metadata."""
        idx = np.asarray(list(indices), dtype=np.int64)
        return ParticleStack(
            images=self.images[idx].copy(),
            pixel_size_a=self.pixel_size_a,
            optics=self.optics,
            ctfs=[self.ctfs[int(i)] for i in idx],
            true_poses=[self.true_poses[int(i)] for i in idx] if self.true_poses is not None else None,
            true_classes=[self.true_classes[int(i)] for i in idx] if self.true_classes is not None else None,
            true_latents=self.true_latents[idx].copy() if self.true_latents is not None else None,
            particle_coords_px=(
                self.particle_coords_px[idx].copy() if self.particle_coords_px is not None else None
            ),
        )


@dataclass
class MRCVolume:
    """3D real-space Coulomb potential map with pure-Python MRC2014 serialization."""

    data: FloatArray
    pixel_size_a: float
    origin_a: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    label: str = "VitroMap Coulomb potential map"

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64)
        if self.data.ndim != 3:
            raise ValueError(f"MRCVolume data must be 3D, got shape {self.data.shape}.")
        if self.pixel_size_a <= 0.0:
            raise ValueError("pixel_size_a must be positive.")

    @property
    def shape(self) -> Tuple[int, int, int]:
        return (int(self.data.shape[0]), int(self.data.shape[1]), int(self.data.shape[2]))

    def save_mrc(self, path: str | Path) -> Path:
        """Write an MRC2014 float32 (mode 2) binary volume file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        arr = np.asarray(self.data, dtype="<f4")
        nz, ny, nx = arr.shape
        xlen = float(nx * self.pixel_size_a)
        ylen = float(ny * self.pixel_size_a)
        zlen = float(nz * self.pixel_size_a)
        dmin = float(np.min(arr))
        dmax = float(np.max(arr))
        dmean = float(np.mean(arr))
        rms = float(np.std(arr))

        header = bytearray(1024)
        struct.pack_into("<10i", header, 0, nx, ny, nz, 2, 0, 0, 0, nx, ny, nz)
        struct.pack_into("<6f", header, 40, xlen, ylen, zlen, 90.0, 90.0, 90.0)
        struct.pack_into("<3i", header, 64, 1, 2, 3)
        struct.pack_into("<3f", header, 76, dmin, dmax, dmean)
        struct.pack_into("<2i", header, 88, 1, 0)
        struct.pack_into("<3f", header, 196, float(self.origin_a[0]), float(self.origin_a[1]),
                         float(self.origin_a[2]))
        header[208:212] = b"MAP "
        header[212:216] = bytes([0x44, 0x44, 0x00, 0x00])  # little-endian IEEE
        struct.pack_into("<f", header, 216, rms)
        struct.pack_into("<i", header, 220, 1)
        label_bytes = self.label.encode("ascii", errors="replace")[:80].ljust(80, b" ")
        header[224:304] = label_bytes

        with target.open("wb") as handle:
            handle.write(header)
            handle.write(arr.tobytes(order="C"))
        return target

    @classmethod
    def load_mrc(cls, path: str | Path) -> "MRCVolume":
        """Read an MRC2014 float32 (mode 2) binary volume file."""
        source = Path(path)
        raw = source.read_bytes()
        if len(raw) < 1024:
            raise ValueError(f"File '{source}' is too small ({len(raw)} bytes) to be MRC2014.")
        nx, ny, nz, mode = struct.unpack_from("<4i", raw, 0)
        if mode != 2:
            raise ValueError(f"Only float32 MRC mode 2 is supported, got mode {mode}.")
        xlen, _ylen, _zlen = struct.unpack_from("<3f", raw, 40)
        ox, oy, oz = struct.unpack_from("<3f", raw, 196)
        nsymbt = struct.unpack_from("<i", raw, 92)[0]
        offset = 1024 + max(0, nsymbt)
        expected = nx * ny * nz * 4
        if len(raw) < offset + expected:
            raise ValueError(f"Truncated MRC payload: expected {expected} bytes, got {len(raw) - offset}.")
        data = np.frombuffer(raw, dtype="<f4", count=nx * ny * nz, offset=offset).reshape((nz, ny, nx))
        label_raw = raw[224:304].decode("ascii", errors="replace").strip()
        pixel_size = xlen / nx if nx > 0 and xlen > 0.0 else 1.0
        return cls(
            data=data.astype(np.float64),
            pixel_size_a=float(pixel_size),
            origin_a=(float(ox), float(oy), float(oz)),
            label=label_raw or source.stem,
        )


@dataclass(frozen=True)
class ReconstructionConfig:
    """Hyperparameters governing Bayesian E-M 3D reconstruction."""

    symmetry: str = "C1"
    n_iterations: int = 4
    n_views_initial: int = 48
    n_psi_initial: int = 8
    shift_range_px: int = 1
    shift_step_px: float = 1.0
    interpolation: str = "trilinear"
    mask_radius_fraction: float = 0.44
    mask_soft_edge_px: float = 3.0
    tau2_fudge: float = 1.0
    gold_standard: bool = True
    seed: int = 42

    def __post_init__(self) -> None:
        sym = self.symmetry.strip().upper()
        if sym not in SUPPORTED_POINT_GROUPS:
            raise ValueError(f"Unsupported symmetry '{self.symmetry}'.")
        if self.n_iterations < 1:
            raise ValueError("n_iterations must be >= 1.")
        if self.interpolation not in ("trilinear", "kaiser_bessel"):
            raise ValueError(f"Unsupported interpolation '{self.interpolation}'.")


@dataclass
class FSCReport:
    """Fourier Shell Correlation, noise-substitution true-FSC, and directional anisotropy."""

    frequencies_inv_a: FloatArray
    fsc_raw: FloatArray
    fsc_masked: FloatArray
    fsc_randomized: FloatArray
    fsc_true: FloatArray
    res_0143_a: float
    res_0500_a: float
    res_true_0143_a: float
    guinier_b_a2: float
    cfsc_min_a: float
    cfsc_max_a: float
    sphericity_ratio: float
    mask_randomized_from_inv_a: float


@dataclass
class LocalResolutionReport:
    """Sliding-window local resolution volume and summary percentiles."""

    resolution_map_a: FloatArray
    p10_a: float
    median_a: float
    p90_a: float
    valid_voxel_count: int


@dataclass
class ReconstructionResult:
    """Complete output of single-particle Bayesian E-M reconstruction."""

    volume: FloatArray
    half_map_a: FloatArray
    half_map_b: FloatArray
    sharpened_volume: FloatArray
    pixel_size_a: float
    symmetry: str
    estimated_poses: List[EulerPose]
    posterior_entropy_history: List[float]
    log_likelihood_history: List[float]
    fsc: FSCReport
    local_resolution: Optional[LocalResolutionReport]
    angular_error_median_deg: Optional[float] = None
    shift_rmse_a: Optional[float] = None
    occupancy_entropy_ratio: float = 0.0
    friedel_residual: float = 0.0


@dataclass
class ClassificationResult:
    """Result of discrete K-class 3D expectation-maximization classification."""

    class_volumes: List[FloatArray]
    class_probabilities: FloatArray
    assignments: List[int]
    occupancies: List[float]
    purity: Optional[float] = None
    log_likelihood_history: List[float] = field(default_factory=list)


@dataclass
class VariabilityResult:
    """Result of continuous 3D Variability Analysis (3DVA) and free-energy mapping."""

    mean_volume: FloatArray
    components: List[FloatArray]
    latents: FloatArray
    explained_variance: FloatArray
    explained_variance_ratio: FloatArray
    latent_grid_1d: FloatArray
    free_energy_1d_kcal: FloatArray
    free_energy_2d_kcal: Optional[FloatArray]
    grid_edges_x: Optional[FloatArray]
    grid_edges_y: Optional[FloatArray]
    barrier_kcal: float
    basins: List[Tuple[float, float, float]]
    truth_correlation: Optional[float] = None


@dataclass(frozen=True)
class DifferenceBlob:
    """Detected positive Fo-Fc difference-density pocket candidate."""

    rank: int
    centroid_a: Tuple[float, float, float]
    centroid_px: Tuple[float, float, float]
    peak_sigma: float
    integrated_sigma: float
    voxel_count: int
    bbox_min_px: Tuple[int, int, int]
    bbox_max_px: Tuple[int, int, int]


@dataclass
class LigandFitResult:
    """Structure-based ligand fitting, refinement, and validation diagnostics."""

    fitted_ligand: AtomicStructure
    difference_map_sigma: FloatArray
    detected_blobs: List[DifferenceBlob]
    selected_blob: DifferenceBlob
    top_poses_scores: List[float]
    rscc: float
    rsr: float
    atom_edia: FloatArray
    clash_score: float
    bond_rmsz: float
    angle_rmsz: float
    rmsd_to_truth_a: Optional[float]
    initial_map_score: float
    refined_map_score: float
    n_torsions_refined: int


@dataclass
class CTFFitResult:
    """Result of astigmatic Thon-ring CTF parameter estimation."""

    fitted: CTFParameters
    score_r2: float
    defocus_error_a: Optional[float] = None
    astigmatism_error_a: Optional[float] = None


@dataclass
class PickerResult:
    """Particle picking output with artifact filtering and optional truth metrics."""

    coordinates_px: FloatArray
    scores: FloatArray
    n_rejected_artifacts: int
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    loc_rmse_px: Optional[float] = None


@dataclass
class MotionResult:
    """Global and patch movie motion-correction diagnostics."""

    aligned_micrograph: FloatArray
    estimated_shifts_px: FloatArray
    patch_shift_rms_px: float
    drift_rmse_px: Optional[float] = None
    hot_pixels_removed: int = 0


@dataclass
class RosenthalHendersonResult:
    """Dataset B-factor scaling curve relating particle count to resolution."""

    particle_counts: List[int]
    resolutions_a: List[float]
    overall_b_factor_a2: float
    intercept_ln_n0: float
    r_squared: float
    projected_particles_for_3a: float
    projected_particles_for_25a: float


@dataclass
class SensitivityReport:
    """Saltelli-Sobol global sensitivity indices for resolution and ligand RSCC."""

    parameter_names: List[str]
    sobol_s1: Dict[str, float]
    sobol_st: Dict[str, float]
    mean_resolution_a: float
    ci95_resolution_a: Tuple[float, float]
    n_base_samples: int


@dataclass
class CalibrationReport:
    """Consolidated synthetic ground-truth recovery and calibration scorecard."""

    ctf_defocus_err_a: float
    ctf_r2: float
    motion_rmse_px: float
    picker_f1: float
    slice_vs_radon_corr: float
    reconstruction_res_a: float
    pose_median_err_deg: float
    ligand_rmsd_a: float
    ligand_rscc: float
    rosenthal_henderson: RosenthalHendersonResult
    sensitivity: SensitivityReport


def safe_angle_deg(rad: float) -> float:
    """Convert radians to degrees normalized cleanly."""
    return math.degrees(rad)
