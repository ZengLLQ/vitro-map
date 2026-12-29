"""VitroMap: Cryo-EM single-particle reconstruction and ligand-fitting suite."""

from __future__ import annotations

from .calibration import (
    fit_rosenthal_henderson,
    run_full_calibration_suite,
    run_rosenthal_henderson_experiment,
    run_sobol_sensitivity_analysis,
)
from .constants import electron_wavelength_angstrom, interaction_parameter, point_group_matrices
from .ligand_fit import (
    compute_difference_map,
    compute_ligand_validation_metrics,
    detect_difference_blobs,
    fit_ligand_into_difference_map,
)
from .micrograph import (
    align_movie_frames,
    extract_and_normalize_particles,
    pick_particles,
    simulate_micrograph_movie,
)
from .models import (
    AtomicStructure,
    CTFParameters,
    DoseSeriesConfig,
    EulerPose,
    MRCVolume,
    MicroscopeOptics,
    ParticleStack,
    ReconstructionConfig,
)
from .optics import (
    apply_ctf_to_image,
    dose_weight_filters,
    estimate_ctf_astigmatic,
    evaluate_ctf_2d,
    phase_flip_image,
    wiener_filter_image,
)
from .projection import (
    backproject_weighted_fourier,
    enforce_friedel_symmetry,
    generate_so3_grid,
    project_volume_fourier,
    project_volume_radon,
)
from .refinement import classify_3d_em, reconstruct_gold_standard_em, simulate_particle_stack
from .resolution import (
    compute_atom_resolvability,
    compute_fsc_curve,
    compute_fsc_report,
    compute_local_resolution,
    sharpen_map_guinier,
)
from .scattering import (
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    build_symmetric_oligomer,
    compute_structure_factors,
    synthesize_potential_map,
)
from .variability import morph_along_mode, run_3d_variability_analysis

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "AtomicStructure",
    "CTFParameters",
    "DoseSeriesConfig",
    "EulerPose",
    "MRCVolume",
    "MicroscopeOptics",
    "ParticleStack",
    "ReconstructionConfig",
    "align_movie_frames",
    "apply_ctf_to_image",
    "backproject_weighted_fourier",
    "build_gpcr_receptor_phantom",
    "build_quinazoline_ligand",
    "build_symmetric_oligomer",
    "classify_3d_em",
    "compute_atom_resolvability",
    "compute_difference_map",
    "compute_fsc_curve",
    "compute_fsc_report",
    "compute_ligand_validation_metrics",
    "compute_local_resolution",
    "compute_structure_factors",
    "detect_difference_blobs",
    "dose_weight_filters",
    "electron_wavelength_angstrom",
    "enforce_friedel_symmetry",
    "estimate_ctf_astigmatic",
    "evaluate_ctf_2d",
    "extract_and_normalize_particles",
    "fit_ligand_into_difference_map",
    "fit_rosenthal_henderson",
    "generate_so3_grid",
    "interaction_parameter",
    "morph_along_mode",
    "phase_flip_image",
    "pick_particles",
    "point_group_matrices",
    "project_volume_fourier",
    "project_volume_radon",
    "reconstruct_gold_standard_em",
    "run_3d_variability_analysis",
    "run_full_calibration_suite",
    "run_rosenthal_henderson_experiment",
    "run_sobol_sensitivity_analysis",
    "sharpen_map_guinier",
    "simulate_micrograph_movie",
    "simulate_particle_stack",
    "synthesize_potential_map",
    "wiener_filter_image",
]
