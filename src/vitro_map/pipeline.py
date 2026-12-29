"""High-level end-to-end cryo-EM workflows and JSON/CSV/MRC telemetry exporters.

Connects atomic phantoms, wave-optics movie simulation, motion correction,
astigmatic CTF estimation, particle picking, gold-standard E-M reconstruction,
3D variability/free-energy mapping, and Fo-Fc ligand fitting into reproducible
single-call pipelines.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .constants import FloatArray
from .ligand_fit import fit_ligand_into_difference_map
from .micrograph import align_movie_frames, pick_particles, simulate_micrograph_movie
from .models import (
    CTFParameters,
    ClassificationResult,
    DoseSeriesConfig,
    EulerPose,
    LigandFitResult,
    MRCVolume,
    MicroscopeOptics,
    ParticleStack,
    ReconstructionConfig,
    ReconstructionResult,
    VariabilityResult,
)
from .optics import compute_power_spectrum, estimate_ctf_astigmatic
from .projection import (
    batch_extract_slices,
    centered_fftn,
    centered_ifft2,
    project_volume_fourier,
    sample_random_poses,
)
from .optics import add_cryoem_noise, evaluate_ctf_2d
from .refinement import classify_3d_em, reconstruct_gold_standard_em, simulate_particle_stack
from .scattering import (
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    build_symmetric_oligomer,
    merge_structures,
    synthesize_potential_map,
)
from .variability import run_3d_variability_analysis


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def write_json_report(payload: Dict[str, Any], path: str | Path) -> Path:
    """Write a deterministic JSON telemetry report using atomic parent creation."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")
    return target


def simulate_continuous_heterogeneity_stack(
    n_particles: int,
    box_size: int,
    pixel_size_a: float,
    optics: MicroscopeOptics,
    snr: float = 1.1,
    bimodal: bool = True,
    seed: int = 13,
) -> Tuple[ParticleStack, FloatArray]:
    """Generate particles sampled along a flexible GPCR extracellular-lid hinge coordinate.

    When ``bimodal=True``, particles populate two metastable wells (closed
    ``xi ~ -0.65`` and open ``xi ~ +0.65``) separated by an energetic barrier,
    ideal for benchmarking both 3DVA Boltzmann free-energy barrier recovery and
    discrete 2-class 3D classification.
    """
    rng = np.random.default_rng(seed)
    n_levels = 9
    levels = np.linspace(-1.0, 1.0, n_levels)
    level_ffts = []
    for lv in levels:
        rec, _ = build_gpcr_receptor_phantom(hinge_state=float(lv), scale=1.0)
        vol = synthesize_potential_map(rec, box_size, pixel_size_a, extra_b_factor=42.0)
        level_ffts.append(centered_fftn(vol))

    consensus_rec, _ = build_gpcr_receptor_phantom(hinge_state=0.0, scale=1.0)
    consensus_vol = synthesize_potential_map(consensus_rec, box_size, pixel_size_a, extra_b_factor=42.0)

    if bimodal:
        classes = [int(i < n_particles // 2) for i in range(n_particles)]
        rng.shuffle(classes)
        latents = np.array(
            [float(np.clip(rng.normal(-0.68 if c == 0 else 0.68, 0.22), -1.0, 1.0)) for c in classes],
            dtype=np.float64,
        )
    else:
        latents = rng.uniform(-1.0, 1.0, size=n_particles)
        classes = [int(v >= 0.0) for v in latents]

    poses = sample_random_poses(n_particles, rng, max_shift_a=0.5)
    freqs = np.fft.fftshift(np.fft.fftfreq(box_size, d=pixel_size_a))
    ky, kx = np.meshgrid(freqs, freqs, indexing="ij")

    images = np.zeros((n_particles, box_size, box_size), dtype=np.float64)
    ctfs: List[CTFParameters] = []
    for i, pose in enumerate(poses):
        lv_idx = int(np.argmin(np.abs(levels - latents[i])))
        slc = batch_extract_slices(level_ffts[lv_idx], [pose])[0]
        df_m = float(rng.uniform(10000.0, 20000.0))
        ctf = CTFParameters(df_m + 350.0, df_m - 350.0, float(rng.uniform(0.0, math.pi)), 35.0)
        ctf_2d = evaluate_ctf_2d(box_size, optics, ctf, include_envelope=True)
        phase = np.exp(-2.0j * math.pi * (kx * pose.shift_x_a + ky * pose.shift_y_a))
        clean = centered_ifft2(slc * phase * ctf_2d)
        images[i] = add_cryoem_noise(clean, snr=snr, rng=rng, ice_pink_alpha=0.25)
        ctfs.append(ctf)

    stack = ParticleStack(
        images=images,
        pixel_size_a=pixel_size_a,
        optics=optics,
        ctfs=ctfs,
        true_poses=poses,
        true_classes=classes,
        true_latents=latents,
    )
    return stack, consensus_vol


def run_micrograph_pipeline(
    box_size: int = 24,
    n_particles: int = 12,
    pixel_size_a: float = 1.5,
    seed: int = 7,
) -> Dict[str, Any]:
    """Run end-to-end movie simulation, motion correction, CTF fit, and picking."""
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    receptor, _ = build_gpcr_receptor_phantom(hinge_state=0.0)
    vol = synthesize_potential_map(receptor, box_size, pixel_size_a, extra_b_factor=45.0)
    tpl = project_volume_fourier(vol, EulerPose(0.0, 0.5 * math.pi, 0.0), pixel_size_a=pixel_size_a)
    ctf_true = CTFParameters(16000.0, 14200.0, 0.55, 40.0)
    dose_cfg = DoseSeriesConfig(n_frames=8, total_dose_e_per_a2=40.0)
    micro_size = max(128, box_size * 5)

    frames, true_shifts, true_coords, _clean = simulate_micrograph_movie(
        tpl, micro_size, n_particles, optics, ctf_true, dose_cfg,
        snr_per_frame=0.8, max_drift_px=3.0, seed=seed,
    )
    motion = align_movie_frames(frames, pixel_size_a, dose_cfg=dose_cfg, true_shifts_px=true_shifts)
    ps = compute_power_spectrum(motion.aligned_micrograph)
    ctf_fit = estimate_ctf_astigmatic(
        ps, optics, defocus_min_a=8000.0, defocus_max_a=26000.0, n_defocus_steps=24
    )
    picker = pick_particles(
        motion.aligned_micrograph, box_size, template=tpl, true_coords_px=true_coords, score_threshold_z=1.8
    )
    return {
        "optics": optics,
        "ctf_true": ctf_true,
        "ctf_fit": ctf_fit,
        "motion": motion,
        "picker": picker,
        "power_spectrum": ps,
    }


def run_reconstruction_pipeline(
    box_size: int = 24,
    n_particles: int = 32,
    symmetry: str = "C1",
    n_iterations: int = 3,
    pixel_size_a: float = 1.5,
    seed: int = 11,
    mrc_out: Optional[str | Path] = None,
) -> Tuple[ReconstructionResult, ParticleStack]:
    """Run gold-standard Bayesian E-M reconstruction on a GPCR or symmetric oligomer."""
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    if symmetry.strip().upper() == "C1":
        struct, _ = build_gpcr_receptor_phantom(hinge_state=0.0)
    else:
        struct = build_symmetric_oligomer(symmetry=symmetry)
    vol_true = synthesize_potential_map(struct, box_size, pixel_size_a, extra_b_factor=45.0)
    stack = simulate_particle_stack(vol_true, n_particles, optics, snr=0.85, max_shift_a=0.5, seed=seed)
    cfg = ReconstructionConfig(
        symmetry=symmetry,
        n_iterations=n_iterations,
        n_views_initial=36,
        n_psi_initial=6,
        shift_range_px=0,
        seed=seed,
    )
    rec = reconstruct_gold_standard_em(stack, cfg, initial_volume=vol_true, compute_local_res=True)
    if mrc_out is not None:
        MRCVolume(rec.sharpened_volume, pixel_size_a, label=f"VitroMap {symmetry}").save_mrc(mrc_out)
    return rec, stack


def run_heterogeneity_pipeline(
    box_size: int = 24,
    n_particles: int = 36,
    n_modes: int = 2,
    pixel_size_a: float = 1.5,
    seed: int = 13,
) -> Tuple[VariabilityResult, ClassificationResult]:
    """Run both continuous 3DVA and discrete 2-class 3D classification."""
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    stack, consensus = simulate_continuous_heterogeneity_stack(
        n_particles, box_size, pixel_size_a, optics, snr=1.3, bimodal=True, seed=seed
    )
    var_res = run_3d_variability_analysis(
        stack, consensus, poses=stack.true_poses, n_modes=n_modes, n_iterations=5, seed=seed
    )
    cls_res = classify_3d_em(stack, n_classes=2, poses=stack.true_poses, n_iterations=4, seed=seed)
    return var_res, cls_res


def run_ligand_fitting_pipeline(
    box_size: int = 24,
    n_orientations: int = 48,
    pixel_size_a: float = 1.5,
    seed: int = 17,
) -> LigandFitResult:
    """Run Fo-Fc difference-density detection and restrained quinazoline fitting."""
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    _ = optics
    rng = np.random.default_rng(seed)
    receptor, pocket = build_gpcr_receptor_phantom(hinge_state=0.0)
    true_lig = build_quinazoline_ligand(center=pocket, torsion_angle_rad=0.25)
    holo = merge_structures([receptor, true_lig], name="gpcr_quinazoline")
    obs_vol = synthesize_potential_map(holo, box_size, pixel_size_a, extra_b_factor=42.0)
    obs_vol = obs_vol + rng.normal(0.0, 0.008 * float(np.max(obs_vol)), size=obs_vol.shape)
    template_lig = build_quinazoline_ligand(center=(0.0, 0.0, 0.0), torsion_angle_rad=0.95)
    return fit_ligand_into_difference_map(
        obs_vol, receptor, template_lig, pixel_size_a=pixel_size_a,
        n_orientations=n_orientations, extra_b_factor=42.0,
        true_ligand=true_lig, min_blob_sigma=2.0,
    )
