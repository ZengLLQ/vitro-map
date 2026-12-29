"""Command-line interface for VitroMap (7 subcommands, pure 7-bit ASCII output)."""

from __future__ import annotations

import argparse
import time
from typing import Any, Dict, Optional, Sequence

import numpy as np

from . import __version__
from .ascii_viz import (
    render_angular_distribution,
    render_blob_table,
    render_fsc_curve,
    render_heatmap_ascii,
    render_ligand_rscc_bars,
    render_ortho_slices,
    render_rosenthal_henderson,
    render_sobol_tornado,
    render_summary_table,
    render_variability_landscape,
)
from .calibration import run_full_calibration_suite
from .models import EulerPose, MicroscopeOptics
from .pipeline import (
    run_heterogeneity_pipeline,
    run_ligand_fitting_pipeline,
    run_micrograph_pipeline,
    run_reconstruction_pipeline,
    write_json_report,
)
from .projection import (
    centered_fftn,
    friedel_symmetry_residual,
    project_volume_fourier,
    project_volume_radon,
)
from .scattering import build_gpcr_receptor_phantom, synthesize_potential_map


def _cmd_simulate(args: argparse.Namespace) -> int:
    res = run_micrograph_pipeline(
        box_size=args.box_size,
        n_particles=args.n_particles,
        pixel_size_a=args.pixel_size,
        seed=args.seed,
    )
    ctf_true = res["ctf_true"]
    ctf_fit = res["ctf_fit"]
    motion = res["motion"]
    picker = res["picker"]

    rows = [
        ["True mean defocus (A)", f"{ctf_true.defocus_mean_a:.1f}"],
        ["Fitted mean defocus (A)", f"{ctf_fit.fitted.defocus_mean_a:.1f}"],
        ["Defocus abs error (A)", f"{abs(ctf_fit.fitted.defocus_mean_a - ctf_true.defocus_mean_a):.1f}"],
        ["CTF Thon-ring R^2", f"{ctf_fit.score_r2:.4f}"],
        ["Motion drift RMSE (px)", f"{(motion.drift_rmse_px or 0.0):.3f}"],
        ["Patch drift RMS (px)", f"{motion.patch_shift_rms_px:.3f}"],
        ["Hot pixels removed", str(motion.hot_pixels_removed)],
        ["Particles picked", str(len(picker.coordinates_px))],
        ["Picker F1 score", f"{(picker.f1 or 0.0):.3f}"],
        ["Picker loc RMSE (px)", f"{(picker.loc_rmse_px or 0.0):.3f}"],
    ]
    print(f"=== VitroMap v{__version__} :: Micrograph Simulation & CTF/Motion/Picking ===")
    print(render_summary_table(["Metric", "Value"], rows))
    print()
    log_ps = np.log(np.maximum(res["power_spectrum"], 1e-12))
    print(render_heatmap_ascii(log_ps, "Aligned Micrograph Log Power Spectrum (Thon Rings)", 12, 34))

    if args.json_out:
        payload: Dict[str, Any] = {
            "command": "simulate",
            "ctf_true_mean_a": ctf_true.defocus_mean_a,
            "ctf_fitted_mean_a": ctf_fit.fitted.defocus_mean_a,
            "ctf_r2": ctf_fit.score_r2,
            "motion_drift_rmse_px": motion.drift_rmse_px,
            "hot_pixels_removed": motion.hot_pixels_removed,
            "picker_f1": picker.f1,
            "picker_count": int(len(picker.coordinates_px)),
        }
        write_json_report(payload, args.json_out)
    return 0


def _cmd_reconstruct(args: argparse.Namespace) -> int:
    rec, stack = run_reconstruction_pipeline(
        box_size=args.box_size,
        n_particles=args.n_particles,
        symmetry=args.symmetry,
        n_iterations=args.iterations,
        pixel_size_a=args.pixel_size,
        seed=args.seed,
        mrc_out=args.mrc_out,
    )
    print(f"=== VitroMap v{__version__} :: Gold-Standard E-M 3D Reconstruction ({rec.symmetry}) ===")
    rows = [
        ["Particles / Box / Apix", f"{stack.n_particles} / {stack.box_size}^3 / {rec.pixel_size_a:.2f} A"],
        ["FSC 0.143 (raw / true)", f"{rec.fsc.res_0143_a:.2f} A / {rec.fsc.res_true_0143_a:.2f} A"],
        ["FSC 0.500", f"{rec.fsc.res_0500_a:.2f} A"],
        ["Guinier B-factor", f"{rec.fsc.guinier_b_a2:.1f} A^2"],
        [
            "Directional cFSC / sphericity",
            f"[{rec.fsc.cfsc_min_a:.2f}, {rec.fsc.cfsc_max_a:.2f}] A / {rec.fsc.sphericity_ratio:.3f}",
        ],
        ["Median pose error (deg)", f"{(rec.angular_error_median_deg or 0.0):.2f}"],
        ["Occupancy entropy ratio", f"{rec.occupancy_entropy_ratio:.3f}"],
        ["Friedel symmetry residual", f"{rec.friedel_residual:.2e}"],
    ]
    if rec.local_resolution is not None:
        lr = rec.local_resolution
        rows.append(["Local res p10/med/p90 (A)", f"{lr.p10_a:.2f} / {lr.median_a:.2f} / {lr.p90_a:.2f}"])
    print(render_summary_table(["Metric", "Value"], rows))
    print()
    print(render_fsc_curve(rec.fsc))
    print()
    print(render_ortho_slices(rec.sharpened_volume, "Sharpened Consensus Map (XY | XZ | YZ)", panel_size=12))
    print()
    print(render_angular_distribution(rec.estimated_poses))

    if args.json_out:
        write_json_report(
            {
                "command": "reconstruct",
                "symmetry": rec.symmetry,
                "res_0143_a": rec.fsc.res_0143_a,
                "res_true_0143_a": rec.fsc.res_true_0143_a,
                "res_0500_a": rec.fsc.res_0500_a,
                "guinier_b_a2": rec.fsc.guinier_b_a2,
                "sphericity_ratio": rec.fsc.sphericity_ratio,
                "pose_error_deg": rec.angular_error_median_deg,
                "friedel_residual": rec.friedel_residual,
                "log_likelihood_history": rec.log_likelihood_history,
            },
            args.json_out,
        )
    return 0


def _cmd_heterogeneity(args: argparse.Namespace) -> int:
    var_res, cls_res = run_heterogeneity_pipeline(
        box_size=args.box_size,
        n_particles=args.n_particles,
        n_modes=args.n_modes,
        pixel_size_a=args.pixel_size,
        seed=args.seed,
    )
    print(f"=== VitroMap v{__version__} :: 3D Variability Analysis & 3D Classification ===")
    rows = [
        ["Modes recovered", str(len(var_res.components))],
        ["Mode 1 variance ratio", f"{var_res.explained_variance_ratio[0]:.3f}"],
        ["Truth coordinate |r|", f"{(var_res.truth_correlation or 0.0):.3f}"],
        ["Free-energy barrier (kcal/mol)", f"{var_res.barrier_kcal:.3f}"],
        ["Metastable basins detected", str(len(var_res.basins))],
        ["3D class occupancies", ", ".join(f"{o:.2f}" for o in cls_res.occupancies)],
        ["3D classification purity", f"{(cls_res.purity or 0.0):.3f}"],
    ]
    print(render_summary_table(["Metric", "Value"], rows))
    print()
    print(render_variability_landscape(var_res))

    if args.json_out:
        write_json_report(
            {
                "command": "heterogeneity",
                "explained_variance_ratio": var_res.explained_variance_ratio,
                "truth_correlation": var_res.truth_correlation,
                "barrier_kcal": var_res.barrier_kcal,
                "class_occupancies": cls_res.occupancies,
                "classification_purity": cls_res.purity,
            },
            args.json_out,
        )
    return 0


def _cmd_fit_ligand(args: argparse.Namespace) -> int:
    res = run_ligand_fitting_pipeline(
        box_size=args.box_size,
        n_orientations=args.n_orientations,
        pixel_size_a=args.pixel_size,
        seed=args.seed,
    )
    print(f"=== VitroMap v{__version__} :: Fo-Fc Difference Map & Ligand Fitting ===")
    rows = [
        [
            "Selected blob peak / mass",
            f"{res.selected_blob.peak_sigma:.2f} sig / {res.selected_blob.integrated_sigma:.1f} sig",
        ],
        ["Map score (init -> refined)", f"{res.initial_map_score:.2f} -> {res.refined_map_score:.2f}"],
        ["Rotatable torsions refined", str(res.n_torsions_refined)],
        ["Ligand RSCC / RSR", f"{res.rscc:.3f} / {res.rsr:.3f}"],
        ["Clash score (per 1000 atoms)", f"{res.clash_score:.2f}"],
        ["Bond / Angle RMSZ", f"{res.bond_rmsz:.3f} / {res.angle_rmsz:.3f}"],
        ["RMSD to crystal pose (A)", f"{(res.rmsd_to_truth_a or 0.0):.3f}"],
    ]
    print(render_summary_table(["Metric", "Value"], rows))
    print()
    print("Detected Fo-Fc Blobs:")
    print(render_blob_table(res.detected_blobs))
    print()
    names = [a.name for a in res.fitted_ligand.atoms]
    print(render_ligand_rscc_bars(names, res.atom_edia))

    if args.json_out:
        write_json_report(
            {
                "command": "fit-ligand",
                "rscc": res.rscc,
                "rsr": res.rsr,
                "clash_score": res.clash_score,
                "bond_rmsz": res.bond_rmsz,
                "angle_rmsz": res.angle_rmsz,
                "rmsd_to_truth_a": res.rmsd_to_truth_a,
                "selected_blob_centroid_a": list(res.selected_blob.centroid_a),
            },
            args.json_out,
        )
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    rep = run_full_calibration_suite(box_size=args.box_size, pixel_size_a=args.pixel_size, seed=args.seed)
    print(f"=== VitroMap v{__version__} :: Calibration, B-Factor Scaling & Sobol UQ ===")
    rows = [
        ["CTF defocus err / R^2", f"{rep.ctf_defocus_err_a:.1f} A / {rep.ctf_r2:.4f}"],
        ["Motion RMSE (px)", f"{rep.motion_rmse_px:.3f}"],
        ["Picker F1", f"{rep.picker_f1:.3f}"],
        ["Slice vs Radon corr", f"{rep.slice_vs_radon_corr:.4f}"],
        ["Reconstruction FSC 0.143", f"{rep.reconstruction_res_a:.2f} A"],
        ["Median pose error (deg)", f"{rep.pose_median_err_deg:.2f}"],
        ["Ligand RMSD / RSCC", f"{rep.ligand_rmsd_a:.3f} A / {rep.ligand_rscc:.3f}"],
        ["Overall RH B-factor (A^2)", f"{rep.rosenthal_henderson.overall_b_factor_a2:.1f}"],
    ]
    print(render_summary_table(["Calibration Metric", "Value"], rows))
    print()
    print(render_rosenthal_henderson(rep.rosenthal_henderson))
    print()
    print(render_sobol_tornado(rep.sensitivity))

    if args.json_out:
        write_json_report(
            {
                "command": "calibrate",
                "ctf_defocus_err_a": rep.ctf_defocus_err_a,
                "motion_rmse_px": rep.motion_rmse_px,
                "picker_f1": rep.picker_f1,
                "slice_vs_radon_corr": rep.slice_vs_radon_corr,
                "ligand_rmsd_a": rep.ligand_rmsd_a,
                "ligand_rscc": rep.ligand_rscc,
                "rh_b_factor_a2": rep.rosenthal_henderson.overall_b_factor_a2,
                "sobol_s1": rep.sensitivity.sobol_s1,
                "sobol_st": rep.sensitivity.sobol_st,
            },
            args.json_out,
        )
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    print(f"=== VitroMap v{__version__} :: Conservation & Performance Benchmarks ===")
    t0 = time.perf_counter()
    box = args.box_size
    apix = args.pixel_size
    receptor, _ = build_gpcr_receptor_phantom(hinge_state=0.0)
    vol = synthesize_potential_map(receptor, box, apix, extra_b_factor=45.0)
    t_syn = time.perf_counter() - t0

    # Parseval energy conservation check
    f_vol = centered_fftn(vol)
    e_real = float(np.sum(vol * vol))
    e_four = float(np.sum(f_vol.real**2 + f_vol.imag**2)) / float(vol.size)
    parseval_rel = abs(e_real - e_four) / max(e_real, 1e-12)

    # Friedel symmetry residual on real-space FFT
    friedel_res = friedel_symmetry_residual(f_vol)

    # Central-slice vs Radon projection agreement
    t1 = time.perf_counter()
    pose = EulerPose(0.9, 1.1, 0.4)
    pf = project_volume_fourier(vol, pose, pixel_size_a=apix)
    t_slice = time.perf_counter() - t1
    pr = project_volume_radon(vol, pose, pixel_size_a=apix)
    slice_corr = float(np.corrcoef(pf.ravel(), pr.ravel())[0, 1])

    # Electron wavelength check at 300 kV
    optics = MicroscopeOptics(voltage_kv=300.0, pixel_size_a=apix)

    # Ligand fitting throughput
    t2 = time.perf_counter()
    lig_res = run_ligand_fitting_pipeline(box_size=box, n_orientations=24, pixel_size_a=apix, seed=args.seed)
    t_lig = time.perf_counter() - t2

    rows = [
        ["Potential map synthesis", f"{t_syn * 1000:.1f} ms ({receptor.n_atoms} atoms -> {box}^3)"],
        ["Relativistic lambda (300 kV)", f"{optics.wavelength_a:.6f} A"],
        ["Parseval energy rel. error", f"{parseval_rel:.2e}"],
        ["Friedel symmetry residual", f"{friedel_res:.2e}"],
        ["Fourier-slice latency", f"{t_slice * 1000:.2f} ms"],
        ["Fourier-slice vs Radon r", f"{slice_corr:.5f}"],
        ["Ligand fit runtime / RMSD", f"{t_lig:.2f} s / {(lig_res.rmsd_to_truth_a or 0.0):.3f} A"],
    ]
    print(render_summary_table(["Benchmark", "Result"], rows))
    if args.json_out:
        write_json_report(
            {
                "command": "benchmark",
                "parseval_rel_error": parseval_rel,
                "friedel_residual": friedel_res,
                "slice_vs_radon_corr": slice_corr,
                "wavelength_300kv_a": optics.wavelength_a,
                "ligand_rmsd_a": lig_res.rmsd_to_truth_a,
            },
            args.json_out,
        )
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    print(f"=== VitroMap v{__version__} :: Full Structure-Based Drug Discovery Demo ===")
    print("Stage 1/4: Micrograph movie drift, CTF estimation, and particle picking...")
    m_res = run_micrograph_pipeline(
        box_size=args.box_size, n_particles=8, pixel_size_a=args.pixel_size, seed=args.seed
    )
    df_err = abs(m_res["ctf_fit"].fitted.defocus_mean_a - m_res["ctf_true"].defocus_mean_a)
    print(f"  CTF err={df_err:.1f} A, "
          f"motion RMSE={m_res['motion'].drift_rmse_px:.3f} px, picker F1={m_res['picker'].f1:.3f}")

    print("Stage 2/4: Gold-standard half-map Bayesian E-M reconstruction & FSC...")
    rec, _ = run_reconstruction_pipeline(
        box_size=args.box_size, n_particles=args.n_particles, symmetry="C1",
        n_iterations=2, pixel_size_a=args.pixel_size, seed=args.seed,
    )
    print(render_fsc_curve(rec.fsc, width=48, height=9))

    print("\nStage 3/4: Continuous 3D Variability Analysis & Free-Energy Landscape...")
    var_res, cls_res = run_heterogeneity_pipeline(
        box_size=args.box_size, n_particles=args.n_particles, n_modes=2,
        pixel_size_a=args.pixel_size, seed=args.seed,
    )
    print(render_variability_landscape(var_res, width=40, height=7))
    print(f"  3D classification purity: {(cls_res.purity or 0.0):.3f}")

    print("\nStage 4/4: Fo-Fc difference-density detection & quinazoline inhibitor fitting...")
    lig = run_ligand_fitting_pipeline(
        box_size=args.box_size, n_orientations=32, pixel_size_a=args.pixel_size, seed=args.seed
    )
    print(f"  RSCC={lig.rscc:.3f}, RSR={lig.rsr:.3f}, RMSD={(lig.rmsd_to_truth_a or 0.0):.3f} A, "
          f"clash={lig.clash_score:.1f}/1000, bond_RMSZ={lig.bond_rmsz:.3f}")
    if args.json_out:
        write_json_report(
            {
                "command": "demo",
                "ctf_r2": m_res["ctf_fit"].score_r2,
                "res_0143_a": rec.fsc.res_0143_a,
                "var_truth_corr": var_res.truth_correlation,
                "classification_purity": cls_res.purity,
                "ligand_rscc": lig.rscc,
                "ligand_rmsd_a": lig.rmsd_to_truth_a,
            },
            args.json_out,
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Construct the top-level ``vitro-map`` CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="vitro-map",
        description=(
            "VitroMap: Cryo-EM single-particle reconstruction, heterogeneity, "
            "and ligand fitting suite."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--box-size", type=int, default=24, help="Cubic grid dimension in voxels.")
        p.add_argument("--pixel-size", type=float, default=1.5, help="Isotropic voxel spacing in Angstroms.")
        p.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed.")
        p.add_argument("--json-out", type=str, default=None, help="Optional JSON telemetry output path.")

    p_sim = sub.add_parser(
        "simulate", help="Simulate cryo-EM movie, correct motion, fit CTF, pick particles."
    )
    add_common(p_sim)
    p_sim.add_argument("--n-particles", type=int, default=12, help="Number of planted particles.")
    p_sim.set_defaults(func=_cmd_simulate)

    p_rec = sub.add_parser("reconstruct", help="Run gold-standard half-map Bayesian E-M reconstruction.")
    add_common(p_rec)
    p_rec.add_argument("--n-particles", type=int, default=32, help="Number of simulated particles.")
    p_rec.add_argument("--symmetry", type=str, default="C1", help="Point-group symmetry (C1..C4, D2..D4).")
    p_rec.add_argument("--iterations", type=int, default=3, help="Number of E-M refinement iterations.")
    p_rec.add_argument(
        "--mrc-out", type=str, default=None, help="Optional MRC2014 sharpened map output path."
    )
    p_rec.set_defaults(func=_cmd_reconstruct)

    p_het = sub.add_parser("heterogeneity", help="Run 3DVA continuous variability and 3D classification.")
    add_common(p_het)
    p_het.add_argument("--n-particles", type=int, default=36, help="Number of simulated particles.")
    p_het.add_argument("--n-modes", type=int, default=2, help="Number of 3DVA eigen-volumes.")
    p_het.set_defaults(func=_cmd_heterogeneity)

    p_lig = sub.add_parser("fit-ligand", help="Detect Fo-Fc pocket density and refine small-molecule ligand.")
    add_common(p_lig)
    p_lig.add_argument("--n-orientations", type=int, default=48, help="Global SO(3) rigid search count.")
    p_lig.set_defaults(func=_cmd_fit_ligand)

    p_cal = sub.add_parser("calibrate", help="Run recovery calibration, RH scaling, and Sobol sensitivity.")
    add_common(p_cal)
    p_cal.set_defaults(func=_cmd_calibrate)

    p_ben = sub.add_parser("benchmark", help="Run conservation-law and latency benchmarks.")
    add_common(p_ben)
    p_ben.set_defaults(func=_cmd_benchmark)

    p_dem = sub.add_parser("demo", help="Execute full 4-stage cryo-EM drug discovery demonstration.")
    add_common(p_dem)
    p_dem.add_argument("--n-particles", type=int, default=28, help="Number of particles per demo stage.")
    p_dem.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
