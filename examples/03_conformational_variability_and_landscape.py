"""Example 03: Continuous 3D Variability Analysis (3DVA) and Boltzmann Free-Energy Landscape.

Simulates a flexible GPCR extracellular lid switching between closed and open
conformational basins, recovers continuous 3D eigen-volumes and latent reaction
coordinates via CTF-aware alternating least squares, separates the states with
2-class 3D classification, and computes the free-energy barrier in kcal/mol.
"""

from __future__ import annotations

from vitro_map.ascii_viz import render_summary_table, render_variability_landscape
from vitro_map.models import MicroscopeOptics
from vitro_map.pipeline import simulate_continuous_heterogeneity_stack
from vitro_map.refinement import classify_3d_em
from vitro_map.variability import morph_along_mode, run_3d_variability_analysis


def main() -> None:
    box_size = 24
    pixel_size_a = 1.5
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    stack, consensus = simulate_continuous_heterogeneity_stack(
        n_particles=48,
        box_size=box_size,
        pixel_size_a=pixel_size_a,
        optics=optics,
        snr=1.4,
        bimodal=True,
        seed=303,
    )

    var_res = run_3d_variability_analysis(
        stack, consensus, poses=stack.true_poses, n_modes=2, n_iterations=6, temperature_k=298.15, seed=303
    )
    frames = morph_along_mode(var_res, mode_index=0, n_frames=5)
    cls_res = classify_3d_em(stack, n_classes=2, poses=stack.true_poses, n_iterations=4, seed=303)

    print("Example 03 :: 3D Variability Analysis, Free-Energy Landscape & 3D Classification")
    print(
        render_summary_table(
            ["Metric", "Value"],
            [
                ["Particles / Box / T", f"{stack.n_particles} / {box_size}^3 / 298.15 K"],
                [
                    "Mode 1 / Mode 2 var ratio",
                    f"{var_res.explained_variance_ratio[0]:.3f} / "
                    f"{var_res.explained_variance_ratio[1]:.3f}",
                ],
                ["|r| vs true hinge coordinate", f"{(var_res.truth_correlation or 0.0):.3f}"],
                ["Free-energy saddle barrier", f"{var_res.barrier_kcal:.3f} kcal/mol"],
                ["Morph trajectory frames", f"{len(frames)} volumes generated"],
                ["2-class 3D occupancies", ", ".join(f"{o:.2f}" for o in cls_res.occupancies)],
                ["2-class clustering purity", f"{(cls_res.purity or 0.0):.3f}"],
            ],
        )
    )
    print()
    print(render_variability_landscape(var_res))


if __name__ == "__main__":
    main()
