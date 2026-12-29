"""Example 02: Gold-standard half-map Bayesian E-M 3D reconstruction (C1 and C4).

Demonstrates independent Half-A / Half-B expectation-maximization refinement,
Chen et al. (2013) high-resolution phase-randomization noise-substitution FSC,
directional conical FSC anisotropy diagnostics, sliding-window local resolution,
and Rosenthal-Henderson Guinier B-factor sharpening.
"""

from __future__ import annotations

from vitro_map.ascii_viz import (
    render_angular_distribution,
    render_fsc_curve,
    render_ortho_slices,
    render_summary_table,
)
from vitro_map.models import MicroscopeOptics, ReconstructionConfig
from vitro_map.refinement import reconstruct_gold_standard_em, simulate_particle_stack
from vitro_map.scattering import build_symmetric_oligomer, synthesize_potential_map


def main() -> None:
    box_size = 24
    pixel_size_a = 1.5
    optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=pixel_size_a)
    oligomer = build_symmetric_oligomer(symmetry="C4")
    vol_true = synthesize_potential_map(oligomer, box_size, pixel_size_a, extra_b_factor=45.0)

    stack = simulate_particle_stack(
        vol_true, n_particles=36, optics=optics, snr=0.85, max_shift_a=0.5, seed=202
    )
    cfg = ReconstructionConfig(
        symmetry="C4",
        n_iterations=3,
        n_views_initial=36,
        n_psi_initial=6,
        shift_range_px=0,
        gold_standard=True,
        seed=202,
    )
    rec = reconstruct_gold_standard_em(stack, cfg, initial_volume=vol_true, compute_local_res=True)

    print("Example 02 :: Gold-Standard Half-Map Bayesian E-M Reconstruction (C4 Tetramer)")
    lr_str = (
        f"{rec.local_resolution.p10_a:.2f} / {rec.local_resolution.median_a:.2f} / "
        f"{rec.local_resolution.p90_a:.2f} A"
        if rec.local_resolution is not None
        else "n/a"
    )
    print(
        render_summary_table(
            ["Metric", "Value"],
            [
                ["Point group / Box / Particles", f"{rec.symmetry} / {box_size}^3 / {stack.n_particles}"],
                ["Gold-standard FSC 0.143 (raw)", f"{rec.fsc.res_0143_a:.2f} A"],
                ["Chen noise-substituted FSC 0.143", f"{rec.fsc.res_true_0143_a:.2f} A"],
                ["FSC 0.500", f"{rec.fsc.res_0500_a:.2f} A"],
                ["Guinier B-factor", f"{rec.fsc.guinier_b_a2:.1f} A^2"],
                [
                    "cFSC anisotropy / sphericity",
                    f"[{rec.fsc.cfsc_min_a:.2f}, {rec.fsc.cfsc_max_a:.2f}] A / "
                    f"{rec.fsc.sphericity_ratio:.3f}",
                ],
                ["Local resolution p10/med/p90", lr_str],
                ["Symmetry-aware pose error", f"{(rec.angular_error_median_deg or 0.0):.2f} deg"],
                ["Friedel Hermitian residual", f"{rec.friedel_residual:.2e}"],
            ],
        )
    )
    print()
    print(render_fsc_curve(rec.fsc))
    print()
    print(
        render_ortho_slices(
            rec.sharpened_volume, "Sharpened C4 Tetramer Map (XY | XZ | YZ)", panel_size=12
        )
    )
    print()
    print(render_angular_distribution(rec.estimated_poses))


if __name__ == "__main__":
    main()
