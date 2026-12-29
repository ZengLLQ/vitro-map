"""Example 04: Fo-Fc difference-density detection and restrained quinazoline ligand fitting.

Builds an apo GPCR receptor and a quinazoline inhibitor placed in its
orthosteric pocket, generates a noisy holo cryo-EM density map, detects the
positive Fo-Fc pocket blob without prior pocket coordinates, performs global
Fibonacci SO(3) rigid placement followed by multi-start rigid + torsional
L-BFGS-B refinement, and validates RSCC, RSR, EDIA, clashes, RMSZ, and RMSD.
"""

from __future__ import annotations

import numpy as np

from vitro_map.ascii_viz import render_blob_table, render_ligand_rscc_bars, render_summary_table
from vitro_map.ligand_fit import fit_ligand_into_difference_map
from vitro_map.scattering import (
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    merge_structures,
    synthesize_potential_map,
)


def main() -> None:
    box_size = 24
    pixel_size_a = 1.5
    rng = np.random.default_rng(404)

    receptor, pocket = build_gpcr_receptor_phantom(hinge_state=0.0)
    true_ligand = build_quinazoline_ligand(center=pocket, torsion_angle_rad=0.25)
    holo_complex = merge_structures([receptor, true_ligand], name="gpcr_quinazoline_holo")
    obs_map = synthesize_potential_map(holo_complex, box_size, pixel_size_a, extra_b_factor=42.0)
    obs_map = obs_map + rng.normal(0.0, 0.008 * float(np.max(obs_map)), size=obs_map.shape)

    # Start from a perturbed conformer at the origin (blind to the true pocket coordinates)
    template_ligand = build_quinazoline_ligand(center=(0.0, 0.0, 0.0), torsion_angle_rad=1.0)
    result = fit_ligand_into_difference_map(
        observed_volume=obs_map,
        receptor_model=receptor,
        template_ligand=template_ligand,
        pixel_size_a=pixel_size_a,
        n_orientations=64,
        extra_b_factor=42.0,
        true_ligand=true_ligand,
        min_blob_sigma=2.0,
    )

    print("Example 04 :: Fo-Fc Difference-Density Pocket Detection & Ligand Fitting")
    print(
        render_summary_table(
            ["Validation Metric", "Value"],
            [
                ["True pocket center (A)", f"({pocket[0]:+.2f}, {pocket[1]:+.2f}, {pocket[2]:+.2f})"],
                [
                    "Detected blob centroid (A)",
                    f"({result.selected_blob.centroid_a[0]:+.2f}, "
                    f"{result.selected_blob.centroid_a[1]:+.2f}, "
                    f"{result.selected_blob.centroid_a[2]:+.2f})",
                ],
                [
                    "Map fitness (init -> refined)",
                    f"{result.initial_map_score:.2f} -> {result.refined_map_score:.2f}",
                ],
                ["Rotatable torsions refined", str(result.n_torsions_refined)],
                ["RSCC / RSR", f"{result.rscc:.3f} / {result.rsr:.3f}"],
                ["Clash score (per 1000 atoms)", f"{result.clash_score:.2f}"],
                ["Bond / Angle RMSZ", f"{result.bond_rmsz:.3f} / {result.angle_rmsz:.3f}"],
                ["Heavy-atom RMSD to truth", f"{(result.rmsd_to_truth_a or 0.0):.3f} A"],
            ],
        )
    )
    print()
    print(render_blob_table(result.detected_blobs))
    print()
    print(render_ligand_rscc_bars([a.name for a in result.fitted_ligand.atoms], result.atom_edia))


if __name__ == "__main__":
    main()
