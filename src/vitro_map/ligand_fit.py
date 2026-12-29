"""Difference-density (Fo-Fc) pocket detection, rigid docking, and ligand refinement.

Implements Fourier amplitude/B-factor scaled ``Fo - Fc`` difference maps,
connected-component positive-density blob ranking, Fibonacci SO(3) rigid-body
docking with steric-clash penalties, stereochemical bond/angle restraint energy
functions, Rodrigues rotatable-torsion parameterization, bounded L-BFGS-B
real-space refinement, and validation metrics (RSCC, RSR, EDIA-like atom
density support, clash score, bond/angle RMSZ, and crystal-pose RMSD).
"""

from __future__ import annotations

import collections
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import label as nd_label, map_coordinates
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation

from .constants import FloatArray, get_vdw_radius
from .models import AtomicStructure, DifferenceBlob, LigandFitResult
from .projection import centered_fftn, generate_so3_grid
from .scattering import synthesize_potential_map


def compute_difference_map(
    observed_volume: FloatArray,
    receptor_model: AtomicStructure,
    pixel_size_a: float,
    extra_b_factor: float = 35.0,
) -> Tuple[FloatArray, FloatArray, float]:
    """Compute a globally scaled and noise-normalized ``Fo - Fc`` difference map.

    Fits optimal scalar amplitude ``s`` matching ``F_obs`` to ``s * F_calc``
    across non-zero Fourier modes, subtracts the calculated apo receptor map,
    and normalizes residuals by robust MAD-based map noise ``sigma``.

    Returns
    -------
    tuple[FloatArray, FloatArray, float]
        ``(diff_map_sigma, scaled_fc_map, sigma_raw)``.
    """
    n = observed_volume.shape[0]
    fc_raw = synthesize_potential_map(
        receptor_model, n, pixel_size_a, extra_b_factor=extra_b_factor
    )
    f_obs = centered_fftn(observed_volume)
    f_calc = centered_fftn(fc_raw)
    denom = float(np.sum((f_calc.real**2 + f_calc.imag**2)))
    scale = float(np.sum((f_obs * np.conj(f_calc)).real) / max(denom, 1e-12))
    scale = max(scale, 1e-6)
    fc_scaled = scale * fc_raw
    diff = observed_volume - fc_scaled

    med = float(np.median(diff))
    mad = float(np.median(np.abs(diff - med)))
    sigma = max(1.4826 * mad, float(np.std(diff)) * 0.25, 1e-6)
    return (diff - med) / sigma, fc_scaled, sigma


def detect_difference_blobs(
    diff_map_sigma: FloatArray,
    pixel_size_a: float,
    min_sigma: float = 3.0,
    min_voxels: int = 4,
    max_blobs: int = 6,
) -> List[DifferenceBlob]:
    """Locate and rank connected positive ``Fo - Fc`` difference-density blobs."""
    n = diff_map_sigma.shape[0]
    center = float(n // 2)
    threshold = min_sigma
    binary = diff_map_sigma >= threshold
    if int(np.sum(binary)) < min_voxels:
        # Adapt smoothly to peak density when working with noisy low-res maps
        peak = float(np.max(diff_map_sigma))
        threshold = max(1.0, 0.55 * peak)
        binary = diff_map_sigma >= threshold

    labeled, n_comp = nd_label(binary)
    blobs: List[Tuple[float, DifferenceBlob]] = []
    for cid in range(1, n_comp + 1):
        coords = np.argwhere(labeled == cid)
        if coords.shape[0] < min_voxels:
            continue
        vals = diff_map_sigma[labeled == cid]
        w_sum = max(float(np.sum(vals)), 1e-9)
        cent_zyx = np.sum(coords * vals[:, None], axis=0) / w_sum
        cz, cy, cx = float(cent_zyx[0]), float(cent_zyx[1]), float(cent_zyx[2])
        cent_a = (
            (cx - center) * pixel_size_a,
            (cy - center) * pixel_size_a,
            (cz - center) * pixel_size_a,
        )
        bmin = tuple(int(v) for v in np.min(coords, axis=0))
        bmax = tuple(int(v) for v in np.max(coords, axis=0))
        blob = DifferenceBlob(
            rank=0,
            centroid_a=cent_a,
            centroid_px=(cx, cy, cz),
            peak_sigma=float(np.max(vals)),
            integrated_sigma=w_sum,
            voxel_count=int(coords.shape[0]),
            bbox_min_px=(bmin[0], bmin[1], bmin[2]),
            bbox_max_px=(bmax[0], bmax[1], bmax[2]),
        )
        blobs.append((w_sum, blob))

    if not blobs:
        peak_zyx = np.unravel_index(int(np.argmax(diff_map_sigma)), diff_map_sigma.shape)
        cz, cy, cx = float(peak_zyx[0]), float(peak_zyx[1]), float(peak_zyx[2])
        fallback = DifferenceBlob(
            rank=1,
            centroid_a=(
                (cx - center) * pixel_size_a,
                (cy - center) * pixel_size_a,
                (cz - center) * pixel_size_a,
            ),
            centroid_px=(cx, cy, cz),
            peak_sigma=float(np.max(diff_map_sigma)),
            integrated_sigma=float(np.max(diff_map_sigma)),
            voxel_count=1,
            bbox_min_px=(int(peak_zyx[0]), int(peak_zyx[1]), int(peak_zyx[2])),
            bbox_max_px=(int(peak_zyx[0]), int(peak_zyx[1]), int(peak_zyx[2])),
        )
        return [fallback]

    blobs.sort(key=lambda pair: pair[0], reverse=True)
    ranked: List[DifferenceBlob] = []
    for r, (_, b) in enumerate(blobs[:max_blobs], start=1):
        ranked.append(
            DifferenceBlob(
                rank=r,
                centroid_a=b.centroid_a,
                centroid_px=b.centroid_px,
                peak_sigma=b.peak_sigma,
                integrated_sigma=b.integrated_sigma,
                voxel_count=b.voxel_count,
                bbox_min_px=b.bbox_min_px,
                bbox_max_px=b.bbox_max_px,
            )
        )
    return ranked


def _sample_map_at_coords(volume: FloatArray, coords_a: FloatArray, pixel_size_a: float) -> FloatArray:
    """Trilinearly interpolate a centered 3D map at Cartesian coordinates (A)."""
    c = float(volume.shape[0] // 2)
    gx = coords_a[:, 0] / pixel_size_a + c
    gy = coords_a[:, 1] / pixel_size_a + c
    gz = coords_a[:, 2] / pixel_size_a + c
    return np.asarray(
        map_coordinates(volume, [gz, gy, gx], order=1, mode="constant", cval=0.0),
        dtype=np.float64,
    )


def _rodrigues_rotate_subset(
    coords: FloatArray,
    pivot_idx: int,
    axis_idx: int,
    angle_rad: float,
    moving_indices: Sequence[int],
) -> FloatArray:
    """Rotate a downstream covalent subgraph around bond ``pivot -> axis``."""
    if abs(angle_rad) <= 1e-12 or not moving_indices:
        return coords
    out = coords.copy()
    p0 = out[pivot_idx]
    axis = out[axis_idx] - p0
    norm = float(np.linalg.norm(axis))
    if norm <= 1e-8:
        return out
    u = axis / norm
    c_a, s_a = math.cos(angle_rad), math.sin(angle_rad)
    vecs = out[list(moving_indices)] - p0
    rotated = (
        vecs * c_a
        + np.cross(u, vecs) * s_a
        + (vecs @ u)[:, None] * u[None, :] * (1.0 - c_a)
    )
    out[list(moving_indices)] = p0 + rotated
    return out


def _identify_rotatable_subgraphs(ligand: AtomicStructure) -> List[Tuple[int, int, List[int]]]:
    """Identify downstream atom sets for every acyclic rotatable ligand bond."""
    adj: Dict[int, List[int]] = {i: [] for i in range(ligand.n_atoms)}
    for b in ligand.bonds:
        adj[b.atom_a].append(b.atom_b)
        adj[b.atom_b].append(b.atom_a)

    specs: List[Tuple[int, int, List[int]]] = []
    for b in ligand.bonds:
        if not b.rotatable:
            continue
        # BFS from atom_b without traversing back through atom_a
        visited = {b.atom_a, b.atom_b}
        queue = collections.deque([b.atom_b])
        moving: List[int] = []
        cycle = False
        while queue:
            cur = queue.popleft()
            for nbr in adj[cur]:
                if nbr == b.atom_a and cur != b.atom_b:
                    cycle = True
                    break
                if nbr not in visited:
                    visited.add(nbr)
                    moving.append(nbr)
                    queue.append(nbr)
            if cycle:
                break
        if not cycle and moving:
            specs.append((b.atom_a, b.atom_b, moving))
    return specs


def stereochemical_restraint_energy(
    coords: FloatArray,
    ligand: AtomicStructure,
    receptor_coords: Optional[FloatArray] = None,
    receptor_vdw: Optional[FloatArray] = None,
    k_bond: float = 200.0,
    k_angle: float = 20.0,
    k_clash: float = 8.0,
    clash_allowance_a: float = 0.55,
) -> Tuple[float, float, float, float]:
    """Evaluate covalent bond, bond-angle, and steric clash energies.

    Returns ``(total_energy, e_bond, e_angle, e_clash)``.
    """
    e_bond = 0.0
    for b in ligand.bonds:
        d = float(np.linalg.norm(coords[b.atom_b] - coords[b.atom_a]))
        diff = d - b.target_length
        e_bond += k_bond * diff * diff

    e_angle = 0.0
    for ang in ligand.angles:
        u = coords[ang.atom_a] - coords[ang.atom_b]
        v = coords[ang.atom_c] - coords[ang.atom_b]
        nu = float(np.linalg.norm(u))
        nv = float(np.linalg.norm(v))
        if nu > 1e-8 and nv > 1e-8:
            cos_t = float(np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0))
            delta = math.acos(cos_t) - ang.target_rad
            e_angle += k_angle * delta * delta

    e_clash = 0.0
    if receptor_coords is not None and receptor_vdw is not None and len(receptor_coords) > 0:
        lig_vdw = np.asarray([get_vdw_radius(a.element) for a in ligand.atoms], dtype=np.float64)
        dists = np.linalg.norm(coords[:, None, :] - receptor_coords[None, :, :], axis=2)
        min_d = lig_vdw[:, None] + receptor_vdw[None, :] - clash_allowance_a
        overlap = np.maximum(0.0, min_d - dists)
        e_clash = float(k_clash * np.sum(overlap * overlap))

    return e_bond + e_angle + e_clash, e_bond, e_angle, e_clash


def compute_ligand_validation_metrics(
    fitted_ligand: AtomicStructure,
    receptor: AtomicStructure,
    observed_volume: FloatArray,
    pixel_size_a: float,
    extra_b_factor: float = 35.0,
) -> Tuple[float, float, FloatArray, float, float, float]:
    """Compute RSCC, RSR, atom EDIA-like support, clash score, bond/angle RMSZ."""
    n = observed_volume.shape[0]
    c = float(n // 2)
    lig_coords = fitted_ligand.coordinates()
    rec_coords = receptor.coordinates()
    lig_map = synthesize_potential_map(fitted_ligand, n, pixel_size_a, extra_b_factor=extra_b_factor)

    # Ligand mask within 2.5 A of any ligand atom
    coords_1d = (np.arange(n, dtype=np.float64) - c) * pixel_size_a
    zz, yy, xx = np.meshgrid(coords_1d, coords_1d, coords_1d, indexing="ij")
    pts = np.stack((xx, yy, zz), axis=-1)
    min_d2 = np.full((n, n, n), np.inf, dtype=np.float64)
    for lc in lig_coords:
        d2 = np.sum((pts - lc[None, None, None, :]) ** 2, axis=-1)
        min_d2 = np.minimum(min_d2, d2)
    mask = min_d2 <= (2.8**2)
    if int(np.sum(mask)) < 4:
        mask = lig_map > 0.05 * max(float(np.max(lig_map)), 1e-9)

    obs_m = observed_volume[mask]
    calc_m = lig_map[mask]
    # Pearson correlation (RSCC)
    o0 = obs_m - float(np.mean(obs_m))
    c0 = calc_m - float(np.mean(calc_m))
    den = math.sqrt(max(float(np.sum(o0 * o0)) * float(np.sum(c0 * c0)), 0.0))
    rscc = float(np.sum(o0 * c0) / den) if den > 1e-12 else 0.0

    # Real-space R-factor after non-negative amplitude scaling
    scale = float(np.sum(obs_m * calc_m) / max(float(np.sum(calc_m * calc_m)), 1e-12))
    obs_p = np.maximum(obs_m, 0.0)
    calc_p = np.maximum(scale * calc_m, 0.0)
    rsr_den = float(np.sum(obs_p + calc_p))
    rsr = float(np.sum(np.abs(obs_p - calc_p)) / rsr_den) if rsr_den > 1e-12 else 1.0

    # EDIA-inspired per-atom electron-density support relative to peak map value
    atom_vals = _sample_map_at_coords(observed_volume, lig_coords, pixel_size_a)
    ref_peak = max(float(np.percentile(obs_m, 95)), 1e-6)
    edia = np.clip(atom_vals / ref_peak, 0.0, 1.0)

    # Clash score (clashes per 1000 atoms)
    lig_vdw = np.asarray([get_vdw_radius(a.element) for a in fitted_ligand.atoms], dtype=np.float64)
    rec_vdw = np.asarray([get_vdw_radius(a.element) for a in receptor.atoms], dtype=np.float64)
    dists = np.linalg.norm(lig_coords[:, None, :] - rec_coords[None, :, :], axis=2)
    clashes = int(np.sum(dists < (lig_vdw[:, None] + rec_vdw[None, :] - 0.55)))
    total_atoms = max(1, fitted_ligand.n_atoms + receptor.n_atoms)
    clash_score = 1000.0 * clashes / float(total_atoms)

    # Covalent geometry RMSZ
    if fitted_ligand.bonds:
        b_z = [
            (
                (float(np.linalg.norm(lig_coords[b.atom_b] - lig_coords[b.atom_a])) - b.target_length)
                / 0.02
            ) ** 2
            for b in fitted_ligand.bonds
        ]
        bond_rmsz = math.sqrt(sum(b_z) / len(b_z))
    else:
        bond_rmsz = 0.0

    if fitted_ligand.angles:
        a_z: List[float] = []
        for ang in fitted_ligand.angles:
            u = lig_coords[ang.atom_a] - lig_coords[ang.atom_b]
            v = lig_coords[ang.atom_c] - lig_coords[ang.atom_b]
            denom_uv = max(float(np.linalg.norm(u) * np.linalg.norm(v)), 1e-12)
            cos_t = float(np.clip(np.dot(u, v) / denom_uv, -1.0, 1.0))
            a_z.append(((math.acos(cos_t) - ang.target_rad) / math.radians(2.5)) ** 2)
        angle_rmsz = math.sqrt(sum(a_z) / len(a_z))
    else:
        angle_rmsz = 0.0

    return rscc, rsr, edia, clash_score, bond_rmsz, angle_rmsz


def fit_ligand_into_difference_map(
    observed_volume: FloatArray,
    receptor_model: AtomicStructure,
    template_ligand: AtomicStructure,
    pixel_size_a: float,
    n_orientations: int = 48,
    extra_b_factor: float = 35.0,
    true_ligand: Optional[AtomicStructure] = None,
    min_blob_sigma: float = 3.0,
) -> LigandFitResult:
    """Detect binding-site ``Fo - Fc`` density and fit/refine a small-molecule ligand.

    Pipeline
    --------
    1. Compute amplitude-scaled, noise-normalized ``Fo - Fc`` difference map.
    2. Rank connected positive blobs and select the highest-mass pocket blob.
    3. Globally screen rigid orientations around the blob centroid maximizing
       difference-map overlap minus receptor steric clash penalty.
    4. Jointly refine 6 rigid DOFs + rotatable bond torsion angles via bounded
       L-BFGS-B optimization balancing map density against covalent geometry
       and steric clash restraints.
    5. Report RSCC, RSR, atom EDIA support, clash score, RMSZ, and optional RMSD.
    """
    diff_sigma, _fc_scaled, _sigma = compute_difference_map(
        observed_volume, receptor_model, pixel_size_a, extra_b_factor=extra_b_factor
    )
    blobs = detect_difference_blobs(diff_sigma, pixel_size_a, min_sigma=min_blob_sigma)
    selected = blobs[0]
    blob_center = np.asarray(selected.centroid_a, dtype=np.float64)

    rec_coords = receptor_model.coordinates()
    rec_vdw = np.asarray([get_vdw_radius(a.element) for a in receptor_model.atoms], dtype=np.float64)
    base_coords = template_ligand.coordinates() - np.mean(template_ligand.coordinates(), axis=0)
    atom_weights = np.asarray(
        [1.5 if a.element.capitalize() in ("F", "S", "Cl", "P") else 1.0 for a in template_ligand.atoms],
        dtype=np.float64,
    )

    # Build Fibonacci SO(3) rigid search grid
    n_views = max(8, n_orientations // 4)
    poses = generate_so3_grid(n_views=n_views, n_psi=4, symmetry="C1")

    scored_candidates: List[Tuple[float, FloatArray, FloatArray]] = []
    for p in poses:
        rot = Rotation.from_euler("ZYZ", [p.rot_rad, p.tilt_rad, p.psi_rad]).as_matrix()
        cand = base_coords @ rot.T + blob_center
        map_score = float(np.sum(atom_weights * _sample_map_at_coords(diff_sigma, cand, pixel_size_a)))
        _, _, _, e_clash = stereochemical_restraint_energy(
            cand, template_ligand, rec_coords, rec_vdw, k_bond=0.0, k_angle=0.0, k_clash=3.5
        )
        total = map_score - e_clash
        scored_candidates.append((total, cand, np.array([p.rot_rad, p.tilt_rad, p.psi_rad])))

    scored_candidates.sort(key=lambda t: t[0], reverse=True)
    best_init_score, best_init_coords, best_euler = scored_candidates[0]
    top_scores = [float(sc[0]) for sc in scored_candidates[:5]]

    # Deduplicated multi-start local rigid + torsional L-BFGS-B refinement
    rot_specs = _identify_rotatable_subgraphs(template_ligand)
    n_tors = len(rot_specs)
    starts = scored_candidates[:min(3, len(scored_candidates))]

    best_obj = float("inf")
    best_coords = best_init_coords.copy()
    best_map_val = best_init_score

    for _s_score, s_coords, s_euler in starts:
        r0 = Rotation.from_euler("ZYZ", s_euler).as_rotvec()

        def apply_dofs(vec: FloatArray) -> FloatArray:
            t_vec = vec[:3]
            r_vec = vec[3:6]
            rot_m = Rotation.from_rotvec(r_vec).as_matrix()
            c_cur = base_coords.copy()
            for ti, (piv, ax, moving) in enumerate(rot_specs):
                c_cur = _rodrigues_rotate_subset(c_cur, piv, ax, float(vec[6 + ti]), moving)
            return np.asarray(c_cur @ rot_m.T + blob_center + t_vec, dtype=np.float64)

        def objective(vec: FloatArray) -> float:
            cand = apply_dofs(vec)
            map_s = float(np.sum(atom_weights * _sample_map_at_coords(diff_sigma, cand, pixel_size_a)))
            e_tot, _, _, _ = stereochemical_restraint_energy(
                cand, template_ligand, rec_coords, rec_vdw, k_bond=100.0, k_angle=12.0, k_clash=5.0
            )
            return -map_s + e_tot

        x0 = np.concatenate([np.zeros(3), r0, np.zeros(n_tors)])
        bounds = (
            [(-3.5, 3.5)] * 3
            + [(float(r0[i]) - math.pi, float(r0[i]) + math.pi) for i in range(3)]
            + [(-math.pi, math.pi)] * n_tors
        )
        res = minimize(objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 65})
        if float(res.fun) < best_obj:
            best_obj = float(res.fun)
            best_coords = apply_dofs(res.x)
            best_map_val = float(
                np.sum(atom_weights * _sample_map_at_coords(diff_sigma, best_coords, pixel_size_a))
            )

    fitted = template_ligand.with_coordinates(best_coords, name=f"{template_ligand.name}_fitted")
    rscc, rsr, edia, clash_score, bond_rmsz, angle_rmsz = compute_ligand_validation_metrics(
        fitted, receptor_model, observed_volume, pixel_size_a, extra_b_factor=extra_b_factor
    )

    rmsd_truth: Optional[float] = None
    if true_ligand is not None and true_ligand.n_atoms == fitted.n_atoms:
        diff_c = fitted.coordinates() - true_ligand.coordinates()
        rmsd_truth = float(math.sqrt(float(np.mean(np.sum(diff_c * diff_c, axis=1)))))

    return LigandFitResult(
        fitted_ligand=fitted,
        difference_map_sigma=diff_sigma,
        detected_blobs=blobs,
        selected_blob=selected,
        top_poses_scores=top_scores,
        rscc=rscc,
        rsr=rsr,
        atom_edia=edia,
        clash_score=clash_score,
        bond_rmsz=bond_rmsz,
        angle_rmsz=angle_rmsz,
        rmsd_to_truth_a=rmsd_truth,
        initial_map_score=float(best_init_score),
        refined_map_score=float(best_map_val),
        n_torsions_refined=n_tors,
    )
