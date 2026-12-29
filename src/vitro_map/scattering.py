"""Atomic Coulomb potential synthesis and synthetic drug-target phantoms.

Implements relativistic five-Gaussian Peng (1996) electron atomic scattering
factors in both Fourier space and real space, symmetry expansion, soft
spherical/cosine solvent masks, and realistic asymmetric receptor/ligand and
symmetric oligomer phantoms suitable for benchmarking cryo-EM reconstruction,
conformational variability analysis, and difference-density ligand fitting.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .constants import (
    FloatArray,
    ComplexArray,
    get_scattering_params,
    ideal_bond_length,
    point_group_matrices,
)
from .models import AngleRestraint, Atom, AtomicStructure, Bond


def electron_scattering_factor(element: str, freq_inv_a: FloatArray, b_factor: float = 0.0) -> FloatArray:
    """Evaluate the Peng 5-Gaussian electron atomic scattering factor ``f_e(k)``.

    Uses ``s = |k| / 2 = sin(theta) / lambda`` and Debye-Waller attenuation
    ``exp(-B * s^2)`` so that ``f_e(0) = sum(a_j)``.

    Parameters
    ----------
    element:
        Chemical element symbol (e.g., ``"C"``, ``"N"``, ``"O"``, ``"S"``).
    freq_inv_a:
        Spatial frequency magnitude ``|k|`` in A^-1.
    b_factor:
        Isotropic Debye-Waller B-factor in A^2.
    """
    a_coeffs, b_coeffs = get_scattering_params(element)
    s2 = 0.25 * np.asarray(freq_inv_a, dtype=np.float64) ** 2
    out = np.zeros_like(s2, dtype=np.float64)
    for a_j, b_j in zip(a_coeffs, b_coeffs):
        out += a_j * np.exp(-(b_j + b_factor) * s2)
    return out


def compute_structure_factors(
    structure: AtomicStructure,
    box_size: int,
    pixel_size_a: float,
    extra_b_factor: float = 0.0,
) -> ComplexArray:
    """Compute exact centered 3D Fourier structure factors ``F(k)`` on a grid.

    Applies the shift convention matching ``fftshift(fftn(ifftshift(vol)))``
    with origin at index ``box_size // 2``:

    ``F(k) = sum_j occ_j * f_j(|k|) * exp(-2*pi*i * k . r_j)``

    To avoid excessive memory on large models, atoms are accumulated in batches.
    """
    freqs = np.fft.fftshift(np.fft.fftfreq(box_size, d=pixel_size_a))
    kz, ky, kx = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky + kz * kz)
    s2 = 0.25 * (k_mag * k_mag)

    # Precompute flat arrays for compact vectorized accumulation
    k_flat = np.stack((kx.ravel(), ky.ravel(), kz.ravel()), axis=1)
    s2_flat = s2.ravel()
    result = np.zeros(k_flat.shape[0], dtype=np.complex128)

    # Group by element for scattering curve reuse
    for atom in structure.atoms:
        if atom.occupancy <= 0.0:
            continue
        a_coeffs, b_coeffs = get_scattering_params(atom.element)
        b_tot = atom.b_factor + extra_b_factor
        f_k = np.zeros_like(s2_flat, dtype=np.float64)
        for a_j, b_j in zip(a_coeffs, b_coeffs):
            f_k += a_j * np.exp(-(b_j + b_tot) * s2_flat)
        phase = -2.0 * math.pi * (k_flat @ np.asarray(atom.coords, dtype=np.float64))
        result += (atom.occupancy * f_k) * np.exp(1j * phase)

    return result.reshape((box_size, box_size, box_size))


def synthesize_potential_map(
    structure: AtomicStructure,
    box_size: int,
    pixel_size_a: float,
    extra_b_factor: float = 0.0,
    cutoff_sigma: float = 4.0,
    normalize_voxel_volume: bool = True,
) -> FloatArray:
    """Synthesize a real-space 3D Coulomb potential map by truncated Gaussian splatting.

    Each Peng Gaussian component ``(a_j, b_j)`` with effective B-factor
    ``b_eff = b_j + B_atom + B_extra`` contributes:

    ``V_j(r) = a_j * (4*pi / b_eff)^(3/2) * exp(-4*pi^2 * r^2 / b_eff)``

    so that the continuous spatial integral over R^3 equals ``sum(a_j)``.

    Parameters
    ----------
    structure:
        Atomic coordinates, elements, occupancies, and B-factors.
    box_size:
        Cubic grid dimension (voxels per side).
    pixel_size_a:
        Isotropic voxel spacing in Angstroms.
    extra_b_factor:
        Additional isotropic blurring B-factor (A^2) to prevent grid aliasing
        at coarser voxel sizes.
    cutoff_sigma:
        Support truncation radius in Gaussian standard deviations.
    normalize_voxel_volume:
        If True, returns potential density in A / A^3 (continuous density whose
        sum times ``pixel_size_a^3`` equals ``sum_i occ_i * sum_j a_ij``).
    """
    if box_size < 8:
        raise ValueError(f"box_size must be >= 8, got {box_size}.")
    if pixel_size_a <= 0.0:
        raise ValueError(f"pixel_size_a must be positive, got {pixel_size_a}.")

    vol = np.zeros((box_size, box_size, box_size), dtype=np.float64)
    center = float(box_size // 2)
    inv_pix = 1.0 / pixel_size_a
    four_pi = 4.0 * math.pi
    four_pi2 = 4.0 * math.pi * math.pi

    for atom in structure.atoms:
        if atom.occupancy <= 0.0:
            continue
        a_coeffs, b_coeffs = get_scattering_params(atom.element)
        ax, ay, az = atom.coords
        gx = ax * inv_pix + center
        gy = ay * inv_pix + center
        gz = az * inv_pix + center
        b_atom = atom.b_factor + extra_b_factor

        max_b = max(b_coeffs) + b_atom
        # Gaussian exp(-4*pi^2 * r^2 / b) = exp(-r^2 / (2*sigma^2)) => sigma = sqrt(b / (8*pi^2))
        max_sigma_px = math.sqrt(max_b / (8.0 * math.pi * math.pi)) * inv_pix
        rad_px = max(2, int(math.ceil(cutoff_sigma * max_sigma_px)))

        x0 = max(0, int(math.floor(gx - rad_px)))
        x1 = min(box_size, int(math.ceil(gx + rad_px)) + 1)
        y0 = max(0, int(math.floor(gy - rad_px)))
        y1 = min(box_size, int(math.ceil(gy + rad_px)) + 1)
        z0 = max(0, int(math.floor(gz - rad_px)))
        z1 = min(box_size, int(math.ceil(gz + rad_px)) + 1)
        if x0 >= x1 or y0 >= y1 or z0 >= z1:
            continue

        xs = (np.arange(x0, x1, dtype=np.float64) - center) * pixel_size_a - ax
        ys = (np.arange(y0, y1, dtype=np.float64) - center) * pixel_size_a - ay
        zs = (np.arange(z0, z1, dtype=np.float64) - center) * pixel_size_a - az
        r2 = zs[:, None, None] ** 2 + ys[None, :, None] ** 2 + xs[None, None, :] ** 2

        patch = np.zeros_like(r2, dtype=np.float64)
        for a_j, b_j in zip(a_coeffs, b_coeffs):
            b_eff = max(b_j + b_atom, 1e-4)
            pref = atom.occupancy * a_j * (four_pi / b_eff) ** 1.5
            patch += pref * np.exp(-(four_pi2 / b_eff) * r2)
        vol[z0:z1, y0:y1, x0:x1] += patch

    if not normalize_voxel_volume:
        vol *= pixel_size_a**3
    return vol


def soft_spherical_mask(
    box_size: int,
    radius_fraction: float = 0.44,
    soft_edge_px: float = 3.0,
) -> FloatArray:
    """Create a cosine-tapered spherical solvent mask in ``[0, 1]``."""
    center = float(box_size // 2)
    coords = np.arange(box_size, dtype=np.float64) - center
    zz, yy, xx = np.meshgrid(coords, coords, coords, indexing="ij")
    rr = np.sqrt(xx * xx + yy * yy + zz * zz)
    r_inner = radius_fraction * box_size
    if soft_edge_px <= 0.0:
        return (rr <= r_inner).astype(np.float64)
    mask = np.ones_like(rr, dtype=np.float64)
    outer = rr >= (r_inner + soft_edge_px)
    taper = (rr > r_inner) & (~outer)
    mask[outer] = 0.0
    mask[taper] = 0.5 * (1.0 + np.cos(math.pi * (rr[taper] - r_inner) / soft_edge_px))
    return mask


def apply_point_group_symmetry(volume: FloatArray, symmetry: str) -> FloatArray:
    """Symmetrize a 3D map by averaging rotated copies over a point group."""
    from scipy.ndimage import affine_transform

    mats = point_group_matrices(symmetry)
    if len(mats) == 1:
        return volume.copy()
    center = np.array([s // 2 for s in volume.shape], dtype=np.float64)
    acc = np.zeros_like(volume, dtype=np.float64)
    for rot in mats:
        # Map output (z, y, x) back to input (z, y, x) via inverse rotation
        rot_zyx = rot[[2, 1, 0], :][:, [2, 1, 0]]
        inv_r = rot_zyx.T
        offset = center - inv_r @ center
        acc += affine_transform(volume, inv_r, offset=offset, order=1, mode="constant", cval=0.0)
    return acc / float(len(mats))


def transform_coordinates(
    coords: FloatArray,
    rotation: FloatArray,
    translation: Optional[FloatArray] = None,
    pivot: Optional[FloatArray] = None,
) -> FloatArray:
    """Apply a 3D rigid transformation ``R (x - p) + p + t``."""
    arr = np.asarray(coords, dtype=np.float64)
    rot = np.asarray(rotation, dtype=np.float64)
    if pivot is None:
        shifted = arr @ rot.T
    else:
        p = np.asarray(pivot, dtype=np.float64)
        shifted = (arr - p) @ rot.T + p
    if translation is not None:
        shifted = shifted + np.asarray(translation, dtype=np.float64)
    return np.asarray(shifted, dtype=np.float64)


def merge_structures(structures: Sequence[AtomicStructure], name: str = "complex") -> AtomicStructure:
    """Concatenate multiple atomic structures with reindexed bonds and angles."""
    atoms: List[Atom] = []
    bonds: List[Bond] = []
    angles: List[AngleRestraint] = []
    offset = 0
    for struct in structures:
        for atom in struct.atoms:
            atoms.append(
                Atom(
                    index=offset + atom.index,
                    element=atom.element,
                    name=atom.name,
                    residue=atom.residue,
                    res_id=atom.res_id,
                    chain=atom.chain,
                    coords=atom.coords,
                    b_factor=atom.b_factor,
                    occupancy=atom.occupancy,
                )
            )
        for bond in struct.bonds:
            bonds.append(
                Bond(
                    atom_a=offset + bond.atom_a,
                    atom_b=offset + bond.atom_b,
                    order=bond.order,
                    target_length=bond.target_length,
                    rotatable=bond.rotatable,
                )
            )
        for ang in struct.angles:
            angles.append(
                AngleRestraint(
                    atom_a=offset + ang.atom_a,
                    atom_b=offset + ang.atom_b,
                    atom_c=offset + ang.atom_c,
                    target_rad=ang.target_rad,
                    weight=ang.weight,
                )
            )
        offset += len(struct.atoms)
    return AtomicStructure(name=name, atoms=atoms, bonds=bonds, angles=angles)


def build_gpcr_receptor_phantom(
    hinge_state: float = 0.0,
    scale: float = 1.0,
    include_ectodomain: bool = True,
) -> Tuple[AtomicStructure, Tuple[float, float, float]]:
    """Build an asymmetric 7-helix GPCR-like receptor with a ligand pocket.

    The receptor is intentionally strongly asymmetric (varied helix lengths,
    helical tilt angles, an off-axis intracellular lobe, and a hingeable
    extracellular lid controlled by ``hinge_state in [-1, 1]``) so that both
    ``C1`` orientation refinement and continuous 3D variability analysis are
    unambiguously identifiable.

    Returns
    -------
    tuple[AtomicStructure, tuple[float, float, float]]
        ``(receptor_structure, pocket_center_angstroms)``.
    """
    atoms: List[Atom] = []
    idx = 0
    # Asymmetric 7-TM helix layout around an orthosteric cavity centered near (0, 0, 2.5)
    helix_specs = [
        # (x0, y0, z_min, z_max, tilt_x, tilt_y, n_pts, elem_cycle)
        (-7.2, -2.5, -10.0, 9.0, 0.14, -0.05, 11, ("C", "N", "O", "C")),
        (-4.8, 5.2, -9.5, 10.5, -0.10, 0.12, 12, ("C", "C", "N", "S")),
        (1.6, 6.8, -11.0, 9.5, 0.08, 0.09, 13, ("C", "O", "N", "C")),
        (7.0, 3.6, -9.0, 8.0, -0.15, -0.08, 10, ("C", "N", "C", "O")),
        (6.8, -4.4, -10.5, 10.0, -0.12, 0.11, 12, ("C", "S", "O", "N")),
        (0.5, -7.2, -9.5, 12.0, 0.06, -0.14, 14, ("C", "N", "O", "C")),
        (-5.2, -6.2, -8.5, 8.5, 0.18, 0.10, 10, ("C", "O", "C", "N")),
    ]
    for h_i, (x0, y0, zmin, zmax, tx, ty, n_pts, cycle) in enumerate(helix_specs, start=1):
        for k in range(n_pts):
            t = k / max(1, n_pts - 1)
            z = (zmin + t * (zmax - zmin)) * scale
            phi = 1.745 * k + 0.4 * h_i
            x = (x0 + tx * (z / scale) + 1.35 * math.cos(phi)) * scale
            y = (y0 + ty * (z / scale) + 1.35 * math.sin(phi)) * scale
            elem = cycle[k % len(cycle)]
            atoms.append(
                Atom(
                    index=idx,
                    element=elem,
                    name=f"H{h_i}_{k}",
                    residue="ALA" if elem == "C" else "SER",
                    res_id=h_i * 100 + k,
                    chain="A",
                    coords=(x, y, z),
                    b_factor=18.0 + 3.0 * (k % 3),
                )
            )
            idx += 1

    # Bulky asymmetric intracellular G-protein-coupling lobe (breaks C2/D2 pseudosymmetry)
    lobe_centers = [(-8.8, -5.8, -9.5), (-6.2, -9.0, -8.0), (-10.2, -2.0, -7.5)]
    for li, (cx, cy, cz) in enumerate(lobe_centers):
        for m in range(5):
            ang = 2.0 * math.pi * m / 5.0
            atoms.append(
                Atom(
                    index=idx,
                    element=("C", "N", "O", "P", "S")[m % 5],
                    name=f"IC{li}_{m}",
                    residue="GLU",
                    res_id=900 + li * 10 + m,
                    chain="A",
                    coords=((cx + 1.7 * math.cos(ang)) * scale, (cy + 1.7 * math.sin(ang)) * scale,
                            (cz + 0.9 * (m - 2)) * scale),
                    b_factor=22.0,
                )
            )
            idx += 1

    # Hingeable extracellular domain lid controlled by hinge_state in [-1, 1]
    if include_ectodomain:
        hinge_pivot = np.array([-3.0 * scale, 4.5 * scale, 9.5 * scale], dtype=np.float64)
        theta = 0.55 * float(hinge_state)  # radians swing opening/closing the top cleft
        c_t, s_t = math.cos(theta), math.sin(theta)
        rot = np.array([[c_t, 0.0, s_t], [0.0, 1.0, 0.0], [-s_t, 0.0, c_t]], dtype=np.float64)
        lid_offsets = [
            (0.5, 0.0, 3.0, "C"),
            (2.8, -1.2, 4.2, "O"),
            (4.8, 0.8, 3.8, "N"),
            (6.5, -0.5, 2.5, "C"),
            (3.6, 2.2, 5.2, "O"),
            (5.4, 2.6, 4.1, "C"),
            (1.8, -2.5, 4.8, "N"),
            (7.2, 1.5, 3.6, "S"),
            (4.2, -2.8, 3.1, "C"),
            (6.0, -2.2, 4.9, "O"),
            (2.4, 1.0, 6.2, "N"),
            (4.9, 0.3, 6.0, "C"),
        ]
        for li, (dx, dy, dz, elem) in enumerate(lid_offsets):
            local = np.array([dx * scale, dy * scale, dz * scale], dtype=np.float64)
            pt = hinge_pivot + rot @ local
            atoms.append(
                Atom(
                    index=idx,
                    element=elem,
                    name=f"EC_{li}",
                    residue="TRP" if elem == "N" else "ASP",
                    res_id=1200 + li,
                    chain="A",
                    coords=(float(pt[0]), float(pt[1]), float(pt[2])),
                    b_factor=26.0,
                )
            )
            idx += 1

    pocket = (0.2 * scale, -0.3 * scale, 2.4 * scale)
    return AtomicStructure(name=f"gpcr_hinge_{hinge_state:+.2f}", atoms=atoms), pocket


def build_quinazoline_ligand(
    center: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    rotation_matrix: Optional[FloatArray] = None,
    torsion_angle_rad: float = 0.0,
    scale: float = 1.0,
) -> AtomicStructure:
    """Construct a 16-heavy-atom quinazoline-like kinase/GPCR inhibitor.

    Includes covalent bonds, ideal lengths, bond-angle restraints, and two
    rotatable torsion bonds (aniline linker and methoxy arm) for real-space
    torsional cryo-EM density refinement.
    """
    # Planar bicyclic quinazoline core + rotatable linker + fluoro-phenyl ring + methoxy
    raw_coords = np.array(
        [
            # Quinazoline ring (0..9)
            [0.00, 0.00, 0.00],    # 0 C
            [1.38, 0.00, 0.00],    # 1 N
            [2.05, 1.18, 0.00],    # 2 C
            [1.36, 2.38, 0.00],    # 3 N
            [0.00, 2.38, 0.00],    # 4 C
            [-0.70, 1.20, 0.00],   # 5 C
            [-2.10, 1.20, 0.00],   # 6 C
            [-2.80, 2.40, 0.00],   # 7 C
            [-2.10, 3.60, 0.00],   # 8 C
            [-0.70, 3.60, 0.00],   # 9 C
            # Aniline linker (10) -> pendant ring (11..14)
            [2.10, 3.55, 0.00],    # 10 N (rotatable bond 4->10? wait use 3->10)
            [3.50, 3.70, 0.00],    # 11 C
            [4.15, 4.92, 0.00],    # 12 C
            [5.54, 5.02, 0.00],    # 13 F
            [4.28, 2.55, 0.00],    # 14 C
            # Methoxy substituent off C7 (15)
            [-4.18, 2.40, 0.00],   # 15 O
        ],
        dtype=np.float64,
    ) * scale
    elems = ["C", "N", "C", "N", "C", "C", "C", "C", "C", "C", "N", "C", "C", "F", "C", "O"]

    bond_specs = [
        (0, 1, 1.5, False),
        (1, 2, 1.5, False),
        (2, 3, 1.5, False),
        (3, 4, 1.5, False),
        (4, 5, 1.5, False),
        (5, 0, 1.5, False),
        (5, 6, 1.5, False),
        (6, 7, 1.5, False),
        (7, 8, 1.5, False),
        (8, 9, 1.5, False),
        (9, 4, 1.5, False),
        (3, 10, 1.0, True),
        (10, 11, 1.0, True),
        (11, 12, 1.5, False),
        (12, 13, 1.0, False),
        (11, 14, 1.5, False),
        (7, 15, 1.0, False),
    ]

    # Center coordinates before optional torsion & rigid transform
    centroid = np.mean(raw_coords, axis=0)
    coords = raw_coords - centroid

    # Apply initial dihedral rotation around bond (10 -> 11) for downstream pendant ring
    if abs(torsion_angle_rad) > 1e-12:
        p0 = coords[10]
        axis = coords[11] - p0
        norm = float(np.linalg.norm(axis))
        if norm > 1e-8:
            axis = axis / norm
            for atom_idx in (12, 13, 14):
                v = coords[atom_idx] - p0
                c, s = math.cos(torsion_angle_rad), math.sin(torsion_angle_rad)
                coords[atom_idx] = (
                    p0
                    + v * c
                    + np.cross(axis, v) * s
                    + axis * float(np.dot(axis, v)) * (1.0 - c)
                )

    if rotation_matrix is not None:
        coords = coords @ np.asarray(rotation_matrix, dtype=np.float64).T
    coords = coords + np.asarray(center, dtype=np.float64)

    atoms = [
        Atom(
            index=i,
            element=elems[i],
            name=f"{elems[i]}{i + 1}",
            residue="LIG",
            res_id=1,
            chain="L",
            coords=(float(coords[i, 0]), float(coords[i, 1]), float(coords[i, 2])),
            b_factor=16.0,
        )
        for i in range(len(elems))
    ]
    bonds = [
        Bond(
            atom_a=a,
            atom_b=b,
            order=order,
            target_length=float(np.linalg.norm(raw_coords[b] - raw_coords[a]))
            if scale != 1.0
            else ideal_bond_length(elems[a], elems[b]),
            rotatable=rot,
        )
        for a, b, order, rot in bond_specs
    ]
    # Exact geometric targets computed from the ideal unrotated geometry
    bonds = [
        Bond(
            atom_a=a,
            atom_b=b,
            order=order,
            target_length=float(np.linalg.norm(raw_coords[b] - raw_coords[a])),
            rotatable=rot,
        )
        for a, b, order, rot in bond_specs
    ]

    # Build angle restraints from adjacent bond pairs
    adj: dict[int, List[int]] = {i: [] for i in range(len(elems))}
    for b in bonds:
        adj[b.atom_a].append(b.atom_b)
        adj[b.atom_b].append(b.atom_a)
    angles: List[AngleRestraint] = []
    for vertex, nbrs in adj.items():
        if len(nbrs) < 2:
            continue
        for i in range(len(nbrs)):
            for j in range(i + 1, len(nbrs)):
                u = raw_coords[nbrs[i]] - raw_coords[vertex]
                v = raw_coords[nbrs[j]] - raw_coords[vertex]
                cos_t = float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1.0, 1.0))
                angles.append(AngleRestraint(nbrs[i], vertex, nbrs[j], math.acos(cos_t), weight=20.0))

    return AtomicStructure(name="quinazoline_inhibitor", atoms=atoms, bonds=bonds, angles=angles)


def build_symmetric_oligomer(symmetry: str = "C4", scale: float = 1.0) -> AtomicStructure:
    """Build an exact ``C_n`` or ``D_n`` homotetrameric/oligomeric complex phantom."""
    mats = point_group_matrices(symmetry)
    # Asymmetric protomer positioned off-axis at +x
    proto_pts = [
        (6.2, 0.5, -3.5, "C"),
        (7.4, 2.0, -2.0, "N"),
        (6.0, 3.1, -0.5, "O"),
        (8.2, 0.8, 0.8, "C"),
        (5.5, 1.4, 2.2, "C"),
        (7.0, 2.8, 3.4, "S"),
        (9.0, 2.4, 1.6, "O"),
        (4.8, -0.3, 1.0, "N"),
    ]
    atoms: List[Atom] = []
    idx = 0
    for ci, rot in enumerate(mats):
        chain_id = chr(ord("A") + (ci % 26))
        for k, (x, y, z, elem) in enumerate(proto_pts):
            pt = rot @ np.array([x * scale, y * scale, z * scale], dtype=np.float64)
            atoms.append(
                Atom(
                    index=idx,
                    element=elem,
                    name=f"P{ci}_{k}",
                    residue="LEU",
                    res_id=k + 1,
                    chain=chain_id,
                    coords=(float(pt[0]), float(pt[1]), float(pt[2])),
                    b_factor=18.0,
                )
            )
            idx += 1
    return AtomicStructure(name=f"oligomer_{symmetry.upper()}", atoms=atoms)
