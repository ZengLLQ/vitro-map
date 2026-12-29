"""SO(3) orientation grids, Kaiser-Bessel gridding, and Fourier-slice projectors.

Implements exact ZYZ Euler / rotation-matrix / quaternion algebra, geodesic
symmetry-aware orientation errors, quasi-uniform Fibonacci SO(3) sampling
reduced to cyclic/dihedral asymmetric units, centered FFT transforms,
Kaiser-Bessel window-sinc interpolation, Fourier central-slice projection,
independent real-space Radon ray-tracing projection, and adjoint CTF-weighted
3D backprojection with Friedel symmetry enforcement.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.special import i0 as bessel_i0

from .constants import ComplexArray, FloatArray, point_group_matrices
from .models import EulerPose
from .scattering import apply_point_group_symmetry


def centered_fftn(volume: FloatArray) -> ComplexArray:
    """3D FFT centered so real-space index ``N//2`` lies at the phase origin."""
    return np.asarray(np.fft.fftshift(np.fft.fftn(np.fft.ifftshift(volume))), dtype=np.complex128)


def centered_ifftn(fourier_vol: ComplexArray) -> FloatArray:
    """Inverse 3D FFT matching :func:`centered_fftn`."""
    return np.asarray(np.fft.fftshift(np.fft.ifftn(np.fft.ifftshift(fourier_vol))).real, dtype=np.float64)


def centered_fft2(image: FloatArray) -> ComplexArray:
    """2D FFT centered so pixel index ``N//2`` lies at the phase origin."""
    return np.asarray(np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(image))), dtype=np.complex128)


def centered_ifft2(fourier_img: ComplexArray) -> FloatArray:
    """Inverse 2D FFT matching :func:`centered_fft2`."""
    return np.asarray(np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(fourier_img))).real, dtype=np.float64)


def euler_zyz_to_matrix(rot_rad: float, tilt_rad: float, psi_rad: float) -> FloatArray:
    """Convert active ZYZ Euler angles to a 3x3 proper rotation matrix.

    Uses ``R = Rz(psi) @ Ry(tilt) @ Rz(rot)`` so object coordinates map to the
    microscope frame via ``r' = R @ r`` with projection along ``z'``.
    """
    cr, sr = math.cos(rot_rad), math.sin(rot_rad)
    ct, st = math.cos(tilt_rad), math.sin(tilt_rad)
    cp, sp = math.cos(psi_rad), math.sin(psi_rad)
    rz1 = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ry = np.array([[ct, 0.0, st], [0.0, 1.0, 0.0], [-st, 0.0, ct]], dtype=np.float64)
    rz2 = np.array([[cp, -sp, 0.0], [sp, cp, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz2 @ ry @ rz1


def matrix_to_euler_zyz(rot: FloatArray) -> Tuple[float, float, float]:
    """Recover ZYZ Euler angles ``(rot, tilt, psi)`` from a 3x3 rotation matrix."""
    r = np.asarray(rot, dtype=np.float64)
    c_tilt = float(np.clip(r[2, 2], -1.0, 1.0))
    tilt = math.acos(c_tilt)
    if abs(math.sin(tilt)) > 1e-7:
        rot_a = math.atan2(r[2, 1], -r[2, 0])
        psi = math.atan2(r[1, 2], r[0, 2])
    else:
        rot_a = 0.0
        psi = math.atan2(r[1, 0], r[0, 0]) if c_tilt > 0.0 else math.atan2(-r[1, 0], -r[0, 0])
    return (rot_a % (2.0 * math.pi), tilt, psi % (2.0 * math.pi))


def matrix_to_quaternion(rot: FloatArray) -> FloatArray:
    """Convert a 3x3 rotation matrix to unit quaternion ``(w, x, y, z)``."""
    m = np.asarray(rot, dtype=np.float64)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return np.asarray(q / max(float(np.linalg.norm(q)), 1e-12), dtype=np.float64)


def geodesic_angular_distance_deg(
    rot_a: FloatArray,
    rot_b: FloatArray,
    symmetry: str = "C1",
) -> float:
    """Compute minimum symmetry-equivalent geodesic SO(3) distance in degrees."""
    q_a = matrix_to_quaternion(rot_a)
    best = 180.0
    for g in point_group_matrices(symmetry):
        q_b = matrix_to_quaternion(rot_b @ g)
        dot = float(np.clip(abs(np.dot(q_a, q_b)), 0.0, 1.0))
        ang = math.degrees(2.0 * math.acos(dot))
        if ang < best:
            best = ang
    return best


def generate_so3_grid(
    n_views: int = 48,
    n_psi: int = 8,
    symmetry: str = "C1",
) -> List[EulerPose]:
    """Generate a quasi-uniform SO(3) orientation grid using a Fibonacci sphere.

    Respects cyclic (``C_n``) and dihedral (``D_n``) point-group asymmetric
    units to avoid redundant projection evaluations.
    """
    sym = symmetry.strip().upper()
    order = int(sym[1:])
    rot_max = (2.0 * math.pi) / max(1, order)
    dihedral = sym.startswith("D")

    golden = math.pi * (3.0 - math.sqrt(5.0))
    poses: List[EulerPose] = []
    # Distribute Fibonacci views in the asymmetric domain
    total_sphere = n_views * order * (2 if dihedral else 1)
    for i in range(total_sphere):
        y = 1.0 - (2.0 * (i + 0.5)) / float(total_sphere)
        if dihedral and y < 0.0:
            continue
        tilt = math.acos(float(np.clip(y, -1.0, 1.0)))
        rot = (golden * i) % (2.0 * math.pi)
        if rot >= rot_max:
            continue
        for p_idx in range(n_psi):
            psi = 2.0 * math.pi * p_idx / float(n_psi)
            poses.append(EulerPose(rot_rad=rot, tilt_rad=tilt, psi_rad=psi))
    if not poses:
        poses.append(EulerPose(0.0, 0.0, 0.0))
    return poses


def sample_random_poses(n_poses: int, rng: np.random.Generator, max_shift_a: float = 0.0) -> List[EulerPose]:
    """Sample Haar-uniform random SO(3) orientations and optional 2D shifts."""
    poses: List[EulerPose] = []
    for _ in range(n_poses):
        rot = float(rng.uniform(0.0, 2.0 * math.pi))
        tilt = math.acos(float(rng.uniform(-1.0, 1.0)))
        psi = float(rng.uniform(0.0, 2.0 * math.pi))
        sx = float(rng.uniform(-max_shift_a, max_shift_a)) if max_shift_a > 0.0 else 0.0
        sy = float(rng.uniform(-max_shift_a, max_shift_a)) if max_shift_a > 0.0 else 0.0
        poses.append(EulerPose(rot_rad=rot, tilt_rad=tilt, psi_rad=psi, shift_x_a=sx, shift_y_a=sy))
    return poses


def kaiser_bessel_kernel(dist: FloatArray, radius: float = 1.5, beta: float = 4.2) -> FloatArray:
    """Evaluate normalized Kaiser-Bessel interpolation kernel on ``|dist| < radius``."""
    u = dist / radius
    inside = np.abs(u) < 1.0
    out = np.zeros_like(dist, dtype=np.float64)
    arg = np.sqrt(np.maximum(0.0, 1.0 - u[inside] ** 2))
    out[inside] = bessel_i0(beta * arg) / max(float(bessel_i0(beta)), 1e-12)
    return out


def enforce_friedel_symmetry(fourier_vol: ComplexArray) -> ComplexArray:
    """Enforce conjugate symmetry ``F(-k) = F*(k)`` on a centered 3D FFT grid."""
    unshifted = np.fft.ifftshift(fourier_vol)
    n0, n1, n2 = unshifted.shape
    iz = (-np.arange(n0)) % n0
    iy = (-np.arange(n1)) % n1
    ix = (-np.arange(n2)) % n2
    conj_rev = np.conj(unshifted[np.ix_(iz, iy, ix)])
    sym = 0.5 * (unshifted + conj_rev)
    return np.asarray(np.fft.fftshift(sym), dtype=np.complex128)


def friedel_symmetry_residual(fourier_vol: ComplexArray) -> float:
    """Measure relative Hermitian violation ``||F(k) - F*(-k)|| / ||F||``."""
    sym = enforce_friedel_symmetry(fourier_vol)
    denom = max(float(np.linalg.norm(fourier_vol)), 1e-12)
    return float(np.linalg.norm(fourier_vol - sym) / denom)


def _extract_slice_trilinear(
    fourier_vol: ComplexArray, rot: FloatArray, k_max_px: Optional[float] = None
) -> ComplexArray:
    """Extract a single 2D central Fourier slice using vectorized trilinear interpolation."""
    n = fourier_vol.shape[0]
    c = float(n // 2)
    idx = np.arange(n, dtype=np.float64) - c
    ky, kx = np.meshgrid(idx, idx, indexing="ij")
    if k_max_px is None:
        k_max_px = c

    # k_obj = R^T @ [kx, ky, 0]
    ox = rot[0, 0] * kx + rot[1, 0] * ky
    oy = rot[0, 1] * kx + rot[1, 1] * ky
    oz = rot[0, 2] * kx + rot[1, 2] * ky

    r2 = kx * kx + ky * ky
    valid = (
        (r2 <= k_max_px * k_max_px)
        & (ox >= -c) & (ox <= n - 1 - c)
        & (oy >= -c) & (oy <= n - 1 - c)
        & (oz >= -c) & (oz <= n - 1 - c)
    )
    out = np.zeros((n, n), dtype=np.complex128)
    if not np.any(valid):
        return out

    fx = ox[valid] + c
    fy = oy[valid] + c
    fz = oz[valid] + c
    x0 = np.clip(np.floor(fx).astype(np.int64), 0, n - 2)
    y0 = np.clip(np.floor(fy).astype(np.int64), 0, n - 2)
    z0 = np.clip(np.floor(fz).astype(np.int64), 0, n - 2)
    dx = fx - x0
    dy = fy - y0
    dz = fz - z0

    vals = (
        (1.0 - dz) * (1.0 - dy) * (1.0 - dx) * fourier_vol[z0, y0, x0]
        + (1.0 - dz) * (1.0 - dy) * dx * fourier_vol[z0, y0, x0 + 1]
        + (1.0 - dz) * dy * (1.0 - dx) * fourier_vol[z0, y0 + 1, x0]
        + (1.0 - dz) * dy * dx * fourier_vol[z0, y0 + 1, x0 + 1]
        + dz * (1.0 - dy) * (1.0 - dx) * fourier_vol[z0 + 1, y0, x0]
        + dz * (1.0 - dy) * dx * fourier_vol[z0 + 1, y0, x0 + 1]
        + dz * dy * (1.0 - dx) * fourier_vol[z0 + 1, y0 + 1, x0]
        + dz * dy * dx * fourier_vol[z0 + 1, y0 + 1, x0 + 1]
    )
    out[valid] = vals
    return out


def _extract_slice_kaiser_bessel(
    fourier_vol: ComplexArray,
    rot: FloatArray,
    radius: float = 1.5,
    beta: float = 4.2,
    k_max_px: Optional[float] = None,
) -> ComplexArray:
    """Extract a 2D central Fourier slice using separable 3D Kaiser-Bessel interpolation."""
    n = fourier_vol.shape[0]
    c = float(n // 2)
    idx = np.arange(n, dtype=np.float64) - c
    ky, kx = np.meshgrid(idx, idx, indexing="ij")
    if k_max_px is None:
        k_max_px = c
    ox = rot[0, 0] * kx + rot[1, 0] * ky + c
    oy = rot[0, 1] * kx + rot[1, 1] * ky + c
    oz = rot[0, 2] * kx + rot[1, 2] * ky + c
    r2 = kx * kx + ky * ky
    valid = (
        (r2 <= k_max_px * k_max_px)
        & (ox >= 0) & (ox <= n - 1)
        & (oy >= 0) & (oy <= n - 1)
        & (oz >= 0) & (oz <= n - 1)
    )
    out = np.zeros((n, n), dtype=np.complex128)
    if not np.any(valid):
        return out

    fx, fy, fz = ox[valid], oy[valid], oz[valid]
    num = np.zeros(fx.shape[0], dtype=np.complex128)
    den = np.zeros(fx.shape[0], dtype=np.float64)
    offsets = (-1, 0, 1, 2)
    bx0 = np.floor(fx).astype(np.int64)
    by0 = np.floor(fy).astype(np.int64)
    bz0 = np.floor(fz).astype(np.int64)

    for dz_i in offsets:
        iz = bz0 + dz_i
        wz = kaiser_bessel_kernel(fz - iz, radius=radius, beta=beta)
        mz = (iz >= 0) & (iz < n) & (wz > 0.0)
        if not np.any(mz):
            continue
        iz_c = np.clip(iz, 0, n - 1)
        for dy_i in offsets:
            iy = by0 + dy_i
            wy = kaiser_bessel_kernel(fy - iy, radius=radius, beta=beta)
            mzy = mz & (iy >= 0) & (iy < n) & (wy > 0.0)
            if not np.any(mzy):
                continue
            iy_c = np.clip(iy, 0, n - 1)
            for dx_i in offsets:
                ix = bx0 + dx_i
                wx = kaiser_bessel_kernel(fx - ix, radius=radius, beta=beta)
                m = mzy & (ix >= 0) & (ix < n) & (wx > 0.0)
                if not np.any(m):
                    continue
                w = wz[m] * wy[m] * wx[m]
                num[m] += w * fourier_vol[iz_c[m], iy_c[m], ix[m]]
                den[m] += w
    good = den > 1e-12
    vals = np.zeros_like(num)
    vals[good] = num[good] / den[good]
    out[valid] = vals
    return out


def extract_fourier_slice(
    fourier_vol: ComplexArray,
    pose: EulerPose,
    interpolation: str = "trilinear",
    k_max_px: Optional[float] = None,
) -> ComplexArray:
    """Extract a 2D central slice of a centered 3D Fourier volume at ``pose``."""
    rot = euler_zyz_to_matrix(pose.rot_rad, pose.tilt_rad, pose.psi_rad)
    if interpolation == "kaiser_bessel":
        return _extract_slice_kaiser_bessel(fourier_vol, rot, k_max_px=k_max_px)
    return _extract_slice_trilinear(fourier_vol, rot, k_max_px=k_max_px)


def project_volume_fourier(
    volume: FloatArray,
    pose: EulerPose,
    pixel_size_a: float = 1.0,
    interpolation: str = "trilinear",
    pad_factor: int = 2,
) -> FloatArray:
    """Forward-project a 3D map via the zero-padded Fourier central-slice theorem."""
    n = volume.shape[0]
    if pad_factor > 1:
        pad = (n * (pad_factor - 1)) // 2
        padded = np.pad(volume, pad_width=pad, mode="constant", constant_values=0.0)
        f_vol = centered_fftn(padded)
        slc = extract_fourier_slice(f_vol, pose, interpolation=interpolation)
        if abs(pose.shift_x_a) > 1e-12 or abs(pose.shift_y_a) > 1e-12:
            m = padded.shape[0]
            freqs = np.fft.fftshift(np.fft.fftfreq(m, d=pixel_size_a))
            ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
            slc = slc * np.exp(-2.0j * math.pi * (kx * pose.shift_x_a + ky * pose.shift_y_a))
        img_pad = centered_ifft2(slc)
        return np.asarray(img_pad[pad:pad + n, pad:pad + n], dtype=np.float64)

    f_vol = centered_fftn(volume)
    slc = extract_fourier_slice(f_vol, pose, interpolation=interpolation)
    if abs(pose.shift_x_a) > 1e-12 or abs(pose.shift_y_a) > 1e-12:
        freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
        ky, kx = np.meshgrid(freqs, freqs, indexing="ij")
        phase = np.exp(-2.0j * math.pi * (kx * pose.shift_x_a + ky * pose.shift_y_a))
        slc = slc * phase
    return centered_ifft2(slc)


def project_volume_radon(volume: FloatArray, pose: EulerPose, pixel_size_a: float = 1.0) -> FloatArray:
    """Direct real-space parallel-beam Radon projection for slice cross-validation."""
    n = volume.shape[0]
    c = float(n // 2)
    idx = np.arange(n, dtype=np.float64) - c
    zz, yy, xx = np.meshgrid(idx, idx, idx, indexing="ij")
    rot = euler_zyz_to_matrix(pose.rot_rad, pose.tilt_rad, pose.psi_rad)
    # Inverse rotation maps projection-frame (x', y', z') back to object (x, y, z)
    sx_px = xx - pose.shift_x_a / pixel_size_a
    sy_px = yy - pose.shift_y_a / pixel_size_a
    ox = rot[0, 0] * sx_px + rot[1, 0] * sy_px + rot[2, 0] * zz + c
    oy = rot[0, 1] * sx_px + rot[1, 1] * sy_px + rot[2, 1] * zz + c
    oz = rot[0, 2] * sx_px + rot[1, 2] * sy_px + rot[2, 2] * zz + c
    sampled = map_coordinates(
        volume, [oz.ravel(), oy.ravel(), ox.ravel()], order=1, mode="constant", cval=0.0
    )
    return np.asarray(np.sum(sampled.reshape((n, n, n)), axis=0), dtype=np.float64)


def batch_extract_slices(
    fourier_vol: ComplexArray,
    poses: Sequence[EulerPose],
    k_max_px: Optional[float] = None,
) -> ComplexArray:
    """Vectorized batch extraction of central slices ``(M, N, N)`` via trilinear lookup."""
    n = fourier_vol.shape[0]
    slices = np.zeros((len(poses), n, n), dtype=np.complex128)
    for i, pose in enumerate(poses):
        rot = euler_zyz_to_matrix(pose.rot_rad, pose.tilt_rad, pose.psi_rad)
        slices[i] = _extract_slice_trilinear(fourier_vol, rot, k_max_px=k_max_px)
    return slices


def backproject_weighted_fourier(
    particle_ffts: ComplexArray,
    ctf_grids: FloatArray,
    poses: Sequence[EulerPose],
    weights: Optional[FloatArray] = None,
    symmetry: str = "C1",
    pixel_size_a: float = 1.0,
    tau_reg: float | FloatArray = 1e-2,
) -> Tuple[ComplexArray, FloatArray]:
    """Perform adjoint CTF-weighted 3D Fourier gridding backprojection.

    Accumulates numerator ``sum_i w_i * CTF_i* * Y_i`` and denominator
    ``sum_i w_i * |CTF_i|^2`` onto the 3D grid using fast ``bincount``
    trilinear splatting, enforces Friedel symmetry, and solves the Wiener
    normal equations.
    """
    n_p, n, _ = particle_ffts.shape
    c = float(n // 2)
    idx = np.arange(n, dtype=np.float64) - c
    ky, kx = np.meshgrid(idx, idx, indexing="ij")
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    fky, fkx = np.meshgrid(freqs, freqs, indexing="ij")
    r_mask = (kx * kx + ky * ky) <= (c * c)
    kx_m = kx[r_mask]
    ky_m = ky[r_mask]

    n_vox = n * n * n
    num_re = np.zeros(n_vox, dtype=np.float64)
    num_im = np.zeros(n_vox, dtype=np.float64)
    den = np.zeros(n_vox, dtype=np.float64)

    p_weights = np.ones(n_p, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)

    for i in range(n_p):
        wi = float(p_weights[i])
        if wi <= 1e-12:
            continue
        pose = poses[i]
        rot = euler_zyz_to_matrix(pose.rot_rad, pose.tilt_rad, pose.psi_rad)
        ox = rot[0, 0] * kx_m + rot[1, 0] * ky_m + c
        oy = rot[0, 1] * kx_m + rot[1, 1] * ky_m + c
        oz = rot[0, 2] * kx_m + rot[1, 2] * ky_m + c
        inb = (
            (ox >= 0.0) & (ox <= n - 1.0001)
            & (oy >= 0.0) & (oy <= n - 1.0001)
            & (oz >= 0.0) & (oz <= n - 1.0001)
        )
        if not np.any(inb):
            continue

        fx = ox[inb]
        fy = oy[inb]
        fz = oz[inb]
        x0 = np.floor(fx).astype(np.int64)
        y0 = np.floor(fy).astype(np.int64)
        z0 = np.floor(fz).astype(np.int64)
        dx = fx - x0
        dy = fy - y0
        dz = fz - z0

        # Shift particle FFT back to reference center (+shift phase compensation)
        y_img = particle_ffts[i]
        if abs(pose.shift_x_a) > 1e-12 or abs(pose.shift_y_a) > 1e-12:
            comp = np.exp(2.0j * math.pi * (fkx * pose.shift_x_a + fky * pose.shift_y_a))
            y_img = y_img * comp

        ctf_m = ctf_grids[i][r_mask][inb]
        data_m = (wi * ctf_m) * y_img[r_mask][inb]
        w_m = wi * (ctf_m * ctf_m)

        base_stride_z = n * n
        corners = (
            (z0, y0, x0, (1.0 - dz) * (1.0 - dy) * (1.0 - dx)),
            (z0, y0, x0 + 1, (1.0 - dz) * (1.0 - dy) * dx),
            (z0, y0 + 1, x0, (1.0 - dz) * dy * (1.0 - dx)),
            (z0, y0 + 1, x0 + 1, (1.0 - dz) * dy * dx),
            (z0 + 1, y0, x0, dz * (1.0 - dy) * (1.0 - dx)),
            (z0 + 1, y0, x0 + 1, dz * (1.0 - dy) * dx),
            (z0 + 1, y0 + 1, x0, dz * dy * (1.0 - dx)),
            (z0 + 1, y0 + 1, x0 + 1, dz * dy * dx),
        )
        for cz, cy, cx, cw in corners:
            flat = cz * base_stride_z + cy * n + cx
            num_re += np.bincount(flat, weights=cw * data_m.real, minlength=n_vox)
            num_im += np.bincount(flat, weights=cw * data_m.imag, minlength=n_vox)
            den += np.bincount(flat, weights=cw * w_m, minlength=n_vox)

    num_3d = (num_re + 1j * num_im).reshape((n, n, n))
    den_3d = den.reshape((n, n, n))

    # Enforce Friedel conjugate symmetry before dividing by regularized weight sum
    num_3d = enforce_friedel_symmetry(num_3d)
    den_3d = np.maximum(enforce_friedel_symmetry(den_3d.astype(np.complex128)).real, 0.0)

    if isinstance(tau_reg, np.ndarray):
        tau_arr: FloatArray | float = tau_reg
    else:
        # Mild frequency-scaled floor prevents noise blow-up at sparse high-k voxels
        k_axis = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
        kz, ky_g, kx_g = np.meshgrid(k_axis, k_axis, k_axis, indexing="ij")
        k_rel2 = (kx_g * kx_g + ky_g * ky_g + kz * kz) / max((0.5 / pixel_size_a) ** 2, 1e-9)
        tau_arr = float(tau_reg) * (1.0 + 4.0 * k_rel2)
    solved = num_3d / (den_3d + tau_arr)
    if symmetry.strip().upper() != "C1":
        real_sym = apply_point_group_symmetry(centered_ifftn(solved), symmetry)
        solved = centered_fftn(real_sym)
    return solved, den_3d


def apply_lowpass_filter_3d(
    volume: FloatArray,
    pixel_size_a: float,
    cutoff_resolution_a: float,
    edge_width_inv_a: float = 0.04,
) -> FloatArray:
    """Apply a smooth raised-cosine 3D low-pass filter at ``cutoff_resolution_a``."""
    n = volume.shape[0]
    freqs = np.fft.fftshift(np.fft.fftfreq(n, d=pixel_size_a))
    kz, ky, kx = np.meshgrid(freqs, freqs, freqs, indexing="ij")
    k_mag = np.sqrt(kx * kx + ky * ky + kz * kz)
    k_cut = 1.0 / max(cutoff_resolution_a, 2.0 * pixel_size_a)
    filt = np.ones_like(k_mag, dtype=np.float64)
    filt[k_mag >= (k_cut + edge_width_inv_a)] = 0.0
    taper = (k_mag > k_cut) & (k_mag < (k_cut + edge_width_inv_a))
    filt[taper] = 0.5 * (1.0 + np.cos(math.pi * (k_mag[taper] - k_cut) / max(edge_width_inv_a, 1e-6)))
    return centered_ifftn(centered_fftn(volume) * filt)
