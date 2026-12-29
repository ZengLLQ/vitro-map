"""Pure 7-bit ASCII terminal visualizers for VitroMap cryo-EM workflows.

Every renderer strictly emits ASCII characters in code points 0..127 so that
Windows cp1252, minimal SSH terminals, and headless CI logs never raise
``UnicodeEncodeError``.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

import numpy as np

from .constants import FloatArray
from .models import (
    DifferenceBlob,
    EulerPose,
    FSCReport,
    RosenthalHendersonResult,
    SensitivityReport,
    VariabilityResult,
)

ASCII_RAMP = " .:-=+*#%@"


def assert_pure_ascii(text: str) -> bool:
    """Verify every character in ``text`` lies strictly in 7-bit ASCII (0..127)."""
    for idx, ch in enumerate(text):
        if ord(ch) > 127:
            raise ValueError(f"Non-ASCII character {ch!r} (U+{ord(ch):04X}) at index {idx}.")
    return True


def _resample_2d(arr: FloatArray, out_h: int, out_w: int) -> FloatArray:
    h, w = arr.shape
    ys = np.linspace(0, h - 1, out_h).astype(np.int64)
    xs = np.linspace(0, w - 1, out_w).astype(np.int64)
    return arr[np.ix_(ys, xs)]


def render_heatmap_ascii(
    image: FloatArray,
    title: str = "2D Intensity Map",
    height: int = 14,
    width: int = 32,
) -> str:
    """Render a 2D array as a framed 7-bit ASCII grayscale heatmap."""
    sub = _resample_2d(np.asarray(image, dtype=np.float64), height, width)
    vmin = float(np.min(sub))
    vmax = float(np.max(sub))
    span = max(vmax - vmin, 1e-12)
    border = "+" + "-" * width + "+"
    lines = [f"{title} [min={vmin:.3g}, max={vmax:.3g}]", border]
    for r in range(height):
        chars: List[str] = []
        for c in range(width):
            norm = float(np.clip((sub[r, c] - vmin) / span, 0.0, 1.0))
            level = min(len(ASCII_RAMP) - 1, int(round(norm * (len(ASCII_RAMP) - 1))))
            chars.append(ASCII_RAMP[level])
        lines.append("|" + "".join(chars) + "|")
    lines.append(border)
    lines.append(f"scale: '{ASCII_RAMP}' (low -> high)")
    return "\n".join(lines)


def render_ortho_slices(
    volume: FloatArray,
    title: str = "Orthogonal Central Slices (XY | XZ | YZ)",
    panel_size: int = 14,
) -> str:
    """Render side-by-side XY, XZ, and YZ central cross-sections of a 3D map."""
    nz, ny, nx = volume.shape
    xy = _resample_2d(volume[nz // 2, :, :], panel_size, panel_size * 2)
    xz = _resample_2d(volume[:, ny // 2, :], panel_size, panel_size * 2)
    yz = _resample_2d(volume[:, :, nx // 2], panel_size, panel_size * 2)
    pw = panel_size * 2
    vmin = float(np.min(volume))
    vmax = float(np.max(volume))
    span = max(vmax - vmin, 1e-12)

    def row_chars(arr: FloatArray, r: int) -> str:
        out: List[str] = []
        for c in range(pw):
            norm = float(np.clip((arr[r, c] - vmin) / span, 0.0, 1.0))
            out.append(ASCII_RAMP[min(len(ASCII_RAMP) - 1, int(round(norm * (len(ASCII_RAMP) - 1))))])
        return "".join(out)

    sep = "+" + "-" * pw + "+" + "-" * pw + "+" + "-" * pw + "+"
    header = (
        "|"
        + " XY (z=mid) ".center(pw)
        + "|"
        + " XZ (y=mid) ".center(pw)
        + "|"
        + " YZ (x=mid) ".center(pw)
        + "|"
    )
    lines = [f"{title} [shape={volume.shape}, range=({vmin:.3g}, {vmax:.3g})]", sep, header, sep]
    for r in range(panel_size):
        lines.append(f"|{row_chars(xy, r)}|{row_chars(xz, r)}|{row_chars(yz, r)}|")
    lines.append(sep)
    return "\n".join(lines)


def render_fsc_curve(
    fsc: FSCReport,
    width: int = 56,
    height: int = 12,
) -> str:
    """Plot raw (*), masked (+), and Chen true (o) FSC curves with 0.143/0.5 lines."""
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    # Threshold reference lines
    for thr in (0.500, 0.143):
        row = int(round((1.0 - thr) * (height - 1)))
        for c in range(width):
            canvas[row][c] = "-"

    freqs = fsc.frequencies_inv_a
    f_min = float(freqs[0])
    f_max = max(float(freqs[-1]), f_min + 1e-6)

    def plot_series(vals: FloatArray, symbol: str) -> None:
        for i, k in enumerate(freqs):
            col = int(round((float(k) - f_min) / (f_max - f_min) * (width - 1)))
            col = max(0, min(width - 1, col))
            y = float(np.clip(vals[i], 0.0, 1.0))
            row = int(round((1.0 - y) * (height - 1)))
            row = max(0, min(height - 1, row))
            canvas[row][col] = symbol

    plot_series(fsc.fsc_masked, "+")
    plot_series(fsc.fsc_raw, "*")
    plot_series(fsc.fsc_true, "o")

    lines = [
        "Gold-Standard Fourier Shell Correlation (FSC)",
        f"  res(0.143)={fsc.res_0143_a:.2f} A | res_true(0.143)={fsc.res_true_0143_a:.2f} A | "
        f"res(0.500)={fsc.res_0500_a:.2f} A | Guinier B={fsc.guinier_b_a2:.1f} A^2",
        f"  cFSC=[{fsc.cfsc_min_a:.2f}, {fsc.cfsc_max_a:.2f}] A | sphericity={fsc.sphericity_ratio:.3f}",
        "  legend: *=raw  +=masked  o=true(Chen)  --=0.500/0.143 thresholds",
    ]
    border = "      +" + "-" * width + "+"
    lines.append(border)
    for r in range(height):
        y_val = 1.0 - r / max(1, height - 1)
        lines.append(f"{y_val:5.2f} |{''.join(canvas[r])}|")
    lines.append(border)
    lines.append(f"       {f_min:<8.3f}spatial frequency (1/A){f_max:>23.3f}")
    return "\n".join(lines)


def render_angular_distribution(
    poses: Sequence[EulerPose],
    n_theta: int = 8,
    n_phi: int = 24,
) -> str:
    """Render an equirectangular occupancy map of particle viewing directions."""
    grid = np.zeros((n_theta, n_phi), dtype=np.int64)
    for p in poses:
        ti = min(n_theta - 1, max(0, int((p.tilt_rad / math.pi) * n_theta)))
        pi = min(n_phi - 1, max(0, int(((p.rot_rad % (2.0 * math.pi)) / (2.0 * math.pi)) * n_phi)))
        grid[ti, pi] += 1
    peak = max(1, int(np.max(grid)))
    border = "     +" + "-" * n_phi + "+"
    lines = [f"Angular Distribution (tilt vs rot, N={len(poses)}, peak={peak})", border]
    for r in range(n_theta):
        row = []
        for c in range(n_phi):
            cnt = int(grid[r, c])
            if cnt == 0:
                row.append(".")
            else:
                idx = min(len(ASCII_RAMP) - 1, max(1, int(round((cnt / peak) * (len(ASCII_RAMP) - 1)))))
                row.append(ASCII_RAMP[idx])
        deg = int(round((r + 0.5) * 180.0 / n_theta))
        lines.append(f"{deg:3d}d |{''.join(row)}|")
    lines.append(border)
    lines.append("      0        rot (deg)        360")
    return "\n".join(lines)


def render_variability_landscape(var_res: VariabilityResult, width: int = 44, height: int = 10) -> str:
    """Render 1D Boltzmann free-energy curve and optional 2D surface preview."""
    dg = var_res.free_energy_1d_kcal
    gx = var_res.latent_grid_1d
    dmax = max(float(np.max(dg)), 0.5)
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    for i in range(width):
        idx = int(round(i * (len(dg) - 1) / max(1, width - 1)))
        val = float(dg[idx])
        row = int(round((1.0 - min(val, dmax) / dmax) * (height - 1)))
        row = max(0, min(height - 1, row))
        canvas[row][i] = "#"
        for r in range(row + 1, height):
            if canvas[r][i] == " ":
                canvas[r][i] = "."

    lines = [
        f"3DVA Conformational Free-Energy Profile (barrier={var_res.barrier_kcal:.2f} kcal/mol)",
        "  explained variance ratio: "
        + ", ".join(f"M{i+1}={v:.3f}" for i, v in enumerate(var_res.explained_variance_ratio)),
    ]
    if var_res.truth_correlation is not None:
        lines.append(f"  |r| vs ground-truth reaction coordinate: {var_res.truth_correlation:.3f}")
    border = "      +" + "-" * width + "+"
    lines.append(border)
    for r in range(height):
        yv = dmax * (1.0 - r / max(1, height - 1))
        lines.append(f"{yv:5.2f} |{''.join(canvas[r])}|")
    lines.append(border)
    lines.append(f"       {float(gx[0]):<8.2f} latent z1 {float(gx[-1]):>24.2f}")
    if var_res.free_energy_2d_kcal is not None:
        lines.append("")
        lines.append(
            render_heatmap_ascii(var_res.free_energy_2d_kcal, "2D Free Energy dG(z1, z2) [kcal/mol]", 8, 28)
        )
    return "\n".join(lines)


def render_ligand_rscc_bars(
    atom_names: Sequence[str],
    atom_edia: FloatArray,
    bar_width: int = 26,
) -> str:
    """Render per-atom electron-density support (EDIA-like) horizontal bars."""
    lines = ["Per-Atom Ligand Density Support (EDIA-like, 0..1)"]
    for name, score in zip(atom_names, atom_edia):
        val = float(np.clip(score, 0.0, 1.0))
        filled = int(round(val * bar_width))
        bar = "#" * filled + "." * (bar_width - filled)
        lines.append(f"  {name:>4s} |{bar}| {val:5.3f}")
    return "\n".join(lines)


def render_rosenthal_henderson(rh: RosenthalHendersonResult, width: int = 44, height: int = 9) -> str:
    """Plot empirical Rosenthal-Henderson ``ln(N)`` vs ``1/d^2`` scaling curve."""
    xs = np.array([1.0 / max(r * r, 1e-6) for r in rh.resolutions_a], dtype=np.float64)
    ys = np.log(np.maximum(np.array(rh.particle_counts, dtype=np.float64), 1.0))
    xmin, xmax = float(np.min(xs)), max(float(np.max(xs)), float(np.min(xs)) + 1e-4)
    ymin, ymax = float(np.min(ys)), max(float(np.max(ys)), float(np.min(ys)) + 0.1)
    canvas = [[" " for _ in range(width)] for _ in range(height)]
    for x, y in zip(xs, ys):
        c = int(round((x - xmin) / (xmax - xmin) * (width - 1)))
        r = int(round((1.0 - (y - ymin) / (ymax - ymin)) * (height - 1)))
        canvas[max(0, min(height - 1, r))][max(0, min(width - 1, c))] = "O"
    border = "      +" + "-" * width + "+"
    lines = [
        f"Rosenthal-Henderson Scaling (B={rh.overall_b_factor_a2:.1f} A^2, R^2={rh.r_squared:.3f})",
        f"  projected N(3.0 A)={rh.projected_particles_for_3a:.0f}, "
        f"N(2.5 A)={rh.projected_particles_for_25a:.0f}",
        border,
    ]
    for r in range(height):
        yv = ymax - (ymax - ymin) * r / max(1, height - 1)
        lines.append(f"{yv:5.2f} |{''.join(canvas[r])}|")
    lines.append(border)
    lines.append(f"       {xmin:<8.3f} 1/d^2 (1/A^2) {xmax:>19.3f}")
    return "\n".join(lines)


def render_sobol_tornado(report: SensitivityReport, bar_width: int = 24) -> str:
    """Render first-order (S1) and total-order (ST) Sobol sensitivity tornado bars."""
    ordered = sorted(report.parameter_names, key=lambda n: report.sobol_st[n], reverse=True)
    lines = [
        f"Saltelli-Sobol Global Sensitivity (N_base={report.n_base_samples}, "
        f"mean={report.mean_resolution_a:.2f} A, 95%CI=[{report.ci95_resolution_a[0]:.2f}, "
        f"{report.ci95_resolution_a[1]:.2f}])"
    ]
    for name in ordered:
        s1 = report.sobol_s1[name]
        st = report.sobol_st[name]
        w1 = int(round(s1 * bar_width))
        wt = int(round(st * bar_width))
        wt = max(w1, min(bar_width, wt))
        bar = "#" * w1 + "=" * (wt - w1) + "." * (bar_width - wt)
        lines.append(f"  {name:<18s} |{bar}| S1={s1:.3f} ST={st:.3f}")
    lines.append("  legend: #=first-order S1  ==interaction (ST-S1)")
    return "\n".join(lines)


def render_summary_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    """Render a clean pure-ASCII bordered summary table."""
    widths = [len(str(h)) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    head = "|" + "|".join(f" {str(h):<{widths[i]}} " for i, h in enumerate(headers)) + "|"
    lines = [sep, head, sep]
    for row in rows:
        lines.append("|" + "|".join(f" {str(cell):<{widths[i]}} " for i, cell in enumerate(row)) + "|")
    lines.append(sep)
    return "\n".join(lines)


def render_blob_table(blobs: Sequence[DifferenceBlob]) -> str:
    """Format ranked Fo-Fc difference-density blobs as an ASCII table."""
    rows = [
        [
            str(b.rank),
            f"({b.centroid_a[0]:+.2f}, {b.centroid_a[1]:+.2f}, {b.centroid_a[2]:+.2f})",
            f"{b.peak_sigma:.2f}",
            f"{b.integrated_sigma:.1f}",
            str(b.voxel_count),
        ]
        for b in blobs
    ]
    return render_summary_table(
        ["Rank", "Centroid (A)", "Peak(sig)", "Mass(sig)", "Voxels"],
        rows,
    )


def format_optional(val: Optional[float], fmt: str = ".3f") -> str:
    """Safely format an optional numeric value for ASCII tables."""
    return "n/a" if val is None else format(val, fmt)
