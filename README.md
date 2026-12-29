# VitroMap

[![CI](https://github.com/ZengLLQ/vitro-map/actions/workflows/ci.yml/badge.svg)](https://github.com/ZengLLQ/vitro-map/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Domain: Cryo-EM & Drug Discovery](https://img.shields.io/badge/domain-cryo--EM%20%26%20drug%20discovery-purple.svg)](#overview)

## Overview

**VitroMap** is a self-contained single-particle cryo-electron microscopy (cryo-EM) reconstruction, aberration physics, conformational variability mapping, and structure-based ligand density refinement simulator. Built for cross-platform computational biophysics and structure-based drug discovery research, it models the complete cryo-EM experimental chain from atomic Coulomb potentials and multi-frame electron movie drift through gold-standard half-map Bayesian Expectation-Maximization (E-M) 3D reconstruction, continuous 3D Variability Analysis (3DVA) free-energy landscapes, and blind $F_o - F_c$ difference-density small-molecule fitting.

Key capabilities:

- **Atomic Electron Scattering & Phantoms**: Relativistic Peng (1996) 5-Gaussian neutral electron scattering factors in both Fourier space and truncated real-space Gaussian splatting, CCP4/MRC2014 binary volume I/O, cyclic/dihedral point-group operators (`C1`–`C4`, `D2`–`D4`), asymmetric flexible GPCR receptor, symmetric oligomer, and 16-heavy-atom quinazoline inhibitor phantoms.
- **Wave Optics & Micrograph Preprocessing**: Exact relativistic de Broglie wavelength $\lambda(V)$, astigmatic Contrast Transfer Function (CTF) with spatial/temporal coherence envelopes, Grant & Grigorieff (2015) radiation-damage exposure filters, camera MTF, cosmic-ray median despiking, redundant pairwise FFT phase-correlation motion alignment, local patch drift diagnostics, bounded TRF least-squares Thon-ring fitting, and normalized cross-correlation (NCC) / Difference-of-Gaussians particle picking.
- **Fourier-Slice 3D Projection & Bayesian E-M Refinement**: Zero-padded Fourier central-slice projection (`trilinear` and `kaiser_bessel` interpolation), independent real-space Radon ray tracing for cross-validation, BLAS-accelerated Hermitian E-step likelihood evaluation, hierarchical coarse-to-fine local angular refinement, adjoint `bincount` CTF-weighted 3D gridding backprojection with exact Friedel symmetry, gold-standard independent Half-A/Half-B splitting, ab-initio initial modeling, and discrete $K$-class 3D classification.
- **Resolution Validation & Sharpening**: Radial FSC (`0.500` and `0.143` criteria), Chen et al. (2013) Hermitian-preserving high-resolution phase-randomization noise substitution ($\mathrm{FSC}_{\mathrm{true}}$), conical directional FSC anisotropy (`cFSC` & sphericity), sliding-window 3D local resolution maps, Rosenthal & Henderson (2003) Guinier B-factor sharpening, and Pintilie-inspired per-atom radial resolvability.
- **Conformational Variability & Free-Energy Landscapes**: CTF-aware alternating regularized least-squares 3DVA with QR+SVD mode orthonormalization, continuous volume morphing, 1D/2D Silverman Gaussian KDE Boltzmann inversion $\Delta G(\mathbf{z})$ (kcal/mol), and exact minimax Dijkstra saddle-barrier detection.
- **Structure-Based Ligand Fitting & Restraints**: Amplitude-scaled noise-normalized $F_o - F_c$ difference maps, connected-component pocket blob ranking, Fibonacci SO(3) rigid-body docking with steric-clash penalties, Rodrigues rotatable-torsion subgraphs, multi-start L-BFGS-B real-space refinement with harmonic bond/angle restraints, and RSCC, RSR, EDIA-like density support, clash score, bond/angle RMSZ, and crystal-pose RMSD reporting.
- **Calibration, Scaling & Global Sensitivity**: End-to-end synthetic parameter recovery, Rosenthal-Henderson dataset B-factor fitting, bootstrap confidence intervals, and Jansen (1999) Saltelli-Sobol sensitivity analysis over scrambled quasi-random Sobol sequences.
- **Headless Pure 7-bit ASCII Terminal Visualization**: Every plot, cross-section slice, FSC curve, angular occupancy map, free-energy profile, EDIA bar chart, and Sobol tornado emits strictly ASCII code points 0–127 for reliable rendering on Windows cp1252 and headless CI logs.

---

## System Architecture

### Module Dependency Graph

```mermaid
flowchart TD
    CONST["constants.py<br/>Relativistic physics, Peng factors, point groups"]
    MODELS["models.py<br/>Validated dataclasses & MRC2014 binary I/O"]
    SCAT["scattering.py<br/>Coulomb potential splatting, phantoms, masks"]
    OPTICS["optics.py<br/>Astigmatic CTF, dose filters, Thon-ring TRF fit"]
    MICRO["micrograph.py<br/>Movie drift, despiking, NCC/DoG picker"]
    PROJ["projection.py<br/>SO(3) grids, Fourier-slice, Radon, Friedel BP"]
    RES["resolution.py<br/>FSC, Chen true-FSC, cFSC, local res, Guinier"]
    REF["refinement.py<br/>Gold-standard E-M, ab-initio, 3D classification"]
    VAR["variability.py<br/>CTF-aware 3DVA, morphing, Boltzmann dG"]
    LIG["ligand_fit.py<br/>Fo-Fc blobs, SO(3) dock, Rodrigues L-BFGS-B"]
    CAL["calibration.py<br/>Recovery suite, RH scaling, Saltelli-Sobol UQ"]
    PIPE["pipeline.py<br/>Integrated workflows & JSON export"]
    VIZ["ascii_viz.py<br/>Pure 7-bit ASCII visualizers"]
    CLI["cli.py / __main__.py<br/>7 argparse subcommands"]

    CONST --> MODELS
    MODELS --> SCAT
    CONST --> OPTICS
    MODELS --> OPTICS
    OPTICS --> MICRO
    SCAT --> PROJ
    PROJ --> RES
    SCAT --> RES
    OPTICS --> REF
    PROJ --> REF
    RES --> REF
    PROJ --> VAR
    OPTICS --> VAR
    SCAT --> LIG
    PROJ --> LIG
    MICRO --> CAL
    REF --> CAL
    LIG --> CAL
    REF --> PIPE
    VAR --> PIPE
    LIG --> PIPE
    MICRO --> PIPE
    PIPE --> CLI
    CAL --> CLI
    VIZ --> CLI
```

### End-to-End Cryo-EM Drug Discovery Workflow

```mermaid
flowchart LR
    A["Atomic Phantom<br/>(GPCR / C4 Oligomer / Ligand)"] --> B["Peng Coulomb Map<br/>& Multi-Frame Movie"]
    B --> C["Despike, Pairwise Phase-Corr<br/>Drift Alignment & Dose Weighting"]
    C --> D["Astigmatic CTF Estimation<br/>& Template NCC Picking"]
    D --> E["Gold-Standard Half-Map<br/>Bayesian E-M 3D Refinement"]
    E --> F["Chen True-FSC, cFSC,<br/>Local Res & Guinier Sharpen"]
    E --> G["CTF-Aware 3DVA &<br/>Boltzmann dG(z1, z2)"]
    F --> H["Fo-Fc Difference Map,<br/>SO(3) Dock & Torsional L-BFGS-B"]
    H --> I["RSCC / RSR / EDIA /<br/>Clash / RMSZ / RMSD Report"]
```

---

## Mathematical Formulation

### 1. Relativistic Electron Optics and Atomic Scattering

For accelerating voltage $V$ (Volts), the relativistic de Broglie wavelength and weak-phase-object interaction parameter are:

$$\lambda(V) = \frac{h}{\sqrt{2 m_e e V \left(1 + \frac{e V}{2 m_e c^2}\right)}}, \qquad \sigma_E(V) = \frac{2\pi \gamma m_e e \lambda}{h^2}$$

At $300\ \mathrm{kV}$, VitroMap evaluates $\lambda = 0.019687\ \mathrm{\AA}$. Elastic neutral electron atomic scattering factors follow Peng et al. (1996) with $s = |\mathbf{k}|/2 = \sin\theta / \lambda$ and isotropic Debye-Waller factor $B$:

$$f_e(s) = \sum_{j=1}^{5} a_j \exp\!\left(-(b_j + B)\, s^2\right)$$

The analytical inverse 3D Fourier transform yields the real-space electrostatic potential splatted per atom, conserving the total integral $\int_{\mathbb{R}^3} V(\mathbf{r})\,d^3r = f_e(0) = \sum_j a_j$:

$$V_j(\mathbf{r}) = a_j \left(\frac{4\pi}{b_j + B}\right)^{3/2} \exp\!\left(-\frac{4\pi^2 |\mathbf{r}|^2}{b_j + B}\right)$$

### 2. Astigmatic CTF, Coherence Envelopes, and Exposure Weighting

With mean defocus $\bar{f} = \frac{1}{2}(\Delta f_u + \Delta f_v)$, half-astigmatism $\delta f = \frac{1}{2}(\Delta f_u - \Delta f_v)$, azimuth $\theta$, spherical aberration $C_s$, amplitude contrast $Q_0$, and optional phase-plate shift $\phi_0$:

$$\Delta f(\theta) = \bar{f} + \delta f \cos\!\bigl(2(\theta - \alpha_{\mathrm{ast}})\bigr)$$

$$\chi(\mathbf{k}) = \pi \lambda \Delta f(\theta) |\mathbf{k}|^2 - \frac{\pi}{2} C_s \lambda^3 |\mathbf{k}|^4 - \phi_0$$

$$\mathrm{CTF}(\mathbf{k}) = -\Bigl(\sqrt{1 - Q_0^2}\sin\chi(\mathbf{k}) + Q_0 \cos\chi(\mathbf{k})\Bigr)\, E_{\mathrm{env}}(\mathbf{k})\, E_{\mathrm{spatial}}(\mathbf{k})\, E_{\mathrm{temp}}(\mathbf{k})$$

Multi-frame radiation-damage weights follow Grant & Grigorieff (2015) normalized to unit $\ell_2$ frame gain across spatial frequencies:

$$N_e(k) = a k^b + c, \qquad q_n(k) = \frac{\exp\!\bigl(-D_n / (2 N_e(k))\bigr)}{\sqrt{\sum_{m=1}^{F} \exp\!\bigl(-D_m / N_e(k)\bigr)}}$$

with $a = 0.245$, $b = -1.665$, and $c = 2.81$.

### 3. Fourier Central-Slice Projection and Hermitian Bayesian E-M

Under active ZYZ Euler rotation $R = R_z(\psi) R_y(\theta) R_z(\phi)$, the projection along $+z'$ satisfies the Fourier central-slice theorem:

$$\widehat{P_R V}(k_x, k_y) = \hat{V}\!\left(R^T \begin{bmatrix} k_x \\ k_y \\ 0 \end{bmatrix}\right)$$

The E-step evaluates particle log-likelihoods across candidate orientations $\omega$ and in-plane shifts $\mathbf{t}$ using the Hermitian inner-product identity executed as dense matrix products:

$$\left\|\hat{Y}_i(\mathbf{t}) - C_i \widehat{P_\omega V}\right\|_2^2 = \|\hat{Y}_i\|_2^2 - 2\,\mathrm{Re}\!\left\langle C_i \hat{Y}_i(\mathbf{t}),\, \widehat{P_\omega V}\right\rangle + \left\langle C_i^2,\, |\widehat{P_\omega V}|^2\right\rangle$$

The M-step solves the regularized Wiener normal equations with exact Friedel symmetry enforcement $\hat{F}(-\mathbf{k}) = \hat{F}^*(\mathbf{k})$ and optional cyclic/dihedral symmetry averaging:

$$\hat{V}(\mathbf{k}) = \frac{\sum_i w_i C_i(\mathbf{k}) \hat{Y}_i(\mathbf{k})}{\sum_i w_i C_i(\mathbf{k})^2 + \tau(\mathbf{k})}, \qquad \tau(\mathbf{k}) = \tau_0 \left(1 + 4 \frac{|\mathbf{k}|^2}{k_{\mathrm{Nyq}}^2}\right)$$

### 4. Gold-Standard FSC, Noise Substitution, and Guinier Sharpening

Half-maps $A$ and $B$ are refined independently and correlated over radial shells to yield $\mathrm{FSC}(k)$. To eliminate mask-induced high-frequency correlation inflation, both half-maps are phase-randomized beyond $k_{\mathrm{rand}} = 0.8 k_{0.143}$ using unit phasors extracted from a real Gaussian noise volume (preserving $|\hat{F}(k)|$ to machine precision and maintaining strict Friedel symmetry), yielding Chen et al. (2013):

$$\mathrm{FSC}_{\mathrm{true}}(k) = \frac{\mathrm{FSC}_t(k) - \mathrm{FSC}_n(k)}{1 - \mathrm{FSC}_n(k)}, \qquad k \ge k_{\mathrm{rand}}$$

Rosenthal & Henderson (2003) Guinier regression fits $\ln\!\bigl(|F(k)| / \sqrt{C_{\mathrm{ref}}(k)}\bigr) = c - \frac{B}{4} k^2$ with figure-of-merit $C_{\mathrm{ref}}(k) = \sqrt{2\,\mathrm{FSC}/(1+\mathrm{FSC})}$, and dataset scaling fits:

$$\ln N = \ln N_0 + \frac{B_{\mathrm{overall}}}{2 d^2}$$

### 5. Continuous 3DVA and Boltzmann Free-Energy Inversion

Residual particle FFTs $\hat{R}_i = \hat{Y}_i - C_i \widehat{P_{\omega_i} V_0}$ are factored into $K$ orthogonal 3D eigen-volumes $\{V_k\}$ and latent coordinates $\mathbf{z}_i \in \mathbb{R}^K$ by alternating ridge-regularized least squares:

$$\min_{\{V_k\},\{\mathbf{z}_i\}} \sum_{i=1}^N \sum_{\mathbf{k}} \left|\hat{R}_i(\mathbf{k}) - C_i(\mathbf{k}) \sum_{k=1}^K z_{ik} \widehat{P_{\omega_i} V_k}(\mathbf{k})\right|^2 + \lambda_V \sum_k \|(1 + \gamma k_{\mathrm{rel}}^2)^{1/2} V_k\|_2^2 + \lambda_z \sum_i \|\mathbf{z}_i\|_2^2$$

Equilibrium KDE densities $p(\mathbf{z})$ map directly onto free energy at temperature $T$ (kcal/mol):

$$\Delta G(\mathbf{z}) = -R T \ln\!\left(\frac{p(\mathbf{z})}{p_{\max}}\right)$$

On 2D landscapes, saddle barrier heights between metastable conformational basins are solved via exact minimax Dijkstra path cost.

### 6. Difference-Density Ligand Fitting and Stereochemical Restraints

Scaled $F_o - F_c$ residuals normalize by robust median absolute deviation (MAD) $\sigma$. After Fibonacci SO(3) rigid screening around the top connected-component pocket blob, L-BFGS-B jointly optimizes 6 rigid DOFs and $T$ Rodrigues rotatable-bond torsions minimizing:

$$E(\mathbf{x}) = -\sum_{i \in L} w_i V_{\Delta\sigma}(\mathbf{x}_i) + k_b \sum_{(a,b)} (r_{ab} - r_{ab}^0)^2 + k_\theta \sum_{(a,b,c)} (\theta_{abc} - \theta_{abc}^0)^2 + k_c \sum_{i \in L, j \in R} \max\!\bigl(0,\, r_i^{\mathrm{vdW}} + r_j^{\mathrm{vdW}} - \delta_c - d_{ij}\bigr)^2$$

### 7. Saltelli-Sobol Global Sensitivity Analysis

Over scrambled quasi-random Sobol matrices $(A, B)$ and hybrid replacements $AB^{(j)}$, Jansen (1999) first-order and total-order sensitivity indices quantify variance contributions across particle count, dataset B-factor, vitreous ice thickness, defocus, and electron dose:

$$S_j = 1 - \frac{\frac{1}{2M}\sum_{m=1}^{M} \bigl(f(B_m) - f(AB_m^{(j)})\bigr)^2}{\mathrm{Var}(f)}, \qquad S_{Tj} = \frac{\frac{1}{2M}\sum_{m=1}^{M} \bigl(f(A_m) - f(AB_m^{(j)})\bigr)^2}{\mathrm{Var}(f)}$$

---

## Subsystem Breakdown

| Module | Lines | Key Components | Responsibilities |
| :--- | ---: | :--- | :--- |
| `src/vitro_map/constants.py` | 293 | `PENG_SCATTERING_PARAMS`, `electron_wavelength_angstrom`, `point_group_matrices` | SI constants, relativistic electron optics, Bondi vdW radii, ideal bond lengths, `C1`–`D4` symmetry |
| `src/vitro_map/models.py` | 622 | `AtomicStructure`, `MicroscopeOptics`, `ParticleStack`, `MRCVolume`, report dataclasses | Typed validated schemas and pure-Python MRC2014 float32 binary volume serialization |
| `src/vitro_map/scattering.py` | 566 | `synthesize_potential_map`, `compute_structure_factors`, `build_gpcr_receptor_phantom`, `build_quinazoline_ligand` | Peng Coulomb map splatting, Fourier structure factors, masks, symmetry expansion, flexible GPCR/ligand/oligomer phantoms |
| `src/vitro_map/optics.py` | 348 | `evaluate_ctf_2d`, `dose_weight_filters`, `wiener_filter_image`, `estimate_ctf_astigmatic` | Astigmatic CTF, spatial/temporal envelopes, Grant-Grigorieff weights, detector MTF, noise synthesis, TRF CTF fitting |
| `src/vitro_map/micrograph.py` | 448 | `simulate_micrograph_movie`, `despike_hot_pixels`, `align_movie_frames`, `pick_particles` | Multi-frame drifted movies, median despiking, redundant pairwise phase correlation, patch RMS, NCC/DoG picking |
| `src/vitro_map/projection.py` | 507 | `generate_so3_grid`, `project_volume_fourier`, `project_volume_radon`, `backproject_weighted_fourier` | Euler/quaternion algebra, asymmetric-unit Fibonacci SO(3) grids, 2x padded central slice, Kaiser-Bessel, Friedel BP |
| `src/vitro_map/refinement.py` | 653 | `reconstruct_gold_standard_em`, `generate_ab_initio_model`, `classify_3d_em` | Hermitian BLAS E-step, hierarchical local pose refinement, gold-standard half-maps, $K$-class 3D classification |
| `src/vitro_map/resolution.py` | 392 | `compute_fsc_report`, `phase_randomize_beyond`, `compute_directional_fsc`, `compute_local_resolution`, `sharpen_map_guinier` | FSC curves, Hermitian noise-substituted true-FSC, conical cFSC, local resolution, Guinier sharpening, atom resolvability |
| `src/vitro_map/variability.py` | 413 | `run_3d_variability_analysis`, `morph_along_mode`, `_minimax_barrier_2d` | CTF-aware 3DVA alternating least squares, QR+SVD orthonormalization, 1D/2D KDE $\Delta G$, minimax Dijkstra barrier |
| `src/vitro_map/ligand_fit.py` | 470 | `compute_difference_map`, `detect_difference_blobs`, `fit_ligand_into_difference_map`, `stereochemical_restraint_energy` | Scaled $F_o - F_c$ maps, connected blobs, SO(3) rigid dock, Rodrigues torsions, L-BFGS-B, RSCC/RSR/EDIA/clashes/RMSZ |
| `src/vitro_map/calibration.py` | 278 | `fit_rosenthal_henderson`, `run_sobol_sensitivity_analysis`, `run_full_calibration_suite` | Recovery validation, RH B-factor regression, bootstrap CIs, Jansen (1999) Saltelli-Sobol global sensitivity |
| `src/vitro_map/pipeline.py` | 247 | `simulate_continuous_heterogeneity_stack`, `run_micrograph_pipeline`, `run_reconstruction_pipeline` | Integrated multi-stage pipelines and JSON telemetry export |
| `src/vitro_map/ascii_viz.py` | 318 | `render_ortho_slices`, `render_fsc_curve`, `render_variability_landscape`, `render_sobol_tornado` | Pure 7-bit ASCII heatmaps, cross-sections, curves, angular maps, tables, and `assert_pure_ascii` guard |
| `src/vitro_map/cli.py` | 437 | `build_parser`, `main` | 7 subcommands (`simulate`, `reconstruct`, `heterogeneity`, `fit-ligand`, `calibrate`, `benchmark`, `demo`) |
| `src/vitro_map/__init__.py` & `__main__.py` | 127 | Public API exports and `python -m vitro_map` entry point | Package surface and module execution hook |

Repository scale: **29 authored Python files**, **7,202 total lines (6,264 non-empty)**, **224 functions/methods**, **24 classes**, and **54 passing pytest tests**.

---

## Installation

VitroMap requires only **Python >= 3.11**, **NumPy**, and **SciPy** (no CUDA, C++, or platform-fragile binary dependencies).

```bash
git clone https://github.com/ZengLLQ/vitro-map.git
cd vitro-map
pip install -e ".[dev]"
```

Run quality checks locally:

```bash
python -m compileall -q src tests examples
python -m flake8 src tests examples --max-line-length=110 --extend-ignore=E203,W503
python -m mypy src/vitro_map
python -m pytest -v
```

---

## CLI Reference

Invoke via the installed `vitro-map` console script or `python -m vitro_map.cli`. All subcommands accept `--box-size`, `--pixel-size`, `--seed`, and `--json-out`:

| Subcommand | Extra Flags | Description |
| :--- | :--- | :--- |
| `simulate` | `--n-particles` | Simulate drifted multi-frame movie, despike hot pixels, align drift, fit astigmatic CTF, pick particles. |
| `reconstruct` | `--n-particles`, `--symmetry`, `--iterations`, `--mrc-out` | Run gold-standard Half-A/Half-B E-M reconstruction, FSC/true-FSC, cFSC, local resolution, and Guinier sharpening. |
| `heterogeneity` | `--n-particles`, `--n-modes` | Run continuous 3DVA + Boltzmann $\Delta G(\mathbf{z})$ landscape and 2-class 3D classification. |
| `fit-ligand` | `--n-orientations` | Compute $F_o - F_c$ map, detect pocket blob, perform SO(3) docking + Rodrigues L-BFGS-B ligand refinement. |
| `calibrate` | — | Run end-to-end parameter recovery, Rosenthal-Henderson scaling, and Saltelli-Sobol sensitivity analysis. |
| `benchmark` | — | Measure Parseval energy conservation, Friedel symmetry residual, slice-vs-Radon agreement, and latencies. |
| `demo` | `--n-particles` | Run all four structure-based drug discovery stages sequentially with ASCII visual summaries. |

Example invocations:

```bash
vitro-map simulate --box-size 24 --n-particles 12 --seed 101
vitro-map reconstruct --box-size 24 --n-particles 36 --symmetry C4 --iterations 3 --mrc-out tetramer.mrc
vitro-map heterogeneity --box-size 24 --n-particles 48 --n-modes 2 --seed 303
vitro-map fit-ligand --box-size 24 --n-orientations 64 --json-out ligand_report.json
vitro-map calibrate --box-size 24 --seed 19
vitro-map benchmark --box-size 24 --seed 23
vitro-map demo --box-size 24 --n-particles 28 --seed 42
```

---

## Python SDK Walkthrough

```python
from vitro_map import (
    MicroscopeOptics,
    ReconstructionConfig,
    build_gpcr_receptor_phantom,
    build_quinazoline_ligand,
    fit_ligand_into_difference_map,
    reconstruct_gold_standard_em,
    simulate_particle_stack,
    synthesize_potential_map,
)
from vitro_map.scattering import merge_structures

optics = MicroscopeOptics(voltage_kv=300.0, cs_mm=2.7, pixel_size_a=1.5)
receptor, pocket = build_gpcr_receptor_phantom(hinge_state=0.0)
true_ligand = build_quinazoline_ligand(center=pocket, torsion_angle_rad=0.25)
holo = merge_structures([receptor, true_ligand])
vol_holo = synthesize_potential_map(holo, box_size=24, pixel_size_a=1.5, extra_b_factor=42.0)

stack = simulate_particle_stack(vol_holo, n_particles=36, optics=optics, snr=0.9, seed=42)
rec = reconstruct_gold_standard_em(
    stack,
    ReconstructionConfig(symmetry="C1", n_iterations=3, n_views_initial=36, n_psi_initial=6, shift_range_px=0),
    initial_volume=vol_holo,
)
fit = fit_ligand_into_difference_map(
    vol_holo, receptor, build_quinazoline_ligand(torsion_angle_rad=0.95),
    pixel_size_a=1.5, n_orientations=64, extra_b_factor=42.0, true_ligand=true_ligand,
)
print(f"FSC 0.143: {rec.fsc.res_0143_a:.2f} A | Ligand RSCC: {fit.rscc:.3f} | RMSD: {fit.rmsd_to_truth_a:.3f} A")
```

Four runnable workflow scripts ship under [`examples/`](examples/):

- `examples/01_optics_motion_and_picking.py`
- `examples/02_gold_standard_reconstruction.py`
- `examples/03_conformational_variability_and_landscape.py`
- `examples/04_difference_map_ligand_fitting.py`

---

## Verified Quantitative Benchmarks & Sample Output

All figures below were measured directly from `examples/*.py` and `python -m vitro_map.cli` under strict `PYTHONIOENCODING=ascii`:

### Conservation Laws & Performance (`vitro-map benchmark --box-size 24 --seed 23`)

| Benchmark / Invariant | Measured Result |
| :--- | :--- |
| Potential map synthesis (109 atoms to $24^3$) | `6.5 ms` |
| Relativistic wavelength (300 kV) | `0.019687 A` |
| Parseval energy relative error | `0.00e+00` |
| Friedel Hermitian symmetry residual | `1.54e-16` |
| Fourier-slice projection latency | `6.24 ms` |
| Fourier-slice vs real-space Radon correlation | `0.99301` |
| Blind ligand fit runtime / heavy-atom RMSD | `1.69 s` / `0.773 A` |

### End-to-End Subsystem Recovery (`Examples 01–04` & `calibrate`)

| Subsystem Metric | Ground Truth | VitroMap Result |
| :--- | :--- | :--- |
| Example 01 — Mean defocus (A) | `16350.0` | `16299.7` (`50.3 A` error) |
| Example 01 — Astigmatism (A) | `2300.0` | `2353.2` (`53.2 A` error) |
| Example 01 — Global drift RMSE / Patch RMS (px) | `0.000` | `0.183` / `0.044` |
| Example 01 — Cosmic-ray hot pixels despiked | `16` injected | `16` removed |
| Example 01 — Particle picking F1 score | `12` planted | `1.000` (`12/12` boxes) |
| Example 02 — C4 gold-standard FSC 0.143 (raw / true) | — | `4.27 A` / `4.35 A` |
| Example 02 — cFSC anisotropy / sphericity | — | `[3.81, 5.66] A` / `0.674` |
| Example 03 — 3DVA `|r|` vs true hinge coordinate | `1.000` | `0.726` (barrier `0.136 kcal/mol`) |
| Example 04 — Fo-Fc pocket centroid (A) | `(+0.20, -0.30, +2.40)` | `(+0.16, -0.35, +2.42)` |
| Example 04 — Ligand map fitness (init -> refined) | — | `830.19 -> 1034.32` |
| Example 04 — RSCC / RSR / Bond & Angle RMSZ | — | `0.824` / `0.256` / `0.000 & 0.000` |
| Example 04 — Heavy-atom RMSD to truth | `0.000 A` | `0.784 A` (`2` torsions refined) |

### Pure 7-bit ASCII Terminal Output Excerpt

```text
Gold-Standard Fourier Shell Correlation (FSC)
  res(0.143)=4.27 A | res_true(0.143)=4.35 A | res(0.500)=5.77 A | Guinier B=200.0 A^2
  cFSC=[3.81, 5.66] A | sphericity=0.674
  legend: *=raw  +=masked  o=true(Chen)  --=0.500/0.143 thresholds
      +--------------------------------------------------------+
 1.00 |o    o    o    o                                        |
 0.91 |                    o                                   |
 0.82 |                         o                              |
 0.45 |------------------------------o-------------------------|
 0.36 |                              *                         |
 0.27 |                                   o                    |
 0.18 |--------------------------------------------------------|
 0.09 |                                        o               |
 0.00 |                                             o    o    o|
      +--------------------------------------------------------+
       0.014   spatial frequency (1/A)                  0.319

Sharpened C4 Tetramer Map (XY | XZ | YZ) [shape=(24, 24, 24), range=(-0.0475, 0.172)]
+------------------------+------------------------+------------------------+
|       XY (z=mid)       |       XZ (y=mid)       |       YZ (x=mid)       |
+------------------------+------------------------+------------------------+
|::::::::::::=+=-::::::::|::::::::::::.:::::::::::|::::::::::::.:::::::::::|
|:::::::-:::-*#*=::::::::|:::::::::-:::::-::::::::|:::::::::-:::::-::::::::|
|::::.:=**+=--==-:.::::::|::::.::=+=-----=+=::.:::|::::.::=+=-----=+=::.:::|
|::::::=+*+-:::-+*+=:::::|::::::=+*+-:::-+*+=:::::|::::::=+*+-:::-+*+=:::::|
|:::::::.:-==--=+**=:.:::|::::::=*#*=:::=*#*=:::::|::::::=*#*=:::=*#*=:::::|
|:::::::::=*#*-:::-::::::|:::::.:--::. .::--:.::::|:::::.:--::. .::--:.::::|
+------------------------+------------------------+------------------------+

Saltelli-Sobol Global Sensitivity (N_base=128, mean=3.10 A, 95%CI=[2.05, 4.32])
  b_overall_a2       |#############...........| S1=0.523 ST=0.547
  log10_particles    |#######=................| S1=0.308 ST=0.335
  defocus_um         |##......................| S1=0.066 ST=0.084
  ice_thickness_nm   |#.......................| S1=0.043 ST=0.058
  dose_e_a2          |........................| S1=0.000 ST=0.003
  legend: #=first-order S1  ==interaction (ST-S1)
```

---

## Trade-offs, Assumptions & Known Limitations

- **Synthetic Phantoms & Box Scale**: Default CLI/example grids run on $24^3$ voxels (`1.5 A/px`) with analytical GPCR, $C_4$ tetramer, and quinazoline phantoms so the full test suite and 6-job CI matrix execute rapidly on CPU runners without external EMDB/PDB downloads. Real high-resolution experimental maps require larger boxes ($256^3$–$512^3$) and GPU acceleration.
- **Single-Micrograph Rayleigh Periodogram $R^2$**: Pointwise 2D periodogram $R^2$ values (~`0.11`–`0.15`) reflect intrinsic exponential ($\chi^2_2$) speckle noise even when defocus and astigmatism are recovered to `< 1%` accuracy (`~50 A` at `16,350 A`).
- **Small-Sample Rosenthal-Henderson Extrapolation**: Measuring FSC across small particle counts (`N = 10, 18, 28`) spans a narrow `1/d^2` lever arm (`0.014`–`0.015 A^-2`), inflating empirical slope-based B-factors (`2239.7 A^2`) and saturating the extrapolated `N(3.0 A)` / `N(2.5 A)` cap; meaningful dataset B-factors require hundreds to thousands of particles spanning wider resolution changes.
- **Coarse Global Grid vs Experimental E-M Pipelines**: Pure-NumPy Bayesian E-M uses a fixed Fibonacci coarse grid plus a compact $\pm 11^\circ$ local polish and is best suited for algorithmic prototyping, benchmarking, and didactic validation rather than replacing GPU-accelerated production packages (RELION, CryoSPARC).
- **Research Scope Disclaimer**: VitroMap is an in silico computational biophysics research simulator. It is not validated for clinical diagnostics, GMP release, or therapeutic prescribing decisions.
- **Headless Terminal Interface**: Intentionally ships without a JavaScript/TypeScript web frontend; visualization uses pure 7-bit ASCII terminal plots alongside JSON and binary MRC2014 export.

---

## License

Released under the [MIT License](LICENSE).
