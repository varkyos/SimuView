# SimuView — Project Overview, Physics Architecture & Progress Report

## 1. What SimuView Is

**SimuView** is a 100% client-side, interactive **Fiber → Chip → Free-Space** photonic integrated circuit (PIC) and optical bench simulator built with **React, TypeScript, Vite, and Three.js (`WebGPURenderer` + WebGL2 fallback)**.

It combines four tightly linked workspaces so an optical or photonics engineer can design a benchtop setup, simulate individual on-chip microstructures with first-principles numerical electromagnetic solvers, wire arbitrary catalog components into a coherent multi-port optical circuit, and inspect synchronized 3D & 2D far-field radiation patterns:

1. **3D SimuView Bench (`3d`)** — Photorealistic interactive Thorlabs optical table (82+ catalog parts, optional STEP→GLB CAD meshes, animated laser beams, UHNA3 fiber coupling, PIC chip die, and live VRC4 Far-Field projection screen).
2. **2D Catalog Circuit Designer (`designer`)** — Drag-and-drop optical schematic & layout editor with snap-to-grid breadboard coordinates, port-to-port wiring (free-space, UHNA3, SMF-28, PM1550), per-component physics sliders, Lumerical `.lsf` script export, and 1-click launch into the Maxwell Physics Lab.
3. **Standalone & Floating Far-Field Monitor (`farfield`)** — High-resolution calibrated 2D angular heatmap ($[-50^\circ, +50^\circ]$ azimuth $\times [-40^\circ, +40^\circ]$ elevation) with synchronized Azimuth (`AZ`) and Elevation (`EL`) cross-section cuts, PNG screenshot export, and parameter-sweep **animated GIF recording studio**.
4. **Maxwell & Photonic Physics Lab (`physics-lab`)** — Full in-browser numerical electromagnetic solver suite (2D FDE, 2D Electrostatic Laplace, 2.5D Crank-Nicolson BPM, 2D Yee-Grid FDTD + NTFF, and Multi-Port Complex S-Matrix C-Band Sweep) with 1-click calibration push into the 4×4 TFLN OPA engine and all Far-Field monitors.

---

## 2. Target Photonic Architecture (Heterogeneous $\text{Si}_3\text{N}_4$ / TFLN 4×4 OPA)

SimuView natively models a complete **Fiber → Chip → Free-Space** heterogeneous silicon nitride / thin-film lithium niobate (TFLN) $4 \times 4$ Optical Phased Array:

| Stage | Physical Implementation | Modeled Physics |
| :--- | :--- | :--- |
| **Fiber-to-Chip Launch** | 1550 nm C-band laser → collimator → FiberPort → UHNA3 fiber edge coupler | 2D numerical fiber-to-waveguide overlap integral, lateral/axial misalignment $(\Delta x, \Delta y, z)$, Fresnel & Fabry-Pérot gap ripple (air vs. index-matching gel) |
| **Optical Power Distribution** | 4-stage balanced $1 \times 16$ binary MMI splitter tree ($2^4 = 16$) | 2.5D BPM self-imaging ($L = 3L_\pi/8$), C-band wavelength detuning passband, per-stage excess loss & splitting imbalance cascaded across all 4 stages |
| **Phase Modulation Stage** | 16 dedicated $3.6\text{ mm}$ unetched x-cut $\text{LiNbO}_3$ slab shifters loaded by $\text{Si}_3\text{N}_4$ ($30\ \mu\text{m}$ GSG pitch, $V_\pi \approx 10\text{ V}$, $0\text{–}20\text{ V}$ for $2\pi$ stroke) | 2D FDE optical mode + 2D inhomogeneous electrostatic Laplace solver ($\varepsilon_{\text{LiNbO}_3}=28$, $r_{33}=30.8\text{ pm/V}$) → $\Gamma_{\text{EO}}$, $V_\pi L$, $V_\pi$, DAC quantization (4–10 bit), and adjacent-electrode crosstalk |
| **Bi-Level 2D Fan-Out** | 12 peripheral emitters on upper $1.0\ \mu\text{m}$ $\text{Si}_3\text{N}_4$ layer; 4 interior emitters routed through interstitial corridors on a lower buried $0.5\ \mu\text{m}$ $\text{Si}_3\text{N}_4$ plane | Separate effective indices ($n_{\text{eff,upper}}$ vs. $n_{\text{eff,buried}}$), interlayer transition & sidewall loss penalty, static path-length calibration toggle, and 2D coupled-mode evanescent crosstalk |
| **Emitting Aperture** | $4 \times 4$ periodic lattice of $1.2\ \mu\text{m}$ broad-acceptance nano-antenna emitters at uniform $2.0\ \mu\text{m}$ pitch ($8 \times 8\ \mu\text{m}$ nominal aperture, $0.36$ fill factor) | Full 16-channel complex phasor summation, Strehl ratio, sidelobe suppression, and selectable analytical $\text{sinc}\cdot\cos$ or live 2D Maxwell FDTD NTFF element envelope $E_{\text{elem}}(\theta)$ |

---

## 3. Numerical Solvers & Material Dispersion Models

### Numerical Algorithms
* **2D FDE Cross-Section Mode Solver (`src/physics/solvers/fdeModeSolver.ts`):** Shifted Inverse Iteration with Red-Black SOR inner relaxation and Gram-Schmidt deflation for $\text{TE}_0$/$\text{TE}_1$ and Even/Odd supermodes; central finite difference at $\lambda \pm 15\text{ nm}$ for $n_g$ and chromatic dispersion $D$.
* **2D Electrostatic Laplace Solver (`src/physics/solvers/fdeModeSolver.ts`):** Flux-conserving Red-Black SOR solving $\nabla\cdot(\varepsilon_{\text{dc}}\nabla\Phi)=0$ across $\text{LiNbO}_3$ / $\text{Si}_3\text{N}_4$ / $\text{SiO}_2$ interfaces for coplanar GSG electrodes to compute $E_x(x,y)$, $\Gamma_{\text{EO}}$, $V_\pi L$, and $V_\pi$.
* **2.5D Crank-Nicolson BPM Solver (`src/physics/solvers/bpmMmiSolver.ts`):** Unconditionally stable implicit paraxial wave propagator using the complex tridiagonal Thomas algorithm ($O(N_x)$ per $z$-step), 1D slab eigenmode launcher/port overlap projection, and 9-point C-band passband sweeps.
* **2D Yee-Grid Maxwell FDTD + NTFF Solver (`src/physics/solvers/fdtdEmitterSolver.ts`):** 2D $\text{TM}_z$ time-domain Maxwell curl solver ($180\times 140$ grid, $60\text{ nm}$ cells, Courant $S=0.5$) with 16-cell cubic-graded PML absorbers, ramped CW modal source, complex on-the-fly DFT monitors (Poynting flux $T$ & return loss $|S_{11}|$), and Angular-Spectrum / Fraunhofer Near-to-Far-Field projection over $-60^\circ\text{ to }+60^\circ$.
* **Multi-Port Complex S-Matrix Circuit Solver (`src/physics/solver/circuitSolver.ts`):** Solves $(\mathbf{I}-\mathbf{C}\mathbf{S})\,\mathbf{a}=\mathbf{b}_{\text{src}}$ with full $2\times 2$ Jones polarization blocks across arbitrary connected catalog graphs, plus ABCD Gaussian beam-radius tracking and C-band wavelength sweeps.

### Material Dispersion Equations (Sellmeier)
All dielectric refractive indices in the FDE engine are evaluated dynamically vs. wavelength $\lambda$ ($\mu\text{m}$) from published Sellmeier models:
* **LPCVD $\text{Si}_3\text{N}_4$:** Luke et al. (2015) — $n \approx 1.996$ at $1550\text{ nm}$
* **Fused Silica $\text{SiO}_2$:** Malitson (1965) — $n \approx 1.444$ at $1550\text{ nm}$
* **Crystalline $\text{Si}$:** Salzberg & Villa (1957) — $n \approx 3.476$ at $1550\text{ nm}$
* **Congruent x-cut $\text{LiNbO}_3$ ($n_e$):** Zelmon et al. (1997) — $n_e \approx 2.138$ at $1550\text{ nm}$, $r_{33} = 30.8\text{ pm/V}$, $\varepsilon_{\text{dc}} = 28.0$

---

## 4. Current Project Progress

### Completed & Verified
- [x] **3D Optical Bench & Hardware Pipeline:** Interactive Three.js WebGPU/WebGL2 bench with 82+ catalog components, camera presets, publication PNG export, and STEP→GLB OpenCascade converter.
- [x] **Synchronized Far-Field Monitors & GIF Studio:** 1-to-1 calibrated far-field rendering across the 3D VRC4 screen, bottom-left HUD preview, floating draggable window, and full-screen standalone studio with AZ/EL cuts and animated parameter-sweep GIF export.
- [x] **Heterogeneous $\text{Si}_3\text{N}_4$/TFLN $4\times 4$ OPA Engine & Interactive Console:** Complete 16-channel model (`TflnChipModal`, `tflnOpa4x4.ts`) with per-channel $0\text{–}20\text{ V}$ DAC controls, enable/disable toggles, buried-layer calibration, phase noise, and real-time Strehl/loss telemetry.
- [x] **In-Browser Maxwell Solver Suite:** Full 2D FDE + Electrostatic Laplace, 2.5D Crank-Nicolson BPM, and 2D Yee-Grid FDTD + NTFF solvers verified numerically and wired directly into the TFLN 4×4 chip and Far-Field monitors.
- [x] **Connectable PIC Microstructures & S-Matrix Solver:** Added `PIC-MMI-1X2`, `PIC-Y-BRANCH`, `PIC-TFLN-EO`, `PIC-WG-BURIED`, `PIC-EMITTER-4X4`, and `PIC-TFLN-OPA-4X4` to the catalog with reciprocal multi-port complex S-matrices, editable inspector sliders, and two Fiber-to-Chip presets (`tfln-4x4-bench` and `pic-microstructure-mzi`).
- [x] **Physics Lab Workspace:** Dedicated 4th top-level workspace tab with interactive 2D field/wave plots, C-band sweeps, NTFF vs. analytic comparison, push-to-chip calibration buttons, and 1-click launch from any selected component in the 2D Designer.

### Known Scope Boundaries & Potential Next Milestones
- [ ] **Full-Vectorial 2D FDE (Yee-cell $E_x, E_y, E_z$):** Upgrade the scalar Helmholtz FDE solver to a full-vectorial formulation to capture TE/TM polarization hybridization and high-contrast slot waveguide discontinuities.
- [ ] **WebGPU / WebWorker Acceleration for Larger FDTD Grids:** Offload time-domain FDTD stepping to a WebWorker or WGSL compute shader to support finer meshes ($\Delta x \le 25\text{ nm}$), pulsed broadband multi-wavelength DFT sweeps, and compact 2.5D/3D vertical interlayer via transitions.
- [ ] **Touchstone `.sNp` Export & Foundry PDK Material Editor:** Allow exporting solved BPM/FDTD/Circuit S-parameters to standard `.s2p`/`.s3p` Touchstone files and customizing custom foundry $\text{Si}_3\text{N}_4$/TFLN layer stacks & Sellmeier coefficients in the UI.
- [ ] **Thermal-Optic & RF Traveling-Wave Bandwidth Modeling:** Add 2D steady-state heat-equation thermal crosstalk and RF microwave velocity-matching / $S_{21}$ electro-optic roll-off modeling for high-speed TFLN phase shifters.
