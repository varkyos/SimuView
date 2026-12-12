# SimuView — Photonic Integrated Circuit & Interactive Optical Bench EDA

SimuView is a 100% client-side, interactive 3D & 2D photonic integrated circuit (PIC) and Thorlabs optical benchtop simulator built with **React, TypeScript, Vite, and Three.js (`WebGPURenderer` + TSL `NodeMaterial` with automatic WebGL2 fallback)**.

---

## Core Workspaces & Capabilities

SimuView opens cleanly into four streamlined topbar workspaces (**`2D Table`** | **`3D Table`** | **`Far-Field`** | **`EM Simulator`**), with an optional non-blocking **Project Hub / Main Menu** (`ProjectHubModal`) accessible anytime by clicking the **SimuView** logo (and `TFLN 4×4` controls placed contextually inside the OPA parameter rack & 3D OPA quick inspector).

1. **3D Table (`3d`)**
   - **Enterprise CAD Viewport:** Clean dark-slate EDA interface with 7 camera presets (including `XY`, `XZ`, and `YZ` chip cross-section views), high-resolution publication PNG capture, automatic discrete/WebGPU hardware selection, unified **Task Manager**, and an app-level `ErrorBoundary`.
   - **Two Benchtop Architectures:**
     - **PIC-OPA Optical Phased Array (`opa`):** 1550 nm C-band laser (`S1FC1550`) → collimator (`LA1131-C`) → polarizer (`LPNIR050`) → FiberPort (`PAF2-7C`) → UHNA3 edge-coupled fiber (`T711-250`) → Lumerical-style 3-layer PIC-OPA die radiating onto a live Far-Field Projection Screen (`VRC4` / `CF125`).
     - **Tabletop Photodetector (`photodetector`):** Straight silicon photonic waveguide chip coupled symmetrically out via UHNA3 fiber, output FiberPort, and FC/PC patch fiber (`P1-SMF28E-FC-1`) into a live-OLED **Tabletop Photodetector (`PM400`)**.
   - **Lumerical-Grade 3-Layer PIC-OPA Wafer, Live Chip Visuals & 3D FDTD Box:**
     - Authentic 3-layer wafer cross-section dynamically styled from the active **Foundry Material & Birefringence Stack**, with toggleable **End-Fire (`+X`)** and **Upward Surface-Grating (`+Y` with overhead imaging canopy)** emission.
     - **Dynamic Scaling Photonics Mask:** Balanced binary $1\times 2$ MMI splitter tree ($N-1$ splitters), TiN phase-shifter electrodes, and 1-to-1 connected top-layer + buried-layer waveguides scale dynamically with emitter count.
     - **On-Chip Electromagnetic Overlays & FDTD Region Box:** Live animated TSL traveling-wave phase fronts (`showChipWaves`), real-time 2D/3D BPM/FDE/FDTD `DataTexture` field overlays projected onto chip components (`fieldOverlayStore`), birefringent optic-axis indicator, and an interactive **3D FDTD solid geometric simulation box** (`fdtdBox3D`) with orthogonal `XY`/`XZ`/`YZ` viewport switching and 7 fit presets (`full-chip`, `core`, `core-cladding`, `mmi-cavity`, `input-facet`, `emitter-facet`, `eo-electrodes`).
   - **Live Per-Component Loss Hover Cards & Quick Inspector:** Hovering any 3D component label reveals live **Input Loss**, **Output Loss**, cumulative loss, and mechanism; clicking a component opens `NodeQuickInspector3D` with inline Simulation Library model binding (and contextual `TFLN 4×4` access on OPA chips).

2. **2D Table (`designer`)**
   - Drag-and-drop optical schematic & layout editor over a **103-part catalog**: defaults to **15 fully customizable Generic components (`GEN-*`)** (laser, fiber, lens, polarizer, waveplate, mirror, beamsplitter, isolator, coupler, waveguide, MMI, EO shifter, OPA chip, detector, breadboard) with a 1-click toggle to browse all **88 Thorlabs & PIC vendor models**.
   - Snap-to-grid breadboard coordinates, port-to-port wiring (`free-space`, `fiber-uhna3`, `fiber-smf28`, `fiber-pm`), **6 built-in bench presets**, clickable wire coupling-loss pills, live per-component **Input/Output Loss hover cards**, inline compact-model binding for nodes & fiber–chip transitions, custom-parameter Lumerical `.lsf` script export, and 1-click launch into the EM Simulator.

3. **Far-Field Monitor (`farfield`)**
   - Calibrated 2D angular heatmap ($[-50^\circ, +50^\circ]$ AZ $\times$ $[-40^\circ, +40^\circ]$ EL) with synchronized Azimuth and Elevation cross-sections, interactive click-to-steer / hover probe, PNG export, and animated parameter-sweep **GIF recording studio**.

4. **EM Simulator (`physics-lab`) & External Co-Simulation Studio**
   - **Lumerical-Grade EM CAD Workbench (`EmCadWorkbenchPanel`, `EmCad3DPreview`, `emSceneModel`):** Hierarchical **Objects Tree** (Structures with `.mdf`/foundry materials & `meshOrder`, Solver Region with 6-face BCs `PML`/`PEC`/`PMC`/`Periodic`/`Symmetric`/`Anti-Symmetric`, Sources, Monitors, Mesh Overrides), synchronized **4-Pane CAD Viewport** (`XY`/`XZ`/`YZ` drag-editable panes + real orbitable Three.js 3D Solid Preview with interactive `TransformControls` Move/Resize gizmo and live scrubbable 3D wavefield slice inside the FDTD box), direct `EmSceneObject[]` → 3D WebGPU FDTD voxelization (`buildFdtd3dGeometryFromEmScene`), and custom-tree Pre-Sim export.
   - **First-Principles Solvers, Sweeps & Interactive Charts:** **2D FDE + Electrostatic Laplace**, **2.5D Crank-Nicolson BPM**, **Hardware-Accelerated 3D WebGPU WGSL FDTD + Broadband C-Band Pulse + Dispersive Drude-Lorentz ADE (TiN/Au) + 6-Face BCs + 2D Huygens NTFF** (with automatic CPU 2D Yee-grid fallback), **Parameter Sweep & Optimization Studio (`EmSweepPanel`)**, **Interactive Scientific Charts (`InteractiveChartCanvas` with hover crosshairs, cursor-anchored zoom/pan, Linear/dB toggle, multi-run comparison pinning, CSV export)**, **Time-Domain Energy Convergence** monitor, **FDTD Wave-Propagation Time Scrubber + Animated GIF Export**, and **Multi-Port Complex S-Matrix C-Band Sweep**.
   - **Foundry Material Library & Lumerical `.mdf` v2.0 Binary Importer:** Built-in Sellmeier & uniaxial/biaxial crystal models ($\text{Si}_3\text{N}_4$, $\text{SiO}_2$, $\text{Si}$, x/y/z-cut $\text{LiNbO}_3$ TFLN, $\text{AlN}$, $\text{BaTiO}_3$, $\text{InP}$, Quartz, Calcite, Custom $(n_x,n_y,n_z)$), zero-dependency binary `.mdf` parser, and a bundled **83-material foundry library** (`public/materials/Material_List_October.mdf`).
   - **External Pre-Sim Package Engine & Auto-Matching Batch Import (`preSimPackageGenerator`, `LumericalDataModal`):** Audits circuit readiness (`Verified` vs. `Needs Sim`) and exports turnkey **`simuview_presim_manifest.json`**, **Ansys Lumerical `.lsf`**, **Flexcompute Tidy3D `.py`**, and **Meep `.py`** scripts; supports multi-file drag-and-drop batch import of Lumerical `.dat`, Touchstone `.s1p–.s4p`, Tidy3D JSON, and CSV/TXT results with 1-click auto-matching back to exact circuit nodes and fiber–chip transitions.
   - **3D WebGPU FDTD Guardrails & Protected Storage:** Explicit adapter buffer-limit negotiation, separate per-field `float32` GPU storage buffers, 50-step batched async dispatch (unthrottled by 60 Hz V-Sync), double-buffered non-blocking staging readbacks, live Memory & VRAM Footprint Bar (red hard-block + **Auto-Fit Grid to GPU**; amber modal above `512 MB VRAM`), 12-cell cubic Roden–Gedney CPML, 1-click **Fresnel Slab Benchmark**, and a protected **Store Simulation Results** prompt (Save & Link to target, Simulation Library save, `.json` download, TFLN push, and a 5-second cooldown discard confirmation guard).
   - Switchable **Realistic Physics** and **Ideal Lossless** reference modes.

---

## Local Development

```bash
# 1. Install dependencies
npm install

# 2. Start the Vite development server
npm run dev

# 3. Type-check / lint
npm run lint

# 4. Run automated unit tests (3D FDTD / ADE / VRAM & Task Manager suites)
npx tsx --test tests/fdtd3d.test.ts tests/taskManager.test.ts

# 5. Build the production static bundle (dist/)
npm run build
```

Windows contributors can also use [`git_sync.bat`](./git_sync.bat) for an interactive Git pull / commit-and-push / status menu.

---

## Thorlabs 3D CAD Asset Pipeline (`occt-import-js` STEP → GLB)

The Thorlabs hardware catalog is synced in [`thorlabs_parts.json`](./thorlabs_parts.json) across 8 categories (`breadboards`, `sources`, `optics`, `fiber`, `optomechanics`, `stages`, `chips`, `detectors`), and available `.glb` assets are indexed in [`public/models/thorlabs/manifest.json`](./public/models/thorlabs/manifest.json).

```bash
# Batch-convert downloaded Thorlabs .step/.stp/.iges/.brep/.stl files to .glb
npm run cad:convert -- --convert-dir ./path/to/thorlabs_cad_downloads

# Convert a single STEP file directly
node scripts/convert_step_to_glb.mjs --input MB1224.step --output public/models/thorlabs/MB1224.glb

# Regenerate public/models/thorlabs/manifest.json from existing .glb files
node scripts/convert_step_to_glb.mjs --manifest

# Self-test the WebAssembly OpenCascade STEP -> GLB pipeline
node scripts/convert_step_to_glb.mjs --self-test
```

The runtime loader consults `public/models/thorlabs/manifest.json` before fetching `.glb` assets, rendering built-in procedural Thorlabs CAD-replica geometry with zero 404 requests whenever a `.glb` is not present and seamlessly upgrading to the CAD mesh once indexed.

---

## Further Documentation

- [`PROJECT_OVERVIEW.md`](./PROJECT_OVERVIEW.md) — Complete physics architecture, numerical solver equations, foundry material library, and live milestone tracker.
- [`Agents.md`](./Agents.md) — Developer & coding-agent handbook covering directory structure, architectural invariants, persistence keys, and verification commands.
