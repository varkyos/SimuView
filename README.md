# SimuView — Photonic Integrated Circuit & Interactive Optical Bench EDA

SimuView is a 100% client-side, interactive 3D & 2D photonic integrated circuit (PIC) and Thorlabs optical benchtop simulator built with **React, TypeScript, Vite, and Three.js (`WebGPURenderer` + TSL `NodeMaterial` with automatic WebGL2 fallback)**.

---

## Core Workspaces & Capabilities

1. **3D Optical Benchtop (`3d`)**
   - **Enterprise CAD Viewport:** Clean dark-slate EDA interface with camera presets, high-resolution publication PNG capture, automatic discrete/WebGPU hardware selection, and an app-level `ErrorBoundary`.
   - **Two Benchtop Architectures:**
     - **PIC-OPA Optical Phased Array (`opa`):** 1550 nm C-band laser (`S1FC1550`) → collimator (`LA1131-C`) → polarizer (`LPNIR050`) → FiberPort (`PAF2-7C`) → UHNA3 edge-coupled fiber (`T711-250`) → Lumerical-style 3-layer PIC-OPA die radiating onto a live Far-Field Projection Screen (`VRC4` / `CF125`).
     - **Tabletop Photodetector (`photodetector`):** Straight silicon photonic waveguide chip coupled symmetrically out via UHNA3 fiber, output FiberPort, and FC/PC patch fiber (`P1-SMF28E-FC-1`) into a live-OLED **Tabletop Photodetector (`PM400`)**.
   - **Lumerical-Grade 3-Layer PIC-OPA Wafer & Switchable Emission:**
     - Authentic 3-layer wafer cross-section (terracotta Si handle, dark-slate BOX oxide cladding with warm dusty-rose top deck, lavender-violet extruded waveguides).
     - Toggleable **End-Fire (`+X` longitudinal edge)** and **Upward Surface-Grating (`+Y` vertical emission with overhead imaging canopy)** emitter architectures.
     - **Dynamic Scaling Photonics Mask:** Balanced binary $1\times 2$ MMI splitter tree ($N-1$ splitters), TiN phase-shifter electrodes, and 1-to-1 connected top-layer waveguides scale dynamically with emitter count. In 2D planar end-fire mode, the top emitter row terminates the exposed top waveguides while lower rows render as buried waveguide layers embedded inside the cleaved oxide facet.
   - **Live Per-Component Loss Hover Cards:** Hovering any component's 3D label reveals its live **Input Loss** (incoming fiber/coupling loss & `dBm`), **Output Loss** (internal insertion, polarization, or exit coupling loss & `dBm`), cumulative loss from the source, and loss mechanism.

2. **2D Catalog Circuit Designer (`designer`)**
   - Drag-and-drop optical schematic & layout editor across an **82+ part Thorlabs + PIC microstructure catalog** (`PIC-MMI-1X2`, `PIC-Y-BRANCH`, `PIC-TFLN-EO`, `PIC-WG-BURIED`, `PIC-EMITTER-4X4`, `PIC-TFLN-OPA-4X4`, etc.).
   - Snap-to-grid breadboard coordinates, port-to-port wiring (`free-space`, `fiber-uhna3`, `fiber-smf28`, `fiber-pm`), live per-component **Input/Output Loss hover cards** on schematic labels, Lumerical `.lsf` script export, and 1-click launch into the Physics Lab.

3. **Far-Field Radiation Monitor (`farfield`)**
   - Calibrated 2D angular heatmap ($[-50^\circ, +50^\circ]$ AZ $\times$ $[-40^\circ, +40^\circ]$ EL) with synchronized Azimuth and Elevation cross-sections, interactive click-to-steer / hover probe, PNG export, and animated parameter-sweep **GIF recording studio**.

4. **Maxwell & Photonic Physics Lab (`physics-lab`)**
   - In-browser numerical electromagnetic solver suite: **2D FDE + Electrostatic Laplace**, **2.5D Crank-Nicolson BPM**, **Hardware-Accelerated 3D WebGPU WGSL FDTD + 2D Huygens NTFF** (with automatic CPU 2D Yee-grid fallback), and **Multi-Port Complex S-Matrix C-Band Sweep** with 1-click calibration push into the heterogeneous $\text{Si}_3\text{N}_4$/TFLN $4\times 4$ OPA engine, Far-Field monitors, and PIC S-matrix nodes.
   - **3D WebGPU FDTD Guardrails & Structures:** Explicit adapter buffer-limit negotiation, separate per-field `float32` GPU storage buffers, 50-step batched `GPUCommandEncoder` submissions driven by an asynchronous `MessageChannel` / `setTimeout(0)` loop (unthrottled by 60 Hz V-Sync), double-buffered non-blocking async staging readbacks for live `XY`/`XZ`/`YZ` slice previews (~100 steps) and 200-step on-GPU field-energy stability checks, live Memory & VRAM Footprint Bar with red hard-block + 1-click **Auto-Fit Grid to GPU** and amber pre-flight confirmation modal (`> 512 MB VRAM`), 12-cell cubic Roden–Gedney CPML, and subpixel-averaged Sellmeier 3D voxelization (Bi-Level End-Fire Cleaved Facet, Upward Surface-Grating Emitter, 3D Vertical Interlayer Coupler/Taper, and 1-click **Fresnel Slab Benchmark**), plus a protected **Store Simulation Results** prompt (JSON download, `localStorage` summary save, and a 5-second cooldown cancel confirmation menu to prevent accidental loss of unsaved results).
   - Switchable **Realistic Physics** (Sellmeier dispersion, UHNA3 edge-coupling misalignment, Fabry-Pérot gap ripple, AR coatings, MMI/EO/routing losses) and **Ideal Lossless** reference modes.

---

## Local Development

```bash
# 1. Install dependencies
npm install

# 2. Start the Vite development server
npm run dev

# 3. Type-check / lint
npm run lint

# 4. Run 3D FDTD / memory / Sellmeier / Fresnel unit tests
npx tsx --test tests/fdtd3d.test.ts

# 5. Build the production static bundle (dist/)
npm run build
```

---

## Thorlabs 3D CAD Asset Pipeline (`occt-import-js` STEP → GLB)

The full Thorlabs hardware catalog is synced in [`thorlabs_parts.json`](./thorlabs_parts.json) across 8 categories (`breadboards`, `sources`, `optics`, `fiber`, `optomechanics`, `stages`, `chips`, `detectors`), and available `.glb` assets are indexed in [`public/models/thorlabs/manifest.json`](./public/models/thorlabs/manifest.json).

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

See [`PROJECT_OVERVIEW.md`](./PROJECT_OVERVIEW.md) for the complete physics architecture, numerical solver equations, material dispersion models, and live project status checklist.
