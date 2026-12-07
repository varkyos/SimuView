# SimuView — 1550 nm PIC-OPA & Interactive Thorlabs Optical Bench Simulator

SimuView is an interactive 3D & 2D web visualization and real-time theoretical physics simulator of a Thorlabs benchtop 1550 nm photonic integrated circuit (PIC) optical characterization setup built with **Vite + React + TypeScript + Three.js (`WebGPURenderer` + TSL `NodeMaterial`)**.

It features an **82-part Thorlabs optical hardware catalog**, a **Node.js WebAssembly OpenCascade (`occt-import-js`) STEP → GLB converter**, automatic highest-performance GPU selection with a Settings Gear Wheel menu, and two switchable benchtop architectures under **100% ideal lossless theoretical optics**:
1. **PIC-OPA Optical Phased Array Mode (`opa`)**: A 1550 nm laser source (`S1FC1550`) passes through free-space collimation (`LA1131-C` / `LMR1`) and linear polarization (`LPNIR050` / `LCRM1`), couples via an input FiberPort (`PAF2-7C`) and UHNA3 fiber into a Silicon/SiN PIC-OPA chip (1×N binary splitter tree + thermo-optic TiN phase shifters + parallel `+X` end-fire emitter facet), and radiates coherent 3D steered beams + grating lobes onto a post-mounted Thorlabs Far-Field Projection Screen (`VRC4` / `CF125`).
2. **Tabletop Photodetector Mode (`photodetector`)**: Classic straight photonic waveguide chip coupled symmetrically out through an output UHNA3 fiber, output FiberPort (`PAF2-7C`), and curved FC/PC patch fiber (`P1-SMF28E-FC-1`) directly into a live-OLED **Tabletop Photodetector Console (`PM400` / `PM100D`)**.

---

## Local Development

```bash
# 1. Install frontend + CAD converter dependencies
npm install

# 2. Start the Vite development server
npm run dev

# 3. Build the production static bundle (dist/)
npm run build
```

---

## Thorlabs 3D CAD Asset Pipeline (`occt-import-js` STEP → GLB)

The full 82-part Thorlabs hardware catalog is synced in [`thorlabs_parts.json`](./thorlabs_parts.json) across 8 categories (`breadboards`, `sources`, `optics`, `fiber`, `optomechanics`, `stages`, `chips`, `detectors`), and available `.glb` assets are indexed in [`public/models/thorlabs/manifest.json`](./public/models/thorlabs/manifest.json).

### 1-Command Official STEP → GLB Conversion

Thorlabs distributes official 3D CAD models as STEP (`.step` / `.stp`) files under each product page's **Support Documents** tab (served via their client-side Vue SPA). Once you download any official Thorlabs `.step`/`.stp`/`.stl` files into a local folder, convert the entire folder into lightweight, centered, PBR-mapped binary `.glb` meshes in one command:

```bash
# Batch-convert a folder of downloaded Thorlabs .step/.stp/.iges/.brep/.stl files
npm run cad:convert -- --convert-dir ./path/to/thorlabs_cad_downloads

# Or convert a single STEP file directly
node scripts/convert_step_to_glb.mjs --input MB1224.step --output public/models/thorlabs/MB1224.glb

# Regenerate public/models/thorlabs/manifest.json from existing .glb files
node scripts/convert_step_to_glb.mjs --manifest

# Verify the WebAssembly OpenCascade STEP -> GLB pipeline with the built-in self-test
node scripts/convert_step_to_glb.mjs --self-test
```

Any part without a `.glb` file in `public/models/thorlabs/` automatically renders using SimuView's built-in procedural Thorlabs CAD-replica Three.js geometry, and seamlessly swaps to the official CAD mesh as soon as `<PART>.glb` is added.

### Optional Python Manifest Helper

An optional Python helper (`scripts/fetch_thorlabs_models.py`) is also included for dry-running the manifest or converting local `.stl` exports:

```bash
python scripts/fetch_thorlabs_models.py --dry-run
```

---

## Google AI Studio Hosting Notes

SimuView is a **100% client-side** Vite + React + Three.js (`WebGPURenderer` with automatic WebGL2 fallback) application with zero backend dependencies:

- Running `npm run build` produces a self-contained static bundle in `dist/` that can be served directly in Google AI Studio or any static web host.
- Optional `.glb` assets placed in `public/models/thorlabs/` and indexed in `public/models/thorlabs/manifest.json` are served as static files by Vite and loaded lazily on the client.
