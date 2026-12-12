# SimuView — Agent & Developer Guide

> **Stack:** React 18 · TypeScript 5.6 · Vite 6 · Three.js 0.170 (`WebGPURenderer` + TSL `NodeMaterial` with automatic WebGL2 fallback) · WebGPU WGSL Compute Shaders · KaTeX · Lucide React  
> **Runtime:** 100% client-side SPA (no backend server required; state & libraries persist in `localStorage`)

---

## 1. Project Overview

**SimuView** is an interactive 3D/2D **Fiber → Chip → Free-Space** photonic integrated circuit (PIC) and Thorlabs optical bench EDA simulator with four tightly coupled workspaces controlled by `src/App.tsx`:

1. **`3d` — 3D Table (`SceneController`, `HudOverlay`, `ParameterRack`, `DetectorReadout`, `CameraPresets`, `NodeQuickInspector3D`)**
2. **`designer` — 2D Table (`CircuitDesigner`, `CatalogBrowser`, `CircuitCanvas2D`, `NodeInspector2D`, `DesignerToolbar`)**
3. **`farfield` — Standalone & Floating Far-Field Monitor (`FarFieldMonitor`, `utils/farFieldRenderer.ts`, `utils/gifEncoder.ts`)**
4. **`physics-lab` — EM Simulator (`PhysicsLabWorkspace`, `EmCadWorkbenchPanel`, `EmCad3DPreview`, `EmSweepPanel`, `InteractiveChartCanvas`, `FdtdMemoryBar`, `FdtdConfirmModal`, `FdtdStoreResultsModal`)**

Global overlays & consoles mounted from `App.tsx`: `WorkspaceSwitcher` (with clickable SimuView brand logo opening `ProjectHubModal`), `LumericalDataModal` (Import & Batch Auto-Match / Pre-Sim & Manifest / Co-Sim / Scripts / UHNA3 Studio), `TflnChipModal` (opened contextually from OPA/TFLN controls in `ParameterRack` & `NodeQuickInspector3D`, not the global top bar), `MathInspectorModal`, `ManualModal` (Guided Labs), and `TaskManagerPanel`.

---

## 2. Repository Architecture

| Directory / File | Responsibility |
| :--- | :--- |
| `src/App.tsx` | Top-level workspace router, active/draft circuit state, optical params, Two-Tier Co-Sim ("Sim All") runner, Task Manager bindings, modal orchestration |
| `src/catalog/` | **103 catalog components** (`THORLABS_CATALOG`): **15 customizable Generic parts** (`items/generics.ts`, `GEN-*`) + **88 Thorlabs/PIC hardware parts** across 8 categories; physics primitive mapping (`skinPresets.ts`) & schema (`schema.ts`) |
| `src/circuit/` | Circuit JSON schema (`circuitSchema.ts`), **6 presets** (`presets.ts`: `pic-opa-bench`, `photodetector-bench`, `mzi-interferometer`, `tfln-4x4-bench`, `pic-microstructure-mzi`, `blank-breadboard`), scene compiler (`circuitCompiler.ts`), `localStorage` I/O (`circuitIO.ts`), BOM/Markdown/download helpers (`labExports.ts`) |
| `src/physics/materials/` | **Foundry Material & Birefringence Library** (`materialLibrary.ts`: built-in Sellmeier & uniaxial/biaxial crystals + custom + `localStorage` imported registry) and zero-dependency binary **Lumerical `.mdf` v2.0 parser** (`lumericalMdfParser.ts`) |
| `src/components/` | UI workspaces, modals & CAD panels (`ProjectHubModal.tsx`, `EmCadWorkbenchPanel.tsx`, `EmCad3DPreview.tsx`, `EmSweepPanel.tsx`, `InteractiveChartCanvas.tsx`, `PhysicsLabWorkspace.tsx`, `LumericalDataModal.tsx`, `FdtdStoreResultsModal.tsx`, `ParameterRack.tsx`, `TaskManagerPanel.tsx`, etc.) |
| `src/physics/solvers/` | First-principles electromagnetic engines: 2D FDE + Electrostatic Laplace (`fdeModeSolver.ts`), 2.5D Crank-Nicolson BPM (`bpmMmiSolver.ts`), 3D WebGPU WGSL FDTD (`webgpuFdtdSolver.ts`, `fdtd3d.wgsl`, `fdtd3dGeometry.ts` including `buildFdtd3dGeometryFromEmScene`, `webgpuFdtdContext.ts`, `FdtdConvergenceSample`), composable EM CAD Objects Tree & async parameter sweep engine (`emSceneModel.ts`), 2D CPU Yee-grid FDTD + NTFF fallback (`fdtdEmitterSolver.ts`), and semi-implicit Drude-Lorentz ADE TiN/Au + broadband C-band pulse utilities (`dispersiveMaterials.ts`) |
| `src/physics/solver/` | System-level multi-port complex S-matrix circuit solver (`circuitSolver.ts`), $2\times 2$ Jones polarization (`jones.ts`), ABCD Gaussian beam tracking (`abcdGaussian.ts`), complex math & dense linear solver (`complex.ts`, `linearSolver.ts`) |
| `src/physics/cosim/` | **Two-Tier Co-Simulation** (`coSimulationEngine.ts`, `cosimWorker.ts`), canonical compact model types (`compactModel.ts`), unified model/binding registry (`compactModelRegistry.ts`), Physics Lab → CompactModel builders (`labModelBuilders.ts`), External Pre-Sim Package generator (`preSimPackageGenerator.ts`: `analyzeCircuitSimRequirements`, `generatePreSimPackage`, `generatePreSimFromEmScene`), universal Lumerical/Tidy3D/Touchstone `.sNp`/CSV importer & auto-matching batch importer (`universalImporter.ts`: `parseAndAutoMatchBatch`), and 3D `DataTexture` field overlay pub/sub store (`fieldOverlayStore.ts`) |
| `src/physics/numerical/` | Built-in Lumerical UHNA3 coupling preset (`uhna3CouplingPreset.ts`), legacy S-param/CSV parser & registry, and Lumerical `.lsf` script generator (`lsfGenerator.ts`) |
| `src/physics/` | Top-level telemetry aggregator (`opticalEngine.ts`), heterogeneous 4×4 $\text{Si}_3\text{N}_4$/TFLN OPA model (`tflnOpa4x4.ts`), primitive definitions (`primitives.ts`), and fiber–chip transition models (`transitions.ts`) |
| `src/scene/` | Three.js `SceneController.ts`, spatial layout & 7 camera presets (`layout.ts`), PBR materials (`materials.ts`), manifest-gated GLB/procedural loader (`modelLoader.ts`), `beam/` (TSL beam & OPA shaders), `gpu/` (adapter discovery, profiler, static batcher, WebGPU compute), and `hardware/` (`benchAssembly.ts`, `circuitBenchBuilder.ts`, `fibersAndChip.ts` including 3D FDTD box, live chip traveling waves & field overlays, `opaScreen.ts`, `partFactory.ts`, etc.) |
| `src/designer/` | 2D schematic canvas (`CircuitCanvas2D.tsx`), Generic-first catalog browser (`CatalogBrowser.tsx`), node/connection/model-binding inspector (`NodeInspector2D.tsx`), toolbar, and SVG symbol renderer |
| `src/utils/` | Task Manager store & smoothed ETA engine (`taskManager.ts`), Far-Field 2D renderer & colormaps (`farFieldRenderer.ts`), animated GIF encoder (`gifEncoder.ts`) |
| `public/materials/` | Bundled Lumerical `.mdf` v2.0 foundry library (`Material_List_October.mdf`, **83 materials**) |
| `public/models/thorlabs/` | Manifest-indexed (`manifest.json`) Thorlabs `.glb` assets |
| `scripts/` | OpenCascade WASM STEP→GLB converter (`convert_step_to_glb.mjs`), Thorlabs fetcher (`fetch_thorlabs_models.py`), Lumerical bridge (`lumerical_bridge.py`) |
| `tests/` | `node:test` unit suites: `fdtd3d.test.ts` (14 tests) and `taskManager.test.ts` (4 tests) |

---

## 3. Core Engineering Invariants & Conventions

Respect these architectural contracts when making changes:

1. **Spatial Coordinates & Scale (`src/scene/layout.ts`):**
   - `1 scene unit = 10 mm`.
   - `+X`: optical propagation axis (left → right); `+Y`: vertical up (breadboard top surface at `y = 0`, optical axis at `y = 7.5`); `+Z`: toward viewer/front.
   - Chip crystal-cut axis mapping (`materialLibrary.ts`): `x` = propagation (`+X`), `y` = vertical epitaxy (`+Y`, TM E-field), `z` = lateral in-plane (`+Z`, TE E-field).
2. **WebGPU / WebGL2 & TSL Compatibility:**
   - Never assume WebGPU is available; Three.js `WebGPURenderer` automatically falls back to WebGL2, and `PhysicsLabWorkspace` falls back from `WebGpuFdtd3dSolver` to `CalibratedFdtdSolver` (CPU 2D).
   - Because `vite.config.ts` aliases `'three'` to `'three/webgpu'`, **never instantiate `THREE.WebGLRenderer`** (it is `undefined` in production builds). Always use `WebGPURenderer` from `'three/webgpu'` + `await renderer.init()` with `forceWebGL: true` fallback (as in `SceneController.ts` and `EmCad3DPreview.tsx`).
   - In `src/physics/solvers/fdtd3d.wgsl`, **every compute shader entry point must stay strictly `<= 8` storage buffers per shader stage** (WebGPU baseline `maxStorageBuffersPerShaderStage = 8`) using separate per-field `float32` `GPUBuffer` pools (`applyFaceBoundaries` uses 3 storage buffers; `SimParams` is 28 `u32` words = 112 bytes).
   - Always route GPU buffer allocations through `FdtdGpuBufferPool` so `.destroy()` cleans up VRAM deterministically on reset, unmount, divergence, or `device.lost`.
   - Use `DoubleBufferedStagingRing` and `createAsyncMacrotaskScheduler()` for non-blocking FDTD dispatch/readback (never block the solver loop on 60 Hz `requestAnimationFrame`).
3. **Compact Model Resolution Precedence (`compactModelRegistry.ts`):**
   1. Pinned external / Physics-Lab-saved model (`nodeBindings[nodeId]` or `transitionBindings["${connId}:${end}"]`)
   2. Fresh Tier-1 Maxwell Co-Sim cache (`compiledByHash[geometryHash]`) — dynamic tuning sliders (voltage, steering angles) are deliberately excluded from `geometryHash` so interactive sweeps remain 60 fps cache hits
   3. Stale Tier-1 cache (`lastCompiledByNode[nodeId]`) — flagged as stale until re-simulated
   4. Built-in analytic compact model inside `circuitSolver.ts`
4. **Live Field Overlays Without React Churn:**
   - Push solver 2D field slices (`bpm-mmi`, `fde-mode`, `fdtd-slice`) through `fieldOverlayStore.ts` (`publishFieldOverlay`) so `SceneController` / `fibersAndChip.ts` updates `THREE.DataTexture` overlays directly without re-rendering React trees.
5. **Task Manager Invariant (`utils/taskManager.ts`):**
   - `category: 'rendering'` tasks (`render-3d`, `render-farfield`) **MUST remain pause-only (`canCancel: false`)**. `TaskManagerStore` enforces this invariant and refuses cancellation.
   - Simulation / sweep tasks support pause, resume (excluding paused wall time from ETA), and cancel.
6. **Protected FDTD Results Storage (`FdtdStoreResultsModal.tsx`):**
   - Unsaved FDTD results cannot be dismissed silently via backdrop click, `Escape`, or tab close; discarding requires passing the 5-second cooldown confirmation guard.
7. **Material Library Single Source of Truth:**
   - All refractive indices, crystal cuts (`x-cut`, `y-cut`, `z-cut`), polarization scalars (`TE`, `TM`, `dual`), and imported `.mdf` materials flow through `src/physics/materials/materialLibrary.ts` into FDE, BPM, 3D FDTD, and 3D chip PBR materials.
   - The `.mdf` parser (`lumericalMdfParser.ts`) must remain zero-dependency and zero-`eval` (uses a recursive-descent math parser for Analytic Materials).
8. **Catalog & Asset Loading:**
   - `CatalogBrowser.tsx` defaults to **Generic Parts (15)** with a toggle to reveal **Thorlabs vendor models (88)**. Keep `isGeneric: true` and `paramSpecs` populated on all `GEN-*` items.
   - `modelLoader.ts` must always consult `public/models/thorlabs/manifest.json` before fetching `.glb` assets so missing CAD files fall back to procedural geometry with zero 404 console errors.
9. **`localStorage` Persistence Keys:**
   - Circuit state: managed by `src/circuit/circuitIO.ts`
   - External compact models & bindings: `simuview.externalCompactModels.v1`, `simuview.nodeModelBindings.v1`, `simuview.tflnRoleBindings.v1`, `simuview.transitionModelBindings.v1`
   - Imported `.mdf` materials: `simuview.importedMaterials.v1`
   - FDTD run history snapshots: `simuview.fdtdResultsHistory.v1`
   - Project Hub startup preference: `simuview.showHubOnStartup.v1` (default `false`)
10. **Deleted / Retired Legacy Modules:**
    - `src/components/FdtdSandboxModal.tsx` and `src/physics/fdtd/fdtdEngine.ts` have been removed. Do not reintroduce or reference them; all FDTD workflows live in `PhysicsLabWorkspace.tsx` + `src/physics/solvers/*`.

---

## 4. Development & Verification Commands

```bash
# Type-check (also mapped to lint)
npm run lint
npm run typecheck

# Production build (type-check + Vite bundle, including cosimWorker)
npm run build

# Run all automated unit tests (Node built-in test runner via tsx)
npx tsx --test tests/fdtd3d.test.ts tests/taskManager.test.ts

# Thorlabs STEP -> GLB CAD pipeline
npm run cad:convert -- --convert-dir ./path/to/cad_downloads
node scripts/convert_step_to_glb.mjs --manifest
node scripts/convert_step_to_glb.mjs --self-test
```

> **Note:** Never start long-lived `vite` / `npm run dev` processes manually inside automated shell commands; rely on the managed dev server on port 3000. Windows contributors also have `git_sync.bat` for interactive Git pull/push/status.

---

## 5. Current Health & Verification

* **TypeScript & Production Build:** `npm run lint` and `npm run build` pass cleanly with **0 errors and 0 Rollup warnings** (1,695 modules transformed; `vite.config.ts` splits `vendor-three`, `vendor-katex`, `vendor-react`, `simuview-solvers`, and `cosimWorker` chunks).
* **Interactive Headless Chrome CDP E2E Verification (`dist/`):** Verified with 0 uncaught exceptions and 0 `console.error` across topbar/`ProjectHubModal`, Pre-Sim package generation & auto-matching batch import, 3D `.mdf` import & FDTD box controls, `EmCad3DPreview` (`WebGPURenderer` + `TransformControls` Move/Resize gizmo), custom-tree 3D FDTD execution, convergence/pin-run `InteractiveChartCanvas`, and `EmSweepPanel`.
* **Unit Tests (`18 / 18` passing):**
  * `tests/fdtd3d.test.ts`: **14 / 14 passing** (3D Yee FDTD, CPML, Sellmeier, Fresnel benchmark, Drude-Lorentz ADE TiN/Au, broadband C-band pulse, VRAM guardrails, double-buffered staging ring, async scheduler).
  * `tests/taskManager.test.ts`: **4 / 4 passing** (rendering pause-only invariant, ETA smoothing & pause-time exclusion, bulk controls).
* **Bundled `.mdf` Library:** `public/materials/Material_List_October.mdf` parses cleanly as Lumerical MDF v2.0 with **83 materials** and **0 warnings**.
