/**
 * Foundry Photonic Material & Birefringence Library.
 *
 * Single source of truth for isotropic Sellmeier dielectrics, uniaxial/biaxial
 * birefringent crystals (x-cut / y-cut / z-cut), custom user indices, and
 * imported Lumerical `.mdf` materials. Drives 2D FDE, 2.5D BPM, 3D WebGPU FDTD
 * (diagonal permittivity tensor), and 3D chip PBR + optic-axis visuals.
 */

export type AnisotropyKind = 'isotropic' | 'uniaxial' | 'biaxial' | 'metal-ade';

export type CrystalCut = 'x-cut' | 'y-cut' | 'z-cut';

export type OpticalPolarization = 'TE' | 'TM' | 'dual';

export interface EvaluatedIndexTensor {
  nx: number;
  ny: number;
  nz: number;
  k: number;
  isBirefringent: boolean;
  no?: number;
  ne?: number;
}

export interface MaterialVisualHint {
  colorHex: string;
  opacity: number;
  roughness: number;
  metalness: number;
  ior: number;
}

export interface MaterialSpec {
  id: string;
  name: string;
  shortLabel: string;
  anisotropy: AnisotropyKind;
  source: 'builtin' | 'lumerical-mdf' | 'custom';
  citation?: string;
  /** Evaluates principal refractive indices (nx, ny, nz) and extinction k at wavelengthNm. */
  evalIndex: (wavelengthNm: number, cut?: CrystalCut) => { nx: number; ny: number; nz: number; k?: number; no?: number; ne?: number };
  /** Optional electro-optic Pockels coefficients (pm/V) for active EO films. */
  pockelsPmPerV?: { r33: number; r13: number };
  /** PBR visual hints for 3D chip rendering. */
  visual: MaterialVisualHint;
  /** Optional serialized constant/sampled data for localStorage persistence of imported materials. */
  serializedData?: {
    constantN?: { nx: number; ny: number; nz: number };
    sampled?: {
      wavelengthsNm: number[];
      nx: number[];
      kx: number[];
      ny?: number[];
      ky?: number[];
      nz?: number[];
      kz?: number[];
    };
  };
}

export interface LayerMaterialAssignment {
  materialId: string;
  crystalCut?: CrystalCut;
  opticAxisDeg?: number;
  customN?: { nx: number; ny: number; nz: number };
  thicknessUm?: number;
}

export interface ChipMaterialStack {
  presetId: ChipStackPresetId;
  substrate: LayerMaterialAssignment;
  box: LayerMaterialAssignment;
  core: LayerMaterialAssignment;
  eoFilm: LayerMaterialAssignment;
  topCladding: LayerMaterialAssignment;
  electrode: 'au' | 'tin' | 'none';
  polarization: OpticalPolarization;
}

export type ChipStackPresetId =
  | 'sin-tfln-hybrid'
  | 'soi-220'
  | 'sin-passive'
  | 'tfln-monolithic'
  | 'custom';

/**
 * Maps uniaxial (no, ne) onto SimuView's 3D chip coordinate axes:
 *   x = propagation (+X along waveguides)
 *   y = vertical epitaxy (+Y out-of-plane, TM E-field axis)
 *   z = lateral in-plane (+Z transverse, TE E-field axis)
 *
 * Conventions for thin-film wafers:
 *   - 'x-cut': extraordinary optic axis (c-axis) lies in-plane along +Z (TE sees n_e, TM sees n_o)
 *   - 'y-cut': c-axis lies in-plane along +Z (TE sees n_e, TM sees n_o; propagation along X)
 *   - 'z-cut': c-axis lies out-of-plane along +Y (TM sees n_e, TE sees n_o)
 */
export function mapUniaxialByCut(
  no: number,
  ne: number,
  cut: CrystalCut = 'x-cut',
): { nx: number; ny: number; nz: number; no: number; ne: number } {
  if (cut === 'z-cut') {
    return { nx: no, ny: ne, nz: no, no, ne };
  }
  // x-cut or y-cut: extraordinary axis in-plane along transverse Z
  return { nx: no, ny: no, nz: ne, no, ne };
}

function clampLamUm(wavelengthNm: number): number {
  return Math.max(0.4, Math.min(4.0, wavelengthNm * 0.001));
}

// ── Built-in Sellmeier & Birefringent Photonic Material Library ───────────────

export const BUILTIN_MATERIALS: readonly MaterialSpec[] = [
  {
    id: 'sin-lpcvd',
    name: 'Silicon Nitride (LPCVD Si₃N₄)',
    shortLabel: 'Si₃N₄',
    anisotropy: 'isotropic',
    source: 'builtin',
    citation: 'Luke et al., Opt. Lett. 40, 4823 (2015)',
    evalIndex: (wavelengthNm) => {
      const lam = clampLamUm(wavelengthNm);
      const l2 = lam * lam;
      const n = Math.sqrt(
        Math.max(
          1.0,
          1 +
            (3.0249 * l2) / (l2 - 0.1353406 * 0.1353406) +
            (40314 * l2) / (l2 - 1239.842 * 1239.842),
        ),
      );
      return { nx: n, ny: n, nz: n, k: 0 };
    },
    visual: { colorHex: '#c084fc', opacity: 0.96, roughness: 0.22, metalness: 0.12, ior: 2.0 },
  },
  {
    id: 'sio2-thermal',
    name: 'Silicon Dioxide (Fused SiO₂)',
    shortLabel: 'SiO₂',
    anisotropy: 'isotropic',
    source: 'builtin',
    citation: 'Malitson, JOSA 55, 1205 (1965)',
    evalIndex: (wavelengthNm) => {
      const lam = clampLamUm(wavelengthNm);
      const l2 = lam * lam;
      const n = Math.sqrt(
        Math.max(
          1.0,
          1 +
            (0.6961663 * l2) / (l2 - 0.0684043 * 0.0684043) +
            (0.4079426 * l2) / (l2 - 0.1162414 * 0.1162414) +
            (0.8974794 * l2) / (l2 - 9.896161 * 9.896161),
        ),
      );
      return { nx: n, ny: n, nz: n, k: 0 };
    },
    visual: { colorHex: '#64748b', opacity: 0.34, roughness: 0.14, metalness: 0.04, ior: 1.444 },
  },
  {
    id: 'si-crystalline',
    name: 'Crystalline Silicon (c-Si)',
    shortLabel: 'Si',
    anisotropy: 'isotropic',
    source: 'builtin',
    citation: 'Salzberg & Villa, JOSA 47, 244 (1957)',
    evalIndex: (wavelengthNm) => {
      const lam = Math.max(1.1, clampLamUm(wavelengthNm));
      const l2 = lam * lam;
      const n = Math.sqrt(
        Math.max(
          1.0,
          1 +
            (10.6684293 * l2) / (l2 - 0.301516485 * 0.301516485) +
            (0.0030434748 * l2) / (l2 - 1.13475115 * 1.13475115) +
            (1.54133408 * l2) / (l2 - 1104 * 1104),
        ),
      );
      return { nx: n, ny: n, nz: n, k: 0 };
    },
    visual: { colorHex: '#475569', opacity: 1.0, roughness: 0.32, metalness: 0.65, ior: 3.476 },
  },
  {
    id: 'tfln-congruent',
    name: 'Thin-Film Lithium Niobate (TFLN)',
    shortLabel: 'LiNbO₃',
    anisotropy: 'uniaxial',
    source: 'builtin',
    citation: 'Zelmon et al., JOSA B 14, 3319 (1997)',
    evalIndex: (wavelengthNm, cut = 'x-cut') => {
      const lam = clampLamUm(wavelengthNm);
      const l2 = lam * lam;
      // Ordinary index n_o (~2.211 @ 1550 nm)
      const no = Math.sqrt(
        Math.max(
          1.0,
          1 +
            (2.6734 * l2) / (l2 - 0.01764) +
            (1.2290 * l2) / (l2 - 0.05914) +
            (12.614 * l2) / (l2 - 474.60),
        ),
      );
      // Extraordinary index n_e (~2.138 @ 1550 nm)
      const ne = Math.sqrt(
        Math.max(
          1.0,
          1 +
            (2.9804 * l2) / (l2 - 0.02047) +
            (0.5981 * l2) / (l2 - 0.0666) +
            (8.9543 * l2) / (l2 - 416.08),
        ),
      );
      return { ...mapUniaxialByCut(no, ne, cut), k: 0 };
    },
    pockelsPmPerV: { r33: 30.8, r13: 9.6 },
    visual: { colorHex: '#2dd4bf', opacity: 0.68, roughness: 0.16, metalness: 0.18, ior: 2.138 },
  },
  {
    id: 'aln',
    name: 'Aluminum Nitride (AlN)',
    shortLabel: 'AlN',
    anisotropy: 'uniaxial',
    source: 'builtin',
    citation: 'Pastrnak & Roskovcova / Wurtzite AlN',
    evalIndex: (wavelengthNm, cut = 'z-cut') => {
      const lam = clampLamUm(wavelengthNm);
      const disp = 0.015 * (1.55 / lam - 1);
      const no = 2.12 + disp;
      const ne = 2.16 + disp;
      return { ...mapUniaxialByCut(no, ne, cut), k: 0 };
    },
    pockelsPmPerV: { r33: 1.0, r13: 0.5 },
    visual: { colorHex: '#60a5fa', opacity: 0.85, roughness: 0.2, metalness: 0.15, ior: 2.14 },
  },
  {
    id: 'bto',
    name: 'Barium Titanate (BaTiO₃)',
    shortLabel: 'BTO',
    anisotropy: 'uniaxial',
    source: 'builtin',
    citation: 'Wemple et al. / Thin-film BTO Pockels',
    evalIndex: (wavelengthNm, cut = 'x-cut') => {
      const lam = clampLamUm(wavelengthNm);
      const disp = 0.022 * (1.55 / lam - 1);
      const no = 2.28 + disp;
      const ne = 2.24 + disp;
      return { ...mapUniaxialByCut(no, ne, cut), k: 0 };
    },
    pockelsPmPerV: { r33: 105.0, r13: 18.0 },
    visual: { colorHex: '#f59e0b', opacity: 0.78, roughness: 0.18, metalness: 0.2, ior: 2.26 },
  },
  {
    id: 'inp',
    name: 'Indium Phosphide (InP)',
    shortLabel: 'InP',
    anisotropy: 'isotropic',
    source: 'builtin',
    citation: 'Pettit & Turner (1965)',
    evalIndex: (wavelengthNm) => {
      const lam = clampLamUm(wavelengthNm);
      const n = 3.17 + 0.06 * (1.55 / lam - 1);
      return { nx: n, ny: n, nz: n, k: 0 };
    },
    visual: { colorHex: '#b45309', opacity: 1.0, roughness: 0.26, metalness: 0.55, ior: 3.17 },
  },
  {
    id: 'quartz',
    name: 'Crystalline Quartz (α-SiO₂)',
    shortLabel: 'Quartz',
    anisotropy: 'uniaxial',
    source: 'builtin',
    citation: 'Ghosh, Opt. Commun. 163, 95 (1999)',
    evalIndex: (wavelengthNm, cut = 'x-cut') => {
      const lam = clampLamUm(wavelengthNm);
      const disp = 0.008 * (1.55 / lam - 1);
      const no = 1.528 + disp;
      const ne = 1.536 + disp;
      return { ...mapUniaxialByCut(no, ne, cut), k: 0 };
    },
    visual: { colorHex: '#cbd5e1', opacity: 0.45, roughness: 0.1, metalness: 0.05, ior: 1.53 },
  },
  {
    id: 'calcite',
    name: 'Calcite (CaCO₃, Strong Birefringent)',
    shortLabel: 'Calcite',
    anisotropy: 'uniaxial',
    source: 'builtin',
    citation: 'Ghosh, Opt. Commun. 163, 95 (1999)',
    evalIndex: (wavelengthNm, cut = 'x-cut') => {
      const lam = clampLamUm(wavelengthNm);
      const disp = 0.012 * (1.55 / lam - 1);
      const no = 1.634 + disp;
      const ne = 1.477 + disp;
      return { ...mapUniaxialByCut(no, ne, cut), k: 0 };
    },
    visual: { colorHex: '#e2e8f0', opacity: 0.52, roughness: 0.12, metalness: 0.08, ior: 1.55 },
  },
  {
    id: 'air',
    name: 'Air / Vacuum (n = 1.0)',
    shortLabel: 'Air',
    anisotropy: 'isotropic',
    source: 'builtin',
    evalIndex: () => ({ nx: 1.0, ny: 1.0, nz: 1.0, k: 0 }),
    visual: { colorHex: '#94a3b8', opacity: 0.06, roughness: 0.05, metalness: 0.0, ior: 1.0 },
  },
  {
    id: 'custom',
    name: 'Custom Refractive Index (n_x, n_y, n_z)',
    shortLabel: 'Custom',
    anisotropy: 'biaxial',
    source: 'custom',
    evalIndex: () => ({ nx: 2.0, ny: 2.0, nz: 2.0, k: 0 }),
    visual: { colorHex: '#38bdf8', opacity: 0.85, roughness: 0.2, metalness: 0.15, ior: 2.0 },
  },
];

// ── Foundry Stack Presets ─────────────────────────────────────────────────────

export const CHIP_STACK_PRESETS: Record<
  Exclude<ChipStackPresetId, 'custom'>,
  { label: string; description: string; stack: ChipMaterialStack }
> = {
  'sin-tfln-hybrid': {
    label: 'Si₃N₄ / TFLN Hybrid (X-cut)',
    description: '300 nm LPCVD Si₃N₄ strip loading unetched X-cut thin-film LiNbO₃ with Au GSG electrodes',
    stack: {
      presetId: 'sin-tfln-hybrid',
      substrate: { materialId: 'si-crystalline', thicknessUm: 500 },
      box: { materialId: 'sio2-thermal', thicknessUm: 2.0 },
      core: { materialId: 'sin-lpcvd', thicknessUm: 0.3 },
      eoFilm: { materialId: 'tfln-congruent', crystalCut: 'x-cut', opticAxisDeg: 90, thicknessUm: 0.3 },
      topCladding: { materialId: 'sio2-thermal', thicknessUm: 1.0 },
      electrode: 'au',
      polarization: 'TE',
    },
  },
  'soi-220': {
    label: 'SOI 220 nm Silicon Photonics',
    description: '220 nm crystalline Si core on 2 µm SiO₂ BOX with TiN thermo-optic phase shifters',
    stack: {
      presetId: 'soi-220',
      substrate: { materialId: 'si-crystalline', thicknessUm: 500 },
      box: { materialId: 'sio2-thermal', thicknessUm: 2.0 },
      core: { materialId: 'si-crystalline', thicknessUm: 0.22 },
      eoFilm: { materialId: 'sio2-thermal', thicknessUm: 0.0 },
      topCladding: { materialId: 'sio2-thermal', thicknessUm: 1.0 },
      electrode: 'tin',
      polarization: 'TE',
    },
  },
  'sin-passive': {
    label: 'Si₃N₄ Passive Low-Loss (300 nm)',
    description: 'Ultra-low-loss 300 nm LPCVD Si₃N₄ in SiO₂ cladding with TiN heaters',
    stack: {
      presetId: 'sin-passive',
      substrate: { materialId: 'si-crystalline', thicknessUm: 500 },
      box: { materialId: 'sio2-thermal', thicknessUm: 3.0 },
      core: { materialId: 'sin-lpcvd', thicknessUm: 0.3 },
      eoFilm: { materialId: 'sio2-thermal', thicknessUm: 0.0 },
      topCladding: { materialId: 'sio2-thermal', thicknessUm: 1.5 },
      electrode: 'tin',
      polarization: 'TE',
    },
  },
  'tfln-monolithic': {
    label: 'Monolithic Etched TFLN (X-cut)',
    description: 'Direct-etched X-cut LiNbO₃ ridge waveguide on SiO₂ BOX with Au electrodes',
    stack: {
      presetId: 'tfln-monolithic',
      substrate: { materialId: 'si-crystalline', thicknessUm: 500 },
      box: { materialId: 'sio2-thermal', thicknessUm: 2.0 },
      core: { materialId: 'tfln-congruent', crystalCut: 'x-cut', opticAxisDeg: 90, thicknessUm: 0.4 },
      eoFilm: { materialId: 'tfln-congruent', crystalCut: 'x-cut', opticAxisDeg: 90, thicknessUm: 0.2 },
      topCladding: { materialId: 'air', thicknessUm: 0 },
      electrode: 'au',
      polarization: 'TE',
    },
  },
};

export function createDefaultChipMaterialStack(
  presetId: Exclude<ChipStackPresetId, 'custom'> = 'sin-tfln-hybrid',
): ChipMaterialStack {
  const base = CHIP_STACK_PRESETS[presetId].stack;
  return {
    ...base,
    substrate: { ...base.substrate },
    box: { ...base.box },
    core: { ...base.core },
    eoFilm: { ...base.eoFilm },
    topCladding: { ...base.topCladding },
  };
}

// ── Imported Material Registry (Persisted to localStorage) ────────────────────

const STORAGE_KEY_IMPORTED_MATERIALS = 'simuview.importedMaterials.v1';

const builtinById = new Map<string, MaterialSpec>(BUILTIN_MATERIALS.map((m) => [m.id, m]));
const importedMaterials = new Map<string, MaterialSpec>();
const listeners = new Set<() => void>();
let materialLibraryVersion = 0;

function notifyLibrary(): void {
  materialLibraryVersion += 1;
  for (const cb of listeners) cb();
}

function interp1D(xs: number[], ys: number[], x: number): number {
  if (xs.length === 0 || ys.length === 0) return 1.0;
  if (xs.length === 1 || x <= xs[0]) return ys[0];
  if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
  let lo = 0;
  let hi = xs.length - 1;
  while (hi - lo > 1) {
    const mid = (lo + hi) >> 1;
    if (xs[mid] <= x) lo = mid;
    else hi = mid;
  }
  const span = Math.max(1e-9, xs[hi] - xs[lo]);
  const t = (x - xs[lo]) / span;
  return ys[lo] * (1 - t) + ys[hi] * t;
}

function hydrateSpecEval(
  raw: Omit<MaterialSpec, 'evalIndex'>,
): MaterialSpec {
  const sd = raw.serializedData;
  return {
    ...raw,
    evalIndex: (wavelengthNm: number) => {
      if (sd?.sampled && sd.sampled.wavelengthsNm.length > 0) {
        const w = sd.sampled.wavelengthsNm;
        const nx = interp1D(w, sd.sampled.nx, wavelengthNm);
        const kx = interp1D(w, sd.sampled.kx, wavelengthNm);
        const ny = sd.sampled.ny ? interp1D(w, sd.sampled.ny, wavelengthNm) : nx;
        const nz = sd.sampled.nz ? interp1D(w, sd.sampled.nz, wavelengthNm) : nx;
        return { nx, ny, nz, k: kx };
      }
      if (sd?.constantN) {
        return { ...sd.constantN, k: 0 };
      }
      return { nx: 1.5, ny: 1.5, nz: 1.5, k: 0 };
    },
  };
}

function persistImportedMaterials(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    const serializable = Array.from(importedMaterials.values()).map((m) => {
      const { evalIndex: _omit, ...rest } = m;
      return rest;
    });
    window.localStorage.setItem(STORAGE_KEY_IMPORTED_MATERIALS, JSON.stringify(serializable));
  } catch {
    // Ignore quota errors cleanly
  }
}

function hydrateImportedMaterials(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY_IMPORTED_MATERIALS);
    if (!raw) return;
    const arr = JSON.parse(raw) as Array<Omit<MaterialSpec, 'evalIndex'>>;
    if (!Array.isArray(arr)) return;
    for (const item of arr) {
      if (item && typeof item.id === 'string' && typeof item.name === 'string') {
        importedMaterials.set(item.id, hydrateSpecEval(item));
      }
    }
  } catch {
    // Ignore corrupt entries
  }
}

hydrateImportedMaterials();

export function getMaterialLibraryVersion(): number {
  return materialLibraryVersion;
}

export function subscribeMaterialLibrary(cb: () => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

export function registerImportedMaterialSpecs(specs: MaterialSpec[]): void {
  if (!specs || specs.length === 0) return;
  for (const spec of specs) {
    importedMaterials.set(spec.id, spec);
  }
  persistImportedMaterials();
  notifyLibrary();
}

export function removeImportedMaterialSpec(id: string): void {
  if (importedMaterials.delete(id)) {
    persistImportedMaterials();
    notifyLibrary();
  }
}

export function clearImportedMaterialSpecs(): void {
  if (importedMaterials.size === 0) return;
  importedMaterials.clear();
  persistImportedMaterials();
  notifyLibrary();
}

export function getMaterialById(id: string): MaterialSpec | undefined {
  return importedMaterials.get(id) ?? builtinById.get(id);
}

export function listAllMaterials(): MaterialSpec[] {
  return [...BUILTIN_MATERIALS, ...Array.from(importedMaterials.values())];
}

/**
 * Evaluates a layer's principal refractive index tensor (nx, ny, nz) at `wavelengthNm`,
 * respecting custom overrides, crystal cut orientation, and birefringence flags.
 */
export function evaluateLayerIndex(
  layer: LayerMaterialAssignment,
  wavelengthNm: number,
): EvaluatedIndexTensor {
  if (layer.materialId === 'custom' && layer.customN) {
    const nx = Math.max(1.0, Number.isFinite(layer.customN.nx) ? layer.customN.nx : 2.0);
    const ny = Math.max(1.0, Number.isFinite(layer.customN.ny) ? layer.customN.ny : nx);
    const nz = Math.max(1.0, Number.isFinite(layer.customN.nz) ? layer.customN.nz : nx);
    const isBirefringent = Math.abs(nx - ny) > 1e-4 || Math.abs(nx - nz) > 1e-4 || Math.abs(ny - nz) > 1e-4;
    return { nx, ny, nz, k: 0, isBirefringent };
  }

  const spec = getMaterialById(layer.materialId) ?? builtinById.get('sio2-thermal')!;
  const res = spec.evalIndex(wavelengthNm, layer.crystalCut ?? 'x-cut');
  const nx = Math.max(1.0, Number.isFinite(res.nx) ? res.nx : 1.5);
  const ny = Math.max(1.0, Number.isFinite(res.ny) ? res.ny : nx);
  const nz = Math.max(1.0, Number.isFinite(res.nz) ? res.nz : nx);
  const k = Math.max(0, Number.isFinite(res.k ?? 0) ? (res.k ?? 0) : 0);
  const isBirefringent =
    spec.anisotropy === 'uniaxial' ||
    spec.anisotropy === 'biaxial' ||
    Math.abs(nx - ny) > 1e-4 ||
    Math.abs(nx - nz) > 1e-4 ||
    Math.abs(ny - nz) > 1e-4;

  return {
    nx,
    ny,
    nz,
    k,
    isBirefringent,
    no: res.no,
    ne: res.ne,
  };
}

/**
 * Returns the effective scalar refractive index seen by the specified optical polarization
 * for a given layer:
 *   - TE (in-plane transverse E_z): nz
 *   - TM (out-of-plane vertical E_y): ny
 *   - dual: average of TE and TM
 */
export function evaluateLayerScalarForPolarization(
  layer: LayerMaterialAssignment,
  wavelengthNm: number,
  polarization: OpticalPolarization = 'TE',
): number {
  const t = evaluateLayerIndex(layer, wavelengthNm);
  if (polarization === 'TM') return t.ny;
  if (polarization === 'dual') return 0.5 * (t.nz + t.ny);
  return t.nz;
}
