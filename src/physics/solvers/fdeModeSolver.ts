/**
 * 2D Cross-Section Finite-Difference Eigenmode (FDE) & Electrostatic Laplace Solver
 *
 * Solves Maxwell's 2D transverse scalar/semi-vectorial Helmholtz eigenvalue problem:
 *   (d^2/dx^2 + d^2/dy^2 + k0^2 * n(x,y)^2) E(x,y) = beta^2 E(x,y)
 * using Shifted Inverse Iteration with Red-Black SOR inner relaxation and
 * Gram-Schmidt orthogonalization for higher-order / supermodes (TE0, TE1, Even, Odd).
 *
 * Also solves the 2D Electrostatic Laplace equation:
 *   div(eps_dc(x,y) * grad(Phi(x,y))) = 0
 * for coplanar GSG electrodes on unetched thin-film LiNbO3 (TFLN) to compute the true
 * electro-optic overlap integral Gamma_EO, V_pi * L (V*cm), and V_pi (V).
 */

import {
  evaluateLayerIndex,
  evaluateLayerScalarForPolarization,
  getMaterialById,
  type ChipMaterialStack,
  type OpticalPolarization,
} from '../materials/materialLibrary';

export type CrossSectionKind =
  | 'tfln-hybrid-eo'
  | 'sin-upper-strip'
  | 'sin-buried-strip'
  | 'bilevel-crosstalk'
  | 'soi-strip'
  | 'custom-fiber'
  | 'custom-waveguide';

export interface CrossSectionRoiUm {
  centerXUm: number;
  centerYUm: number;
  widthUm: number;
  heightUm: number;
}

export type FiberCouplingPreset = 'uhna3' | 'smf28' | 'lensed';

export interface FdeCrossSectionConfig {
  kind: CrossSectionKind;
  wavelengthNm: number;
  /** Primary Si3N4 (or Si) core width (um). Nominal: 1.0 um upper, 0.5 um buried, 1.0 um hybrid EO */
  coreWidthUm: number;
  /** Primary Si3N4 (or Si) core thickness (um). Nominal: 0.30 um (300 nm) */
  coreHeightUm: number;
  /** Unetched thin-film LiNbO3 slab thickness (um). Nominal: 0.30 um (300 nm) */
  tflnThicknessUm: number;
  /** Coplanar GSG electrode inner gap across the hybrid waveguide (um). Nominal: 6.5 um */
  electrodeGapUm: number;
  /** Active EO shifter length for V_pi calculation (mm). Nominal: 3.6 mm */
  eoLengthMm: number;
  /** Vertical or horizontal center-to-center spacing for crosstalk study (um). */
  crosstalkSepUm: number;
  /** Length of parallel crosstalk corridor (um). Nominal: 220 um */
  crosstalkLengthUm: number;
  /** Fiber preset for 2D overlap integral calculation */
  fiberPreset: FiberCouplingPreset;
  /** Fiber lateral offset dx (um) */
  fiberDxUm: number;
  /** Fiber vertical offset dy (um) */
  fiberDyUm: number;
  /** Fiber axial air/gel gap z (um) */
  fiberGapZUm: number;
  /** Use index-matching gel (n=1.45) instead of air (n=1.0) in the fiber-chip gap */
  indexMatchGel: boolean;
  /** Optional foundry material & birefringence stack overriding built-in Sellmeier layers */
  materialStack?: ChipMaterialStack;
  /** Optional Region-of-Interest square window (um) restricting the FDE simulation domain */
  roi?: CrossSectionRoiUm;
  /** Optional custom circular step-index fiber parameters (when kind === 'custom-fiber') */
  customFiber?: {
    coreDiameterUm: number;
    claddingDiameterUm: number;
    nCore: number;
    nClad: number;
  };
  /** Optional custom rectangular waveguide parameters (when kind === 'custom-waveguide') */
  customWaveguide?: {
    coreWidthUm: number;
    coreThicknessUm: number;
    claddingThicknessUm: number;
    nCore: number;
    nClad: number;
    birefringenceDeltaN?: number;
  };
}

export interface FdeSolvedMode {
  label: string;
  nEff: number;
  /** Normalized 2D electric field amplitude E(x,y), length nx*ny, peak = 1 */
  field: Float32Array;
  /** Normalized intensity |E(x,y)|^2, length nx*ny, peak = 1 */
  intensity: Float32Array;
  confinementCorePct: number;
  confinementTflnPct: number;
  effectiveAreaUm2: number;
  mfdXUm: number;
  mfdYUm: number;
}

export interface FdeElectrostaticResult {
  /** Normalized electrostatic potential Phi(x,y) in [0, 1] for 1V applied */
  potential: Float32Array;
  /** Horizontal RF electric field Ex(x,y) in V/um per 1V applied */
  exFieldVPerUm: Float32Array;
  /** Peak |Ex| in TFLN core region (V/um per 1V) */
  peakExInTflnVPerUm: number;
  /** Dimensionless EO overlap integral Gamma_EO */
  eoOverlapGamma: number;
  /** Derived V_pi * L product (V * cm) */
  vPiLCm: number;
  /** Derived half-wave voltage V_pi (V) for config.eoLengthMm */
  vPiVolts: number;
}

export interface FdeFiberOverlapResult {
  fiberMfdUm: number;
  overlapEfficiency: number;
  fresnelTransmission: number;
  totalCouplingLossDb: number;
  fpMinLossDb: number;
  fpMaxLossDb: number;
  /** Normalized fiber Gaussian intensity on the same (nx, ny) grid */
  fiberIntensity: Float32Array;
}

export interface FdeRegionOverlay {
  label: string;
  x0Um: number;
  x1Um: number;
  y0Um: number;
  y1Um: number;
  color: string;
}

export interface FdeSolution {
  config: FdeCrossSectionConfig;
  nx: number;
  ny: number;
  xMinUm: number;
  xMaxUm: number;
  yMinUm: number;
  yMaxUm: number;
  /** Physical coordinate frame of the solved cross-section domain (um) */
  domainBoundsUm: {
    xMinUm: number;
    xMaxUm: number;
    yMinUm: number;
    yMaxUm: number;
  };
  dxUm: number;
  dyUm: number;
  /** Refractive index map n(x,y) */
  nMap: Float32Array;
  regions: FdeRegionOverlay[];
  modes: FdeSolvedMode[];
  /** Group index of fundamental mode via finite difference d(nEff)/d(lambda) */
  nGroup: number;
  /** Dispersion parameter D (ps / (nm * km)) */
  dispersionPsNmKm: number;
  /** Fundamental fiber coupling overlap result */
  fiberOverlap: FdeFiberOverlapResult;
  /** Electrostatic Laplace & V_pi result (populated for tfln-hybrid-eo) */
  electrostatic?: FdeElectrostaticResult;
  /** Evanescent supermode crosstalk metrics (populated for bilevel-crosstalk) */
  crosstalk?: {
    nEven: number;
    nOdd: number;
    deltaN: number;
    couplingLengthUm: number;
    crosstalkDbAtLength: number;
  };
  /** Modal birefringence Δn_eff = n_eff(TE) - n_eff(TM) when materialStack is active */
  birefringenceDeltaNEff?: number;
  solveTimeMs: number;
}

export function createDefaultFdeConfig(
  kind: CrossSectionKind = 'tfln-hybrid-eo',
): FdeCrossSectionConfig {
  switch (kind) {
    case 'sin-buried-strip':
      return {
        kind,
        wavelengthNm: 1550,
        coreWidthUm: 0.5,
        coreHeightUm: 0.3,
        tflnThicknessUm: 0.3,
        electrodeGapUm: 6.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 1.0,
        crosstalkLengthUm: 220,
        fiberPreset: 'uhna3',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
      };
    case 'bilevel-crosstalk':
      return {
        kind,
        wavelengthNm: 1550,
        coreWidthUm: 0.5,
        coreHeightUm: 0.3,
        tflnThicknessUm: 0.3,
        electrodeGapUm: 6.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 0.95,
        crosstalkLengthUm: 220,
        fiberPreset: 'uhna3',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
      };
    case 'soi-strip':
      return {
        kind,
        wavelengthNm: 1550,
        coreWidthUm: 0.45,
        coreHeightUm: 0.22,
        tflnThicknessUm: 0.3,
        electrodeGapUm: 6.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 0.8,
        crosstalkLengthUm: 220,
        fiberPreset: 'lensed',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
      };
    case 'sin-upper-strip':
      return {
        kind,
        wavelengthNm: 1550,
        coreWidthUm: 1.0,
        coreHeightUm: 0.3,
        tflnThicknessUm: 0.3,
        electrodeGapUm: 6.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 1.2,
        crosstalkLengthUm: 220,
        fiberPreset: 'uhna3',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
      };
    case 'custom-fiber':
      return {
        kind,
        wavelengthNm: 1550,
        coreWidthUm: 8.2,
        coreHeightUm: 8.2,
        tflnThicknessUm: 0.3,
        electrodeGapUm: 6.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 1.0,
        crosstalkLengthUm: 220,
        fiberPreset: 'smf28',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
        customFiber: {
          coreDiameterUm: 8.2,
          claddingDiameterUm: 125.0,
          nCore: 1.450,
          nClad: 1.444,
        },
      };
    case 'custom-waveguide':
      return {
        kind,
        wavelengthNm: 1550,
        coreWidthUm: 0.8,
        coreHeightUm: 0.4,
        tflnThicknessUm: 0.3,
        electrodeGapUm: 6.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 1.0,
        crosstalkLengthUm: 220,
        fiberPreset: 'uhna3',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
        customWaveguide: {
          coreWidthUm: 0.8,
          coreThicknessUm: 0.4,
          claddingThicknessUm: 2.0,
          nCore: 1.996,
          nClad: 1.444,
          birefringenceDeltaN: 0,
        },
      };
    case 'tfln-hybrid-eo':
    default:
      return {
        kind: 'tfln-hybrid-eo',
        wavelengthNm: 1550,
        coreWidthUm: 1.0,
        coreHeightUm: 0.2,
        tflnThicknessUm: 0.4,
        electrodeGapUm: 4.5,
        eoLengthMm: 3.6,
        crosstalkSepUm: 1.0,
        crosstalkLengthUm: 220,
        fiberPreset: 'uhna3',
        fiberDxUm: 0,
        fiberDyUm: 0,
        fiberGapZUm: 0,
        indexMatchGel: false,
      };
  }
}

/**
 * Empirical C-band Sellmeier refractive index models evaluated dynamically at wavelength lambda (um):
 *  - Si3N4 (LPCVD): Luke et al., Opt. Lett. 40, 4823 (2015)   -> n ~ 1.996 @ 1550 nm
 *  - SiO2 (Fused Silica): Malitson, JOSA 55, 1205 (1965)      -> n ~ 1.444 @ 1550 nm
 *  - Si (Crystalline): Salzberg & Villa, JOSA 47, 244 (1957)  -> n ~ 3.476 @ 1550 nm
 *  - x-cut Congruent LiNbO3 (n_e): Zelmon et al., JOSA B 14, 3319 (1997) -> n_e ~ 2.138 @ 1550 nm
 */
export function sellmeierMaterials(wavelengthNm: number): {
  nSi3N4: number;
  nSiO2: number;
  nSi: number;
  nTflnE: number;
} {
  const lam = Math.max(1.2, Math.min(2.0, wavelengthNm * 0.001));
  const lam2 = lam * lam;

  // LPCVD Silicon Nitride (Luke et al. 2015)
  const nSi3N4 = Math.sqrt(
    1 +
      (3.0249 * lam2) / (lam2 - 0.1353406 * 0.1353406) +
      (40314 * lam2) / (lam2 - 1239.842 * 1239.842),
  );
  // Fused Silica Cladding (Malitson 1965)
  const nSiO2 = Math.sqrt(
    1 +
      (0.6961663 * lam2) / (lam2 - 0.0684043 * 0.0684043) +
      (0.4079426 * lam2) / (lam2 - 0.1162414 * 0.1162414) +
      (0.8974794 * lam2) / (lam2 - 9.896161 * 9.896161),
  );
  // Crystalline Silicon (Salzberg & Villa 1957)
  const nSi = Math.sqrt(
    1 +
      (10.6684293 * lam2) / (lam2 - 0.301516485 * 0.301516485) +
      (0.0030434748 * lam2) / (lam2 - 1.13475115 * 1.13475115) +
      (1.54133408 * lam2) / (lam2 - 1104 * 1104),
  );
  // Congruent x-cut LiNbO3 extraordinary index n_e (Zelmon et al. 1997)
  const nTflnE = Math.sqrt(
    1 +
      (2.9804 * lam2) / (lam2 - 0.02047) +
      (0.5981 * lam2) / (lam2 - 0.0666) +
      (8.9543 * lam2) / (lam2 - 416.08),
  );

  return { nSi3N4, nSiO2, nSi, nTflnE };
}

interface GridBuild {
  nx: number;
  ny: number;
  xMinUm: number;
  xMaxUm: number;
  yMinUm: number;
  yMaxUm: number;
  dxUm: number;
  dyUm: number;
  nMap: Float32Array;
  coreMask: Uint8Array;
  tflnMask: Uint8Array;
  regions: FdeRegionOverlay[];
  nMax: number;
  nClad: number;
}

function buildCrossSectionGrid(
  config: FdeCrossSectionConfig,
  polOverride?: OpticalPolarization,
): GridBuild {
  const baseMats = sellmeierMaterials(config.wavelengthNm);
  const stack = config.materialStack;
  const activePol: OpticalPolarization = polOverride ?? stack?.polarization ?? 'TE';
  const nSi3N4 = stack
    ? evaluateLayerScalarForPolarization(stack.core, config.wavelengthNm, activePol)
    : baseMats.nSi3N4;
  const nSiO2 = stack
    ? evaluateLayerScalarForPolarization(stack.box, config.wavelengthNm, activePol)
    : baseMats.nSiO2;
  const nSi = stack
    ? evaluateLayerScalarForPolarization(stack.core, config.wavelengthNm, activePol)
    : baseMats.nSi;
  const nTflnE = stack
    ? evaluateLayerScalarForPolarization(stack.eoFilm, config.wavelengthNm, activePol)
    : baseMats.nTflnE;

  const isHybrid = config.kind === 'tfln-hybrid-eo';
  const nx = isHybrid ? 76 : 64;
  const ny = 56;

  // Wider window for hybrid TFLN (to capture 6.5 um electrode gap cleanly) or custom fiber
  const defaultXHalf = isHybrid
    ? Math.max(4.8, config.electrodeGapUm * 0.72)
    : config.kind === 'custom-fiber'
      ? Math.max(4.0, (config.customFiber?.coreDiameterUm ?? 8.2) * 1.35)
      : config.kind === 'custom-waveguide'
        ? Math.max(2.4, (config.customWaveguide?.coreWidthUm ?? config.coreWidthUm) * 2.0)
        : config.kind === 'bilevel-crosstalk'
          ? Math.max(2.6, config.crosstalkSepUm + 1.8)
          : Math.max(2.4, config.coreWidthUm * 1.8);
  const defaultYHalf =
    config.kind === 'custom-fiber'
      ? defaultXHalf
      : config.kind === 'custom-waveguide'
        ? Math.max(1.7, (config.customWaveguide?.claddingThicknessUm ?? 2.0) * 0.85)
        : isHybrid
          ? 1.8
          : 1.7;

  const hasRoi =
    config.roi !== undefined &&
    Number.isFinite(config.roi.centerXUm) &&
    Number.isFinite(config.roi.centerYUm) &&
    Number.isFinite(config.roi.widthUm) &&
    Number.isFinite(config.roi.heightUm);
  const roiW = hasRoi ? Math.max(0.6, config.roi!.widthUm) : defaultXHalf * 2;
  const roiH = hasRoi ? Math.max(0.6, config.roi!.heightUm) : defaultYHalf * 2;

  const xMinUm = hasRoi ? config.roi!.centerXUm - roiW * 0.5 : -defaultXHalf;
  const xMaxUm = hasRoi ? config.roi!.centerXUm + roiW * 0.5 : defaultXHalf;
  const yMinUm = hasRoi ? config.roi!.centerYUm - roiH * 0.5 : -defaultYHalf;
  const yMaxUm = hasRoi ? config.roi!.centerYUm + roiH * 0.5 : defaultYHalf;
  const dxUm = (xMaxUm - xMinUm) / (nx - 1);
  const dyUm = (yMaxUm - yMinUm) / (ny - 1);

  const nMap = new Float32Array(nx * ny);
  const coreMask = new Uint8Array(nx * ny);
  const tflnMask = new Uint8Array(nx * ny);
  const regions: FdeRegionOverlay[] = [];

  nMap.fill(nSiO2);
  let nMax = nSiO2;

  const w = Math.max(0.25, config.coreWidthUm);
  const h = Math.max(0.12, config.coreHeightUm);

  if (config.kind === 'tfln-hybrid-eo') {
    const tLn = Math.max(0.12, config.tflnThicknessUm);
    const yLn0 = -tLn * 0.5;
    const yLn1 = tLn * 0.5;
    const ySin0 = yLn1;
    const ySin1 = yLn1 + h;

    for (let j = 0; j < ny; j += 1) {
      const y = yMinUm + j * dyUm;
      for (let i = 0; i < nx; i += 1) {
        const x = xMinUm + i * dxUm;
        const idx = j * nx + i;
        if (y >= yLn0 && y <= yLn1) {
          nMap[idx] = nTflnE;
          tflnMask[idx] = 1;
        }
        if (y >= ySin0 && y <= ySin1 && Math.abs(x) <= w * 0.5) {
          nMap[idx] = nSi3N4;
          coreMask[idx] = 1;
        }
      }
    }
    nMax = Math.max(nTflnE, nSi3N4);
    regions.push(
      { label: 'Unetched TFLN Slab', x0Um: xMinUm, x1Um: xMaxUm, y0Um: yLn0, y1Um: yLn1, color: '#ff5e8a' },
      { label: 'Si₃N₄ Loading Strip', x0Um: -w * 0.5, x1Um: w * 0.5, y0Um: ySin0, y1Um: ySin1, color: '#38bdf8' },
      { label: 'GSG Signal (-)', x0Um: xMinUm, x1Um: -config.electrodeGapUm * 0.5, y0Um: yLn1 + 0.05, y1Um: yLn1 + 0.45, color: '#fbbf24' },
      { label: 'GSG Ground (+)', x0Um: config.electrodeGapUm * 0.5, x1Um: xMaxUm, y0Um: yLn1 + 0.05, y1Um: yLn1 + 0.45, color: '#fbbf24' },
    );
  } else if (config.kind === 'bilevel-crosstalk') {
    // Lower buried 0.5 um waveguide + Upper 1.0 um routing waveguide separated by vertical/lateral gap
    const wBuried = Math.max(0.3, config.coreWidthUm);
    const wUpper = 1.0;
    const sep = Math.max(0.45, config.crosstalkSepUm);
    const x1 = -sep * 0.5;
    const x2 = sep * 0.5;
    const yBuried = -0.35;
    const yUpper = 0.35;

    for (let j = 0; j < ny; j += 1) {
      const y = yMinUm + j * dyUm;
      for (let i = 0; i < nx; i += 1) {
        const x = xMinUm + i * dxUm;
        const idx = j * nx + i;
        const inBuried = Math.abs(x - x1) <= wBuried * 0.5 && Math.abs(y - yBuried) <= h * 0.5;
        const inUpper = Math.abs(x - x2) <= wUpper * 0.5 && Math.abs(y - yUpper) <= h * 0.5;
        if (inBuried || inUpper) {
          nMap[idx] = nSi3N4;
          coreMask[idx] = 1;
        }
      }
    }
    nMax = nSi3N4;
    regions.push(
      { label: `Buried ${wBuried.toFixed(2)} µm`, x0Um: x1 - wBuried * 0.5, x1Um: x1 + wBuried * 0.5, y0Um: yBuried - h * 0.5, y1Um: yBuried + h * 0.5, color: '#f59e0b' },
      { label: `Upper ${wUpper.toFixed(2)} µm`, x0Um: x2 - wUpper * 0.5, x1Um: x2 + wUpper * 0.5, y0Um: yUpper - h * 0.5, y1Um: yUpper + h * 0.5, color: '#38bdf8' },
    );
  } else if (config.kind === 'custom-fiber') {
    const cf = config.customFiber ?? {
      coreDiameterUm: 8.2,
      claddingDiameterUm: 125.0,
      nCore: 1.450,
      nClad: 1.444,
    };
    const rCore = Math.max(0.4, cf.coreDiameterUm * 0.5);
    const rClad = Math.max(rCore + 0.5, cf.claddingDiameterUm * 0.5);
    const nCoreFib = Math.max(1.01, cf.nCore);
    const nCladFib = Math.max(1.0, cf.nClad);
    for (let j = 0; j < ny; j += 1) {
      const y = yMinUm + j * dyUm;
      for (let i = 0; i < nx; i += 1) {
        const x = xMinUm + i * dxUm;
        const idx = j * nx + i;
        const r = Math.hypot(x, y);
        if (r <= rCore) {
          nMap[idx] = nCoreFib;
          coreMask[idx] = 1;
        } else if (r <= rClad) {
          nMap[idx] = nCladFib;
        } else {
          nMap[idx] = 1.0;
        }
      }
    }
    nMax = Math.max(nCoreFib, nCladFib);
    regions.push(
      {
        label: `Fiber Core Ø${cf.coreDiameterUm.toFixed(1)} µm`,
        x0Um: -rCore,
        x1Um: rCore,
        y0Um: -rCore,
        y1Um: rCore,
        color: '#38bdf8',
      },
      {
        label: `Cladding Ø${cf.claddingDiameterUm.toFixed(0)} µm`,
        x0Um: Math.max(xMinUm, -rClad),
        x1Um: Math.min(xMaxUm, rClad),
        y0Um: Math.max(yMinUm, -rClad),
        y1Um: Math.min(yMaxUm, rClad),
        color: '#64748b',
      },
    );
  } else if (config.kind === 'custom-waveguide') {
    const cw = config.customWaveguide ?? {
      coreWidthUm: w,
      coreThicknessUm: h,
      claddingThicknessUm: 2.0,
      nCore: nSi3N4,
      nClad: nSiO2,
      birefringenceDeltaN: 0,
    };
    const wC = Math.max(0.15, cw.coreWidthUm);
    const hC = Math.max(0.08, cw.coreThicknessUm);
    const hClad = Math.max(hC + 0.2, cw.claddingThicknessUm);
    const deltaN = cw.birefringenceDeltaN ?? 0;
    const nCoreActive =
      activePol === 'TM' ? Math.max(1.01, cw.nCore - deltaN) : Math.max(1.01, cw.nCore);
    const nCladActive = Math.max(1.0, cw.nClad);
    for (let j = 0; j < ny; j += 1) {
      const y = yMinUm + j * dyUm;
      for (let i = 0; i < nx; i += 1) {
        const x = xMinUm + i * dxUm;
        const idx = j * nx + i;
        if (Math.abs(x) <= wC * 0.5 && Math.abs(y) <= hC * 0.5) {
          nMap[idx] = nCoreActive;
          coreMask[idx] = 1;
        } else if (y > hClad * 0.5) {
          nMap[idx] = 1.0;
        } else {
          nMap[idx] = nCladActive;
        }
      }
    }
    nMax = Math.max(nCoreActive, nCladActive);
    regions.push({
      label: `Custom Core (${wC.toFixed(2)}×${hC.toFixed(2)} µm)`,
      x0Um: -wC * 0.5,
      x1Um: wC * 0.5,
      y0Um: -hC * 0.5,
      y1Um: hC * 0.5,
      color: '#38bdf8',
    });
  } else {
    const nCore = config.kind === 'soi-strip' ? nSi : nSi3N4;
    for (let j = 0; j < ny; j += 1) {
      const y = yMinUm + j * dyUm;
      for (let i = 0; i < nx; i += 1) {
        const x = xMinUm + i * dxUm;
        const idx = j * nx + i;
        if (Math.abs(x) <= w * 0.5 && Math.abs(y) <= h * 0.5) {
          nMap[idx] = nCore;
          coreMask[idx] = 1;
        }
      }
    }
    nMax = nCore;
    regions.push({
      label: config.kind === 'soi-strip' ? 'Si Strip Core' : 'Si₃N₄ Core',
      x0Um: -w * 0.5,
      x1Um: w * 0.5,
      y0Um: -h * 0.5,
      y1Um: h * 0.5,
      color: config.kind === 'sin-buried-strip' ? '#f59e0b' : '#38bdf8',
    });
  }

  return {
    nx,
    ny,
    xMinUm,
    xMaxUm,
    yMinUm,
    yMaxUm,
    dxUm,
    dyUm,
    nMap,
    coreMask,
    tflnMask,
    regions,
    nMax,
    nClad: nSiO2,
  };
}

/**
 * Extracts a single 2D Helmholtz eigenmode (A u = beta^2 u) via Shifted Inverse Iteration:
 *   Solve (-A + sigma*I) u^{(k+1)} = u^{(k)}
 * where (A u)_{i,j} = (u_{i+1,j} - 2u + u_{i-1,j})/dx^2 + (u_{i,j+1} - 2u + u_{i,j-1})/dy^2 + k0^2 n^2 u.
 * Choosing sigma slightly above k0^2 * nMax^2 guarantees that M = (-A + sigma*I) is symmetric
 * positive-definite (SPD) and strictly diagonally dominant, so inner Red-Black SOR converges
 * rapidly toward the largest guided eigenvalue beta^2 without explicit matrix factorization.
 */
function solveShiftedHelmholtzMode(
  grid: GridBuild,
  wavelengthNm: number,
  deflateModes: Float32Array[],
  initialGuessKind: 'symmetric' | 'antisymmetric-x' | 'second-core',
  outerIters = 10,
  sorSweeps = 34,
): { nEff: number; field: Float32Array } {
  const { nx, ny, dxUm, dyUm, nMap, nMax, nClad, xMinUm, yMinUm } = grid;
  const N = nx * ny;
  const k0 = (2 * Math.PI) / Math.max(0.5, wavelengthNm * 0.001);
  const k02 = k0 * k0;

  // Spectral shift just above the upper bound k0^2 * nMax^2 so M is strictly SPD
  const sigma = k02 * (nMax * nMax + 0.04);
  const invDx2 = 1 / (dxUm * dxUm);
  const invDy2 = 1 / (dyUm * dyUm);
  const lapCenter = 2 * (invDx2 + invDy2);

  // Diagonal of M = -A + sigma*I
  const diag = new Float32Array(N);
  for (let idx = 0; idx < N; idx += 1) {
    diag[idx] = lapCenter + sigma - k02 * nMap[idx] * nMap[idx];
  }

  // Initial field guess
  const u = new Float32Array(N);
  const rhs = new Float32Array(N);
  for (let j = 1; j < ny - 1; j += 1) {
    const y = yMinUm + j * dyUm;
    for (let i = 1; i < nx - 1; i += 1) {
      const x = xMinUm + i * dxUm;
      const env = Math.exp(-(x * x) / 1.2 - (y * y) / 0.5);
      let val = env;
      if (initialGuessKind === 'antisymmetric-x') {
        val = x * env;
      } else if (initialGuessKind === 'second-core') {
        val = (x > 0 ? 1 : -1) * env;
      }
      u[j * nx + i] = val;
    }
  }

  const orthogonalizeAndNormalize = (vec: Float32Array) => {
    for (const prev of deflateModes) {
      let dot = 0;
      for (let k = 0; k < N; k += 1) dot += vec[k] * prev[k];
      for (let k = 0; k < N; k += 1) vec[k] -= dot * prev[k];
    }
    let norm2 = 0;
    for (let k = 0; k < N; k += 1) norm2 += vec[k] * vec[k];
    const invNorm = norm2 > 1e-24 ? 1 / Math.sqrt(norm2) : 1;
    for (let k = 0; k < N; k += 1) vec[k] *= invNorm;
  };

  orthogonalizeAndNormalize(u);

  const omega = 1.62; // SOR relaxation factor for fast convergence on ~64x56 grid

  for (let iter = 0; iter < outerIters; iter += 1) {
    rhs.set(u);
    for (let s = 0; s < sorSweeps; s += 1) {
      // Red-Black Gauss-Seidel SOR sweep on interior points
      for (let parity = 0; parity < 2; parity += 1) {
        for (let j = 1; j < ny - 1; j += 1) {
          const row = j * nx;
          let i = 1 + ((j + parity) & 1);
          for (; i < nx - 1; i += 2) {
            const idx = row + i;
            const neighborSum =
              (u[idx - 1] + u[idx + 1]) * invDx2 +
              (u[idx - nx] + u[idx + nx]) * invDy2;
            const gsVal = (rhs[idx] + neighborSum) / diag[idx];
            u[idx] = u[idx] + omega * (gsVal - u[idx]);
          }
        }
      }
    }
    orthogonalizeAndNormalize(u);
  }

  // Compute exact Rayleigh quotient beta^2 = (u^T A u) / (u^T u)
  let rayleighNum = 0;
  let rayleighDen = 0;
  for (let j = 1; j < ny - 1; j += 1) {
    const row = j * nx;
    for (let i = 1; i < nx - 1; i += 1) {
      const idx = row + i;
      const val = u[idx];
      const lap =
        (u[idx - 1] - 2 * val + u[idx + 1]) * invDx2 +
        (u[idx - nx] - 2 * val + u[idx + nx]) * invDy2;
      const au = lap + k02 * nMap[idx] * nMap[idx] * val;
      rayleighNum += val * au;
      rayleighDen += val * val;
    }
  }

  const beta2 = rayleighDen > 1e-24 ? rayleighNum / rayleighDen : k02 * nClad * nClad;
  const nEff = beta2 > 0 ? Math.sqrt(beta2) / k0 : nClad;

  // Ensure positive dominant sign for clean visualization
  let maxAbs = 0;
  let signAtPeak = 1;
  for (let k = 0; k < N; k += 1) {
    if (Math.abs(u[k]) > maxAbs) {
      maxAbs = Math.abs(u[k]);
      signAtPeak = u[k] >= 0 ? 1 : -1;
    }
  }
  if (signAtPeak < 0) {
    for (let k = 0; k < N; k += 1) u[k] = -u[k];
  }

  return { nEff, field: u };
}

function summarizeMode(
  label: string,
  nEff: number,
  unitNormField: Float32Array,
  grid: GridBuild,
): FdeSolvedMode {
  const { nx, ny, dxUm, dyUm, xMinUm, yMinUm, coreMask, tflnMask } = grid;
  const N = nx * ny;
  const dA = dxUm * dyUm;

  let maxAbs = 0;
  for (let k = 0; k < N; k += 1) {
    const a = Math.abs(unitNormField[k]);
    if (a > maxAbs) maxAbs = a;
  }
  const invMax = maxAbs > 1e-12 ? 1 / maxAbs : 1;

  const field = new Float32Array(N);
  const intensity = new Float32Array(N);
  let sumI = 0;
  let sumI2 = 0;
  let sumCore = 0;
  let sumTfln = 0;
  let sumX = 0;
  let sumY = 0;

  for (let j = 0; j < ny; j += 1) {
    const y = yMinUm + j * dyUm;
    for (let i = 0; i < nx; i += 1) {
      const x = xMinUm + i * dxUm;
      const idx = j * nx + i;
      const e = unitNormField[idx] * invMax;
      const I = e * e;
      field[idx] = e;
      intensity[idx] = I;
      sumI += I;
      sumI2 += I * I;
      if (coreMask[idx]) sumCore += I;
      if (tflnMask[idx]) sumTfln += I;
      sumX += x * I;
      sumY += y * I;
    }
  }

  const safeSumI = Math.max(1e-12, sumI);
  const xBar = sumX / safeSumI;
  const yBar = sumY / safeSumI;

  let varX = 0;
  let varY = 0;
  for (let j = 0; j < ny; j += 1) {
    const y = yMinUm + j * dyUm;
    for (let i = 0; i < nx; i += 1) {
      const x = xMinUm + i * dxUm;
      const I = intensity[j * nx + i];
      varX += (x - xBar) * (x - xBar) * I;
      varY += (y - yBar) * (y - yBar) * I;
    }
  }

  // Petermann / 4-sigma MFD definition: MFD = 2 * sqrt(2) * sigma (for Gaussian, matches 1/e^2 diameter 2*w0)
  const mfdXUm = 2 * Math.SQRT2 * Math.sqrt(Math.max(1e-6, varX / safeSumI));
  const mfdYUm = 2 * Math.SQRT2 * Math.sqrt(Math.max(1e-6, varY / safeSumI));
  const effectiveAreaUm2 = sumI2 > 1e-18 ? ((sumI * dA) * (sumI * dA)) / (sumI2 * dA) : 1;

  return {
    label,
    nEff,
    field,
    intensity,
    confinementCorePct: (sumCore / safeSumI) * 100,
    confinementTflnPct: (sumTfln / safeSumI) * 100,
    effectiveAreaUm2,
    mfdXUm,
    mfdYUm,
  };
}

/**
 * 2D Electrostatic Laplace Solver: div(eps_dc * grad(Phi)) = 0
 * Computes RF electric field Ex(x,y) for coplanar GSG electrodes across unetched TFLN slab
 * and integrates against the solved optical mode intensity to yield true V_pi * L and V_pi.
 */
function solveElectrostaticTfln(
  grid: GridBuild,
  optMode: FdeSolvedMode,
  config: FdeCrossSectionConfig,
): FdeElectrostaticResult {
  const { nx, ny, dxUm, dyUm, xMinUm, yMinUm, tflnMask, coreMask } = grid;
  const N = nx * ny;
  const { nTflnE } = sellmeierMaterials(config.wavelengthNm);

  // Static relative permittivities (anisotropic LiNbO3 eps_z ~ 28, Si3N4 ~ 7.5, SiO2 ~ 3.9)
  const epsDc = new Float32Array(N);
  epsDc.fill(3.9);
  for (let k = 0; k < N; k += 1) {
    if (tflnMask[k]) epsDc[k] = 28.0;
    else if (coreMask[k]) epsDc[k] = 7.5;
  }

  // Identify Dirichlet electrode masks (left electrode = 0 V, right electrode = 1 V)
  const phi = new Float32Array(N);
  const fixed = new Uint8Array(N);
  const halfGap = Math.max(1.2, config.electrodeGapUm * 0.5);
  const yElec0 = config.tflnThicknessUm * 0.5 + 0.05;
  const yElec1 = yElec0 + 0.45;

  for (let j = 0; j < ny; j += 1) {
    const y = yMinUm + j * dyUm;
    for (let i = 0; i < nx; i += 1) {
      const x = xMinUm + i * dxUm;
      const idx = j * nx + i;
      phi[idx] = Math.max(0, Math.min(1, (x + halfGap) / (2 * halfGap)));
      if (y >= yElec0 && y <= yElec1) {
        if (x <= -halfGap) {
          phi[idx] = 0;
          fixed[idx] = 1;
        } else if (x >= halfGap) {
          phi[idx] = 1;
          fixed[idx] = 1;
        }
      }
    }
  }

  // Red-Black SOR solver for inhomogeneous Laplace equation
  const invDx2 = 1 / (dxUm * dxUm);
  const invDy2 = 1 / (dyUm * dyUm);
  const omega = 1.72;

  for (let sweep = 0; sweep < 140; sweep += 1) {
    for (let parity = 0; parity < 2; parity += 1) {
      for (let j = 1; j < ny - 1; j += 1) {
        const row = j * nx;
        let i = 1 + ((j + parity) & 1);
        for (; i < nx - 1; i += 2) {
          const idx = row + i;
          if (fixed[idx]) continue;
          const eC = epsDc[idx];
          const eR = 0.5 * (eC + epsDc[idx + 1]) * invDx2;
          const eL = 0.5 * (eC + epsDc[idx - 1]) * invDx2;
          const eU = 0.5 * (eC + epsDc[idx + nx]) * invDy2;
          const eD = 0.5 * (eC + epsDc[idx - nx]) * invDy2;
          const denom = eR + eL + eU + eD;
          const target =
            (eR * phi[idx + 1] + eL * phi[idx - 1] + eU * phi[idx + nx] + eD * phi[idx - nx]) /
            denom;
          phi[idx] = phi[idx] + omega * (target - phi[idx]);
        }
      }
    }
    // Zero-flux Neumann on outer box edges
    for (let i = 0; i < nx; i += 1) {
      if (!fixed[i]) phi[i] = phi[nx + i];
      const top = (ny - 1) * nx + i;
      if (!fixed[top]) phi[top] = phi[(ny - 2) * nx + i];
    }
    for (let j = 0; j < ny; j += 1) {
      const left = j * nx;
      const right = j * nx + nx - 1;
      if (!fixed[left]) phi[left] = phi[left + 1];
      if (!fixed[right]) phi[right] = phi[right - 1];
    }
  }

  // Compute Ex = -dPhi/dx (V/um per 1 V applied) and integrate against optical mode intensity in TFLN
  const exFieldVPerUm = new Float32Array(N);
  let numOverlap = 0;
  let denOpt = 0;
  let peakExInTfln = 0;

  for (let j = 1; j < ny - 1; j += 1) {
    const row = j * nx;
    for (let i = 1; i < nx - 1; i += 1) {
      const idx = row + i;
      const ex = (phi[idx + 1] - phi[idx - 1]) / (2 * dxUm); // magnitude along +x
      exFieldVPerUm[idx] = ex;
      const optI = optMode.intensity[idx];
      denOpt += optI;
      if (tflnMask[idx]) {
        numOverlap += Math.abs(ex) * optI;
        if (Math.abs(ex) > peakExInTfln) peakExInTfln = Math.abs(ex);
      }
    }
  }

  const gapUm = Math.max(1.5, config.electrodeGapUm);
  const avgExWeightedVPerUm = denOpt > 1e-12 ? numOverlap / denOpt : 0.05;
  const eoOverlapGamma = Math.min(0.98, Math.max(0.05, avgExWeightedVPerUm * gapUm));

  // Pockels effect: delta_n = 0.5 * n_eo^3 * r_eff * E_RF
  // For horizontal RF field E_x: x-cut/y-cut aligns E_x || c-axis -> r33; z-cut has E_x perp c-axis -> r13
  const stack = config.materialStack;
  const eoSpec = stack ? getMaterialById(stack.eoFilm.materialId) : undefined;
  const eoCut = stack?.eoFilm.crystalCut ?? 'x-cut';
  const r33Pm = eoSpec?.pockelsPmPerV?.r33 ?? 30.8;
  const r13Pm = eoSpec?.pockelsPmPerV?.r13 ?? 9.6;
  const rEffPm = eoCut === 'z-cut' ? r13Pm : r33Pm;
  const r33UmPerV = Math.max(0.1, rEffPm) * 1e-6;
  const nEoActive = stack
    ? evaluateLayerScalarForPolarization(stack.eoFilm, config.wavelengthNm, stack.polarization)
    : nTflnE;
  const lamUm = config.wavelengthNm * 0.001;
  const ne3 = nEoActive * nEoActive * nEoActive;
  const vPiLUm = (lamUm * gapUm) / Math.max(1e-12, ne3 * r33UmPerV * eoOverlapGamma);
  const vPiLCm = vPiLUm * 1e-4;
  const vPiVolts = vPiLCm / Math.max(0.05, config.eoLengthMm * 0.1);

  return {
    potential: phi,
    exFieldVPerUm,
    peakExInTflnVPerUm: peakExInTfln,
    eoOverlapGamma,
    vPiLCm,
    vPiVolts,
  };
}

/**
 * Computes exact 2D Fiber-to-Waveguide overlap integral including lateral/vertical offset,
 * Gaussian beam diffraction over axial gap z, and Fresnel/Fabry-Perot facet reflections.
 */
function computeFiberModeOverlap(
  grid: GridBuild,
  optMode: FdeSolvedMode,
  config: FdeCrossSectionConfig,
): FdeFiberOverlapResult {
  const { nx, ny, dxUm, dyUm, xMinUm, yMinUm } = grid;
  const N = nx * ny;
  const fiberMfdUm =
    config.fiberPreset === 'smf28' ? 10.4 : config.fiberPreset === 'lensed' ? 2.5 : 4.1;
  const w0 = fiberMfdUm * 0.5;
  const nGap = config.indexMatchGel ? 1.45 : 1.0;
  const lamUm = config.wavelengthNm * 0.001;
  const zR = (Math.PI * w0 * w0 * nGap) / lamUm;
  const z = Math.max(0, config.fiberGapZUm);
  const wz = w0 * Math.sqrt(1 + (z / zR) * (z / zR));
  const invR = z > 1e-4 ? z / (z * z + zR * zR) : 0;
  const kGap = (2 * Math.PI * nGap) / lamUm;

  // Center fiber on mode centroid + user misalignment
  let sumI = 0;
  let cX = 0;
  let cY = 0;
  for (let j = 0; j < ny; j += 1) {
    const y = yMinUm + j * dyUm;
    for (let i = 0; i < nx; i += 1) {
      const x = xMinUm + i * dxUm;
      const I = optMode.intensity[j * nx + i];
      sumI += I;
      cX += x * I;
      cY += y * I;
    }
  }
  const x0 = (sumI > 1e-12 ? cX / sumI : 0) + config.fiberDxUm;
  const y0 = (sumI > 1e-12 ? cY / sumI : 0) + config.fiberDyUm;

  const fiberIntensity = new Float32Array(N);
  let overlapRe = 0;
  let overlapIm = 0;
  let normFib = 0;
  let normWg = 0;

  for (let j = 0; j < ny; j += 1) {
    const y = yMinUm + j * dyUm;
    const dy = y - y0;
    for (let i = 0; i < nx; i += 1) {
      const x = xMinUm + i * dxUm;
      const dx = x - x0;
      const r2 = dx * dx + dy * dy;
      const ampFib = Math.exp(-r2 / (wz * wz));
      const phaseCurv = 0.5 * kGap * r2 * invR;
      const idx = j * nx + i;
      const eWg = optMode.field[idx];

      fiberIntensity[idx] = ampFib * ampFib;
      overlapRe += ampFib * Math.cos(phaseCurv) * eWg;
      overlapIm += ampFib * Math.sin(phaseCurv) * eWg;
      normFib += ampFib * ampFib;
      normWg += eWg * eWg;
    }
  }

  const overlapEfficiency =
    normFib > 1e-12 && normWg > 1e-12
      ? Math.min(1, (overlapRe * overlapRe + overlapIm * overlapIm) / (normFib * normWg))
      : 0;

  // Fresnel reflections at Fiber->Gap (n=1.468 -> nGap) and Gap->Chip (nGap -> nEff)
  const r1 = Math.abs((1.468 - nGap) / (1.468 + nGap));
  const r2 = Math.abs((nGap - optMode.nEff) / (nGap + optMode.nEff));
  const R1 = r1 * r1;
  const R2 = r2 * r2;
  const Tavg = (1 - R1) * (1 - R2);
  const Tmax = Tavg / ((1 - r1 * r2) * (1 - r1 * r2));
  const Tmin = Tavg / ((1 + r1 * r2) * (1 + r1 * r2));

  const toDb = (t: number) => -10 * Math.log10(Math.max(1e-6, t));

  return {
    fiberMfdUm,
    overlapEfficiency,
    fresnelTransmission: Tavg,
    totalCouplingLossDb: toDb(overlapEfficiency * Tavg),
    fpMinLossDb: toDb(overlapEfficiency * Tmax),
    fpMaxLossDb: toDb(overlapEfficiency * Tmin),
    fiberIntensity,
  };
}

/**
 * Main entry point: runs 2D FDE mode solver (+ dispersion, fiber overlap, and optional
 * TFLN electrostatic Laplace / crosstalk supermode analysis).
 */
export function solveFdeCrossSection(config: FdeCrossSectionConfig): FdeSolution {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const grid = buildCrossSectionGrid(config);

  const modes: FdeSolvedMode[] = [];
  const rawFields: Float32Array[] = [];

  // Mode 0: Fundamental TE0 (or Even supermode)
  const m0 = solveShiftedHelmholtzMode(grid, config.wavelengthNm, rawFields, 'symmetric', 11, 34);
  rawFields.push(m0.field);
  modes.push(
    summarizeMode(
      config.kind === 'bilevel-crosstalk' ? 'Even Supermode' : 'TE₀ Fundamental',
      m0.nEff,
      m0.field,
      grid,
    ),
  );

  // Mode 1: First Higher-Order Mode TE1 (or Odd supermode for crosstalk)
  const m1 = solveShiftedHelmholtzMode(
    grid,
    config.wavelengthNm,
    rawFields,
    config.kind === 'bilevel-crosstalk' ? 'second-core' : 'antisymmetric-x',
    11,
    34,
  );
  rawFields.push(m1.field);
  modes.push(
    summarizeMode(
      config.kind === 'bilevel-crosstalk' ? 'Odd Supermode' : 'TE₁ First-Order',
      m1.nEff,
      m1.field,
      grid,
    ),
  );

  // Group index & dispersion via central finite difference at lambda +/- 15 nm
  const dLamNm = 15;
  const gMinus = buildCrossSectionGrid({ ...config, wavelengthNm: config.wavelengthNm - dLamNm });
  const gPlus = buildCrossSectionGrid({ ...config, wavelengthNm: config.wavelengthNm + dLamNm });
  const nMinus = solveShiftedHelmholtzMode(gMinus, config.wavelengthNm - dLamNm, [], 'symmetric', 7, 24).nEff;
  const nPlus = solveShiftedHelmholtzMode(gPlus, config.wavelengthNm + dLamNm, [], 'symmetric', 7, 24).nEff;

  const dnDlam = (nPlus - nMinus) / (2 * dLamNm);
  const nGroup = m0.nEff - config.wavelengthNm * dnDlam;
  const d2nDlam2 = (nPlus - 2 * m0.nEff + nMinus) / (dLamNm * dLamNm);
  // D = -(lambda / c) * d^2 n_eff / d lambda^2  -> convert to ps/(nm*km): c = 2.99792458e-4 nm/ps -> * 1e12 / 2.9979e5
  const dispersionPsNmKm = -(config.wavelengthNm / 2.99792458e-4) * d2nDlam2 * 1e-3;

  const fiberOverlap = computeFiberModeOverlap(grid, modes[0], config);

  let electrostatic: FdeElectrostaticResult | undefined;
  if (config.kind === 'tfln-hybrid-eo') {
    electrostatic = solveElectrostaticTfln(grid, modes[0], config);
  }

  let crosstalk: FdeSolution['crosstalk'];
  if (config.kind === 'bilevel-crosstalk') {
    const nEven = modes[0].nEff;
    const nOdd = modes[1].nEff;
    const deltaN = Math.max(1e-6, Math.abs(nEven - nOdd));
    const lamUm = config.wavelengthNm * 0.001;
    // Exact coupled-mode maximum power transfer from 2D eigenmode localization across the midplane (y = 0):
    // Symmetric identical waveguides -> fUpper = 0.5 -> etaMax = 1.0 (100% power exchange).
    // Dissimilar bi-level waveguides (1.0 um upper vs 0.5 um buried) -> phase mismatch delta_beta >> kappa
    // confines mode0 to one core (fUpper -> 0.99+), suppressing crosstalk by >20 dB!
    let pUpper = 0;
    let pTotal = 0;
    for (let j = 0; j < grid.ny; j += 1) {
      const y = grid.yMinUm + j * grid.dyUm;
      const row = j * grid.nx;
      for (let i = 0; i < grid.nx; i += 1) {
        const val = modes[0].intensity[row + i];
        pTotal += val;
        if (y >= 0) pUpper += val;
      }
    }
    const fUpper = pTotal > 1e-12 ? pUpper / pTotal : 0.5;
    const etaMax = Math.max(1e-6, Math.min(1.0, 4 * fUpper * (1 - fUpper)));
    // Effective evanescent coupling length L_c = pi / (2 * kappa) where kappa = (pi * deltaN / lam) * sqrt(etaMax)
    const kappaPerUm = (Math.PI * deltaN / lamUm) * Math.sqrt(etaMax);
    const couplingLengthUm = Math.PI / Math.max(1e-9, 2 * kappaPerUm);
    const beatHalfLenUm = lamUm / (2 * deltaN);
    const sinTerm = Math.sin((Math.PI * config.crosstalkLengthUm) / (2 * beatHalfLenUm));
    const powerXtalk = Math.max(1e-7, etaMax * sinTerm * sinTerm);
    crosstalk = {
      nEven,
      nOdd,
      deltaN,
      couplingLengthUm,
      crosstalkDbAtLength: 10 * Math.log10(powerXtalk),
    };
  }

  let birefringenceDeltaNEff: number | undefined;
  const hasCustomBiref =
    config.kind === 'custom-waveguide' &&
    Math.abs(config.customWaveguide?.birefringenceDeltaN ?? 0) > 1e-5;
  if (config.materialStack || hasCustomBiref) {
    const coreIdx = config.materialStack
      ? evaluateLayerIndex(config.materialStack.core, config.wavelengthNm)
      : null;
    const eoIdx = config.materialStack
      ? evaluateLayerIndex(config.materialStack.eoFilm, config.wavelengthNm)
      : null;
    if (hasCustomBiref || coreIdx?.isBirefringent || eoIdx?.isBirefringent) {
      const activePol = config.materialStack?.polarization ?? 'TE';
      if (activePol === 'TM') {
        const gTe = buildCrossSectionGrid(config, 'TE');
        const nTe = solveShiftedHelmholtzMode(gTe, config.wavelengthNm, [], 'symmetric', 7, 24).nEff;
        birefringenceDeltaNEff = nTe - m0.nEff;
      } else {
        const gTm = buildCrossSectionGrid(config, 'TM');
        const nTm = solveShiftedHelmholtzMode(gTm, config.wavelengthNm, [], 'symmetric', 7, 24).nEff;
        birefringenceDeltaNEff = m0.nEff - nTm;
      }
    }
  }

  const solveTimeMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;

  return {
    config,
    nx: grid.nx,
    ny: grid.ny,
    xMinUm: grid.xMinUm,
    xMaxUm: grid.xMaxUm,
    yMinUm: grid.yMinUm,
    yMaxUm: grid.yMaxUm,
    domainBoundsUm: {
      xMinUm: grid.xMinUm,
      xMaxUm: grid.xMaxUm,
      yMinUm: grid.yMinUm,
      yMaxUm: grid.yMaxUm,
    },
    dxUm: grid.dxUm,
    dyUm: grid.dyUm,
    nMap: grid.nMap,
    regions: grid.regions,
    modes,
    nGroup,
    dispersionPsNmKm,
    fiberOverlap,
    electrostatic,
    crosstalk,
    birefringenceDeltaNEff,
    solveTimeMs,
  };
}
