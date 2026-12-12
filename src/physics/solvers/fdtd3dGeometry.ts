/**
 * 3D Photonic Geometry Voxelizer, Sellmeier Material Integration,
 * 3D Courant Stability Step, 12-Cell Roden-Gedney CPML Grading,
 * 2D FDE Modal Source Mapper, and 3D Huygens NTFF / Poynting Analyzer.
 *
 * Pure TypeScript math (zero WebGPU runtime dependency) so every physics
 * calculation can be deterministically unit-tested in Node.
 */
import {
  buildCbandWavelengths,
  computeAdeCoefficients,
  designBroadbandCbandPulse,
  DISPERSIVE_METALS,
  evaluateDrudeLorentz,
  MAT_ID_AU,
  MAT_ID_DIELECTRIC,
  MAT_ID_TIN,
  type AdeTimeCoeffs,
  type BroadbandPulseParams,
  type DispersiveMaterialId,
  type DispersiveMetalKind,
} from './dispersiveMaterials';
import {
  evaluateLayerIndex,
  evaluateLayerScalarForPolarization,
  getMaterialById,
  type ChipMaterialStack,
} from '../materials/materialLibrary';
import type {
  EmBoundaryCondition,
  EmMonitorObject,
  EmSceneObject,
  EmSolverRegionObject,
  EmSourceObject,
  EmStructureObject,
} from './emSceneModel';
import {
  createDefaultFdeConfig,
  sellmeierMaterials,
  solveFdeCrossSection,
} from './fdeModeSolver';
import {
  resolveEffectiveMetalMode,
  type FdtdBroadbandSpectrum,
  type FdtdLabConfig,
  type FdtdNtff2DData,
  type FdtdNtffResult,
  type FdtdSourceMode,
  type FdtdSpectrumPoint,
} from './fdtdEmitterSolver';

export const C0_UM_PER_S = 2.99792458e14; // speed of light in um/s
export const FDTD3D_DEFAULT_PML_CELLS = 12;

export type FdtdSliceAxis = 'xy' | 'xz' | 'yz';

/** 0=PML, 1=PEC, 2=PMC, 3=Periodic, 4=Symmetric, 5=Anti-Symmetric */
export type FdtdBcCode = 0 | 1 | 2 | 3 | 4 | 5;

export function emBcToCode(bc: EmBoundaryCondition): FdtdBcCode {
  switch (bc) {
    case 'PEC':
      return 1;
    case 'PMC':
      return 2;
    case 'Periodic':
      return 3;
    case 'Symmetric':
      return 4;
    case 'Anti-Symmetric':
      return 5;
    case 'PML':
    default:
      return 0;
  }
}

/**
 * Encodes 6-face boundary conditions [xMin, xMax, yMin, yMax, zMin, zMax]
 * using 3 bits per face (18 bits total, fitting inside one WGSL u32).
 */
export function encodeFaceBcBitfield(
  bc: [FdtdBcCode, FdtdBcCode, FdtdBcCode, FdtdBcCode, FdtdBcCode, FdtdBcCode],
): number {
  return (
    ((bc[0] & 0x7) << 0) |
    ((bc[1] & 0x7) << 3) |
    ((bc[2] & 0x7) << 6) |
    ((bc[3] & 0x7) << 9) |
    ((bc[4] & 0x7) << 12) |
    ((bc[5] & 0x7) << 15)
  ) >>> 0;
}

export interface Fdtd3dGridSpec {
  nx: number;
  ny: number;
  nz: number;
  dxUm: number;
  dyUm: number;
  dzUm: number;
  pmlCells: number;
}

export interface Courant3dStep {
  courantFactor: number;
  c0DtUm: number;
  dtSec: number;
  dtFs: number;
  sx: number;
  sy: number;
  sz: number;
}

/**
 * Computes exact 3D Courant-Friedrichs-Lewy (CFL) time step:
 *   S = 0.99 / sqrt(1/dx^2 + 1/dy^2 + 1/dz^2)
 */
export function compute3dCourantStep(
  dxUm: number,
  dyUm: number,
  dzUm: number,
  safetyFactor = 0.99,
): Courant3dStep {
  const safeDx = Math.max(0.01, dxUm);
  const safeDy = Math.max(0.01, dyUm);
  const safeDz = Math.max(0.01, dzUm);
  const invSqSum = 1 / (safeDx * safeDx) + 1 / (safeDy * safeDy) + 1 / (safeDz * safeDz);
  const c0DtUm = safetyFactor / Math.sqrt(invSqSum);
  const dtSec = c0DtUm / C0_UM_PER_S;
  const dtFs = dtSec * 1e15;
  return {
    courantFactor: safetyFactor,
    c0DtUm,
    dtSec,
    dtFs,
    sx: c0DtUm / safeDx,
    sy: c0DtUm / safeDy,
    sz: c0DtUm / safeDz,
  };
}

export interface Cpml1dProfile {
  /** Full-axis 1/kappa_e(i) and 1/kappa_h(i) arrays (length n) */
  invKappaE: Float32Array;
  invKappaH: Float32Array;
  /** Compact 2*pml slab arrays [0..pml-1 = lower face, pml..2*pml-1 = upper face] */
  bE: Float32Array;
  cE: Float32Array;
  bH: Float32Array;
  cH: Float32Array;
}

/**
 * Roden-Gedney Convolutional Perfectly Matched Layer (CPML) 1D grading profile
 * with cubic polynomial grading (m = 3) for normalized Maxwell equations (H' = eta0 * H).
 *
 * In normalized units (c0 = 1 length/c0dt, eps0 = mu0 = 1):
 *   sigma_opt = 0.8 * (m + 1) / dUm
 *   sigma(u)  = sigma_max * u^m
 *   kappa(u)  = 1 + (kappa_max - 1) * u^m
 *   alpha(u)  = alpha_max * (1 - u)
 *   b = exp(-(sigma / kappa + alpha) * c0 * dt)
 *   c = (sigma / (sigma * kappa + kappa^2 * alpha)) * (b - 1)
 */
export function buildCpml1dProfile(
  n: number,
  pmlCells: number,
  dUm: number,
  c0DtUm: number,
  polyOrder = 3,
): Cpml1dProfile {
  const pml = Math.max(4, Math.min(Math.floor(n / 3), pmlCells));
  const invKappaE = new Float32Array(n).fill(1.0);
  const invKappaH = new Float32Array(n).fill(1.0);
  const bE = new Float32Array(2 * pml);
  const cE = new Float32Array(2 * pml);
  const bH = new Float32Array(2 * pml);
  const cH = new Float32Array(2 * pml);

  const sigmaMax = (0.8 * (polyOrder + 1)) / Math.max(0.01, dUm);
  const kappaMax = 6.0;
  const alphaMax = 0.06 / Math.max(0.01, dUm);

  const evalLayer = (uRaw: number): { invK: number; b: number; c: number } => {
    const u = Math.max(0, Math.min(1, uRaw));
    const um = Math.pow(u, polyOrder);
    const sigma = sigmaMax * um;
    const kappa = 1.0 + (kappaMax - 1.0) * um;
    const alpha = alphaMax * (1.0 - u);
    const b = Math.exp(-(sigma / kappa + alpha) * c0DtUm);
    const denom = sigma * kappa + kappa * kappa * alpha;
    const c = denom > 1e-12 ? (sigma / denom) * (b - 1.0) : 0.0;
    return { invK: 1.0 / kappa, b, c };
  };

  for (let p = 0; p < pml; p += 1) {
    // Lower face: cell 0 is deepest (u -> 1), cell pml-1 is inner interface (u -> 0)
    const uE_lo = (pml - p) / pml;
    const uH_lo = (pml - p - 0.5) / pml;
    const eLo = evalLayer(uE_lo);
    const hLo = evalLayer(uH_lo);
    invKappaE[p] = eLo.invK;
    invKappaH[p] = hLo.invK;
    bE[p] = eLo.b;
    cE[p] = eLo.c;
    bH[p] = hLo.b;
    cH[p] = hLo.c;

    // Upper face: cell n - pml is inner interface (u -> 0), cell n - 1 is deepest (u -> 1)
    const uE_hi = (p + 1) / pml;
    const uH_hi = (p + 0.5) / pml;
    const eHi = evalLayer(uE_hi);
    const hHi = evalLayer(uH_hi);
    const idxHi = n - pml + p;
    if (idxHi >= 0 && idxHi < n) {
      invKappaE[idxHi] = eHi.invK;
      invKappaH[idxHi] = hHi.invK;
    }
    bE[pml + p] = eHi.b;
    cE[pml + p] = eHi.c;
    bH[pml + p] = hHi.b;
    cH[pml + p] = hHi.c;
  }

  return { invKappaE, invKappaH, bE, cE, bH, cH };
}

export interface Fdtd3dBuiltGeometry {
  grid: Fdtd3dGridSpec;
  courant: Courant3dStep;
  materials: {
    nSi3N4: number;
    nSiO2: number;
    nSi: number;
    nTflnE: number;
    nAir: number;
  };
  ca: Float32Array;
  cb: Float32Array;
  /** Packed per-voxel anisotropic E-field update tensor [1/epsX, 1/epsY, 1/epsZ, ca], length 4*nx*ny*nz */
  matE: Float32Array;
  /** Source polarization: 0 = Ez (TE), 1 = Ey (TM) */
  sourcePol: 0 | 1;
  da: Float32Array;
  db: Float32Array;
  nMap: Float32Array;
  modeProfile2D: Float32Array;
  srcX: number;
  inMonX: number;
  refMonX: number;
  outMonX: number;
  topMonY: number;
  facetX: number;
  isUpwardRadiator: boolean;
  /** Medium 1 & 2 indices for Fresnel Slab Benchmark */
  fresnelN1?: number;
  fresnelN2?: number;
  sourceNEff: number;
  /** Effective dispersive ADE metal mode */
  metalMode: DispersiveMetalKind;
  /** Per-voxel material ID map (0 = dielectric, 1 = TiN, 2 = Au) for 2D slice overlay */
  metalMap: Uint8Array;
  /** Number of sparse dispersive TiN/Au voxels strictly inside the non-PML interior */
  metalVoxelCount: number;
  /** Packed GPU MetalVoxelMeta array (16 bytes/voxel: [u32 voxelIdx, u32 matId, f32 fillFraction, u32 0]) */
  metalMetaBuffer: ArrayBuffer;
  /** Unscaled (fillFraction = 1.0) semi-implicit ADE coefficients for TiN & Au */
  adeCoeffsTin: AdeTimeCoeffs;
  adeCoeffsAu: AdeTimeCoeffs;
  /** Active source mode ('cw' or 'broadband-pulse') */
  sourceMode: FdtdSourceMode;
  /** Simultaneous DFT wavelength bins (length 1 for CW, 9..31 for broadband pulse) */
  wavelengthsNm: number[];
  /** Packed 6-face boundary condition bitfield (3 bits/face: xMin..zMax; 0 = all PML) */
  bcBitfield?: number;
  /** Optional descriptive label when built from a custom EmSceneObject[] CAD tree */
  customSceneLabel?: string;
  /** Gaussian C-band pulse parameters for broadband excitation */
  pulseParams: BroadbandPulseParams;
}

/**
 * Evaluates point-wise dielectric refractive index n(xUm, yUm, zUm) in 3D space
 * for every SimuView photonic structure using live Sellmeier dispersion models.
 *
 * Coordinate convention (centered on waveguide axis):
 *   xUm: propagation axis (+X from input toward cleaved facet / output)
 *   yUm: vertical epitaxy axis (+Y upward toward overhead imaging canopy)
 *   zUm: lateral / array pitch axis (azimuthal aperture direction)
 */
function sampleStructureIndex3D(
  config: FdtdLabConfig,
  xUm: number,
  yUm: number,
  zUm: number,
  xLenUm: number,
  mats: { nSi3N4: number; nSiO2: number; nSi: number; nTflnE: number; nAir: number },
): number {
  const { nSi3N4, nSiO2, nSi, nTflnE, nAir } = mats;
  const hCore = 0.3; // 300 nm LPCVD Si3N4 thickness
  const facetXUm = xLenUm * 0.56;

  switch (config.structure) {
    case 'fresnel-slab-benchmark': {
      const slabXUm = xLenUm * 0.55;
      // Planar air (n1=1.0) to LPCVD Si3N4 (Luke 2015 Sellmeier) dielectric interface
      return xUm >= slabXUm ? nSi3N4 : nAir;
    }

    case 'bilevel-endfire-facet': {
      // Exposed upper 1.0 um Si3N4 waveguide + buried lower 0.5 um Si3N4 waveguide
      // over SiO2 BOX + Si handle substrate, cleaved at facetXUm into free space (+X)
      if (xUm >= facetXUm) return nAir;
      if (yUm < -1.15) return nSi; // Crystalline Si handle substrate (Salzberg & Villa 1957)
      // Upper 1.0 um exposed Si3N4 layer (y in [+0.15, +0.45])
      const upperW = Math.max(0.5, config.emitterWidthUm);
      const inUpper =
        yUm >= 0.15 && yUm <= 0.15 + hCore && Math.abs(zUm) <= upperW * 0.5;
      if (inUpper) return nSi3N4;
      // Buried lower 0.5 um Si3N4 layer (y in [-0.65, -0.35])
      const inBuried =
        yUm >= -0.65 && yUm <= -0.65 + hCore && Math.abs(zUm) <= 0.25;
      if (inBuried) return nSi3N4;
      // Air above upper cladding surface (y > 0.45 -> exposed upper waveguide facet)
      if (yUm > 0.45) return nAir;
      return nSiO2;
    }

    case 'surface-grating-emitter': {
      // Upward (+Y) surface grating: Si handle -> BOX SiO2 -> etched Si3N4 grating -> top SiO2 -> Air (+Y)
      if (yUm < -1.05) return nSi;
      if (yUm > 0.58) return nAir; // Overhead free space toward imaging canopy
      const wgY0 = -0.25;
      const wgY1 = wgY0 + 0.32;
      const wgHalfZ = Math.max(0.6, config.emitterWidthUm * 0.65);
      const gStartUm = xLenUm * 0.34;
      const gEndUm = xLenUm * 0.78;
      if (xUm < gEndUm && yUm >= wgY0 && yUm <= wgY1 && Math.abs(zUm) <= wgHalfZ) {
        if (xUm >= gStartUm) {
          const period = Math.max(0.55, config.gratingPeriodUm);
          const phase = ((xUm - gStartUm) % period) / period;
          const etchDepth = 0.18; // 180 nm partial etch
          if (phase < 0.5 && yUm > wgY1 - etchDepth) {
            return nSiO2;
          }
        }
        return nSi3N4;
      }
      return nSiO2;
    }

    case 'vertical-interlayer-coupler': {
      // Adiabatic 3D vertical coupler transitioning from buried lower 0.5 um WG to upper 1.0 um WG
      if (yUm < -1.15) return nSi;
      const tStart = xLenUm * 0.28;
      const tEnd = xLenUm * 0.76;
      const u = Math.max(0, Math.min(1, (xUm - tStart) / Math.max(0.5, tEnd - tStart)));
      // Smooth raised-cosine adiabatic taper profile
      const s = 0.5 * (1 - Math.cos(Math.PI * u));

      // Buried lower layer (y in [-0.48, -0.18]): tapers from 0.50 um -> 0.14 um tip
      const wLower = xUm <= tEnd ? 0.5 * (1 - 0.72 * s) : 0;
      if (wLower > 0.08 && yUm >= -0.48 && yUm <= -0.18 && Math.abs(zUm) <= wLower * 0.5) {
        return nSi3N4;
      }
      // Upper layer (y in [+0.14, +0.44]): inverse-tapers from 0.16 um tip -> 1.00 um waveguide
      const wUpper = xUm >= tStart ? 0.16 + (Math.max(0.7, config.emitterWidthUm) - 0.16) * s : 0;
      if (wUpper > 0.08 && yUm >= 0.14 && yUm <= 0.44 && Math.abs(zUm) <= wUpper * 0.5) {
        return nSi3N4;
      }
      return nSiO2;
    }

    case 'emitter-unit-cell-3x': {
      if (xUm >= facetXUm) return nAir;
      if (yUm < -1.1) return nSi;
      const hw = Math.max(0.3, config.emitterWidthUm * 0.5);
      const pitch = Math.max(config.emitterWidthUm + 0.2, config.pitchUm);
      if (Math.abs(yUm) <= hCore * 0.5) {
        for (const zOff of [-pitch, 0, pitch]) {
          if (Math.abs(zUm - zOff) <= hw) return nSi3N4;
        }
      }
      return nSiO2;
    }

    case 'edge-coupler': {
      const fiberEndUm = xLenUm * 0.42;
      const chipStartUm = fiberEndUm + Math.max(0.05, config.gapZUm);
      if (xUm >= fiberEndUm && xUm < chipStartUm) return nAir;
      if (xUm < fiberEndUm) {
        // Circular UHNA3 fiber core (MFD ~ 4.1 um, core radius ~ 1.1 um)
        const r = Math.hypot(yUm, zUm - config.offsetYUm);
        return r <= 1.1 ? 1.485 : nSiO2;
      }
      const hw = Math.max(0.25, config.emitterWidthUm * 0.5);
      if (Math.abs(yUm) <= hCore * 0.5 && Math.abs(zUm) <= hw) return nSi3N4;
      return nSiO2;
    }

    case 'nano-antenna-emitter':
    default: {
      // Heterogeneous TFLN slab + Si3N4 strip tapering to broad-acceptance emitter at cleaved facet
      if (xUm >= facetXUm) return nAir;
      if (yUm < -1.1) return nSi;
      const taperStart = xLenUm * 0.28;
      const u = Math.max(0, Math.min(1, (xUm - taperStart) / Math.max(0.2, facetXUm - taperStart)));
      const hw = 0.45 + (Math.max(0.35, config.emitterWidthUm * 0.5) - 0.45) * u;
      // Optional unetched TFLN slab beneath Si3N4 strip (Zelmon et al. 1997)
      if (yUm >= -0.45 && yUm <= -0.15) return nTflnE;
      if (yUm >= -0.15 && yUm <= 0.15 && Math.abs(zUm) <= hw) return nSi3N4;
      return nSiO2;
    }
  }
}

/**
 * Evaluates 3D dispersive metallic region ID (0 = dielectric, 1 = TiN heater, 2 = Au electrode)
 * for CMOS thermo-optic TiN micro-heaters and coplanar Gold (Au) GSG traveling-wave electrodes.
 */
function sampleMetalId3D(
  config: FdtdLabConfig,
  metalMode: DispersiveMetalKind,
  xUm: number,
  yUm: number,
  zUm: number,
  xLenUm: number,
  yHalfInteriorUm: number,
  zHalfInteriorUm: number,
): DispersiveMaterialId {
  if (metalMode === 'none') return MAT_ID_DIELECTRIC;

  if (config.structure === 'fresnel-slab-benchmark') {
    const slabXUm = xLenUm * 0.55;
    if (xUm >= slabXUm) {
      return metalMode === 'au-electrodes' ? MAT_ID_AU : MAT_ID_TIN;
    }
    return MAT_ID_DIELECTRIC;
  }

  const gap = Math.max(0.12, Math.min(1.8, config.metalCladGapUm ?? 0.45));
  const wgHalfZ = Math.max(0.25, config.emitterWidthUm * 0.5);
  const wgTopY =
    config.structure === 'bilevel-endfire-facet'
      ? 0.45
      : config.structure === 'surface-grating-emitter'
        ? 0.07
        : 0.15;

  const isEndfireFacet =
    config.structure === 'bilevel-endfire-facet' ||
    config.structure === 'nano-antenna-emitter' ||
    config.structure === 'emitter-unit-cell-3x';
  const x0 = xLenUm * 0.26;
  const x1 = isEndfireFacet ? xLenUm * 0.53 : xLenUm * 0.78;
  if (xUm < x0 || xUm > x1) return MAT_ID_DIELECTRIC;

  // 1. Overhead refractory TiN thermo-optic micro-heater strip (150 nm thick)
  if (metalMode === 'tin-heater' || metalMode === 'tin-and-au') {
    const maxSafeTinY0 = Math.max(wgTopY + 0.12, yHalfInteriorUm - 0.22);
    const tinY0 = Math.min(wgTopY + gap, maxSafeTinY0);
    const tinY1 = tinY0 + 0.16;
    const tinHalfZ = Math.max(0.7, wgHalfZ + 0.22);
    if (yUm >= tinY0 && yUm <= tinY1 && Math.abs(zUm) <= tinHalfZ) {
      return MAT_ID_TIN;
    }
  }

  // 2. Flanking coplanar Gold (Au) GSG traveling-wave electrodes (500 nm thick)
  if (metalMode === 'au-electrodes' || metalMode === 'tin-and-au') {
    const maxSafeAuInnerZ = Math.max(wgHalfZ + 0.14, zHalfInteriorUm - 0.24);
    const auInnerZ = Math.min(wgHalfZ + gap, maxSafeAuInnerZ);
    const auOuterZ = auInnerZ + 0.7;
    if (
      Math.abs(zUm) >= auInnerZ &&
      Math.abs(zUm) <= auOuterZ &&
      yUm >= -0.22 &&
      yUm <= 0.34
    ) {
      return MAT_ID_AU;
    }
  }

  return MAT_ID_DIELECTRIC;
}

/**
 * Builds the complete 3D Yee-lattice material arrays (Ca, Cb, Da, Db, nMap) with
 * 2x2x2 subpixel permittivity averaging at material boundaries, plus the 2D FDE
 * eigenmode source profile.
 */
export function buildFdtd3dGeometry(
  config: FdtdLabConfig,
  grid: Fdtd3dGridSpec,
  materialStack?: ChipMaterialStack,
): Fdtd3dBuiltGeometry {
  const { nx, ny, nz, dxUm, dyUm, dzUm, pmlCells } = grid;
  const totalCells = nx * ny * nz;
  const courant = compute3dCourantStep(dxUm, dyUm, dzUm);

  const sell = sellmeierMaterials(config.wavelengthNm);
  const pol = materialStack?.polarization ?? 'TE';
  const sourcePol: 0 | 1 = pol === 'TM' ? 1 : 0;
  const coreTensor = materialStack ? evaluateLayerIndex(materialStack.core, config.wavelengthNm) : null;
  const eoTensor = materialStack ? evaluateLayerIndex(materialStack.eoFilm, config.wavelengthNm) : null;
  const mats = materialStack
    ? {
        nSi3N4:
          config.customWaveguide?.nCore !== undefined && Number.isFinite(config.customWaveguide.nCore)
            ? config.customWaveguide.nCore
            : evaluateLayerScalarForPolarization(materialStack.core, config.wavelengthNm, pol),
        nSiO2:
          config.customWaveguide?.nClad !== undefined && Number.isFinite(config.customWaveguide.nClad)
            ? config.customWaveguide.nClad
            : evaluateLayerScalarForPolarization(materialStack.box, config.wavelengthNm, pol),
        nSi: evaluateLayerScalarForPolarization(materialStack.substrate, config.wavelengthNm, pol),
        nTflnE: evaluateLayerScalarForPolarization(materialStack.eoFilm, config.wavelengthNm, pol),
        nAir: 1.0,
      }
    : {
        ...sell,
        nSi3N4:
          config.customWaveguide?.nCore !== undefined && Number.isFinite(config.customWaveguide.nCore)
            ? config.customWaveguide.nCore
            : sell.nSi3N4,
        nSiO2:
          config.customWaveguide?.nClad !== undefined && Number.isFinite(config.customWaveguide.nClad)
            ? config.customWaveguide.nClad
            : sell.nSiO2,
        nAir: 1.0,
      };

  const ca = new Float32Array(totalCells);
  const cb = new Float32Array(totalCells);
  const matE = new Float32Array(totalCells * 4);
  const da = new Float32Array(totalCells);
  const db = new Float32Array(totalCells);
  const nMap = new Float32Array(totalCells);
  const metalMap = new Uint8Array(totalCells);

  const metalMode = resolveEffectiveMetalMode(config);
  const adeCoeffsTin = computeAdeCoefficients(DISPERSIVE_METALS.tin, courant.dtSec, 1.0, mats.nSiO2 * mats.nSiO2);
  const adeCoeffsAu = computeAdeCoefficients(DISPERSIVE_METALS.au, courant.dtSec, 1.0, mats.nSiO2 * mats.nSiO2);

  const sourceMode: FdtdSourceMode = config.sourceMode ?? 'cw';
  const bbMinNm = config.broadbandMinNm ?? 1520;
  const bbMaxNm = config.broadbandMaxNm ?? 1580;
  const bbCount = Math.max(3, Math.min(31, Math.round(config.broadbandFreqCount ?? 13)));
  const wavelengthsNm =
    sourceMode === 'broadband-pulse'
      ? buildCbandWavelengths(bbMinNm, bbMaxNm, bbCount)
      : [config.wavelengthNm];
  const pulseParams = designBroadbandCbandPulse(courant.dtSec, bbMinNm, bbMaxNm);

  const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
  const xLenUm = nx * dxUm;
  const yCenterIdx = (ny - 1) * 0.5;
  const zCenterIdx = (nz - 1) * 0.5;
  const yHalfInteriorUm = Math.max(0.25, (ny - 2 * pml) * 0.5 * dyUm);
  const zHalfInteriorUm = Math.max(0.25, (nz - 2 * pml) * 0.5 * dzUm);

  // Optional ROI offset shifts the physical sampling window (clamped safely inside non-PML interior)
  const maxSafeShiftX = Math.max(0, (nx - 2 * pml) * dxUm * 0.25);
  const maxSafeShiftY = Math.max(0, (ny - 2 * pml) * dyUm * 0.3);
  const roiOffsetX =
    config.roi && Number.isFinite(config.roi.centerXUm)
      ? Math.max(-maxSafeShiftX, Math.min(maxSafeShiftX, config.roi.centerXUm))
      : 0;
  const roiOffsetY =
    config.roi && Number.isFinite(config.roi.centerYUm)
      ? Math.max(-maxSafeShiftY, Math.min(maxSafeShiftY, config.roi.centerYUm))
      : 0;

  // Fast coarse pass + 2x2x2 subpixel permittivity / metal fill-fraction averaging on boundary cells
  const coarseN = new Float32Array(totalCells);
  const coarseMetal = new Uint8Array(totalCells);
  for (let z = 0; z < nz; z += 1) {
    const zUm = (z - zCenterIdx) * dzUm;
    const zOff = z * ny * nx;
    for (let y = 0; y < ny; y += 1) {
      const yUm = (y - yCenterIdx) * dyUm + roiOffsetY;
      const rowOff = zOff + y * nx;
      for (let x = 0; x < nx; x += 1) {
        const xUm = x * dxUm + roiOffsetX;
        const idx = rowOff + x;
        coarseN[idx] = sampleStructureIndex3D(config, xUm, yUm, zUm, xLenUm, mats);
        if (metalMode !== 'none') {
          coarseMetal[idx] = sampleMetalId3D(
            config,
            metalMode,
            xUm,
            yUm,
            zUm,
            xLenUm,
            yHalfInteriorUm,
            zHalfInteriorUm,
          );
        }
      }
    }
  }

  // Sparse list of interior dispersive TiN/Au voxels: [voxelIdx, matId, fillFraction]
  const metalIdxList: number[] = [];
  const metalIdList: number[] = [];
  const metalFillList: number[] = [];

  const subOffsets = [-0.25, 0.25];
  for (let z = 0; z < nz; z += 1) {
    const zUm = (z - zCenterIdx) * dzUm;
    const zOff = z * ny * nx;
    const inInteriorZ = z >= pml && z < nz - pml;
    for (let y = 0; y < ny; y += 1) {
      const yUm = (y - yCenterIdx) * dyUm + roiOffsetY;
      const rowOff = zOff + y * nx;
      const inInteriorYZ = inInteriorZ && y >= pml && y < ny - pml;
      for (let x = 0; x < nx; x += 1) {
        const idx = rowOff + x;
        const nC = coarseN[idx];
        const mC = coarseMetal[idx];

        const isDielBoundary =
          (x > 0 && Math.abs(coarseN[idx - 1] - nC) > 1e-3) ||
          (x < nx - 1 && Math.abs(coarseN[idx + 1] - nC) > 1e-3) ||
          (y > 0 && Math.abs(coarseN[idx - nx] - nC) > 1e-3) ||
          (y < ny - 1 && Math.abs(coarseN[idx + nx] - nC) > 1e-3) ||
          (z > 0 && Math.abs(coarseN[idx - nx * ny] - nC) > 1e-3) ||
          (z < nz - 1 && Math.abs(coarseN[idx + nx * ny] - nC) > 1e-3);

        const isMetalBoundary =
          metalMode !== 'none' &&
          ((x > 0 && coarseMetal[idx - 1] !== mC) ||
            (x < nx - 1 && coarseMetal[idx + 1] !== mC) ||
            (y > 0 && coarseMetal[idx - nx] !== mC) ||
            (y < ny - 1 && coarseMetal[idx + nx] !== mC) ||
            (z > 0 && coarseMetal[idx - nx * ny] !== mC) ||
            (z < nz - 1 && coarseMetal[idx + nx * ny] !== mC));

        let epsR = nC * nC;
        let fillFrac = mC !== MAT_ID_DIELECTRIC ? 1.0 : 0.0;
        let matId: DispersiveMaterialId = mC as DispersiveMaterialId;
        let hostEps = nC * nC;

        if (isDielBoundary || isMetalBoundary) {
          let epsSum = 0;
          let hostEpsSum = 0;
          let hostCount = 0;
          let tinHits = 0;
          let auHits = 0;
          const xUm = x * dxUm + roiOffsetX;
          for (let sz = 0; sz < 2; sz += 1) {
            const zs = zUm + subOffsets[sz] * dzUm;
            for (let sy = 0; sy < 2; sy += 1) {
              const ys = yUm + subOffsets[sy] * dyUm;
              for (let sx = 0; sx < 2; sx += 1) {
                const xs = xUm + subOffsets[sx] * dxUm;
                const ns = sampleStructureIndex3D(config, xs, ys, zs, xLenUm, mats);
                epsSum += ns * ns;
                const ms =
                  metalMode !== 'none'
                    ? sampleMetalId3D(
                        config,
                        metalMode,
                        xs,
                        ys,
                        zs,
                        xLenUm,
                        yHalfInteriorUm,
                        zHalfInteriorUm,
                      )
                    : MAT_ID_DIELECTRIC;
                if (ms === MAT_ID_TIN) tinHits += 1;
                else if (ms === MAT_ID_AU) auHits += 1;
                else {
                  hostEpsSum += ns * ns;
                  hostCount += 1;
                }
              }
            }
          }
          epsR = epsSum * 0.125;
          const metalHits = tinHits + auHits;
          if (metalHits > 0) {
            fillFrac = metalHits * 0.125;
            matId = auHits >= tinHits ? MAT_ID_AU : MAT_ID_TIN;
            hostEps = hostCount > 0 ? hostEpsSum / hostCount : mats.nSiO2 * mats.nSiO2;
          } else {
            fillFrac = 0;
            matId = MAT_ID_DIELECTRIC;
          }
        }

        const inInterior = inInteriorYZ && x >= pml && x < nx - pml;
        const mOff = idx * 4;
        if (matId !== MAT_ID_DIELECTRIC && fillFrac > 0 && inInterior) {
          const metalParams = matId === MAT_ID_AU ? DISPERSIVE_METALS.au : DISPERSIVE_METALS.tin;
          const ade = computeAdeCoefficients(metalParams, courant.dtSec, fillFrac, hostEps);
          nMap[idx] = Math.sqrt(Math.max(1.0, ade.epsInf));
          ca[idx] = ade.ca;
          cb[idx] = ade.cb;
          matE[mOff + 0] = ade.cb;
          matE[mOff + 1] = ade.cb;
          matE[mOff + 2] = ade.cb;
          matE[mOff + 3] = ade.ca;
          metalMap[idx] = matId;
          metalIdxList.push(idx);
          metalIdList.push(matId);
          metalFillList.push(fillFrac);
        } else {
          const nEffCell = Math.sqrt(Math.max(1.0, epsR));
          nMap[idx] = nEffCell;
          ca[idx] = 1.0;
          cb[idx] = 1.0 / epsR; // normalized update: Sx/Sy/Sz are multiplied inside WGSL
          let epsX = epsR;
          let epsY = epsR;
          let epsZ = epsR;
          if (eoTensor && eoTensor.isBirefringent && Math.abs(nEffCell - mats.nTflnE) < 0.035) {
            epsX = eoTensor.nx * eoTensor.nx;
            epsY = eoTensor.ny * eoTensor.ny;
            epsZ = eoTensor.nz * eoTensor.nz;
          } else if (coreTensor && coreTensor.isBirefringent && Math.abs(nEffCell - mats.nSi3N4) < 0.035) {
            epsX = coreTensor.nx * coreTensor.nx;
            epsY = coreTensor.ny * coreTensor.ny;
            epsZ = coreTensor.nz * coreTensor.nz;
          }
          matE[mOff + 0] = 1.0 / Math.max(1.0, epsX);
          matE[mOff + 1] = 1.0 / Math.max(1.0, epsY);
          matE[mOff + 2] = 1.0 / Math.max(1.0, epsZ);
          matE[mOff + 3] = 1.0;
        }
        da[idx] = 1.0;
        db[idx] = 1.0;
      }
    }
  }

  // Pack sparse MetalVoxelMeta GPU staging buffer (16 bytes/voxel)
  const metalVoxelCount = metalIdxList.length;
  const metaSlots = Math.max(1, metalVoxelCount);
  const metalMetaBuffer = new ArrayBuffer(metaSlots * 16);
  const metaU32 = new Uint32Array(metalMetaBuffer);
  const metaF32 = new Float32Array(metalMetaBuffer);
  for (let m = 0; m < metalVoxelCount; m += 1) {
    const o = m * 4;
    metaU32[o + 0] = metalIdxList[m];
    metaU32[o + 1] = metalIdList[m];
    metaF32[o + 2] = metalFillList[m];
    metaU32[o + 3] = 0;
  }

  // Monitor and source plane placements (strictly outside CPML)
  const srcX = pml + 6;
  const refMonX = pml + 3;
  const inMonX = Math.min(nx - pml - 10, srcX + 5);
  const facetX = Math.floor(nx * 0.56);
  const isUpwardRadiator = config.structure === 'surface-grating-emitter';
  const outMonX =
    config.structure === 'nano-antenna-emitter' ||
    config.structure === 'bilevel-endfire-facet' ||
    config.structure === 'emitter-unit-cell-3x'
      ? Math.min(nx - pml - 4, facetX + Math.max(6, Math.round(0.75 / dxUm)))
      : nx - pml - 6;
  const topMonY = ny - pml - 4;

  // Build 2D FDE modal source profile on (Ny, Nz) plane at x = srcX
  const modeProfile2D = new Float32Array(ny * nz);
  let sourceNEff = mats.nSi3N4 * 0.9;

  if (config.structure === 'fresnel-slab-benchmark') {
    // Broad flat-top cosine-tapered plane-wave beam in air (n1 = 1.0)
    sourceNEff = mats.nAir;
    const marginY = pml + 4;
    const marginZ = pml + 4;
    const spanY = Math.max(1, ny - 2 * marginY);
    const spanZ = Math.max(1, nz - 2 * marginZ);
    for (let z = 0; z < nz; z += 1) {
      const wz =
        z >= marginZ && z < nz - marginZ
          ? Math.pow(Math.sin((Math.PI * (z - marginZ + 0.5)) / spanZ), 0.35)
          : 0;
      for (let y = 0; y < ny; y += 1) {
        const wy =
          y >= marginY && y < ny - marginY
            ? Math.pow(Math.sin((Math.PI * (y - marginY + 0.5)) / spanY), 0.35)
            : 0;
        modeProfile2D[z * ny + y] = wy * wz;
      }
    }
  } else {
    // Drive with real 2D FDE solved TE0 eigenmode!
    const fdeKind =
      config.structure === 'vertical-interlayer-coupler'
        ? 'sin-buried-strip'
        : config.structure === 'nano-antenna-emitter'
          ? 'tfln-hybrid-eo'
          : 'sin-upper-strip';
    const fdeCfg = {
      ...createDefaultFdeConfig(fdeKind),
      wavelengthNm: config.wavelengthNm,
      coreWidthUm:
        config.structure === 'vertical-interlayer-coupler'
          ? 0.5
          : Math.min(1.6, Math.max(0.45, config.emitterWidthUm)),
      materialStack,
    };
    const fdeSol = solveFdeCrossSection(fdeCfg);
    const te0 = fdeSol.modes[0];
    if (te0) {
      sourceNEff = te0.nEff;
      // Vertical offset of target waveguide core in our 3D grid
      const coreCenterYUm =
        config.structure === 'bilevel-endfire-facet'
          ? 0.30 // drive upper exposed waveguide
          : config.structure === 'vertical-interlayer-coupler'
            ? -0.33 // drive buried lower waveguide
            : config.structure === 'surface-grating-emitter'
              ? -0.09
              : 0.0;
      const coreCenterZUm = config.structure === 'edge-coupler' ? config.offsetYUm : 0.0;

      for (let z = pml; z < nz - pml; z += 1) {
        const zUm = (z - zCenterIdx) * dzUm - coreCenterZUm;
        // Map 3D lateral zUm -> FDE x axis; 3D vertical yUm -> FDE y axis
        const fx = ((zUm - fdeSol.xMinUm) / Math.max(1e-4, fdeSol.xMaxUm - fdeSol.xMinUm)) * (fdeSol.nx - 1);
        if (fx < 0 || fx > fdeSol.nx - 1) continue;
        const ix0 = Math.floor(fx);
        const ix1 = Math.min(fdeSol.nx - 1, ix0 + 1);
        const tx = fx - ix0;

        for (let y = pml; y < ny - pml; y += 1) {
          const yUm = (y - yCenterIdx) * dyUm - coreCenterYUm;
          const fy = ((yUm - fdeSol.yMinUm) / Math.max(1e-4, fdeSol.yMaxUm - fdeSol.yMinUm)) * (fdeSol.ny - 1);
          if (fy < 0 || fy > fdeSol.ny - 1) continue;
          const iy0 = Math.floor(fy);
          const iy1 = Math.min(fdeSol.ny - 1, iy0 + 1);
          const ty = fy - iy0;

          const f00 = te0.field[iy0 * fdeSol.nx + ix0];
          const f10 = te0.field[iy0 * fdeSol.nx + ix1];
          const f01 = te0.field[iy1 * fdeSol.nx + ix0];
          const f11 = te0.field[iy1 * fdeSol.nx + ix1];
          const val =
            (f00 * (1 - tx) + f10 * tx) * (1 - ty) + (f01 * (1 - tx) + f11 * tx) * ty;
          modeProfile2D[z * ny + y] = Math.max(0, val);
        }
      }
    }
  }

  return {
    grid,
    courant,
    materials: mats,
    ca,
    cb,
    matE,
    sourcePol,
    da,
    db,
    nMap,
    modeProfile2D,
    srcX,
    inMonX,
    refMonX,
    outMonX,
    topMonY,
    facetX,
    isUpwardRadiator,
    fresnelN1: config.structure === 'fresnel-slab-benchmark' ? mats.nAir : undefined,
    fresnelN2: config.structure === 'fresnel-slab-benchmark' ? mats.nSi3N4 : undefined,
    sourceNEff,
    metalMode,
    metalMap,
    metalVoxelCount,
    metalMetaBuffer,
    adeCoeffsTin,
    adeCoeffsAu,
    sourceMode,
    wavelengthsNm,
    pulseParams,
  };
}

function pointInsideEmStructure(
  obj: EmStructureObject,
  xUm: number,
  yUm: number,
  zUm: number,
): boolean {
  const dx = xUm - obj.xUm;
  const dy = yUm - obj.yUm;
  const dz = zUm - obj.zUm;
  const hx = Math.max(0.02, obj.spanXUm * 0.5);
  const hy = Math.max(0.02, obj.spanYUm * 0.5);
  const hz = Math.max(0.02, obj.spanZUm * 0.5);

  if (Math.abs(dx) > hx || Math.abs(dy) > hy || Math.abs(dz) > hz) {
    return false;
  }

  switch (obj.shape) {
    case 'fiber': {
      // Cylinder oriented along X with elliptical/circular YZ cross-section
      const ny = dy / hy;
      const nz = dz / hz;
      return ny * ny + nz * nz <= 1.0;
    }
    case 'ring': {
      // Annular ring in the XZ plane with outer radius = min(hx, hz) and track width ~ 25% of radius
      const rOuter = Math.min(hx, hz);
      const rInner = Math.max(0.1, rOuter * 0.72);
      const r = Math.hypot(dx, dz);
      return r >= rInner && r <= rOuter;
    }
    case 'taper': {
      // Linear lateral taper along +X from 100% spanZ at xMin down to 35% spanZ at xMax
      const u = (dx + hx) / Math.max(1e-4, 2 * hx);
      const localHz = hz * (1.0 - 0.65 * u);
      return Math.abs(dz) <= localHz;
    }
    case 'grating': {
      // Base slab (lower 45% of Y) + 50% duty-cycle teeth in upper 55% of Y
      if (dy <= -hy + 0.45 * (2 * hy)) return true;
      const period = Math.max(0.4, Math.min(1.2, obj.spanXUm / 8));
      const phase = (((dx + hx) % period) + period) % period;
      return phase < period * 0.5;
    }
    case 'rect':
    case 'waveguide':
    case 'electrode':
    case 'etch':
    default:
      return true;
  }
}

/**
 * Voxelizes a composable Lumerical-style `EmSceneObject[]` CAD scene directly into
 * a ready-to-run `Fdtd3dBuiltGeometry` (with meshOrder precedence, full 3D diagonal
 * anisotropy in `matE`, sparse ADE TiN/Au electrodes, 6-face BC bitfield, and mapped
 * source/monitor planes).
 */
export function buildFdtd3dGeometryFromEmScene(
  objects: EmSceneObject[],
  config: FdtdLabConfig,
  grid: Fdtd3dGridSpec,
  materialStack?: ChipMaterialStack,
): Fdtd3dBuiltGeometry {
  const { nx, ny, nz, dxUm, dyUm, dzUm, pmlCells } = grid;
  const totalCells = nx * ny * nz;
  const courant = compute3dCourantStep(dxUm, dyUm, dzUm);
  const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));

  const solverObj = objects.find(
    (o): o is EmSolverRegionObject => o.kind === 'solver-region' && o.enabled,
  );
  const sourceObj = objects.find(
    (o): o is EmSourceObject => o.kind === 'source' && o.enabled,
  );
  const monitors = objects.filter(
    (o): o is EmMonitorObject => o.kind === 'monitor' && o.enabled,
  );
  // Lumerical convention: lower meshOrder first, higher meshOrder overwrites
  const structures = objects
    .filter((o): o is EmStructureObject => o.kind === 'structure' && o.enabled)
    .sort((a, b) => a.meshOrder - b.meshOrder);

  const bcBitfield = solverObj
    ? encodeFaceBcBitfield([
        emBcToCode(solverObj.bcXMin),
        emBcToCode(solverObj.bcXMax),
        emBcToCode(solverObj.bcYMin),
        emBcToCode(solverObj.bcYMax),
        emBcToCode(solverObj.bcZMin),
        emBcToCode(solverObj.bcZMax),
      ])
    : 0;

  const xMin = solverObj ? solverObj.xUm - solverObj.spanXUm * 0.5 : -nx * dxUm * 0.5;
  const xMax = solverObj ? solverObj.xUm + solverObj.spanXUm * 0.5 : nx * dxUm * 0.5;
  const yMin = solverObj ? solverObj.yUm - solverObj.spanYUm * 0.5 : -ny * dyUm * 0.5;
  const yMax = solverObj ? solverObj.yUm + solverObj.spanYUm * 0.5 : ny * dyUm * 0.5;
  const zMin = solverObj ? solverObj.zUm - solverObj.spanZUm * 0.5 : -nz * dzUm * 0.5;
  const zMax = solverObj ? solverObj.zUm + solverObj.spanZUm * 0.5 : nz * dzUm * 0.5;

  const spanX = Math.max(0.5, xMax - xMin);
  const spanY = Math.max(0.5, yMax - yMin);
  const spanZ = Math.max(0.5, zMax - zMin);

  const sell = sellmeierMaterials(config.wavelengthNm);
  const pol = sourceObj?.polarization ?? materialStack?.polarization ?? 'TE';
  const sourcePol: 0 | 1 = pol === 'TM' ? 1 : 0;
  const mats = {
    nSi3N4: materialStack
      ? evaluateLayerScalarForPolarization(materialStack.core, config.wavelengthNm, pol)
      : sell.nSi3N4,
    nSiO2: materialStack
      ? evaluateLayerScalarForPolarization(materialStack.box, config.wavelengthNm, pol)
      : sell.nSiO2,
    nSi: materialStack
      ? evaluateLayerScalarForPolarization(materialStack.substrate, config.wavelengthNm, pol)
      : sell.nSi,
    nTflnE: materialStack
      ? evaluateLayerScalarForPolarization(materialStack.eoFilm, config.wavelengthNm, pol)
      : sell.nTflnE,
    nAir: 1.0,
  };

  // Pre-evaluate refractive index tensor & metal ID for each structure
  const structMeta = structures.map((st) => {
    if (st.shape === 'etch') {
      return { st, nx: 1.0, ny: 1.0, nz: 1.0, metalId: MAT_ID_DIELECTRIC as DispersiveMaterialId };
    }
    if (st.shape === 'electrode') {
      const low = (st.materialId + ' ' + st.name).toLowerCase();
      const metalId: DispersiveMaterialId = low.includes('tin') ? MAT_ID_TIN : MAT_ID_AU;
      return { st, nx: mats.nSiO2, ny: mats.nSiO2, nz: mats.nSiO2, metalId };
    }
    if (st.customN !== undefined && Number.isFinite(st.customN) && st.customN >= 1.0) {
      return { st, nx: st.customN, ny: st.customN, nz: st.customN, metalId: MAT_ID_DIELECTRIC as DispersiveMaterialId };
    }
    const spec = getMaterialById(st.materialId);
    if (spec) {
      const ev = spec.evalIndex(config.wavelengthNm, st.crystalCut ?? 'x-cut');
      return {
        st,
        nx: Math.max(1.0, ev.nx),
        ny: Math.max(1.0, ev.ny),
        nz: Math.max(1.0, ev.nz),
        metalId: MAT_ID_DIELECTRIC as DispersiveMaterialId,
      };
    }
    return { st, nx: mats.nSi3N4, ny: mats.nSi3N4, nz: mats.nSi3N4, metalId: MAT_ID_DIELECTRIC as DispersiveMaterialId };
  });

  const ca = new Float32Array(totalCells);
  const cb = new Float32Array(totalCells);
  const matE = new Float32Array(totalCells * 4);
  const da = new Float32Array(totalCells);
  const db = new Float32Array(totalCells);
  const nMap = new Float32Array(totalCells);
  const metalMap = new Uint8Array(totalCells);

  const adeCoeffsTin = computeAdeCoefficients(DISPERSIVE_METALS.tin, courant.dtSec, 1.0, mats.nSiO2 * mats.nSiO2);
  const adeCoeffsAu = computeAdeCoefficients(DISPERSIVE_METALS.au, courant.dtSec, 1.0, mats.nSiO2 * mats.nSiO2);

  const metalIdxList: number[] = [];
  const metalIdList: number[] = [];
  const metalFillList: number[] = [];
  let hasTin = false;
  let hasAu = false;

  for (let z = 0; z < nz; z += 1) {
    const zUm = zMin + ((z + 0.5) / nz) * spanZ;
    const zOff = z * ny * nx;
    const inIntZ = z >= pml && z < nz - pml;
    for (let y = 0; y < ny; y += 1) {
      const yUm = yMin + ((y + 0.5) / ny) * spanY;
      const rowOff = zOff + y * nx;
      const inIntYZ = inIntZ && y >= pml && y < ny - pml;
      for (let x = 0; x < nx; x += 1) {
        const xUm = xMin + ((x + 0.5) / nx) * spanX;
        const idx = rowOff + x;
        let nxVal = 1.0;
        let nyVal = 1.0;
        let nzVal = 1.0;
        let matId: DispersiveMaterialId = MAT_ID_DIELECTRIC;

        for (let s = 0; s < structMeta.length; s += 1) {
          const item = structMeta[s];
          if (pointInsideEmStructure(item.st, xUm, yUm, zUm)) {
            nxVal = item.nx;
            nyVal = item.ny;
            nzVal = item.nz;
            matId = item.metalId;
          }
        }

        const mOff = idx * 4;
        const inInterior = inIntYZ && x >= pml && x < nx - pml;
        if (matId !== MAT_ID_DIELECTRIC && inInterior) {
          const ade = matId === MAT_ID_AU ? adeCoeffsAu : adeCoeffsTin;
          if (matId === MAT_ID_AU) hasAu = true;
          else hasTin = true;
          nMap[idx] = Math.sqrt(Math.max(1.0, ade.epsInf));
          ca[idx] = ade.ca;
          cb[idx] = ade.cb;
          matE[mOff + 0] = ade.cb;
          matE[mOff + 1] = ade.cb;
          matE[mOff + 2] = ade.cb;
          matE[mOff + 3] = ade.ca;
          metalMap[idx] = matId;
          metalIdxList.push(idx);
          metalIdList.push(matId);
          metalFillList.push(1.0);
        } else {
          const nScalar = pol === 'TM' ? nyVal : nzVal;
          const epsScalar = Math.max(1.0, nScalar * nScalar);
          nMap[idx] = nScalar;
          ca[idx] = 1.0;
          cb[idx] = 1.0 / epsScalar;
          matE[mOff + 0] = 1.0 / Math.max(1.0, nxVal * nxVal);
          matE[mOff + 1] = 1.0 / Math.max(1.0, nyVal * nyVal);
          matE[mOff + 2] = 1.0 / Math.max(1.0, nzVal * nzVal);
          matE[mOff + 3] = 1.0;
        }
        da[idx] = 1.0;
        db[idx] = 1.0;
      }
    }
  }

  const metalMode: DispersiveMetalKind =
    hasTin && hasAu ? 'tin-and-au' : hasAu ? 'au-electrodes' : hasTin ? 'tin-heater' : 'none';

  const metalVoxelCount = metalIdxList.length;
  const metaSlots = Math.max(1, metalVoxelCount);
  const metalMetaBuffer = new ArrayBuffer(metaSlots * 16);
  const metaU32 = new Uint32Array(metalMetaBuffer);
  const metaF32 = new Float32Array(metalMetaBuffer);
  for (let m = 0; m < metalVoxelCount; m += 1) {
    const o = m * 4;
    metaU32[o + 0] = metalIdxList[m];
    metaU32[o + 1] = metalIdList[m];
    metaF32[o + 2] = metalFillList[m];
    metaU32[o + 3] = 0;
  }

  const clampInt = (v: number, lo: number, hi: number) => Math.max(lo, Math.min(hi, Math.round(v)));
  const xUmToIdx = (xUm: number) => clampInt(((xUm - xMin) / spanX) * (nx - 1), pml + 2, nx - pml - 3);
  const yUmToIdx = (yUm: number) => clampInt(((yUm - yMin) / spanY) * (ny - 1), pml + 2, ny - pml - 3);

  const srcX = sourceObj ? xUmToIdx(sourceObj.xUm) : pml + 6;
  const refMonObj = monitors.find((m) => m.name.toLowerCase().includes('refl') || m.xUm < (sourceObj?.xUm ?? 0));
  const transMonObj = monitors.find((m) => m.name.toLowerCase().includes('trans') || (m.normalAxis === 'x' && m.xUm > (sourceObj?.xUm ?? 0)));
  const topMonObj = monitors.find((m) => m.normalAxis === 'y' || m.monitorKind === 'far-field');

  const refMonX = refMonObj ? xUmToIdx(refMonObj.xUm) : Math.max(pml + 2, srcX - 3);
  const inMonX = Math.min(nx - pml - 6, srcX + 4);
  const outMonX = transMonObj ? xUmToIdx(transMonObj.xUm) : nx - pml - 6;
  const topMonY = topMonObj ? yUmToIdx(topMonObj.yUm) : ny - pml - 6;
  const facetX = Math.floor((srcX + outMonX) * 0.5);
  const isUpwardRadiator = Boolean(topMonObj && topMonObj.normalAxis === 'y');

  // Gaussian transverse source profile centered on sourceObj (yUm, zUm)
  const modeProfile2D = new Float32Array(ny * nz);
  const srcYUm = sourceObj?.yUm ?? 0;
  const srcZUm = sourceObj?.zUm ?? 0;
  const wyUm = Math.max(0.25, (sourceObj?.spanYUm ?? 1.2) * 0.28);
  const wzUm = Math.max(0.25, (sourceObj?.spanZUm ?? 1.2) * 0.28);
  for (let z = pml; z < nz - pml; z += 1) {
    const zUm = zMin + ((z + 0.5) / nz) * spanZ;
    const dz = (zUm - srcZUm) / wzUm;
    for (let y = pml; y < ny - pml; y += 1) {
      const yUm = yMin + ((y + 0.5) / ny) * spanY;
      const dy = (yUm - srcYUm) / wyUm;
      modeProfile2D[z * ny + y] = Math.exp(-(dy * dy + dz * dz));
    }
  }

  const sourceMode: FdtdSourceMode = config.sourceMode ?? 'cw';
  const bbMinNm = sourceObj?.wavelengthStartNm ?? config.broadbandMinNm ?? 1520;
  const bbMaxNm = sourceObj?.wavelengthStopNm ?? config.broadbandMaxNm ?? 1580;
  const bbCount = Math.max(3, Math.min(31, Math.round(config.broadbandFreqCount ?? 13)));
  const wavelengthsNm =
    sourceMode === 'broadband-pulse'
      ? buildCbandWavelengths(bbMinNm, bbMaxNm, bbCount)
      : [config.wavelengthNm];
  const pulseParams = designBroadbandCbandPulse(courant.dtSec, bbMinNm, bbMaxNm);

  return {
    grid,
    courant,
    materials: mats,
    ca,
    cb,
    matE,
    sourcePol,
    da,
    db,
    nMap,
    modeProfile2D,
    srcX,
    inMonX,
    refMonX,
    outMonX,
    topMonY,
    facetX,
    isUpwardRadiator,
    sourceNEff: mats.nSi3N4,
    metalMode,
    metalMap,
    metalVoxelCount,
    metalMetaBuffer,
    adeCoeffsTin,
    adeCoeffsAu,
    sourceMode,
    wavelengthsNm,
    bcBitfield,
    customSceneLabel: solverObj ? `EM CAD: ${solverObj.name} (${structures.length} structs)` : `EM CAD (${structures.length} structs)`,
    pulseParams,
  };
}

/**
 * Extracts a 2D refractive index cross-section slice from the 3D nMap array
 * to overlay crisp dielectric contours on the live GPU wavefield slice.
 */
export function extract2dRefractiveSlice(
  nMap: Float32Array,
  nx: number,
  ny: number,
  nz: number,
  axis: FdtdSliceAxis,
  sliceIndex: number,
): { width: number; height: number; data: Float32Array } {
  if (axis === 'xy') {
    const z = Math.max(0, Math.min(nz - 1, sliceIndex));
    const out = new Float32Array(nx * ny);
    const offset = z * nx * ny;
    out.set(nMap.subarray(offset, offset + nx * ny));
    return { width: nx, height: ny, data: out };
  }
  if (axis === 'xz') {
    const y = Math.max(0, Math.min(ny - 1, sliceIndex));
    const out = new Float32Array(nx * nz);
    for (let z = 0; z < nz; z += 1) {
      const srcRow = (z * ny + y) * nx;
      out.set(nMap.subarray(srcRow, srcRow + nx), z * nx);
    }
    return { width: nx, height: nz, data: out };
  }
  // 'yz'
  const x = Math.max(0, Math.min(nx - 1, sliceIndex));
  const out = new Float32Array(ny * nz);
  for (let z = 0; z < nz; z += 1) {
    const zOff = z * ny * nx;
    for (let y = 0; y < ny; y += 1) {
      out[z * ny + y] = nMap[zOff + y * nx + x];
    }
  }
  return { width: ny, height: nz, data: out };
}

/**
 * Extracts a 2D metallic material ID cross-section slice (0 = dielectric, 1 = TiN, 2 = Au)
 * from the 3D metalMap array for crisp TiN/Au overlays on live 2D slices.
 */
export function extract2dMetalSlice(
  metalMap: Uint8Array,
  nx: number,
  ny: number,
  nz: number,
  axis: FdtdSliceAxis,
  sliceIndex: number,
): { width: number; height: number; data: Uint8Array } {
  if (axis === 'xy') {
    const z = Math.max(0, Math.min(nz - 1, sliceIndex));
    const out = new Uint8Array(nx * ny);
    const offset = z * nx * ny;
    out.set(metalMap.subarray(offset, offset + nx * ny));
    return { width: nx, height: ny, data: out };
  }
  if (axis === 'xz') {
    const y = Math.max(0, Math.min(ny - 1, sliceIndex));
    const out = new Uint8Array(nx * nz);
    for (let z = 0; z < nz; z += 1) {
      const srcRow = (z * ny + y) * nx;
      out.set(metalMap.subarray(srcRow, srcRow + nx), z * nx);
    }
    return { width: nx, height: nz, data: out };
  }
  const x = Math.max(0, Math.min(nx - 1, sliceIndex));
  const out = new Uint8Array(ny * nz);
  for (let z = 0; z < nz; z += 1) {
    const zOff = z * ny * nx;
    for (let y = 0; y < ny; y += 1) {
      out[z * ny + y] = metalMap[zOff + y * nx + x];
    }
  }
  return { width: ny, height: nz, data: out };
}

/**
 * Computes full 3D Near-to-Far-Field (NTFF) 2D angular radiation pattern E_elem(theta_AZ, theta_EL)
 * over [-50°, +50°] × [-40°, +40°], 121-pt 1D azimuth cut [-60°, +60°], Poynting flux T / |S11|,
 * multi-wavelength C-band broadband DFT spectra, and Fresnel Slab Benchmark metrics.
 */
export function compute3dNtffAndMetrics(params: {
  config: FdtdLabConfig;
  geom: Fdtd3dBuiltGeometry;
  dftIn: Float32Array;
  dftRef: Float32Array;
  dftOut: Float32Array;
  dftTop: Float32Array;
  dftSamples: number;
  steps: number;
  selectedFreqIndex?: number;
  stabilityEnergy?: number;
  diverged?: boolean;
}): FdtdNtffResult {
  const { config, geom, dftIn, dftRef, dftOut, dftTop, dftSamples, steps } = params;
  const { nx, ny, nz, dxUm, dyUm, dzUm, pmlCells } = geom.grid;
  const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
  const norm = Math.max(1, dftSamples);

  const wavelengthsNm = geom.wavelengthsNm.length > 0 ? geom.wavelengthsNm : [config.wavelengthNm];
  const freqCount = wavelengthsNm.length;
  const centerBinIdx = Math.floor(freqCount / 2);
  const activeBinIdx = Math.max(
    0,
    Math.min(freqCount - 1, params.selectedFreqIndex ?? centerBinIdx),
  );
  const xPlaneStride = ny * nz * 8;
  const topPlaneStride = nx * nz * 8;
  const eta1Inv = geom.sourceNEff;

  // Helper to evaluate Poynting flux T, reflection R, absorption A for frequency bin `f`
  const evaluateBinFlux = (f: number) => {
    const lamNm = wavelengthsNm[f];
    const lamUm = Math.max(0.5, lamNm * 0.001);
    const omegaDt = (2 * Math.PI * geom.courant.c0DtUm) / lamUm;
    const cosHalf = Math.cos(0.5 * omegaDt);
    const sinHalf = Math.sin(0.5 * omegaDt);
    const xBase = f * xPlaneStride;
    const topBase = f * topPlaneStride;

    let pInFwd = 0;
    let pInBack = 0;
    let pOutFwd = 0;
    let pUpperOut = 0;
    let pLowerOut = 0;

    for (let z = pml; z < nz - pml; z += 1) {
      for (let y = pml; y < ny - pml; y += 1) {
        const b = xBase + (z * ny + y) * 8;
        const eyIr = dftIn[b] / norm;
        const eyIi = dftIn[b + 1] / norm;
        const ezIr = dftIn[b + 2] / norm;
        const ezIi = dftIn[b + 3] / norm;
        const rawHyIr = dftIn[b + 4] / norm;
        const rawHyIi = dftIn[b + 5] / norm;
        const rawHzIr = dftIn[b + 6] / norm;
        const rawHzIi = dftIn[b + 7] / norm;
        const hyIr = rawHyIr * cosHalf - rawHyIi * sinHalf;
        const hyIi = rawHyIr * sinHalf + rawHyIi * cosHalf;
        const hzIr = rawHzIr * cosHalf - rawHzIi * sinHalf;
        const hzIi = rawHzIr * sinHalf + rawHzIi * cosHalf;

        const sxIn = 0.5 * (eyIr * hzIr + eyIi * hzIi - (ezIr * hyIr + ezIi * hyIi));
        pInFwd += Math.max(0, sxIn);

        const invN = 1 / Math.max(1.0, eta1Inv);
        const aPlusRe = 0.5 * (ezIr - hyIr * invN);
        const aPlusIm = 0.5 * (ezIi - hyIi * invN);
        const aMinusRe = 0.5 * (ezIr + hyIr * invN);
        const aMinusIm = 0.5 * (ezIi + hyIi * invN);
        pInBack += aMinusRe * aMinusRe + aMinusIm * aMinusIm;
        if (config.structure === 'fresnel-slab-benchmark') {
          pInFwd += (aPlusRe * aPlusRe + aPlusIm * aPlusIm) * 0.5 - Math.max(0, sxIn);
        }

        const eyOr = dftOut[b] / norm;
        const eyOi = dftOut[b + 1] / norm;
        const ezOr = dftOut[b + 2] / norm;
        const ezOi = dftOut[b + 3] / norm;
        const rawHyOr = dftOut[b + 4] / norm;
        const rawHyOi = dftOut[b + 5] / norm;
        const rawHzOr = dftOut[b + 6] / norm;
        const rawHzOi = dftOut[b + 7] / norm;
        const hyOr = rawHyOr * cosHalf - rawHyOi * sinHalf;
        const hyOi = rawHyOr * sinHalf + rawHyOi * cosHalf;
        const hzOr = rawHzOr * cosHalf - rawHzOi * sinHalf;
        const hzOi = rawHzOr * sinHalf + rawHzOi * cosHalf;

        const sxOut = 0.5 * (eyOr * hzOr + eyOi * hzOi - (ezOr * hyOr + ezOi * hyOi));
        const posOut = Math.max(0, sxOut);
        pOutFwd += posOut;

        const yUm = (y - (ny - 1) * 0.5) * dyUm;
        if (yUm >= 0) pUpperOut += posOut;
        else pLowerOut += posOut;
      }
    }

    if (geom.isUpwardRadiator) {
      let pTop = 0;
      for (let z = pml; z < nz - pml; z += 1) {
        for (let x = pml; x < nx - pml; x += 1) {
          const b = topBase + (z * nx + x) * 8;
          const exr = dftTop[b] / norm;
          const exi = dftTop[b + 1] / norm;
          const ezr = dftTop[b + 2] / norm;
          const ezi = dftTop[b + 3] / norm;
          const hxr = dftTop[b + 4] / norm;
          const hxi = dftTop[b + 5] / norm;
          const hzr = dftTop[b + 6] / norm;
          const hzi = dftTop[b + 7] / norm;
          const syTop = 0.5 * (ezr * hxr + ezi * hxi - (exr * hzr + exi * hzi));
          pTop += Math.max(0, syTop);
        }
      }
      pOutFwd = pTop;
    }

    const safeIn = Math.max(1e-12, pInFwd);
    const transmissionFrac = Math.min(0.995, Math.max(0.002, pOutFwd / safeIn));
    const rawRefFrac = pInBack / Math.max(1e-12, pInFwd * 2);
    const reflectionFrac = Math.min(0.985, Math.max(1e-5, rawRefFrac));
    const returnLossDb = -10 * Math.log10(reflectionFrac);
    const absorptionFrac = Math.max(0, Math.min(0.995, 1 - transmissionFrac - reflectionFrac));
    const insertionLossDb = -10 * Math.log10(Math.max(1e-4, transmissionFrac));
    return {
      lamNm,
      lamUm,
      transmissionFrac,
      reflectionFrac,
      returnLossDb,
      absorptionFrac,
      insertionLossDb,
      pUpperOut,
      pLowerOut,
    };
  };

  // Suppress unused warning on dftRef
  let refEnergyFallback = 0;
  for (let i = 0; i < Math.min(dftRef.length, xPlaneStride); i += 8) {
    const er = dftRef[i + 2] / norm;
    const ei = dftRef[i + 3] / norm;
    refEnergyFallback += er * er + ei * ei;
  }
  void refEnergyFallback;

  const activeFlux = evaluateBinFlux(activeBinIdx);
  const {
    transmissionFrac,
    reflectionFrac,
    returnLossDb,
    absorptionFrac,
    pUpperOut,
    pLowerOut,
  } = activeFlux;

  const lamUm = activeFlux.lamUm;
  const k0 = (2 * Math.PI) / lamUm;
  const activeXBase = activeBinIdx * xPlaneStride;
  const activeTopBase = activeBinIdx * topPlaneStride;

  // 2. Full 2D Angular NTFF Element Pattern E_elem(theta_AZ, theta_EL) over [-50°, +50°] × [-40°, +40°]
  const azCount = 41;
  const elCount = 33;
  const azAnglesDeg: number[] = [];
  const elAnglesDeg: number[] = [];
  for (let ia = 0; ia < azCount; ia += 1) azAnglesDeg.push(-50 + (ia * 100) / (azCount - 1));
  for (let ie = 0; ie < elCount; ie += 1) elAnglesDeg.push(-40 + (ie * 80) / (elCount - 1));

  const pattern2D = new Float32Array(azCount * elCount);
  const yMid = (ny - 1) * 0.5;
  const zMid = (nz - 1) * 0.5;
  const xMid = (nx - 1) * 0.5;

  const stride1 = Math.max(1, Math.floor((ny - 2 * pml) / 48));
  const stride2 = Math.max(1, Math.floor((nz - 2 * pml) / 48));
  const strideX = Math.max(1, Math.floor((nx - 2 * pml) / 48));

  let max2D = 1e-15;
  for (let ie = 0; ie < elCount; ie += 1) {
    const thEl = (elAnglesDeg[ie] * Math.PI) / 180;
    const sinEl = Math.sin(thEl);
    const cosEl = Math.max(0, Math.cos(thEl));
    for (let ia = 0; ia < azCount; ia += 1) {
      const thAz = (azAnglesDeg[ia] * Math.PI) / 180;
      const sinAz = Math.sin(thAz);
      const cosAz = Math.max(0, Math.cos(thAz));

      let sumEzRe = 0;
      let sumEzIm = 0;
      let sumEyRe = 0;
      let sumEyIm = 0;

      if (geom.isUpwardRadiator) {
        for (let z = pml + 1; z < nz - pml - 1; z += stride2) {
          const zUm = (z - zMid) * dzUm;
          for (let x = pml + 1; x < nx - pml - 1; x += strideX) {
            const xUm = (x - xMid) * dxUm;
            const ph = -k0 * (zUm * sinAz + xUm * sinEl);
            const c = Math.cos(ph);
            const s = Math.sin(ph);
            const b = activeTopBase + (z * nx + x) * 8;
            const exr = dftTop[b] / norm;
            const exi = dftTop[b + 1] / norm;
            const ezr = dftTop[b + 2] / norm;
            const ezi = dftTop[b + 3] / norm;
            sumEyRe += exr * c - exi * s;
            sumEyIm += exr * s + exi * c;
            sumEzRe += ezr * c - ezi * s;
            sumEzIm += ezr * s + ezi * c;
          }
        }
      } else {
        for (let z = pml + 1; z < nz - pml - 1; z += stride2) {
          const zUm = (z - zMid) * dzUm;
          for (let y = pml + 1; y < ny - pml - 1; y += stride1) {
            const yUm = (y - yMid) * dyUm;
            const ph = -k0 * (zUm * sinAz + yUm * sinEl);
            const c = Math.cos(ph);
            const s = Math.sin(ph);
            const b = activeXBase + (z * ny + y) * 8;
            const eyr = dftOut[b] / norm;
            const eyi = dftOut[b + 1] / norm;
            const ezr = dftOut[b + 2] / norm;
            const ezi = dftOut[b + 3] / norm;
            sumEyRe += eyr * c - eyi * s;
            sumEyIm += eyr * s + eyi * c;
            sumEzRe += ezr * c - ezi * s;
            sumEzIm += ezr * s + ezi * c;
          }
        }
      }

      const obliquity = cosAz * cosAz * cosEl * cosEl;
      const pwr =
        obliquity *
        (sumEzRe * sumEzRe + sumEzIm * sumEzIm + sumEyRe * sumEyRe + sumEyIm * sumEyIm);
      pattern2D[ie * azCount + ia] = pwr;
      if (pwr > max2D) max2D = pwr;
    }
  }

  for (let i = 0; i < pattern2D.length; i += 1) {
    pattern2D[i] /= max2D;
  }

  const computeBw = (arr: number[], degs: number[], pIdx: number): number => {
    let l = degs[0];
    for (let i = pIdx; i >= 0; i -= 1) {
      if (arr[i] <= 0.5) {
        l = degs[i];
        break;
      }
    }
    let r = degs[degs.length - 1];
    for (let i = pIdx; i < arr.length; i += 1) {
      if (arr[i] <= 0.5) {
        r = degs[i];
        break;
      }
    }
    return Math.max(4, r - l);
  };

  // Helper for 1D principal cut at any frequency bin
  const compute1dCut = (f: number) => {
    const lamF = Math.max(0.5, wavelengthsNm[f] * 0.001);
    const kF = (2 * Math.PI) / lamF;
    const xB = f * xPlaneStride;
    const tB = f * topPlaneStride;
    const degs: number[] = [];
    const raw: number[] = [];
    const sincArr: number[] = [];
    const ratio = config.emitterWidthUm / lamF;
    let mx = 1e-15;

    for (let deg = -60; deg <= 60; deg += 1) {
      degs.push(deg);
      const th = (deg * Math.PI) / 180;
      const sinTh = Math.sin(th);
      const cosTh = Math.max(0, Math.cos(th));

      let sumRe = 0;
      let sumIm = 0;
      if (geom.isUpwardRadiator) {
        const zCenter = Math.floor(nz / 2);
        for (let x = pml + 1; x < nx - pml - 1; x += 1) {
          const xUm = (x - xMid) * dxUm;
          const ph = -kF * xUm * sinTh;
          const c = Math.cos(ph);
          const s = Math.sin(ph);
          const b = tB + (zCenter * nx + x) * 8;
          const ezr = dftTop[b + 2] / norm;
          const ezi = dftTop[b + 3] / norm;
          sumRe += ezr * c - ezi * s;
          sumIm += ezr * s + ezi * c;
        }
      } else {
        const yCenter = Math.floor(ny / 2);
        for (let z = pml + 1; z < nz - pml - 1; z += 1) {
          const zUm = (z - zMid) * dzUm;
          const ph = -kF * zUm * sinTh;
          const c = Math.cos(ph);
          const s = Math.sin(ph);
          const b = xB + (z * ny + yCenter) * 8;
          const ezr = dftOut[b + 2] / norm;
          const ezi = dftOut[b + 3] / norm;
          sumRe += ezr * c - ezi * s;
          sumIm += ezr * s + ezi * c;
        }
      }

      const pwr = cosTh * cosTh * (sumRe * sumRe + sumIm * sumIm);
      raw.push(pwr);
      if (pwr > mx) mx = pwr;

      const px = Math.PI * ratio * sinTh;
      const sinc = Math.abs(px) < 1e-5 ? 1 : Math.sin(px) / px;
      sincArr.push(cosTh * cosTh * sinc * sinc);
    }

    const pat = raw.map((v) => v / mx);
    let pkIdx = 60;
    for (let i = 0; i < pat.length; i += 1) {
      if (pat[i] > pat[pkIdx]) pkIdx = i;
    }
    return {
      anglesDeg: degs,
      fdtdPattern: pat,
      analyticSincPattern: sincArr,
      peakAngleDeg: degs[pkIdx],
      beamwidth3dBDeg: computeBw(pat, degs, pkIdx),
    };
  };

  const active1D = compute1dCut(activeBinIdx);
  const { anglesDeg, fdtdPattern, analyticSincPattern, peakAngleDeg, beamwidth3dBDeg } = active1D;

  // Extract Az & El 3-dB beamwidths from 2D pattern
  const elMidIdx = Math.floor(elCount / 2);
  const azMidIdx = Math.floor(azCount / 2);
  const azCut: number[] = [];
  for (let ia = 0; ia < azCount; ia += 1) azCut.push(pattern2D[elMidIdx * azCount + ia]);
  const elCut: number[] = [];
  for (let ie = 0; ie < elCount; ie += 1) elCut.push(pattern2D[ie * azCount + azMidIdx]);
  const azPeakI = azCut.reduce((bi, v, i) => (v > azCut[bi] ? i : bi), azMidIdx);
  const elPeakI = elCut.reduce((bi, v, i) => (v > elCut[bi] ? i : bi), elMidIdx);
  const beamwidthAz3dBDeg = computeBw(azCut, azAnglesDeg, azPeakI);
  const beamwidthEl3dBDeg = computeBw(elCut, elAnglesDeg, elPeakI);

  const ntff2D: FdtdNtff2DData = {
    azAnglesDeg,
    elAnglesDeg,
    pattern2D,
    beamwidthAz3dBDeg,
    beamwidthEl3dBDeg,
  };

  // Multi-wavelength C-band broadband spectrum assembly
  let broadbandSpectrum: FdtdBroadbandSpectrum | undefined;
  if (freqCount > 1) {
    const points: FdtdSpectrumPoint[] = [];
    let peakT = -1;
    let peakLam = wavelengthsNm[centerBinIdx];
    let sumIl = 0;
    let sumAbs = 0;

    for (let f = 0; f < freqCount; f += 1) {
      const fl = f === activeBinIdx ? activeFlux : evaluateBinFlux(f);
      const cut = f === activeBinIdx ? active1D : compute1dCut(f);
      const pt: FdtdSpectrumPoint = {
        wavelengthNm: fl.lamNm,
        transmissionFrac: fl.transmissionFrac,
        transmissionDb: 10 * Math.log10(Math.max(1e-4, fl.transmissionFrac)),
        reflectionFrac: fl.reflectionFrac,
        returnLossDb: fl.returnLossDb,
        absorptionFrac: fl.absorptionFrac,
        insertionLossDb: fl.insertionLossDb,
        peakAngleDeg: cut.peakAngleDeg,
        beamwidth3dBDeg: cut.beamwidth3dBDeg,
      };
      points.push(pt);
      if (pt.transmissionFrac > peakT) {
        peakT = pt.transmissionFrac;
        peakLam = pt.wavelengthNm;
      }
      sumIl += pt.insertionLossDb;
      sumAbs += pt.absorptionFrac;
    }

    const halfPeak = peakT * 0.5;
    let leftNm: number | null = null;
    let rightNm: number | null = null;
    for (let i = 0; i < points.length; i += 1) {
      if (points[i].transmissionFrac >= halfPeak) {
        if (leftNm === null) leftNm = points[i].wavelengthNm;
        rightNm = points[i].wavelengthNm;
      }
    }
    const bandwidth3dBNm =
      leftNm !== null && rightNm !== null && rightNm > leftNm
        ? Number((rightNm - leftNm).toFixed(1))
        : null;

    const centerLam = wavelengthsNm[centerBinIdx];
    const xLenMm = (nx * dxUm * 0.5) / 1000;
    let metalOptics: FdtdBroadbandSpectrum['metalOptics'];
    if (geom.metalMode !== 'none') {
      const tinOpt =
        geom.metalMode === 'tin-heater' || geom.metalMode === 'tin-and-au'
          ? evaluateDrudeLorentz(DISPERSIVE_METALS.tin, centerLam)
          : undefined;
      const auOpt =
        geom.metalMode === 'au-electrodes' || geom.metalMode === 'tin-and-au'
          ? evaluateDrudeLorentz(DISPERSIVE_METALS.au, centerLam)
          : undefined;
      const meanT = Math.max(0.01, 1 - sumAbs / freqCount);
      const metalLossDbPerMm = (-10 * Math.log10(meanT)) / Math.max(1e-4, xLenMm);
      metalOptics = {
        material: geom.metalMode,
        tin: tinOpt
          ? {
              n: tinOpt.n,
              k: tinOpt.k,
              epsReal: tinOpt.epsReal,
              epsImag: tinOpt.epsImag,
              skinDepthNm: tinOpt.skinDepthNm,
            }
          : undefined,
        au: auOpt
          ? {
              n: auOpt.n,
              k: auOpt.k,
              epsReal: auOpt.epsReal,
              epsImag: auOpt.epsImag,
              skinDepthNm: auOpt.skinDepthNm,
            }
          : undefined,
        metalLossDbPerMm,
      };
    }

    broadbandSpectrum = {
      wavelengthsNm: [...wavelengthsNm],
      points,
      centerWavelengthNm: centerLam,
      bandwidth3dBNm,
      peakTransmissionFrac: peakT,
      peakWavelengthNm: peakLam,
      meanInsertionLossDb: sumIl / freqCount,
      meanAbsorptionFrac: sumAbs / freqCount,
      metalOptics,
    };
  }

  // Optional Fresnel Slab Benchmark analytical vs simulated comparison
  let fresnelBenchmark: FdtdNtffResult['fresnelBenchmark'];
  if (config.structure === 'fresnel-slab-benchmark' && geom.fresnelN1 && geom.fresnelN2) {
    const n1 = geom.fresnelN1;
    let n2 = geom.fresnelN2;
    let analyticalR = Math.pow((n1 - n2) / (n1 + n2), 2);
    if (geom.metalMode !== 'none') {
      const mOpt = evaluateDrudeLorentz(
        geom.metalMode === 'au-electrodes' ? DISPERSIVE_METALS.au : DISPERSIVE_METALS.tin,
        activeFlux.lamNm,
      );
      n2 = mOpt.n;
      analyticalR = mOpt.normalReflectanceAir;
    }
    const analyticalT = Math.max(0, 1 - analyticalR);
    const simulatedR = reflectionFrac;
    const simulatedT = Math.min(0.995, Math.max(0.002, 1 - simulatedR));
    const relativeErrorPct =
      analyticalR > 1e-6 ? (Math.abs(simulatedR - analyticalR) / analyticalR) * 100 : 0;
    fresnelBenchmark = {
      n1,
      n2,
      analyticalR,
      simulatedR,
      relativeErrorPct,
      analyticalT,
      simulatedT,
    };
  }

  let interlayerCrosstalkDb: number | undefined;
  if (
    config.structure === 'bilevel-endfire-facet' ||
    config.structure === 'vertical-interlayer-coupler'
  ) {
    const totalSplit = Math.max(1e-12, pUpperOut + pLowerOut);
    const minorFrac =
      config.structure === 'bilevel-endfire-facet'
        ? pLowerOut / totalSplit
        : pUpperOut / totalSplit;
    interlayerCrosstalkDb = 10 * Math.log10(Math.max(1e-5, minorFrac));
  }

  return {
    anglesDeg,
    fdtdPattern,
    analyticSincPattern,
    beamwidth3dBDeg,
    peakAngleDeg,
    transmissionFrac,
    reflectionFrac,
    returnLossDb,
    steps,
    solverBackend: 'webgpu-3d',
    sourceMode: geom.sourceMode,
    gridDims: [nx, ny, nz],
    dxUm,
    dtFs: geom.courant.dtFs,
    ntff2D,
    fresnelBenchmark,
    interlayerCrosstalkDb,
    broadbandSpectrum,
    metalMode: geom.metalMode,
    metalAbsorptionFrac: absorptionFrac,
    stabilityEnergy: params.stabilityEnergy,
    diverged: params.diverged,
  };
}
