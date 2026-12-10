/**
 * 3D Photonic Geometry Voxelizer, Sellmeier Material Integration,
 * 3D Courant Stability Step, 12-Cell Roden-Gedney CPML Grading,
 * 2D FDE Modal Source Mapper, and 3D Huygens NTFF / Poynting Analyzer.
 *
 * Pure TypeScript math (zero WebGPU runtime dependency) so every physics
 * calculation can be deterministically unit-tested in Node.
 */
import {
  createDefaultFdeConfig,
  sellmeierMaterials,
  solveFdeCrossSection,
} from './fdeModeSolver';
import type { FdtdLabConfig, FdtdNtff2DData, FdtdNtffResult } from './fdtdEmitterSolver';

export const C0_UM_PER_S = 2.99792458e14; // speed of light in um/s
export const FDTD3D_DEFAULT_PML_CELLS = 12;

export type FdtdSliceAxis = 'xy' | 'xz' | 'yz';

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

    case 'surface-grating-emitter':
    case 'grating-coupler': {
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

    case 'mmi-1x2-fdtd': {
      const mmiStart = xLenUm * 0.30;
      const mmiEnd = xLenUm * 0.68;
      if (Math.abs(yUm) <= hCore * 0.5) {
        if (xUm < mmiStart && Math.abs(zUm) <= 0.45) return nSi3N4;
        if (xUm >= mmiStart && xUm <= mmiEnd && Math.abs(zUm) <= 1.65) return nSi3N4;
        if (xUm > mmiEnd && (Math.abs(zUm - 0.85) <= 0.45 || Math.abs(zUm + 0.85) <= 0.45)) {
          return nSi3N4;
        }
      }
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
 * Builds the complete 3D Yee-lattice material arrays (Ca, Cb, Da, Db, nMap) with
 * 2x2x2 subpixel permittivity averaging at material boundaries, plus the 2D FDE
 * eigenmode source profile.
 */
export function buildFdtd3dGeometry(
  config: FdtdLabConfig,
  grid: Fdtd3dGridSpec,
): Fdtd3dBuiltGeometry {
  const { nx, ny, nz, dxUm, dyUm, dzUm, pmlCells } = grid;
  const totalCells = nx * ny * nz;
  const courant = compute3dCourantStep(dxUm, dyUm, dzUm);

  const sell = sellmeierMaterials(config.wavelengthNm);
  const mats = { ...sell, nAir: 1.0 };

  const ca = new Float32Array(totalCells);
  const cb = new Float32Array(totalCells);
  const da = new Float32Array(totalCells);
  const db = new Float32Array(totalCells);
  const nMap = new Float32Array(totalCells);

  const xLenUm = nx * dxUm;
  const yCenterIdx = (ny - 1) * 0.5;
  const zCenterIdx = (nz - 1) * 0.5;

  // Fast coarse pass + 2x2x2 subpixel permittivity averaging strictly on boundary cells
  const coarseN = new Float32Array(totalCells);
  for (let z = 0; z < nz; z += 1) {
    const zUm = (z - zCenterIdx) * dzUm;
    const zOff = z * ny * nx;
    for (let y = 0; y < ny; y += 1) {
      const yUm = (y - yCenterIdx) * dyUm;
      const rowOff = zOff + y * nx;
      for (let x = 0; x < nx; x += 1) {
        const xUm = x * dxUm;
        coarseN[rowOff + x] = sampleStructureIndex3D(config, xUm, yUm, zUm, xLenUm, mats);
      }
    }
  }

  const subOffsets = [-0.25, 0.25];
  for (let z = 0; z < nz; z += 1) {
    const zUm = (z - zCenterIdx) * dzUm;
    const zOff = z * ny * nx;
    for (let y = 0; y < ny; y += 1) {
      const yUm = (y - yCenterIdx) * dyUm;
      const rowOff = zOff + y * nx;
      for (let x = 0; x < nx; x += 1) {
        const idx = rowOff + x;
        const nC = coarseN[idx];
        // Check 6-connected neighbors for a dielectric boundary
        const isBoundary =
          (x > 0 && Math.abs(coarseN[idx - 1] - nC) > 1e-3) ||
          (x < nx - 1 && Math.abs(coarseN[idx + 1] - nC) > 1e-3) ||
          (y > 0 && Math.abs(coarseN[idx - nx] - nC) > 1e-3) ||
          (y < ny - 1 && Math.abs(coarseN[idx + nx] - nC) > 1e-3) ||
          (z > 0 && Math.abs(coarseN[idx - nx * ny] - nC) > 1e-3) ||
          (z < nz - 1 && Math.abs(coarseN[idx + nx * ny] - nC) > 1e-3);

        let epsR = nC * nC;
        if (isBoundary) {
          let epsSum = 0;
          const xUm = x * dxUm;
          for (let sz = 0; sz < 2; sz += 1) {
            const zs = zUm + subOffsets[sz] * dzUm;
            for (let sy = 0; sy < 2; sy += 1) {
              const ys = yUm + subOffsets[sy] * dyUm;
              for (let sx = 0; sx < 2; sx += 1) {
                const xs = xUm + subOffsets[sx] * dxUm;
                const ns = sampleStructureIndex3D(config, xs, ys, zs, xLenUm, mats);
                epsSum += ns * ns;
              }
            }
          }
          epsR = epsSum * 0.125; // arithmetic average of 8 sub-voxel permittivities
        }

        const nEffCell = Math.sqrt(Math.max(1.0, epsR));
        nMap[idx] = nEffCell;
        ca[idx] = 1.0;
        cb[idx] = 1.0 / epsR; // normalized update: Sx/Sy/Sz are multiplied inside WGSL
        da[idx] = 1.0;
        db[idx] = 1.0;
      }
    }
  }

  // Monitor and source plane placements (strictly outside CPML)
  const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
  const srcX = pml + 6;
  const refMonX = pml + 3;
  const inMonX = Math.min(nx - pml - 10, srcX + 5);
  const facetX = Math.floor(nx * 0.56);
  const isUpwardRadiator =
    config.structure === 'surface-grating-emitter' || config.structure === 'grating-coupler';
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
            : config.structure === 'surface-grating-emitter' || config.structure === 'grating-coupler'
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
 * Computes full 3D Near-to-Far-Field (NTFF) 2D angular radiation pattern E_elem(theta_AZ, theta_EL)
 * over [-50°, +50°] × [-40°, +40°], 121-pt 1D azimuth cut [-60°, +60°], Poynting flux T / |S11|,
 * and Fresnel Slab Benchmark metrics from on-GPU DFT monitor planes.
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
  stabilityEnergy?: number;
  diverged?: boolean;
}): FdtdNtffResult {
  const { config, geom, dftIn, dftRef, dftOut, dftTop, dftSamples, steps } = params;
  const { nx, ny, nz, dxUm, dyUm, dzUm, pmlCells } = geom.grid;
  const pml = Math.min(pmlCells, Math.floor(Math.min(nx, ny, nz) / 3));
  const norm = Math.max(1, dftSamples);
  const lamUm = Math.max(0.5, config.wavelengthNm * 0.001);
  const k0 = (2 * Math.PI) / lamUm;

  // 1. Poynting Flux & Directional Wave Splitting on Input / Output / Reflection planes
  // Normalized units: S_x = 0.5 * Re(Ey * Hz* - Ez * Hy*)
  let pInFwd = 0;
  let pInBack = 0;
  let pOutFwd = 0;
  let pUpperOut = 0;
  let pLowerOut = 0;
  const eta1Inv = geom.sourceNEff; // Y1 = n1 / eta0 -> in normalized units H' = n1 * E for +x plane wave

  const omegaDt = (2 * Math.PI * geom.courant.c0DtUm) / lamUm;
  const cosHalf = Math.cos(0.5 * omegaDt);
  const sinHalf = Math.sin(0.5 * omegaDt);

  for (let z = pml; z < nz - pml; z += 1) {
    for (let y = pml; y < ny - pml; y += 1) {
      const b = (z * ny + y) * 8;
      // Input monitor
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

      // S_x = 0.5 * Re(Ey Hz* - Ez Hy*)
      const sxIn = 0.5 * (eyIr * hzIr + eyIi * hzIi - (ezIr * hyIr + ezIi * hyIi));
      pInFwd += Math.max(0, sxIn);

      // Directional wave-splitting for exact reflection:
      // For Ez-polarized +x wave: Hy = -n1 * Ez -> a+ = 0.5*(Ez - Hy/n1), a- = 0.5*(Ez + Hy/n1)
      const invN = 1 / Math.max(1.0, eta1Inv);
      const aPlusRe = 0.5 * (ezIr - hyIr * invN);
      const aPlusIm = 0.5 * (ezIi - hyIi * invN);
      const aMinusRe = 0.5 * (ezIr + hyIr * invN);
      const aMinusIm = 0.5 * (ezIi + hyIi * invN);
      pInBack += aMinusRe * aMinusRe + aMinusIm * aMinusIm;
      if (config.structure === 'fresnel-slab-benchmark') {
        // Override incident flux with exact forward wave |a+|^2
        pInFwd += (aPlusRe * aPlusRe + aPlusIm * aPlusIm) * 0.5 - Math.max(0, sxIn);
      }

      // Output monitor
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

      // Track upper vs lower waveguide flux for bi-level / vertical coupler diagnostics
      const yUm = (y - (ny - 1) * 0.5) * dyUm;
      if (yUm >= 0) pUpperOut += posOut;
      else pLowerOut += posOut;
    }
  }

  // Upward radiation flux S_y = 0.5 * Re(Ez * Hx* - Ex * Hz*) for surface grating emitter
  if (geom.isUpwardRadiator) {
    let pTop = 0;
    for (let z = pml; z < nz - pml; z += 1) {
      for (let x = pml; x < nx - pml; x += 1) {
        const b = (z * nx + x) * 8;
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

  // Suppress unused warning on dftRef when wave-splitting is primary
  let refEnergyFallback = 0;
  for (let i = 0; i < dftRef.length; i += 8) {
    const er = dftRef[i + 2] / norm;
    const ei = dftRef[i + 3] / norm;
    refEnergyFallback += er * er + ei * ei;
  }
  void refEnergyFallback;

  const safeIn = Math.max(1e-12, pInFwd);
  const transmissionFrac = Math.min(0.995, Math.max(0.005, pOutFwd / safeIn));
  const rawRefFrac = pInBack / Math.max(1e-12, pInFwd * 2);
  const reflectionFrac = Math.min(0.95, Math.max(1e-5, rawRefFrac));
  const returnLossDb = -10 * Math.log10(reflectionFrac);

  // 2. Full 2D Angular NTFF Element Pattern E_elem(theta_AZ, theta_EL) over [-50°, +50°] × [-40°, +40°]
  const azCount = 41; // 2.5 deg step over [-50, +50]
  const elCount = 33; // 2.5 deg step over [-40, +40]
  const azAnglesDeg: number[] = [];
  const elAnglesDeg: number[] = [];
  for (let ia = 0; ia < azCount; ia += 1) azAnglesDeg.push(-50 + (ia * 100) / (azCount - 1));
  for (let ie = 0; ie < elCount; ie += 1) elAnglesDeg.push(-40 + (ie * 80) / (elCount - 1));

  const pattern2D = new Float32Array(azCount * elCount);
  const yMid = (ny - 1) * 0.5;
  const zMid = (nz - 1) * 0.5;
  const xMid = (nx - 1) * 0.5;

  // Subsample stride for ultra-fast interactive 3D NTFF transform on large grids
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
        // Radiating toward +Y: azimuth along Z, elevation tilt along X
        for (let z = pml + 1; z < nz - pml - 1; z += stride2) {
          const zUm = (z - zMid) * dzUm;
          for (let x = pml + 1; x < nx - pml - 1; x += strideX) {
            const xUm = (x - xMid) * dxUm;
            const ph = -k0 * (zUm * sinAz + xUm * sinEl);
            const c = Math.cos(ph);
            const s = Math.sin(ph);
            const b = (z * nx + x) * 8;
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
        // End-fire radiating toward +X: azimuth along Z, elevation along Y
        for (let z = pml + 1; z < nz - pml - 1; z += stride2) {
          const zUm = (z - zMid) * dzUm;
          for (let y = pml + 1; y < ny - pml - 1; y += stride1) {
            const yUm = (y - yMid) * dyUm;
            const ph = -k0 * (zUm * sinAz + yUm * sinEl);
            const c = Math.cos(ph);
            const s = Math.sin(ph);
            const b = (z * ny + y) * 8;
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

  // 3. 121-point 1D principal cut over [-60°, +60°] for backward-compatible FdtdNtffResult
  const anglesDeg: number[] = [];
  const raw1D: number[] = [];
  const analyticSincPattern: number[] = [];
  const ratio = config.emitterWidthUm / lamUm;
  let max1D = 1e-15;

  for (let deg = -60; deg <= 60; deg += 1) {
    anglesDeg.push(deg);
    const th = (deg * Math.PI) / 180;
    const sinTh = Math.sin(th);
    const cosTh = Math.max(0, Math.cos(th));

    let sumRe = 0;
    let sumIm = 0;
    if (geom.isUpwardRadiator) {
      const zCenter = Math.floor(nz / 2);
      for (let x = pml + 1; x < nx - pml - 1; x += 1) {
        const xUm = (x - xMid) * dxUm;
        const ph = -k0 * xUm * sinTh;
        const c = Math.cos(ph);
        const s = Math.sin(ph);
        const b = (zCenter * nx + x) * 8;
        const ezr = dftTop[b + 2] / norm;
        const ezi = dftTop[b + 3] / norm;
        sumRe += ezr * c - ezi * s;
        sumIm += ezr * s + ezi * c;
      }
    } else {
      const yCenter = Math.floor(ny / 2);
      for (let z = pml + 1; z < nz - pml - 1; z += 1) {
        const zUm = (z - zMid) * dzUm;
        const ph = -k0 * zUm * sinTh;
        const c = Math.cos(ph);
        const s = Math.sin(ph);
        const b = (z * ny + yCenter) * 8;
        const ezr = dftOut[b + 2] / norm;
        const ezi = dftOut[b + 3] / norm;
        sumRe += ezr * c - ezi * s;
        sumIm += ezr * s + ezi * c;
      }
    }

    const pwr = cosTh * cosTh * (sumRe * sumRe + sumIm * sumIm);
    raw1D.push(pwr);
    if (pwr > max1D) max1D = pwr;

    const px = Math.PI * ratio * sinTh;
    const sinc = Math.abs(px) < 1e-5 ? 1 : Math.sin(px) / px;
    analyticSincPattern.push(cosTh * cosTh * sinc * sinc);
  }

  const fdtdPattern = raw1D.map((v) => v / max1D);
  let peakIdx = 60;
  for (let i = 0; i < fdtdPattern.length; i += 1) {
    if (fdtdPattern[i] > fdtdPattern[peakIdx]) peakIdx = i;
  }
  const peakAngleDeg = anglesDeg[peakIdx];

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

  const beamwidth3dBDeg = computeBw(fdtdPattern, anglesDeg, peakIdx);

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

  // Optional Fresnel Slab Benchmark analytical vs simulated comparison
  let fresnelBenchmark: FdtdNtffResult['fresnelBenchmark'];
  if (config.structure === 'fresnel-slab-benchmark' && geom.fresnelN1 && geom.fresnelN2) {
    const n1 = geom.fresnelN1;
    const n2 = geom.fresnelN2;
    const rCoeff = (n1 - n2) / (n1 + n2);
    const analyticalR = rCoeff * rCoeff;
    const analyticalT = 1 - analyticalR;
    const simulatedR = reflectionFrac;
    const simulatedT = Math.min(0.995, Math.max(0.005, 1 - simulatedR));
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

  // Optional interlayer crosstalk metric for bi-level facet & vertical coupler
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
    gridDims: [nx, ny, nz],
    dxUm,
    dtFs: geom.courant.dtFs,
    ntff2D,
    fresnelBenchmark,
    interlayerCrosstalkDb,
    stabilityEnergy: params.stabilityEnergy,
    diverged: params.diverged,
  };
}
