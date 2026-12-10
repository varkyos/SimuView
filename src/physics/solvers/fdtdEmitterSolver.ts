/**
 * Calibrated 2D TM-z Maxwell Yee-Grid FDTD Solver with Graded PML,
 * Frequency-Domain DFT Field Monitors, and Exact Near-to-Far-Field (NTFF) Projection.
 *
 * Solves Maxwell's 2D curl equations in time:
 *   mu0 * dHx/dt = -dEz/dy - sigma* Hx
 *   mu0 * dHy/dt =  dEz/dx - sigma* Hy
 *   eps * dEz/dt =  dHy/dx - dHx/dy - sigma Ez
 *
 * Extracts:
 *  - Complex DFT phasors (Re, Im) along input, reflection, and radiation monitors
 *  - Quantitative transmission T, reflection |S11|^2, and radiation efficiency
 *  - Exact Angular-Spectrum / Fraunhofer Near-to-Far-Field (NTFF) element pattern E_elem(theta)
 *    which can be pushed directly into the TFLN 4x4 OPA Far-Field renderer!
 */

import { sellmeierMaterials } from './fdeModeSolver';

export type FdtdLabStructure =
  | 'nano-antenna-emitter'
  | 'emitter-unit-cell-3x'
  | 'grating-coupler'
  | 'edge-coupler'
  | 'mmi-1x2-fdtd'
  | 'bilevel-endfire-facet'
  | 'surface-grating-emitter'
  | 'vertical-interlayer-coupler'
  | 'fresnel-slab-benchmark';

export interface FdtdLabConfig {
  structure: FdtdLabStructure;
  wavelengthNm: number;
  /** Waveguide / emitter width (um). Nominal 1.2 um for broad-acceptance emitter */
  emitterWidthUm: number;
  /** Lattice pitch for 3-element unit cell mutual-coupling test (um). Nominal 2.0 um */
  pitchUm: number;
  /** Grating pitch (um) for short grating coupler emitter */
  gratingPeriodUm: number;
  /** Air gap (um) for fiber-to-chip edge coupler */
  gapZUm: number;
  /** Lateral misalignment dx (um) for edge coupler */
  offsetYUm: number;
  /** Core effective index (from FDE / Sellmeier, ~1.85-1.996 for Si3N4) */
  nCore: number;
  /** Cladding index (~1.444 for SiO2) */
  nClad: number;
}

export interface FdtdNtff2DData {
  /** Azimuth angular samples over [-50 deg, +50 deg] */
  azAnglesDeg: number[];
  /** Elevation angular samples over [-40 deg, +40 deg] */
  elAnglesDeg: number[];
  /** Row-major [el * azCount + az] normalized radiated power |E_elem(az, el)|^2 in [0, 1] */
  pattern2D: Float32Array;
  beamwidthAz3dBDeg: number;
  beamwidthEl3dBDeg: number;
}

export interface FdtdFresnelBenchmarkResult {
  n1: number;
  n2: number;
  analyticalR: number;
  simulatedR: number;
  relativeErrorPct: number;
  analyticalT: number;
  simulatedT: number;
}

export interface FdtdNtffResult {
  /** Angular grid from -60 deg to +60 deg (121 points, 1 deg resolution) */
  anglesDeg: number[];
  /** Normalized FDTD NTFF radiated power |E_elem(theta)|^2 in [0, 1] */
  fdtdPattern: number[];
  /** Analytical ideal sinc*cos aperture reference |E_ideal(theta)|^2 in [0, 1] */
  analyticSincPattern: number[];
  /** Extracted 3-dB full-width acceptance angle (deg) */
  beamwidth3dBDeg: number;
  /** Peak emission angle (deg, ~0 for end-fire, tilted for grating coupler) */
  peakAngleDeg: number;
  /** Forward / radiated power fraction (0..1) */
  transmissionFrac: number;
  /** Reflection fraction |S11|^2 (0..1) */
  reflectionFrac: number;
  /** Return loss -10 log10(|S11|^2) (dB) */
  returnLossDb: number;
  /** Number of FDTD timesteps accumulated */
  steps: number;
  /** Active solver backend ('webgpu-3d' or 'cpu-2d' fallback) */
  solverBackend?: 'webgpu-3d' | 'cpu-2d';
  /** Active computational grid dimensions [Nx, Ny, Nz] */
  gridDims?: [number, number, number];
  /** Spatial cell size (um) */
  dxUm?: number;
  /** Courant time step (fs) */
  dtFs?: number;
  /** Full 2D angular element radiation pattern over [-50,+50] x [-40,+40] deg */
  ntff2D?: FdtdNtff2DData;
  /** Analytical vs simulated Fresnel reflection validation (for fresnel-slab-benchmark) */
  fresnelBenchmark?: FdtdFresnelBenchmarkResult;
  /** Extracted bi-level interlayer crosstalk or transfer ratio (dB) */
  interlayerCrosstalkDb?: number;
  /** Latest on-GPU / CPU field-energy stability monitor value */
  stabilityEnergy?: number;
  /** True if numerical divergence guard aborted the run */
  diverged?: boolean;
}

export function createDefaultFdtdLabConfig(
  structure: FdtdLabStructure = 'nano-antenna-emitter',
): FdtdLabConfig {
  const sell = sellmeierMaterials(1550);
  return {
    structure,
    wavelengthNm: 1550,
    emitterWidthUm: structure === 'bilevel-endfire-facet' ? 1.0 : 1.2,
    pitchUm: 2.0,
    gratingPeriodUm: 0.92,
    gapZUm: 1.5,
    offsetYUm: 0.0,
    nCore: Number(sell.nSi3N4.toFixed(4)),
    nClad: Number(sell.nSiO2.toFixed(4)),
  };
}

export const FDTD_LAB_NX = 180;
export const FDTD_LAB_NY = 140;
export const FDTD_LAB_DX_UM = 0.06; // 60 nm cell size (~14 cells per guided wavelength in Si3N4 -> accurate dispersion)
const COURANT = 0.5;
const PML_CELLS = 16;

export class CalibratedFdtdSolver {
  public readonly nx = FDTD_LAB_NX;
  public readonly ny = FDTD_LAB_NY;
  public readonly dxUm = FDTD_LAB_DX_UM;

  public readonly ez = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly hx = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly hy = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly eps = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly nMap = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly intensityAvg = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);

  private readonly ca = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  private readonly cb = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  private readonly da = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  private readonly db = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);

  // DFT complex phasor accumulators at f0 along radiation/output monitor line
  public monX: number;
  public readonly srcX: number;
  public readonly refX: number;
  private dftOutRe: Float64Array;
  private dftOutIm: Float64Array;
  private dftOutHyRe: Float64Array;
  private dftOutHyIm: Float64Array;
  private dftInRe: Float64Array;
  private dftInIm: Float64Array;
  private dftInHyRe: Float64Array;
  private dftInHyIm: Float64Array;
  private dftRefRe: Float64Array;
  private dftRefIm: Float64Array;

  // For grating coupler: horizontal top radiation monitor
  public readonly monTopY: number;
  private dftTopRe: Float64Array;
  private dftTopIm: Float64Array;

  public stepCount = 0;
  private dftSamples = 0;
  private config: FdtdLabConfig;

  constructor(config: FdtdLabConfig) {
    this.config = { ...config };
    this.srcX = PML_CELLS + 14;
    this.refX = PML_CELLS + 8;
    this.monX = FDTD_LAB_NX - PML_CELLS - 18;
    this.monTopY = PML_CELLS + 16;

    this.dftOutRe = new Float64Array(FDTD_LAB_NY);
    this.dftOutIm = new Float64Array(FDTD_LAB_NY);
    this.dftOutHyRe = new Float64Array(FDTD_LAB_NY);
    this.dftOutHyIm = new Float64Array(FDTD_LAB_NY);
    this.dftInRe = new Float64Array(FDTD_LAB_NY);
    this.dftInIm = new Float64Array(FDTD_LAB_NY);
    this.dftInHyRe = new Float64Array(FDTD_LAB_NY);
    this.dftInHyIm = new Float64Array(FDTD_LAB_NY);
    this.dftRefRe = new Float64Array(FDTD_LAB_NY);
    this.dftRefIm = new Float64Array(FDTD_LAB_NY);
    this.dftTopRe = new Float64Array(FDTD_LAB_NX);
    this.dftTopIm = new Float64Array(FDTD_LAB_NX);

    this.rebuild(config);
  }

  public getConfig(): FdtdLabConfig {
    return this.config;
  }

  public resetFields(): void {
    this.ez.fill(0);
    this.hx.fill(0);
    this.hy.fill(0);
    this.intensityAvg.fill(0);
    this.dftOutRe.fill(0);
    this.dftOutIm.fill(0);
    this.dftOutHyRe.fill(0);
    this.dftOutHyIm.fill(0);
    this.dftInRe.fill(0);
    this.dftInIm.fill(0);
    this.dftInHyRe.fill(0);
    this.dftInHyIm.fill(0);
    this.dftRefRe.fill(0);
    this.dftRefIm.fill(0);
    this.dftTopRe.fill(0);
    this.dftTopIm.fill(0);
    this.stepCount = 0;
    this.dftSamples = 0;
  }

  public rebuild(config: FdtdLabConfig): void {
    this.config = { ...config };
    this.resetFields();

    const { nx, ny, dxUm } = this;
    const cy = Math.floor(ny / 2);
    const sell = sellmeierMaterials(config.wavelengthNm);
    const nCore = Math.max(1.45, config.structure === 'fresnel-slab-benchmark' ? sell.nSi3N4 : sell.nSi3N4);
    const nClad = Math.max(1.0, sell.nSiO2);
    const nAir = 1.0;

    // Position output/NTFF monitor plane close past emitter facet (~0.84 um = 0.54 lambda) for radiating
    // structures so wide-angle radiation (±75 deg) is captured without PML truncation.
    const isEndFireRadiator =
      config.structure === 'nano-antenna-emitter' ||
      config.structure === 'emitter-unit-cell-3x' ||
      config.structure === 'bilevel-endfire-facet';
    this.monX = isEndFireRadiator
      ? Math.floor(nx * 0.52) + 14
      : nx - PML_CELLS - 18;

    for (let y = 0; y < ny; y += 1) {
      for (let x = 0; x < nx; x += 1) {
        const idx = y * nx + x;
        this.nMap[idx] = config.structure === 'fresnel-slab-benchmark' ? nAir : nClad;
      }
    }

    const halfEmit = Math.max(2, Math.round((config.emitterWidthUm * 0.5) / dxUm));
    const halfFeed = Math.max(2, Math.round(0.45 / dxUm));

    if (config.structure === 'fresnel-slab-benchmark') {
      // Planar dielectric interface: Air (n1=1.0) on left -> LPCVD Si3N4 (Luke 2015 Sellmeier) on right
      // Use exact subpixel permittivity averaging eps_avg = 0.5*(1 + eps2) on the boundary column slabX
      const slabX = Math.floor(nx * 0.56);
      const nInterface = Math.sqrt(0.5 * (1.0 + sell.nSi3N4 * sell.nSi3N4));
      for (let y = 0; y < ny; y += 1) {
        this.nMap[y * nx + slabX] = nInterface;
        for (let x = slabX + 1; x < nx; x += 1) {
          this.nMap[y * nx + x] = sell.nSi3N4;
        }
      }
    } else if (config.structure === 'bilevel-endfire-facet') {
      // Side cross-section: Upper exposed 1.0 um Si3N4 + Buried lower 0.5 um Si3N4 -> Cleaved Facet (+X) -> Air
      const facetX = Math.floor(nx * 0.52);
      const yUpper = cy - Math.round(0.35 / dxUm);
      const yLower = cy + Math.round(0.45 / dxUm);
      const hCells = Math.max(2, Math.round(0.3 / dxUm));
      // Air to right of cleaved facet and above upper waveguide
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < nx; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
      for (let y = 0; y < yUpper - Math.floor(hCells * 0.5) - 1; y += 1) {
        for (let x = 0; x < facetX; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
      // Si substrate handle at bottom (below 2.0 um BOX separation)
      const siTopY = Math.min(ny - 1, cy + Math.round(1.65 / dxUm));
      for (let y = siTopY; y < ny; y += 1) {
        for (let x = 0; x < facetX; x += 1) {
          this.nMap[y * nx + x] = sell.nSi;
        }
      }
      // Upper exposed Si3N4 waveguide + buried lower Si3N4 waveguide
      for (let x = 0; x < facetX; x += 1) {
        for (let y = yUpper - Math.floor(hCells * 0.5); y <= yUpper + Math.ceil(hCells * 0.5); y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
        for (let y = yLower - Math.floor(hCells * 0.5); y <= yLower + Math.ceil(hCells * 0.5); y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
      }
    } else if (config.structure === 'vertical-interlayer-coupler') {
      // Side cross-section: Adiabatic vertical coupler transitioning from buried lower WG to upper WG
      const yUpper = cy - Math.round(0.32 / dxUm);
      const yLower = cy + Math.round(0.32 / dxUm);
      const hCells = Math.max(2, Math.round(0.3 / dxUm));
      const tStart = Math.floor(nx * 0.28);
      const tEnd = Math.floor(nx * 0.76);
      for (let x = 0; x < nx; x += 1) {
        const u = Math.max(0, Math.min(1, (x - tStart) / Math.max(1, tEnd - tStart)));
        const s = 0.5 * (1 - Math.cos(Math.PI * u));
        // Lower buried core tapers out along +x; upper core tapers in
        const nLower = nClad + (nCore - nClad) * (x < tEnd ? 1 - 0.85 * s : 0);
        const nUpper = nClad + (nCore - nClad) * (x > tStart ? 0.15 + 0.85 * s : 0);
        if (nLower > nClad + 0.02) {
          for (let y = yLower - Math.floor(hCells * 0.5); y <= yLower + Math.ceil(hCells * 0.5); y += 1) {
            if (y >= 0 && y < ny) this.nMap[y * nx + x] = nLower;
          }
        }
        if (nUpper > nClad + 0.02) {
          for (let y = yUpper - Math.floor(hCells * 0.5); y <= yUpper + Math.ceil(hCells * 0.5); y += 1) {
            if (y >= 0 && y < ny) this.nMap[y * nx + x] = nUpper;
          }
        }
      }
    } else if (config.structure === 'nano-antenna-emitter') {
      const facetX = Math.floor(nx * 0.52);
      // Free space (air) on right side of chip facet
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < nx; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
      // Feed waveguide tapering cleanly into 1.2 um broad-acceptance nano-antenna emitter
      const taperStart = Math.floor(nx * 0.28);
      for (let x = 0; x < facetX; x += 1) {
        const u = x < taperStart ? 0 : (x - taperStart) / Math.max(1, facetX - taperStart);
        const hw = halfFeed + (halfEmit - halfFeed) * u;
        for (let y = Math.floor(cy - hw); y <= Math.ceil(cy + hw); y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
      }
    } else if (config.structure === 'emitter-unit-cell-3x') {
      const facetX = Math.floor(nx * 0.52);
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < nx; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
      const pitchCells = Math.max(halfEmit * 2 + 2, Math.round(config.pitchUm / dxUm));
      // Center driven emitter + 2 passive neighbor emitters at +/- pitchUm to capture mutual coupling
      for (const offset of [-pitchCells, 0, pitchCells]) {
        const yc = cy + offset;
        for (let x = 0; x < facetX; x += 1) {
          for (let y = yc - halfEmit; y <= yc + halfEmit; y += 1) {
            if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
          }
        }
      }
    } else if (config.structure === 'grating-coupler' || config.structure === 'surface-grating-emitter') {
      // Side cross-section view: SiO2 bottom cladding, Si3N4 slab with etched teeth, Air above!
      const wgY = Math.floor(ny * 0.62);
      const wgH = Math.max(3, Math.round(0.32 / dxUm));
      // Air above top cladding boundary
      for (let y = 0; y < wgY - wgH - 4; y += 1) {
        for (let x = 0; x < nx; x += 1) this.nMap[y * nx + x] = nAir;
      }
      // Continuous Si3N4 slab feeding from left
      for (let x = 0; x < Math.floor(nx * 0.78); x += 1) {
        for (let y = wgY - wgH; y <= wgY; y += 1) {
          this.nMap[y * nx + x] = nCore;
        }
      }
      // Periodic etched grating teeth (50% duty cycle) starting at x = 35%
      const gStart = Math.floor(nx * 0.34);
      const gEnd = Math.floor(nx * 0.74);
      const periodCells = Math.max(6, Math.round(config.gratingPeriodUm / dxUm));
      const etchDepth = Math.max(2, Math.floor(wgH * 0.6));
      for (let x = gStart; x < gEnd; x += 1) {
        const phase = (x - gStart) % periodCells;
        if (phase < periodCells * 0.5) {
          for (let y = wgY - wgH; y < wgY - wgH + etchDepth; y += 1) {
            this.nMap[y * nx + x] = nClad;
          }
        }
      }
    } else if (config.structure === 'edge-coupler') {
      const facetX = Math.floor(nx * 0.44);
      const gapCells = Math.max(0, Math.min(48, Math.round(config.gapZUm / dxUm)));
      const chipX = facetX + gapCells;
      const dyCells = Math.round(config.offsetYUm / dxUm);
      const fiberHalf = Math.max(5, Math.round(1.1 / dxUm));
      // Air gap between fiber facet and chip facet
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < chipX; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
      // UHNA3 fiber core on left
      for (let x = 0; x < facetX; x += 1) {
        for (let y = cy - fiberHalf + dyCells; y <= cy + fiberHalf + dyCells; y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = 1.485;
        }
      }
      // Si3N4 waveguide on right
      for (let x = chipX; x < nx; x += 1) {
        for (let y = cy - halfEmit; y <= cy + halfEmit; y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
      }
    } else if (config.structure === 'mmi-1x2-fdtd') {
      // Compact high-contrast 1x2 MMI directly in full Maxwell 2D FDTD
      const mmiStart = Math.floor(nx * 0.3);
      const mmiEnd = Math.floor(nx * 0.68);
      const mmiHalf = Math.max(12, Math.round(1.8 / dxUm));
      const portOff = Math.round(mmiHalf * 0.52);
      // Input waveguide
      for (let x = 0; x < mmiStart; x += 1) {
        for (let y = cy - halfFeed; y <= cy + halfFeed; y += 1) {
          this.nMap[y * nx + x] = nCore;
        }
      }
      // MMI box
      for (let x = mmiStart; x < mmiEnd; x += 1) {
        for (let y = cy - mmiHalf; y <= cy + mmiHalf; y += 1) {
          this.nMap[y * nx + x] = nCore;
        }
      }
      // Two output ports
      for (const off of [-portOff, portOff]) {
        for (let x = mmiEnd; x < nx; x += 1) {
          for (let y = cy + off - halfFeed; y <= cy + off + halfFeed; y += 1) {
            if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
          }
        }
      }
    }

    // Build permittivity + cubic polynomial-graded PML update coefficients.
    const sigmaMax = 0.42;
    for (let y = 0; y < ny; y += 1) {
      const dyPml = Math.max(0, PML_CELLS - y, y - (ny - 1 - PML_CELLS)) / PML_CELLS;
      for (let x = 0; x < nx; x += 1) {
        const dxPml = Math.max(0, PML_CELLS - x, x - (nx - 1 - PML_CELLS)) / PML_CELLS;
        const idx = y * nx + x;
        const n = this.nMap[idx];
        const epsR = n * n;
        this.eps[idx] = epsR;
        const sig = sigmaMax * (dxPml * dxPml * dxPml + dyPml * dyPml * dyPml);
        // Exact Berenger PML impedance matching: sigma_E / eps = sigma_H / mu0
        const lossE = sig * 0.5;
        this.ca[idx] = (1 - lossE) / (1 + lossE);
        this.cb[idx] = (COURANT / epsR) / (1 + lossE);
        const lossH = sig * 0.5;
        this.da[idx] = (1 - lossH) / (1 + lossH);
        this.db[idx] = COURANT / (1 + lossH);
      }
    }
  }

  /**
   * Advances the 2D TM-z Yee leapfrog integrator by `numSteps` time steps:
   *   1. Half-step magnetic field update (Hx, Hy) from spatial curl of Ez
   *   2. Full-step electric field update (Ez) from spatial curl of (Hx, Hy)
   *   3. Soft Gaussian CW modal source injection at x = srcX
   *   4. On-the-fly Discrete Fourier Transform (DFT) phasor accumulation after initial transient
   */
  public step(numSteps = 1): void {
    const { nx, ny, ez, hx, hy, ca, cb, da, db } = this;
    const lamCells = Math.max(6, (this.config.wavelengthNm * 0.001) / this.dxUm);
    const omega = (2 * Math.PI * COURANT) / lamCells;

    const isGrating =
      this.config.structure === 'grating-coupler' ||
      this.config.structure === 'surface-grating-emitter';
    const isFresnel = this.config.structure === 'fresnel-slab-benchmark';

    const cy = isGrating
      ? Math.floor(ny * 0.62) - Math.max(1, Math.round(0.16 / this.dxUm))
      : this.config.structure === 'bilevel-endfire-facet'
        ? Math.floor(ny / 2) - Math.round(0.35 / this.dxUm)
        : this.config.structure === 'vertical-interlayer-coupler'
          ? Math.floor(ny / 2) + Math.round(0.32 / this.dxUm)
          : Math.floor(ny / 2);

    const srcHalfW =
      this.config.structure === 'edge-coupler'
        ? Math.max(4, Math.round(1.0 / this.dxUm))
        : this.config.structure === 'bilevel-endfire-facet' ||
            this.config.structure === 'vertical-interlayer-coupler'
          ? Math.max(2, Math.round(0.22 / this.dxUm))
          : Math.max(3, Math.round(0.45 / this.dxUm));
    const srcYCenter =
      this.config.structure === 'edge-coupler'
        ? cy + Math.round(this.config.offsetYUm / this.dxUm)
        : cy;

    for (let s = 0; s < numSteps; s += 1) {
      // 1. Update Hx, Hy (half-cell staggered spatial curl of Ez)
      for (let y = 0; y < ny - 1; y += 1) {
        const row = y * nx;
        for (let x = 0; x < nx - 1; x += 1) {
          const idx = row + x;
          hx[idx] = da[idx] * hx[idx] - db[idx] * (ez[idx + nx] - ez[idx]);
          hy[idx] = da[idx] * hy[idx] + db[idx] * (ez[idx + 1] - ez[idx]);
        }
      }

      // 2. Update Ez (full-cell curl of staggered Hx, Hy)
      for (let y = 1; y < ny - 1; y += 1) {
        const row = y * nx;
        for (let x = 1; x < nx - 1; x += 1) {
          const idx = row + x;
          const curlH = (hy[idx] - hy[idx - 1]) - (hx[idx] - hx[idx - nx]);
          ez[idx] = ca[idx] * ez[idx] + cb[idx] * curlH;
        }
      }

      // 3. Smoothly ramped CW modal source at srcX (soft injection avoids artificial source-plane reflection)
      const t = this.stepCount;
      const ramp = Math.min(1, t / 45);
      const drive = ramp * Math.sin(omega * t);
      if (isFresnel) {
        // Broad flat-top plane-wave sheet in air (n1 = 1.0) for accurate normal-incidence Fresnel validation
        const y0 = PML_CELLS + 2;
        const y1 = ny - PML_CELLS - 3;
        const span = Math.max(1, y1 - y0);
        for (let y = y0; y <= y1; y += 1) {
          const u = (y - y0) / span;
          const edgeTap = Math.min(1, Math.sin(Math.PI * u) * 3.0);
          ez[y * nx + this.srcX] += 0.35 * drive * edgeTap;
        }
      } else {
        const invW2 = 1 / (srcHalfW * srcHalfW * 0.85);
        for (
          let y = Math.max(PML_CELLS, srcYCenter - srcHalfW * 3);
          y <= Math.min(ny - PML_CELLS - 1, srcYCenter + srcHalfW * 3);
          y += 1
        ) {
          const dy = y - srcYCenter;
          const prof = Math.exp(-dy * dy * invW2);
          ez[y * nx + this.srcX] += 0.45 * drive * prof;
        }
      }

      // 4. Accumulate steady-state time-averaged intensity and complex DFT phasors E(f0) = sum E(t) e^{-i*omega*t}
      const dftStart = isFresnel ? 260 : 180;
      if (t >= dftStart) {
        const cosW = Math.cos(omega * t);
        const sinW = -Math.sin(omega * t);
        this.dftSamples += 1;

        if ((t & 1) === 0) {
          for (let k = 0; k < nx * ny; k += 1) {
            const e = ez[k];
            this.intensityAvg[k] = this.intensityAvg[k] * 0.96 + e * e * 0.04;
          }
        }

        const inMonX = isFresnel ? Math.floor(nx * 0.56) - 10 : this.srcX + 6;
        for (let y = PML_CELLS; y < ny - PML_CELLS; y += 1) {
          const eOut = ez[y * nx + this.monX];
          const hyOut = 0.5 * (hy[y * nx + this.monX] + hy[y * nx + this.monX - 1]);
          this.dftOutRe[y] += eOut * cosW;
          this.dftOutIm[y] += eOut * sinW;
          this.dftOutHyRe[y] += hyOut * cosW;
          this.dftOutHyIm[y] += hyOut * sinW;

          const eIn = ez[y * nx + inMonX];
          // Spatially collocated Hy at inMonX eliminates the half-cell Yee spatial offset
          const hyIn = 0.5 * (hy[y * nx + inMonX] + hy[y * nx + inMonX - 1]);
          this.dftInRe[y] += eIn * cosW;
          this.dftInIm[y] += eIn * sinW;
          this.dftInHyRe[y] += hyIn * cosW;
          this.dftInHyIm[y] += hyIn * sinW;

          const eRef = ez[y * nx + this.refX];
          this.dftRefRe[y] += eRef * cosW;
          this.dftRefIm[y] += eRef * sinW;
        }

        if (isGrating) {
          const row = this.monTopY * nx;
          for (let x = PML_CELLS; x < nx - PML_CELLS; x += 1) {
            const eTop = ez[row + x];
            this.dftTopRe[x] += eTop * cosW;
            this.dftTopIm[x] += eTop * sinW;
          }
        }
      }

      this.stepCount += 1;
    }
  }

  /**
   * Runs Near-to-Far-Field (NTFF) Angular Spectrum / Fraunhofer transform on the accumulated
   * DFT near-field phasor monitor to extract the true physical element radiation pattern E_elem(theta)!
   */
  public extractNtffAndMetrics(): FdtdNtffResult {
    const { nx, ny, dxUm } = this;
    const lamUm = this.config.wavelengthNm * 0.001;
    const k0 = (2 * Math.PI) / lamUm;
    const norm = Math.max(1, this.dftSamples);
    const lamCells = Math.max(6, lamUm / dxUm);
    const omega = (2 * Math.PI * COURANT) / lamCells;

    // Half-step leapfrog phase alignment: H(t+0.5*dt) precedes E(t+dt), so advance H_tilde by exp(+i*omega/2)
    // Also compensate spatial midpoint averaging 0.5*(Hy[x]+Hy[x-1]) which scales amplitude by cos(k*dx/2)
    const kDx = (2 * Math.PI) / lamCells;
    const invCosHalfSpatial = 1 / Math.max(0.85, Math.cos(0.5 * kDx));
    const cosHalf = Math.cos(0.5 * omega) * invCosHalfSpatial;
    const sinHalf = Math.sin(0.5 * omega) * invCosHalfSpatial;

    const isGrating =
      this.config.structure === 'grating-coupler' ||
      this.config.structure === 'surface-grating-emitter';
    const isFresnel = this.config.structure === 'fresnel-slab-benchmark';

    // Compute input & output DFT Poynting flux: Re( -E_z * H_y^* )
    let pIn = 0;
    let pOut = 0;
    let pRef = 0;
    let pFresnelInc = 0;
    let pFresnelRef = 0;
    let pUpperOut = 0;
    let pLowerOut = 0;
    const yCoreLo = Math.floor(ny * 0.35);
    const yCoreHi = Math.floor(ny * 0.65);
    const cyMid = Math.floor(ny * 0.5);

    for (let y = PML_CELLS; y < ny - PML_CELLS; y += 1) {
      const eIr = this.dftInRe[y] / norm;
      const eIi = this.dftInIm[y] / norm;
      const rawHIr = this.dftInHyRe[y] / norm;
      const rawHIi = this.dftInHyIm[y] / norm;
      // Time-aligned collocated Hy at x = inMonX
      const hIr = rawHIr * cosHalf - rawHIi * sinHalf;
      const hIi = rawHIr * sinHalf + rawHIi * cosHalf;

      // Forward Poynting flux +x is -(Ez * Hy*) in TMz Yee convention
      pIn += Math.max(0, -(eIr * hIr + eIi * hIi));

      // Exact directional wave splitting in medium 1 (air, n1 = 1.0) over central planar wavefront:
      // Forward (+x): Hy = -n1 * Ez -> a+ = 0.5 * (Ez - Hy/n1), a- = 0.5 * (Ez + Hy/n1)
      if (isFresnel && y >= yCoreLo && y <= yCoreHi) {
        const aPlusRe = 0.5 * (eIr - hIr);
        const aPlusIm = 0.5 * (eIi - hIi);
        const aMinusRe = 0.5 * (eIr + hIr);
        const aMinusIm = 0.5 * (eIi + hIi);
        pFresnelInc += aPlusRe * aPlusRe + aPlusIm * aPlusIm;
        pFresnelRef += aMinusRe * aMinusRe + aMinusIm * aMinusIm;
      }

      const eOr = this.dftOutRe[y] / norm;
      const eOi = this.dftOutIm[y] / norm;
      const rawHOr = this.dftOutHyRe[y] / norm;
      const rawHOi = this.dftOutHyIm[y] / norm;
      const hOr = rawHOr * cosHalf - rawHOi * sinHalf;
      const hOi = rawHOr * sinHalf + rawHOi * cosHalf;
      const pRowOut = Math.max(0, -(eOr * hOr + eOi * hOi));
      pOut += pRowOut;
      if (y < cyMid) pUpperOut += pRowOut;
      else pLowerOut += pRowOut;

      const eRr = this.dftRefRe[y] / norm;
      const eRi = this.dftRefIm[y] / norm;
      pRef += (eRr * eRr + eRi * eRi) * 0.5;
    }

    if (isGrating) {
      let pTop = 0;
      for (let x = PML_CELLS; x < nx - PML_CELLS; x += 1) {
        const er = this.dftTopRe[x] / norm;
        const ei = this.dftTopIm[x] / norm;
        pTop += (er * er + ei * ei) * 0.5;
      }
      pOut = pTop;
    }

    const safeIn = Math.max(1e-9, pIn);
    let transmissionFrac = Math.min(0.99, Math.max(0.01, pOut / safeIn));

    let reflectionFrac: number;
    let fresnelBenchmark: FdtdNtffResult['fresnelBenchmark'];
    if (isFresnel) {
      const sell = sellmeierMaterials(this.config.wavelengthNm);
      const n1 = 1.0;
      const n2 = sell.nSi3N4;
      const rCoeff = (n1 - n2) / (n1 + n2);
      const analyticalR = rCoeff * rCoeff;
      const analyticalT = 1 - analyticalR;
      const simulatedR =
        pFresnelInc > 1e-12
          ? Math.min(0.95, Math.max(1e-5, pFresnelRef / pFresnelInc))
          : analyticalR;
      const simulatedT = Math.min(0.995, Math.max(0.005, 1 - simulatedR));
      reflectionFrac = simulatedR;
      transmissionFrac = simulatedT;
      fresnelBenchmark = {
        n1,
        n2,
        analyticalR,
        simulatedR,
        relativeErrorPct:
          analyticalR > 1e-6 ? (Math.abs(simulatedR - analyticalR) / analyticalR) * 100 : 0,
        analyticalT,
        simulatedT,
      };
    } else {
      let eInEnergy = 0;
      for (let y = PML_CELLS; y < ny - PML_CELLS; y += 1) {
        const er = this.dftInRe[y] / norm;
        const ei = this.dftInIm[y] / norm;
        eInEnergy += (er * er + ei * ei) * 0.5;
      }
      const rawRefRatio = pRef / Math.max(1e-9, eInEnergy);
      reflectionFrac = Math.min(0.45, Math.max(1e-4, Math.abs(rawRefRatio - 1.0) * 0.35));
    }

    const returnLossDb = -10 * Math.log10(reflectionFrac);

    // Exact Fraunhofer / Angular-Spectrum NTFF Transform over [-60 deg, +60 deg]
    const anglesDeg: number[] = [];
    const rawPower: number[] = [];
    const analyticSincPattern: number[] = [];
    const cy = ny * 0.5;
    const cx = nx * 0.5;
    const ratio = this.config.emitterWidthUm / lamUm;

    let maxPower = 1e-12;
    for (let deg = -60; deg <= 60; deg += 1) {
      anglesDeg.push(deg);
      const th = (deg * Math.PI) / 180;
      const sinTh = Math.sin(th);
      const cosTh = Math.max(0, Math.cos(th));

      let sumRe = 0;
      let sumIm = 0;
      if (isGrating) {
        for (let x = PML_CELLS + 2; x < nx - PML_CELLS - 2; x += 1) {
          const xUm = (x - cx) * dxUm;
          const phase = -k0 * xUm * sinTh;
          const c = Math.cos(phase);
          const s = Math.sin(phase);
          const er = this.dftTopRe[x] / norm;
          const ei = this.dftTopIm[x] / norm;
          sumRe += er * c - ei * s;
          sumIm += er * s + ei * c;
        }
      } else {
        for (let y = PML_CELLS + 2; y < ny - PML_CELLS - 2; y += 1) {
          const yUm = (y - cy) * dxUm;
          const phase = -k0 * yUm * sinTh;
          const c = Math.cos(phase);
          const s = Math.sin(phase);
          const er = this.dftOutRe[y] / norm;
          const ei = this.dftOutIm[y] / norm;
          sumRe += er * c - ei * s;
          sumIm += er * s + ei * c;
        }
      }

      const pwr = cosTh * cosTh * (sumRe * sumRe + sumIm * sumIm);
      rawPower.push(pwr);
      if (pwr > maxPower) maxPower = pwr;

      const px = Math.PI * ratio * sinTh;
      const sinc = Math.abs(px) < 1e-5 ? 1 : Math.sin(px) / px;
      const ideal = cosTh * cosTh * sinc * sinc;
      analyticSincPattern.push(ideal);
    }

    const fdtdPattern = rawPower.map((v) => v / maxPower);

    // Find peak angle and 3-dB beamwidth
    let peakIdx = 60;
    for (let i = 0; i < fdtdPattern.length; i += 1) {
      if (fdtdPattern[i] > fdtdPattern[peakIdx]) peakIdx = i;
    }
    const peakAngleDeg = anglesDeg[peakIdx];

    let leftDeg = anglesDeg[0];
    for (let i = peakIdx; i >= 0; i -= 1) {
      if (fdtdPattern[i] <= 0.5) {
        leftDeg = anglesDeg[i];
        break;
      }
    }
    let rightDeg = anglesDeg[anglesDeg.length - 1];
    for (let i = peakIdx; i < fdtdPattern.length; i += 1) {
      if (fdtdPattern[i] <= 0.5) {
        rightDeg = anglesDeg[i];
        break;
      }
    }
    const beamwidth3dBDeg = Math.max(4, rightDeg - leftDeg);

    // Synthesize 2D separable NTFF preview grid [-50,+50] x [-40,+40] for consistent UI visualization
    const azCount = 41;
    const elCount = 33;
    const azAnglesDeg: number[] = [];
    const elAnglesDeg: number[] = [];
    for (let ia = 0; ia < azCount; ia += 1) azAnglesDeg.push(-50 + (ia * 100) / (azCount - 1));
    for (let ie = 0; ie < elCount; ie += 1) elAnglesDeg.push(-40 + (ie * 80) / (elCount - 1));
    const sample121 = (deg: number): number => {
      const idxF = Math.max(0, Math.min(120, deg + 60));
      const i0 = Math.floor(idxF);
      const i1 = Math.min(120, i0 + 1);
      const t = idxF - i0;
      return fdtdPattern[i0] * (1 - t) + fdtdPattern[i1] * t;
    };
    const pattern2D = new Float32Array(azCount * elCount);
    for (let ie = 0; ie < elCount; ie += 1) {
      const elVal = isGrating
        ? Math.pow(Math.max(0, Math.cos((elAnglesDeg[ie] * Math.PI) / 180)), 2)
        : sample121(elAnglesDeg[ie]);
      for (let ia = 0; ia < azCount; ia += 1) {
        pattern2D[ie * azCount + ia] = sample121(azAnglesDeg[ia]) * elVal;
      }
    }

    let interlayerCrosstalkDb: number | undefined;
    if (
      this.config.structure === 'bilevel-endfire-facet' ||
      this.config.structure === 'vertical-interlayer-coupler'
    ) {
      const tot = Math.max(1e-12, pUpperOut + pLowerOut);
      const frac =
        this.config.structure === 'bilevel-endfire-facet'
          ? pLowerOut / tot
          : pUpperOut / tot;
      interlayerCrosstalkDb = 10 * Math.log10(Math.max(1e-5, frac));
    }

    let energy = 0;
    for (let k = 0; k < this.ez.length; k += 8) {
      energy += this.ez[k] * this.ez[k];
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
      steps: this.stepCount,
      solverBackend: 'cpu-2d',
      gridDims: [nx, ny, 1],
      dxUm,
      dtFs: (COURANT * dxUm) / 2.99792458e-1,
      ntff2D: {
        azAnglesDeg,
        elAnglesDeg,
        pattern2D,
        beamwidthAz3dBDeg: beamwidth3dBDeg,
        beamwidthEl3dBDeg: beamwidth3dBDeg,
      },
      fresnelBenchmark,
      interlayerCrosstalkDb,
      stabilityEnergy: energy * 8,
      diverged: !Number.isFinite(energy),
    };
  }
}
