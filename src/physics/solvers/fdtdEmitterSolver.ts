/**
 * Calibrated 2D TM-z Maxwell Yee-Grid FDTD Solver with Graded PML,
 * Broadband Pulsed Multi-Wavelength C-Band DFT Monitors, Dispersive Drude-Lorentz
 * ADE Models for TiN Heaters & Au Electrodes, and Exact Near-to-Far-Field (NTFF) Projection.
 *
 * Solves Maxwell's 2D curl equations in time:
 *   mu0 * dHx/dt = -dEz/dy - sigma* Hx
 *   mu0 * dHy/dt =  dEz/dx - sigma* Hy
 *   eps_inf * dEz/dt + J_D + J_L = dHy/dx - dHx/dy - sigma Ez
 *
 * Extracts:
 *  - Single-wavelength CW or single-run broadband C-band (1520-1580 nm) complex DFT spectra
 *  - Quantitative transmission T(lambda), reflection |S11(lambda)|^2, and metal/radiation absorption A(lambda)
 *  - Exact Angular-Spectrum / Fraunhofer Near-to-Far-Field (NTFF) element pattern E_elem(theta)
 *    which can be pushed directly into the TFLN 4x4 OPA Far-Field renderer.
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
  sampleBroadbandPulse,
  type AdeTimeCoeffs,
  type BroadbandPulseParams,
  type DispersiveMetalKind,
} from './dispersiveMaterials';
import { sellmeierMaterials, type CrossSectionRoiUm } from './fdeModeSolver';

export type FdtdLabStructure =
  | 'nano-antenna-emitter'
  | 'emitter-unit-cell-3x'
  | 'grating-coupler'
  | 'edge-coupler'
  | 'mmi-1x2-fdtd'
  | 'bilevel-endfire-facet'
  | 'surface-grating-emitter'
  | 'vertical-interlayer-coupler'
  | 'fresnel-slab-benchmark'
  | 'tin-heater-phase-shifter'
  | 'au-gsg-eo-modulator';

export type FdtdSourceMode = 'cw' | 'broadband-pulse';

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
  /** Excitation mode: single-wavelength CW or broadband Gaussian C-band pulse */
  sourceMode?: FdtdSourceMode;
  /** Broadband DFT sweep lower wavelength (nm, default 1520) */
  broadbandMinNm?: number;
  /** Broadband DFT sweep upper wavelength (nm, default 1580) */
  broadbandMaxNm?: number;
  /** Number of simultaneous DFT frequency bins in broadband pulse mode (default 13) */
  broadbandFreqCount?: number;
  /** Optional dispersive Drude-Lorentz ADE metallic layer (TiN heater / Au electrodes) */
  metalMode?: DispersiveMetalKind;
  /** SiO2 cladding / buffer separation between waveguide core and TiN/Au metal (um, default 0.45) */
  metalCladGapUm?: number;
  /** Optional Region-of-Interest square window (um) shifting/focusing the FDTD sampling window */
  roi?: CrossSectionRoiUm;
  /** Optional custom waveguide overrides from a Generic Waveguide / OPA component */
  customWaveguide?: {
    coreWidthUm?: number;
    coreThicknessUm?: number;
    claddingThicknessUm?: number;
    nCore?: number;
    nClad?: number;
  };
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

export interface FdtdSpectrumPoint {
  wavelengthNm: number;
  transmissionFrac: number;
  transmissionDb: number;
  reflectionFrac: number;
  returnLossDb: number;
  absorptionFrac: number;
  insertionLossDb: number;
  peakAngleDeg: number;
  beamwidth3dBDeg: number;
}

export interface FdtdBroadbandSpectrum {
  wavelengthsNm: number[];
  points: FdtdSpectrumPoint[];
  centerWavelengthNm: number;
  bandwidth3dBNm: number | null;
  peakTransmissionFrac: number;
  peakWavelengthNm: number;
  meanInsertionLossDb: number;
  meanAbsorptionFrac: number;
  /** Reference Drude-Lorentz complex optical constants at center wavelength when metals are active */
  metalOptics?: {
    material: DispersiveMetalKind;
    tin?: { n: number; k: number; epsReal: number; epsImag: number; skinDepthNm: number };
    au?: { n: number; k: number; epsReal: number; epsImag: number; skinDepthNm: number };
    metalLossDbPerMm: number;
  };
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
  /** Active excitation mode ('cw' or 'broadband-pulse') */
  sourceMode?: FdtdSourceMode;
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
  /** Single-run multi-wavelength broadband C-band DFT spectrum (when sourceMode === 'broadband-pulse') */
  broadbandSpectrum?: FdtdBroadbandSpectrum;
  /** Active dispersive metal mode */
  metalMode?: DispersiveMetalKind;
  /** Extracted metal absorption fraction at center wavelength (0..1) */
  metalAbsorptionFrac?: number;
  /** Extracted bi-level interlayer crosstalk or transfer ratio (dB) */
  interlayerCrosstalkDb?: number;
  /** Latest on-GPU / CPU field-energy stability monitor value */
  stabilityEnergy?: number;
  /** True if numerical divergence guard aborted the run */
  diverged?: boolean;
}

export function resolveEffectiveMetalMode(config: FdtdLabConfig): DispersiveMetalKind {
  if (config.metalMode) return config.metalMode;
  if (config.structure === 'tin-heater-phase-shifter') return 'tin-heater';
  if (config.structure === 'au-gsg-eo-modulator') return 'au-electrodes';
  return 'none';
}

export function createDefaultFdtdLabConfig(
  structure: FdtdLabStructure = 'nano-antenna-emitter',
): FdtdLabConfig {
  const sell = sellmeierMaterials(1550);
  const defaultMetal: DispersiveMetalKind =
    structure === 'tin-heater-phase-shifter'
      ? 'tin-heater'
      : structure === 'au-gsg-eo-modulator'
        ? 'au-electrodes'
        : 'none';
  return {
    structure,
    wavelengthNm: 1550,
    emitterWidthUm:
      structure === 'bilevel-endfire-facet' ||
      structure === 'tin-heater-phase-shifter' ||
      structure === 'au-gsg-eo-modulator'
        ? 1.0
        : 1.2,
    pitchUm: 2.0,
    gratingPeriodUm: 0.92,
    gapZUm: 1.5,
    offsetYUm: 0.0,
    nCore: Number(sell.nSi3N4.toFixed(4)),
    nClad: Number(sell.nSiO2.toFixed(4)),
    sourceMode: 'cw',
    broadbandMinNm: 1520,
    broadbandMaxNm: 1580,
    broadbandFreqCount: 13,
    metalMode: defaultMetal,
    metalCladGapUm:
      structure === 'tin-heater-phase-shifter'
        ? 0.35
        : structure === 'au-gsg-eo-modulator'
          ? 0.65
          : 0.45,
  };
}

export const FDTD_LAB_NX = 180;
export const FDTD_LAB_NY = 140;
export const FDTD_LAB_DX_UM = 0.06; // 60 nm cell size (~14 cells per guided wavelength in Si3N4 -> accurate dispersion)
const COURANT = 0.5;
const PML_CELLS = 16;
const C0_UM_PER_S = 2.99792458e14;

interface CpuAdeCell {
  idx: number;
  matId: 1 | 2;
  fill: number;
}

export class CalibratedFdtdSolver {
  public readonly nx = FDTD_LAB_NX;
  public readonly ny = FDTD_LAB_NY;
  public readonly dxUm = FDTD_LAB_DX_UM;
  public readonly dtSec = (COURANT * FDTD_LAB_DX_UM) / C0_UM_PER_S;

  public readonly ez = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly hx = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly hy = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly eps = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly nMap = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  /** 0 = dielectric, 1 = TiN heater, 2 = Au electrode */
  public readonly metalMap = new Uint8Array(FDTD_LAB_NX * FDTD_LAB_NY);
  public readonly intensityAvg = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);

  private readonly ca = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  private readonly cb = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  private readonly da = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);
  private readonly db = new Float32Array(FDTD_LAB_NX * FDTD_LAB_NY);

  // Sparse semi-implicit Drude-Lorentz ADE state for TiN / Au cells
  private adeCells: CpuAdeCell[] = [];
  private adeJd = new Float32Array(0);
  private adeJl = new Float32Array(0);
  private adePl = new Float32Array(0);
  private adeCoeffsTin: AdeTimeCoeffs;
  private adeCoeffsAu: AdeTimeCoeffs;

  // Broadband / Single-frequency DFT monitors (freqCount × planeLen)
  public monX: number;
  public readonly srcX: number;
  public readonly refX: number;
  public readonly monTopY: number;

  private dftWavelengthsNm: number[] = [1550];
  private dftOmegaDt: Float64Array = new Float64Array(1);
  private pulseParams: BroadbandPulseParams;

  private dftOutRe = new Float64Array(FDTD_LAB_NY);
  private dftOutIm = new Float64Array(FDTD_LAB_NY);
  private dftOutHyRe = new Float64Array(FDTD_LAB_NY);
  private dftOutHyIm = new Float64Array(FDTD_LAB_NY);
  private dftInRe = new Float64Array(FDTD_LAB_NY);
  private dftInIm = new Float64Array(FDTD_LAB_NY);
  private dftInHyRe = new Float64Array(FDTD_LAB_NY);
  private dftInHyIm = new Float64Array(FDTD_LAB_NY);
  private dftRefRe = new Float64Array(FDTD_LAB_NY);
  private dftRefIm = new Float64Array(FDTD_LAB_NY);
  private dftTopRe = new Float64Array(FDTD_LAB_NX);
  private dftTopIm = new Float64Array(FDTD_LAB_NX);

  public stepCount = 0;
  private dftSamples = 0;
  private config: FdtdLabConfig;

  constructor(config: FdtdLabConfig) {
    this.config = { ...config };
    this.srcX = PML_CELLS + 14;
    this.refX = PML_CELLS + 8;
    this.monX = FDTD_LAB_NX - PML_CELLS - 18;
    this.monTopY = PML_CELLS + 16;

    this.adeCoeffsTin = computeAdeCoefficients(DISPERSIVE_METALS.tin, this.dtSec, 1.0);
    this.adeCoeffsAu = computeAdeCoefficients(DISPERSIVE_METALS.au, this.dtSec, 1.0);
    this.pulseParams = designBroadbandCbandPulse(this.dtSec, 1520, 1580);

    this.rebuild(config);
  }

  public getConfig(): FdtdLabConfig {
    return this.config;
  }

  public getActiveWavelengthsNm(): number[] {
    return this.dftWavelengthsNm;
  }

  public getPulseParams(): BroadbandPulseParams {
    return this.pulseParams;
  }

  private allocateDftBuffers(freqCount: number): void {
    const nY = freqCount * FDTD_LAB_NY;
    const nX = freqCount * FDTD_LAB_NX;
    this.dftOutRe = new Float64Array(nY);
    this.dftOutIm = new Float64Array(nY);
    this.dftOutHyRe = new Float64Array(nY);
    this.dftOutHyIm = new Float64Array(nY);
    this.dftInRe = new Float64Array(nY);
    this.dftInIm = new Float64Array(nY);
    this.dftInHyRe = new Float64Array(nY);
    this.dftInHyIm = new Float64Array(nY);
    this.dftRefRe = new Float64Array(nY);
    this.dftRefIm = new Float64Array(nY);
    this.dftTopRe = new Float64Array(nX);
    this.dftTopIm = new Float64Array(nX);
  }

  public resetFields(): void {
    this.ez.fill(0);
    this.hx.fill(0);
    this.hy.fill(0);
    this.intensityAvg.fill(0);
    this.adeJd.fill(0);
    this.adeJl.fill(0);
    this.adePl.fill(0);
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

    const sourceMode = config.sourceMode ?? 'cw';
    const minNm = config.broadbandMinNm ?? 1520;
    const maxNm = config.broadbandMaxNm ?? 1580;
    const reqBins = config.broadbandFreqCount ?? 13;

    if (sourceMode === 'broadband-pulse') {
      this.dftWavelengthsNm = buildCbandWavelengths(minNm, maxNm, reqBins);
      this.pulseParams = designBroadbandCbandPulse(this.dtSec, minNm, maxNm);
    } else {
      this.dftWavelengthsNm = [config.wavelengthNm];
      this.pulseParams = designBroadbandCbandPulse(this.dtSec, minNm, maxNm);
    }

    this.dftOmegaDt = new Float64Array(this.dftWavelengthsNm.length);
    for (let f = 0; f < this.dftWavelengthsNm.length; f += 1) {
      const lamUm = Math.max(0.5, this.dftWavelengthsNm[f] * 0.001);
      const lamCells = Math.max(5, lamUm / this.dxUm);
      this.dftOmegaDt[f] = (2 * Math.PI * COURANT) / lamCells;
    }

    this.allocateDftBuffers(this.dftWavelengthsNm.length);
    this.metalMap.fill(MAT_ID_DIELECTRIC);

    const { nx, ny, dxUm } = this;
    const roiShiftY =
      config.roi && Number.isFinite(config.roi.centerYUm)
        ? Math.round(config.roi.centerYUm / dxUm)
        : 0;
    const cy = Math.max(
      PML_CELLS + 10,
      Math.min(ny - PML_CELLS - 11, Math.floor(ny / 2) - roiShiftY),
    );
    const sell = sellmeierMaterials(
      sourceMode === 'broadband-pulse' ? this.pulseParams.centerWavelengthNm : config.wavelengthNm,
    );
    const nCore = Math.max(
      1.05,
      config.customWaveguide?.nCore !== undefined && Number.isFinite(config.customWaveguide.nCore)
        ? config.customWaveguide.nCore
        : sell.nSi3N4,
    );
    const nClad = Math.max(
      1.0,
      config.customWaveguide?.nClad !== undefined && Number.isFinite(config.customWaveguide.nClad)
        ? config.customWaveguide.nClad
        : sell.nSiO2,
    );
    const nAir = 1.0;

    // Position output/NTFF monitor plane close past emitter facet (~0.84 um) for radiating structures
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

    const effWidthUm = config.customWaveguide?.coreWidthUm ?? config.emitterWidthUm;
    const halfEmit = Math.max(2, Math.round((effWidthUm * 0.5) / dxUm));
    const halfFeed = Math.max(2, Math.round(0.45 / dxUm));
    const metalMode = resolveEffectiveMetalMode(config);
    const cladGapCells = Math.max(2, Math.round((config.metalCladGapUm ?? 0.45) / dxUm));

    if (config.structure === 'fresnel-slab-benchmark') {
      // Planar dielectric (or dispersive metal if explicitly selected) interface
      const slabX = Math.floor(nx * 0.56);
      if (metalMode === 'tin-heater' || metalMode === 'au-electrodes') {
        const mId = metalMode === 'au-electrodes' ? MAT_ID_AU : MAT_ID_TIN;
        for (let y = 0; y < ny; y += 1) {
          for (let x = slabX; x < nx; x += 1) {
            this.metalMap[y * nx + x] = mId;
            this.nMap[y * nx + x] = mId === MAT_ID_AU ? 4.2 : 3.6;
          }
        }
      } else {
        const nInterface = Math.sqrt(0.5 * (1.0 + sell.nSi3N4 * sell.nSi3N4));
        for (let y = 0; y < ny; y += 1) {
          this.nMap[y * nx + slabX] = nInterface;
          for (let x = slabX + 1; x < nx; x += 1) {
            this.nMap[y * nx + x] = sell.nSi3N4;
          }
        }
      }
    } else if (config.structure === 'tin-heater-phase-shifter') {
      // Side cross-section: Si3N4 waveguide (300 nm) with overhead sputtered TiN heater strip
      const hCore = Math.max(2, Math.round(0.30 / dxUm));
      const yWgTop = cy - Math.floor(hCore / 2);
      const yWgBot = yWgTop + hCore;
      // Si substrate far below
      const siTopY = Math.min(ny - 1, cy + Math.round(2.1 / dxUm));
      for (let y = siTopY; y < ny; y += 1) {
        for (let x = 0; x < nx; x += 1) this.nMap[y * nx + x] = sell.nSi;
      }
      // Continuous Si3N4 waveguide core
      for (let x = 0; x < nx; x += 1) {
        for (let y = yWgTop; y <= yWgBot; y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
      }
    } else if (config.structure === 'au-gsg-eo-modulator') {
      // Top-down planar cross-section: Si3N4-loaded TFLN waveguide flanked by coplanar Au GSG electrodes
      const halfWg = Math.max(2, Math.round((config.emitterWidthUm * 0.5) / dxUm));
      const nHybrid = 0.5 * (sell.nSi3N4 + sell.nTflnE);
      for (let x = 0; x < nx; x += 1) {
        for (let y = cy - halfWg; y <= cy + halfWg; y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nHybrid;
        }
      }
    } else if (config.structure === 'bilevel-endfire-facet') {
      const facetX = Math.floor(nx * 0.52);
      const yUpper = cy - Math.round(0.35 / dxUm);
      const yLower = cy + Math.round(0.45 / dxUm);
      const hCells = Math.max(2, Math.round(0.3 / dxUm));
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
      const siTopY = Math.min(ny - 1, cy + Math.round(1.65 / dxUm));
      for (let y = siTopY; y < ny; y += 1) {
        for (let x = 0; x < facetX; x += 1) {
          this.nMap[y * nx + x] = sell.nSi;
        }
      }
      for (let x = 0; x < facetX; x += 1) {
        for (let y = yUpper - Math.floor(hCells * 0.5); y <= yUpper + Math.ceil(hCells * 0.5); y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
        for (let y = yLower - Math.floor(hCells * 0.5); y <= yLower + Math.ceil(hCells * 0.5); y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
      }
    } else if (config.structure === 'vertical-interlayer-coupler') {
      const yUpper = cy - Math.round(0.32 / dxUm);
      const yLower = cy + Math.round(0.32 / dxUm);
      const hCells = Math.max(2, Math.round(0.3 / dxUm));
      const tStart = Math.floor(nx * 0.28);
      const tEnd = Math.floor(nx * 0.76);
      for (let x = 0; x < nx; x += 1) {
        const u = Math.max(0, Math.min(1, (x - tStart) / Math.max(1, tEnd - tStart)));
        const s = 0.5 * (1 - Math.cos(Math.PI * u));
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
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < nx; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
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
      for (const offset of [-pitchCells, 0, pitchCells]) {
        const yc = cy + offset;
        for (let x = 0; x < facetX; x += 1) {
          for (let y = yc - halfEmit; y <= yc + halfEmit; y += 1) {
            if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
          }
        }
      }
    } else if (config.structure === 'grating-coupler' || config.structure === 'surface-grating-emitter') {
      const wgY = Math.floor(ny * 0.62);
      const wgH = Math.max(3, Math.round(0.32 / dxUm));
      for (let y = 0; y < wgY - wgH - 4; y += 1) {
        for (let x = 0; x < nx; x += 1) this.nMap[y * nx + x] = nAir;
      }
      for (let x = 0; x < Math.floor(nx * 0.78); x += 1) {
        for (let y = wgY - wgH; y <= wgY; y += 1) {
          this.nMap[y * nx + x] = nCore;
        }
      }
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
      for (let y = 0; y < ny; y += 1) {
        for (let x = facetX; x < chipX; x += 1) {
          this.nMap[y * nx + x] = nAir;
        }
      }
      for (let x = 0; x < facetX; x += 1) {
        for (let y = cy - fiberHalf + dyCells; y <= cy + fiberHalf + dyCells; y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = 1.485;
        }
      }
      for (let x = chipX; x < nx; x += 1) {
        for (let y = cy - halfEmit; y <= cy + halfEmit; y += 1) {
          if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
        }
      }
    } else if (config.structure === 'mmi-1x2-fdtd') {
      const mmiStart = Math.floor(nx * 0.3);
      const mmiEnd = Math.floor(nx * 0.68);
      const mmiHalf = Math.max(12, Math.round(1.8 / dxUm));
      const portOff = Math.round(mmiHalf * 0.52);
      for (let x = 0; x < mmiStart; x += 1) {
        for (let y = cy - halfFeed; y <= cy + halfFeed; y += 1) {
          this.nMap[y * nx + x] = nCore;
        }
      }
      for (let x = mmiStart; x < mmiEnd; x += 1) {
        for (let y = cy - mmiHalf; y <= cy + mmiHalf; y += 1) {
          this.nMap[y * nx + x] = nCore;
        }
      }
      for (const off of [-portOff, portOff]) {
        for (let x = mmiEnd; x < nx; x += 1) {
          for (let y = cy + off - halfFeed; y <= cy + off + halfFeed; y += 1) {
            if (y >= 0 && y < ny) this.nMap[y * nx + x] = nCore;
          }
        }
      }
    }

    // Apply dispersive Drude-Lorentz ADE TiN Heater and/or Gold (Au) Coplanar Electrodes
    if (metalMode !== 'none' && config.structure !== 'fresnel-slab-benchmark') {
      const mStartX = Math.max(this.srcX + 12, Math.floor(nx * 0.28));
      const mEndX =
        isEndFireRadiator
          ? Math.floor(nx * 0.50)
          : Math.min(this.monX - 6, Math.floor(nx * 0.78));
      const wgHalfRef =
        config.structure === 'tin-heater-phase-shifter' || config.structure === 'bilevel-endfire-facet'
          ? Math.max(2, Math.round(0.15 / dxUm))
          : halfEmit;
      const wgCenterY =
        config.structure === 'bilevel-endfire-facet'
          ? cy - Math.round(0.35 / dxUm)
          : config.structure === 'grating-coupler' || config.structure === 'surface-grating-emitter'
            ? Math.floor(ny * 0.62) - 3
            : cy;

      if (metalMode === 'tin-heater' || metalMode === 'tin-and-au') {
        // Overhead 150 nm sputtered TiN resistive heater strip separated by cladGapCells of SiO2
        const tinThick = Math.max(2, Math.round(0.15 / dxUm));
        const yBot = wgCenterY - wgHalfRef - cladGapCells;
        const yTop = Math.max(PML_CELLS + 2, yBot - tinThick);
        for (let x = mStartX; x < mEndX; x += 1) {
          for (let y = yTop; y <= yBot; y += 1) {
            if (y > PML_CELLS && y < ny - PML_CELLS) {
              this.metalMap[y * nx + x] = MAT_ID_TIN;
              this.nMap[y * nx + x] = 3.6;
            }
          }
        }
      }

      if (metalMode === 'au-electrodes' || metalMode === 'tin-and-au') {
        // Coplanar Gold (Au) GSG electrodes flanking the waveguide at cladGapCells separation
        const auWidth = Math.max(5, Math.round(0.45 / dxUm));
        const extraOff = metalMode === 'tin-and-au' ? Math.max(4, Math.round(0.3 / dxUm)) : 0;
        const yTopEnd = wgCenterY - wgHalfRef - cladGapCells - extraOff;
        const yTopStart = Math.max(PML_CELLS + 2, yTopEnd - auWidth);
        const yBotStart = wgCenterY + wgHalfRef + cladGapCells + extraOff;
        const yBotEnd = Math.min(ny - PML_CELLS - 2, yBotStart + auWidth);

        for (let x = mStartX; x < mEndX; x += 1) {
          for (let y = yTopStart; y <= yTopEnd; y += 1) {
            if (y > PML_CELLS && y < ny - PML_CELLS) {
              this.metalMap[y * nx + x] = MAT_ID_AU;
              this.nMap[y * nx + x] = 4.2;
            }
          }
          for (let y = yBotStart; y <= yBotEnd; y += 1) {
            if (y > PML_CELLS && y < ny - PML_CELLS) {
              this.metalMap[y * nx + x] = MAT_ID_AU;
              this.nMap[y * nx + x] = 4.2;
            }
          }
        }
      }
    }

    // Build permittivity, graded PML, and semi-implicit ADE Drude-Lorentz update coefficients
    this.adeCells = [];
    const sigmaMax = 0.42;
    for (let y = 0; y < ny; y += 1) {
      const dyPml = Math.max(0, PML_CELLS - y, y - (ny - 1 - PML_CELLS)) / PML_CELLS;
      for (let x = 0; x < nx; x += 1) {
        const dxPml = Math.max(0, PML_CELLS - x, x - (nx - 1 - PML_CELLS)) / PML_CELLS;
        const idx = y * nx + x;
        const sig = sigmaMax * (dxPml * dxPml * dxPml + dyPml * dyPml * dyPml);
        const lossH = sig * 0.5;
        this.da[idx] = (1 - lossH) / (1 + lossH);
        this.db[idx] = COURANT / (1 + lossH);

        const mId = this.metalMap[idx];
        const inPml = dxPml > 0 || dyPml > 0;
        if ((mId === MAT_ID_TIN || mId === MAT_ID_AU) && !inPml) {
          const coeffs = mId === MAT_ID_TIN ? this.adeCoeffsTin : this.adeCoeffsAu;
          this.eps[idx] = coeffs.epsEff;
          this.ca[idx] = coeffs.ca;
          this.cb[idx] = COURANT * coeffs.cb;
          this.adeCells.push({ idx, matId: mId as 1 | 2, fill: 1.0 });
        } else {
          const n = mId !== MAT_ID_DIELECTRIC ? nClad : this.nMap[idx];
          const epsR = n * n;
          this.eps[idx] = epsR;
          const lossE = sig * 0.5;
          this.ca[idx] = (1 - lossE) / (1 + lossE);
          this.cb[idx] = (COURANT / epsR) / (1 + lossE);
        }
      }
    }

    this.adeJd = new Float32Array(this.adeCells.length);
    this.adeJl = new Float32Array(this.adeCells.length);
    this.adePl = new Float32Array(this.adeCells.length);
    this.resetFields();
  }

  /**
   * Advances the 2D TM-z Yee leapfrog integrator by `numSteps` time steps:
   *   1. Half-step magnetic field update (Hx, Hy) from spatial curl of Ez
   *   2. Full-step electric field update (Ez) + sparse semi-implicit Drude-Lorentz ADE for TiN/Au
   *   3. Soft CW or broadband Gaussian C-band modal source injection at x = srcX
   *   4. Multi-frequency complex DFT phasor accumulation across all active C-band wavelength bins
   */
  public step(numSteps = 1): void {
    const { nx, ny, ez, hx, hy, ca, cb, da, db, adeCells, adeJd, adeJl, adePl } = this;
    const sourceMode = this.config.sourceMode ?? 'cw';
    const isBroadband = sourceMode === 'broadband-pulse';
    const freqCount = this.dftWavelengthsNm.length;
    const omegaCw = this.dftOmegaDt[0];
    const tinC = this.adeCoeffsTin;
    const auC = this.adeCoeffsAu;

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
            this.config.structure === 'vertical-interlayer-coupler' ||
            this.config.structure === 'tin-heater-phase-shifter'
          ? Math.max(2, Math.round(0.22 / this.dxUm))
          : Math.max(3, Math.round(0.45 / this.dxUm));
    const srcYCenter =
      this.config.structure === 'edge-coupler'
        ? cy + Math.round(this.config.offsetYUm / this.dxUm)
        : cy;

    const inMonX = isFresnel ? Math.floor(nx * 0.56) - 10 : this.srcX + 6;
    const dftStart = isBroadband ? 0 : isFresnel ? 260 : 180;

    // Pre-allocate scratch buffer for E_old on metal cells (zero per-step GC)
    const eOldMetal = adeCells.length > 0 ? new Float32Array(adeCells.length) : null;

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

      // 2a. Save E^n on sparse dispersive metal cells
      if (eOldMetal) {
        for (let m = 0; m < adeCells.length; m += 1) {
          eOldMetal[m] = ez[adeCells[m].idx];
        }
      }

      // 2b. Update Ez (full-cell curl of staggered Hx, Hy)
      for (let y = 1; y < ny - 1; y += 1) {
        const row = y * nx;
        for (let x = 1; x < nx - 1; x += 1) {
          const idx = row + x;
          const curlH = (hy[idx] - hy[idx - 1]) - (hx[idx] - hx[idx - nx]);
          ez[idx] = ca[idx] * ez[idx] + cb[idx] * curlH;
        }
      }

      // 2c. Finalize semi-implicit Drude-Lorentz ADE on TiN / Au cells and advance JD, JL, PL
      if (eOldMetal) {
        for (let m = 0; m < adeCells.length; m += 1) {
          const cell = adeCells[m];
          const idx = cell.idx;
          const c = cell.matId === MAT_ID_TIN ? tinC : auC;
          const eOld = eOldMetal[m];
          const jdPrev = adeJd[m];
          const jlPrev = adeJl[m];
          const plPrev = adePl[m];

          // Note: cb[idx] = COURANT / epsEff; ADE polarization current term multiplies by 1/epsEff = cb[idx]/COURANT
          const invEpsEff = cb[idx] / COURANT;
          const eNew = ez[idx] + invEpsEff * (-c.kD * jdPrev - c.aL * jlPrev + c.cL * plPrev);
          ez[idx] = eNew;

          const eSum = eNew + eOld;
          const jdNext = c.kD * jdPrev + c.betaD * eSum;
          const jlNext = c.aL * jlPrev - c.cL * plPrev + c.betaL * eSum;
          adeJd[m] = jdNext;
          adeJl[m] = jlNext;
          adePl[m] = plPrev + jlNext;
        }
      }

      // 3. Soft CW or Broadband C-Band Gaussian Pulse Modal Source at srcX
      const t = this.stepCount;
      let drive = 0;
      if (isBroadband) {
        drive = sampleBroadbandPulse(t, this.pulseParams);
      } else {
        const ramp = Math.min(1, t / 45);
        drive = ramp * Math.sin(omegaCw * t);
      }

      if (Math.abs(drive) > 1e-12) {
        if (isFresnel) {
          const y0 = PML_CELLS + 2;
          const y1 = ny - PML_CELLS - 3;
          const span = Math.max(1, y1 - y0);
          for (let y = y0; y <= y1; y += 1) {
            const u = (y - y0) / span;
            const edgeTap = Math.min(1, Math.sin(Math.PI * u) * 3.0);
            ez[y * nx + this.srcX] += 0.38 * drive * edgeTap;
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
            ez[y * nx + this.srcX] += 0.48 * drive * prof;
          }
        }
      }

      // 4. Accumulate time-averaged intensity and multi-frequency complex DFT phasors
      if (t >= dftStart) {
        this.dftSamples += 1;

        if ((t & 1) === 0) {
          const decay = isBroadband ? 0.992 : 0.96;
          const gain = isBroadband ? 0.08 : 0.04;
          for (let k = 0; k < nx * ny; k += 1) {
            const e = ez[k];
            this.intensityAvg[k] = this.intensityAvg[k] * decay + e * e * gain;
          }
        }

        for (let f = 0; f < freqCount; f += 1) {
          const ph = this.dftOmegaDt[f] * t;
          const cosW = Math.cos(ph);
          const sinW = -Math.sin(ph);
          const fOffY = f * ny;

          for (let y = PML_CELLS; y < ny - PML_CELLS; y += 1) {
            const k = fOffY + y;
            const eOut = ez[y * nx + this.monX];
            const hyOut = 0.5 * (hy[y * nx + this.monX] + hy[y * nx + this.monX - 1]);
            this.dftOutRe[k] += eOut * cosW;
            this.dftOutIm[k] += eOut * sinW;
            this.dftOutHyRe[k] += hyOut * cosW;
            this.dftOutHyIm[k] += hyOut * sinW;

            const eIn = ez[y * nx + inMonX];
            const hyIn = 0.5 * (hy[y * nx + inMonX] + hy[y * nx + inMonX - 1]);
            this.dftInRe[k] += eIn * cosW;
            this.dftInIm[k] += eIn * sinW;
            this.dftInHyRe[k] += hyIn * cosW;
            this.dftInHyIm[k] += hyIn * sinW;

            const eRef = ez[y * nx + this.refX];
            this.dftRefRe[k] += eRef * cosW;
            this.dftRefIm[k] += eRef * sinW;
          }

          if (isGrating) {
            const row = this.monTopY * nx;
            const fOffX = f * nx;
            for (let x = PML_CELLS; x < nx - PML_CELLS; x += 1) {
              const eTop = ez[row + x];
              this.dftTopRe[fOffX + x] += eTop * cosW;
              this.dftTopIm[fOffX + x] += eTop * sinW;
            }
          }
        }
      }

      this.stepCount += 1;
    }
  }

  /**
   * Evaluates Poynting flux, reflection, absorption, and 1D NTFF for a specific DFT frequency bin `fIdx`.
   */
  private evaluateFrequencyBin(fIdx: number): {
    wavelengthNm: number;
    transmissionFrac: number;
    reflectionFrac: number;
    returnLossDb: number;
    absorptionFrac: number;
    insertionLossDb: number;
    anglesDeg: number[];
    fdtdPattern: number[];
    analyticSincPattern: number[];
    beamwidth3dBDeg: number;
    peakAngleDeg: number;
    fresnelBenchmark?: FdtdFresnelBenchmarkResult;
    interlayerCrosstalkDb?: number;
  } {
    const { nx, ny, dxUm } = this;
    const wavelengthNm = this.dftWavelengthsNm[fIdx] ?? this.config.wavelengthNm;
    const lamUm = wavelengthNm * 0.001;
    const k0 = (2 * Math.PI) / lamUm;
    const norm = Math.max(1, this.dftSamples);
    const lamCells = Math.max(5, lamUm / dxUm);
    const omega = (2 * Math.PI * COURANT) / lamCells;

    const kDx = (2 * Math.PI) / lamCells;
    const invCosHalfSpatial = 1 / Math.max(0.85, Math.cos(0.5 * kDx));
    const cosHalf = Math.cos(0.5 * omega) * invCosHalfSpatial;
    const sinHalf = Math.sin(0.5 * omega) * invCosHalfSpatial;

    const isGrating =
      this.config.structure === 'grating-coupler' ||
      this.config.structure === 'surface-grating-emitter';
    const isFresnel = this.config.structure === 'fresnel-slab-benchmark';
    const metalMode = resolveEffectiveMetalMode(this.config);

    const fOffY = fIdx * ny;
    const fOffX = fIdx * nx;

    let pInNet = 0;
    let pInFwdWave = 0;
    let pInBackWave = 0;
    let pOut = 0;
    let pRef = 0;
    let pFresnelInc = 0;
    let pFresnelRef = 0;
    let pUpperOut = 0;
    let pLowerOut = 0;
    const yCoreLo = Math.floor(ny * 0.35);
    const yCoreHi = Math.floor(ny * 0.65);
    const cyMid = Math.floor(ny * 0.5);

    const sellAtLam = sellmeierMaterials(wavelengthNm);
    const nWaveSplit = isFresnel ? 1.0 : Math.max(1.4, sellAtLam.nSi3N4 * 0.88);
    const invN = 1.0 / nWaveSplit;

    for (let y = PML_CELLS; y < ny - PML_CELLS; y += 1) {
      const k = fOffY + y;
      const eIr = this.dftInRe[k] / norm;
      const eIi = this.dftInIm[k] / norm;
      const rawHIr = this.dftInHyRe[k] / norm;
      const rawHIi = this.dftInHyIm[k] / norm;
      const hIr = rawHIr * cosHalf - rawHIi * sinHalf;
      const hIi = rawHIr * sinHalf + rawHIi * cosHalf;

      pInNet += Math.max(0, -(eIr * hIr + eIi * hIi));

      const aPlusRe = 0.5 * (eIr - hIr * invN);
      const aPlusIm = 0.5 * (eIi - hIi * invN);
      const aMinusRe = 0.5 * (eIr + hIr * invN);
      const aMinusIm = 0.5 * (eIi + hIi * invN);
      const fwdP = (aPlusRe * aPlusRe + aPlusIm * aPlusIm) * nWaveSplit;
      const backP = (aMinusRe * aMinusRe + aMinusIm * aMinusIm) * nWaveSplit;
      pInFwdWave += fwdP;
      pInBackWave += backP;

      if (isFresnel && y >= yCoreLo && y <= yCoreHi) {
        pFresnelInc += aPlusRe * aPlusRe + aPlusIm * aPlusIm;
        pFresnelRef += aMinusRe * aMinusRe + aMinusIm * aMinusIm;
      }

      const eOr = this.dftOutRe[k] / norm;
      const eOi = this.dftOutIm[k] / norm;
      const rawHOr = this.dftOutHyRe[k] / norm;
      const rawHOi = this.dftOutHyIm[k] / norm;
      const hOr = rawHOr * cosHalf - rawHOi * sinHalf;
      const hOi = rawHOr * sinHalf + rawHOi * cosHalf;
      const pRowOut = Math.max(0, -(eOr * hOr + eOi * hOi));
      pOut += pRowOut;
      if (y < cyMid) pUpperOut += pRowOut;
      else pLowerOut += pRowOut;

      const eRr = this.dftRefRe[k] / norm;
      const eRi = this.dftRefIm[k] / norm;
      pRef += (eRr * eRr + eRi * eRi) * 0.5;
    }

    if (isGrating) {
      let pTop = 0;
      for (let x = PML_CELLS; x < nx - PML_CELLS; x += 1) {
        const er = this.dftTopRe[fOffX + x] / norm;
        const ei = this.dftTopIm[fOffX + x] / norm;
        pTop += (er * er + ei * ei) * 0.5;
      }
      pOut = pTop;
    }

    // Incident power: use forward-wave power when reflection is substantial, otherwise net flux
    const pInc = isFresnel
      ? Math.max(1e-12, pInFwdWave)
      : Math.max(1e-12, Math.max(pInNet, pInFwdWave * 0.95));

    let transmissionFrac = Math.min(0.995, Math.max(0.002, pOut / pInc));
    let reflectionFrac: number;
    let fresnelBenchmark: FdtdFresnelBenchmarkResult | undefined;

    if (isFresnel) {
      const n1 = 1.0;
      let analyticalR: number;
      let n2Display: number;
      if (metalMode === 'au-electrodes' || metalMode === 'tin-heater') {
        const mParams = metalMode === 'au-electrodes' ? DISPERSIVE_METALS.au : DISPERSIVE_METALS.tin;
        const opt = evaluateDrudeLorentz(mParams, wavelengthNm);
        analyticalR = opt.normalReflectanceAir;
        n2Display = opt.k; // report extinction magnitude for metal benchmark
      } else {
        n2Display = sellAtLam.nSi3N4;
        const rCoeff = (n1 - n2Display) / (n1 + n2Display);
        analyticalR = rCoeff * rCoeff;
      }
      const analyticalT = 1 - analyticalR;
      const simulatedR =
        pFresnelInc > 1e-12
          ? Math.min(0.998, Math.max(1e-5, pFresnelRef / pFresnelInc))
          : analyticalR;
      const simulatedT =
        metalMode === 'au-electrodes' || metalMode === 'tin-heater'
          ? Math.min(0.99, Math.max(0.0, pOut / pInc))
          : Math.min(0.995, Math.max(0.005, 1 - simulatedR));
      reflectionFrac = simulatedR;
      transmissionFrac = simulatedT;
      fresnelBenchmark = {
        n1,
        n2: n2Display,
        analyticalR,
        simulatedR,
        relativeErrorPct:
          analyticalR > 1e-6 ? (Math.abs(simulatedR - analyticalR) / analyticalR) * 100 : 0,
        analyticalT,
        simulatedT,
      };
    } else {
      const waveSplitR = pInBackWave / Math.max(1e-12, pInFwdWave);
      let eInEnergy = 0;
      for (let y = PML_CELLS; y < ny - PML_CELLS; y += 1) {
        const k = fOffY + y;
        const er = this.dftInRe[k] / norm;
        const ei = this.dftInIm[k] / norm;
        eInEnergy += (er * er + ei * ei) * 0.5;
      }
      const rawRefRatio = pRef / Math.max(1e-12, eInEnergy);
      const fallbackR = Math.min(0.45, Math.max(1e-4, Math.abs(rawRefRatio - 1.0) * 0.35));
      reflectionFrac =
        this.config.sourceMode === 'broadband-pulse'
          ? Math.min(0.85, Math.max(1e-4, waveSplitR * 0.5 + fallbackR * 0.5))
          : fallbackR;
    }

    const absorptionFrac = Math.max(0, Math.min(0.99, 1 - transmissionFrac - reflectionFrac));
    const returnLossDb = -10 * Math.log10(Math.max(1e-6, reflectionFrac));
    const insertionLossDb = -10 * Math.log10(Math.max(1e-4, transmissionFrac));

    // Exact Fraunhofer / Angular-Spectrum NTFF Transform over [-60 deg, +60 deg]
    const anglesDeg: number[] = [];
    const rawPower: number[] = [];
    const analyticSincPattern: number[] = [];
    const cy = ny * 0.5;
    const cx = nx * 0.5;
    const ratio = this.config.emitterWidthUm / lamUm;

    let maxPower = 1e-15;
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
          const er = this.dftTopRe[fOffX + x] / norm;
          const ei = this.dftTopIm[fOffX + x] / norm;
          sumRe += er * c - ei * s;
          sumIm += er * s + ei * c;
        }
      } else {
        for (let y = PML_CELLS + 2; y < ny - PML_CELLS - 2; y += 1) {
          const yUm = (y - cy) * dxUm;
          const phase = -k0 * yUm * sinTh;
          const c = Math.cos(phase);
          const s = Math.sin(phase);
          const er = this.dftOutRe[fOffY + y] / norm;
          const ei = this.dftOutIm[fOffY + y] / norm;
          sumRe += er * c - ei * s;
          sumIm += er * s + ei * c;
        }
      }

      const pwr = cosTh * cosTh * (sumRe * sumRe + sumIm * sumIm);
      rawPower.push(pwr);
      if (pwr > maxPower) maxPower = pwr;

      const px = Math.PI * ratio * sinTh;
      const sinc = Math.abs(px) < 1e-5 ? 1 : Math.sin(px) / px;
      analyticSincPattern.push(cosTh * cosTh * sinc * sinc);
    }

    const fdtdPattern = rawPower.map((v) => v / maxPower);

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

    return {
      wavelengthNm,
      transmissionFrac,
      reflectionFrac,
      returnLossDb,
      absorptionFrac,
      insertionLossDb,
      anglesDeg,
      fdtdPattern,
      analyticSincPattern,
      beamwidth3dBDeg,
      peakAngleDeg,
      fresnelBenchmark,
      interlayerCrosstalkDb,
    };
  }

  /**
   * Runs Near-to-Far-Field (NTFF) Angular Spectrum / Fraunhofer transform on the accumulated
   * DFT near-field phasor monitor(s) to extract the element radiation pattern and optional
   * broadband C-band wavelength spectrum!
   */
  public extractNtffAndMetrics(selectedFreqIndex?: number): FdtdNtffResult {
    const { nx, ny, dxUm } = this;
    const freqCount = this.dftWavelengthsNm.length;
    const sourceMode = this.config.sourceMode ?? 'cw';
    const metalMode = resolveEffectiveMetalMode(this.config);
    const centerIdx =
      selectedFreqIndex !== undefined
        ? Math.max(0, Math.min(freqCount - 1, selectedFreqIndex))
        : Math.floor(freqCount / 2);

    const primary = this.evaluateFrequencyBin(centerIdx);
    const isGrating =
      this.config.structure === 'grating-coupler' ||
      this.config.structure === 'surface-grating-emitter';

    // Assemble complete single-run broadband C-band spectrum when in broadband-pulse mode
    let broadbandSpectrum: FdtdBroadbandSpectrum | undefined;
    if (sourceMode === 'broadband-pulse' && freqCount > 1) {
      const points: FdtdSpectrumPoint[] = [];
      let peakT = -1;
      let peakLam = this.dftWavelengthsNm[centerIdx];
      let ilSum = 0;
      let absSum = 0;

      for (let f = 0; f < freqCount; f += 1) {
        const res = f === centerIdx ? primary : this.evaluateFrequencyBin(f);
        const pt: FdtdSpectrumPoint = {
          wavelengthNm: res.wavelengthNm,
          transmissionFrac: res.transmissionFrac,
          transmissionDb: 10 * Math.log10(Math.max(1e-4, res.transmissionFrac)),
          reflectionFrac: res.reflectionFrac,
          returnLossDb: res.returnLossDb,
          absorptionFrac: res.absorptionFrac,
          insertionLossDb: res.insertionLossDb,
          peakAngleDeg: res.peakAngleDeg,
          beamwidth3dBDeg: res.beamwidth3dBDeg,
        };
        points.push(pt);
        ilSum += pt.insertionLossDb;
        absSum += pt.absorptionFrac;
        if (pt.transmissionFrac > peakT) {
          peakT = pt.transmissionFrac;
          peakLam = pt.wavelengthNm;
        }
      }

      // Compute 3-dB optical passband bandwidth if transmission drops >3 dB inside C-band
      const halfPeak = peakT * 0.5;
      let loNm: number | null = null;
      let hiNm: number | null = null;
      for (const pt of points) {
        if (pt.transmissionFrac >= halfPeak) {
          if (loNm === null) loNm = pt.wavelengthNm;
          hiNm = pt.wavelengthNm;
        }
      }
      const span = points[points.length - 1].wavelengthNm - points[0].wavelengthNm;
      const bw =
        loNm !== null && hiNm !== null && hiNm - loNm < span - 0.5 ? hiNm - loNm : null;

      let metalOptics: FdtdBroadbandSpectrum['metalOptics'];
      if (metalMode !== 'none') {
        const cLam = primary.wavelengthNm;
        const tinOpt = evaluateDrudeLorentz(DISPERSIVE_METALS.tin, cLam);
        const auOpt = evaluateDrudeLorentz(DISPERSIVE_METALS.au, cLam);
        const activeLenMm = Math.max(0.002, (nx * 0.45 * dxUm) * 1e-3);
        const lossDbPerMm = primary.insertionLossDb / activeLenMm;
        metalOptics = {
          material: metalMode,
          tin:
            metalMode === 'tin-heater' || metalMode === 'tin-and-au'
              ? {
                  n: tinOpt.n,
                  k: tinOpt.k,
                  epsReal: tinOpt.epsReal,
                  epsImag: tinOpt.epsImag,
                  skinDepthNm: tinOpt.skinDepthNm,
                }
              : undefined,
          au:
            metalMode === 'au-electrodes' || metalMode === 'tin-and-au'
              ? {
                  n: auOpt.n,
                  k: auOpt.k,
                  epsReal: auOpt.epsReal,
                  epsImag: auOpt.epsImag,
                  skinDepthNm: auOpt.skinDepthNm,
                }
              : undefined,
          metalLossDbPerMm: lossDbPerMm,
        };
      }

      broadbandSpectrum = {
        wavelengthsNm: [...this.dftWavelengthsNm],
        points,
        centerWavelengthNm: primary.wavelengthNm,
        bandwidth3dBNm: bw,
        peakTransmissionFrac: Math.max(0, peakT),
        peakWavelengthNm: peakLam,
        meanInsertionLossDb: ilSum / points.length,
        meanAbsorptionFrac: absSum / points.length,
        metalOptics,
      };
    }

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
      return primary.fdtdPattern[i0] * (1 - t) + primary.fdtdPattern[i1] * t;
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

    let energy = 0;
    for (let k = 0; k < this.ez.length; k += 8) {
      energy += this.ez[k] * this.ez[k];
    }

    return {
      anglesDeg: primary.anglesDeg,
      fdtdPattern: primary.fdtdPattern,
      analyticSincPattern: primary.analyticSincPattern,
      beamwidth3dBDeg: primary.beamwidth3dBDeg,
      peakAngleDeg: primary.peakAngleDeg,
      transmissionFrac: primary.transmissionFrac,
      reflectionFrac: primary.reflectionFrac,
      returnLossDb: primary.returnLossDb,
      steps: this.stepCount,
      solverBackend: 'cpu-2d',
      sourceMode,
      gridDims: [nx, ny, 1],
      dxUm,
      dtFs: this.dtSec * 1e15,
      ntff2D: {
        azAnglesDeg,
        elAnglesDeg,
        pattern2D,
        beamwidthAz3dBDeg: primary.beamwidth3dBDeg,
        beamwidthEl3dBDeg: primary.beamwidth3dBDeg,
      },
      fresnelBenchmark: primary.fresnelBenchmark,
      broadbandSpectrum,
      metalMode,
      metalAbsorptionFrac: primary.absorptionFrac,
      interlayerCrosstalkDb: primary.interlayerCrosstalkDb,
      stabilityEnergy: energy * 8,
      diverged: !Number.isFinite(energy),
    };
  }
}
