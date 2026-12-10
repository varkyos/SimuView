/**
 * Physics Lab -> CanonicalCompactModel Builders.
 *
 * Converts interactive Physics Lab simulation outputs (2D FDE + Laplace + Fiber Overlap,
 * 2.5D BPM MMI/Y-Branch, and 2D/3D FDTD + NTFF + Broadband DFT) into canonical compact
 * models ready for `registerExternalCompactModel(...)` and binding to any circuit node,
 * fiber-to-chip connection transition, or TFLN 4x4 OPA role.
 */
import { cFromPolar } from '../solver/complex';
import type { FdtdNtffResult } from '../solvers/fdtdEmitterSolver';
import {
  computeFarFieldDiagnostics,
  computeSMatrixDiagnostics,
  resampleFarFieldTo121,
  type FarFieldCompactModel,
  type ModeFdeCompactModel,
  type SMatrixCompactModel,
  type SMatrixSample,
} from './compactModel';

export interface FdeLabModelOptions {
  label: string;
  wavelengthNm: number;
  nEff: number;
  nGroup?: number;
  dispersionPsNmKm?: number;
  lossDbPerCm?: number;
  polarization?: 'TE' | 'TM' | 'hybrid';
  eoVpiVolts?: number;
  eoVpiLVcm?: number;
  eoShifterLengthMm?: number;
  eoElectrodeGapUm?: number;
  eoGamma?: number;
  tflnConfinementPct?: number;
  fiberOverlap?: {
    couplingLossDb: number;
    overlapPct: number;
    returnLossDb?: number;
    fpMinLossDb?: number;
    fpMaxLossDb?: number;
    mfdUm?: number;
  };
}

export interface BpmLabModelOptions {
  label: string;
  wavelengthNm: number;
  excessLossDb: number;
  splitImbalanceDb?: number;
  ports?: 2 | 3;
  wavelengthsNm?: number[];
  transmissionDbByLambda?: number[];
}

export interface FdtdLabModelOptions {
  label: string;
  structure: string;
  engine: 'webgpu-3d' | 'cpu-2d';
  wavelengthNm: number;
  ntff: FdtdNtffResult;
  emitterWidthUm?: number;
}

function makeModelId(prefix: string): string {
  return `${prefix}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
}

const EMITTER_FDTD_STRUCTURES = new Set<string>([
  'nano-antenna-emitter',
  'emitter-unit-cell-3x',
  'surface-grating-emitter',
  'bilevel-endfire-facet',
]);

/**
 * Build a `ModeFdeCompactModel` from an interactive Physics Lab 2D FDE (+ Laplace EO / Fiber Overlap) run.
 */
export function buildFdeLabCompactModel(opts: FdeLabModelOptions): ModeFdeCompactModel {
  const lam0 = Number.isFinite(opts.wavelengthNm) ? opts.wavelengthNm : 1550;
  const nEff0 = Number.isFinite(opts.nEff) ? opts.nEff : 1.62;
  const nGroup = opts.nGroup !== undefined && Number.isFinite(opts.nGroup) ? opts.nGroup : nEff0 * 1.15;
  const lossDbPerCm = opts.lossDbPerCm !== undefined && Number.isFinite(opts.lossDbPerCm) ? opts.lossDbPerCm : 0.35;
  const dispersionPsNmKm = opts.dispersionPsNmKm ?? 0;
  const dnDlam = -(nGroup - nEff0) / Math.max(200, lam0);

  const offsets = [-30, -15, 0, 15, 30];
  const samples = offsets.map((dLam) => ({
    wavelengthNm: lam0 + dLam,
    nEff: nEff0 + dnDlam * dLam,
    nGroup,
    dispersionPsNmKm,
    lossDbPerCm,
    teFraction: opts.polarization === 'TM' ? 0.05 : 0.96,
  }));

  const eo =
    opts.eoVpiVolts !== undefined && Number.isFinite(opts.eoVpiVolts)
      ? {
          vPiL_Vcm:
            opts.eoVpiLVcm !== undefined && Number.isFinite(opts.eoVpiLVcm)
              ? opts.eoVpiLVcm
              : opts.eoVpiVolts * ((opts.eoShifterLengthMm ?? 3.6) / 10),
          vPiVolts: opts.eoVpiVolts,
          shifterLengthMm: opts.eoShifterLengthMm ?? 3.6,
          electrodeGapUm: opts.eoElectrodeGapUm ?? 4.5,
          gammaEo: opts.eoGamma,
          tflnConfinementPct: opts.tflnConfinementPct,
        }
      : undefined;

  const fiberOverlap = opts.fiberOverlap
    ? {
        couplingLossDb: Math.max(0, opts.fiberOverlap.couplingLossDb),
        overlapPct: Math.max(0, Math.min(100, opts.fiberOverlap.overlapPct)),
        returnLossDb: opts.fiberOverlap.returnLossDb ?? 40,
        fpMinLossDb: opts.fiberOverlap.fpMinLossDb ?? Math.max(0, opts.fiberOverlap.couplingLossDb),
        fpMaxLossDb: opts.fiberOverlap.fpMaxLossDb ?? Math.max(0, opts.fiberOverlap.couplingLossDb),
        mfdUm: opts.fiberOverlap.mfdUm ?? 4.1,
      }
    : undefined;

  return {
    id: makeModelId('lab-fde'),
    name: opts.label,
    kind: 'mode-fde',
    source: 'simuview-fde',
    originDetail: `Physics Lab 2D FDE${eo ? ' + Laplace EO' : ''}${fiberOverlap ? ' + Fiber Overlap' : ''}`,
    polarization: opts.polarization ?? 'TE',
    samples,
    eo,
    fiberOverlap,
    wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
    diagnostics: {
      lossAt1550Db: fiberOverlap ? fiberOverlap.couplingLossDb : lossDbPerCm,
      returnLossAt1550Db: fiberOverlap?.returnLossDb,
      warnings: [],
    },
    createdAt: Date.now(),
  };
}

/**
 * Build an `SMatrixCompactModel` (2-port or 3-port) from an interactive Physics Lab 2.5D BPM run.
 */
export function buildBpmLabCompactModel(opts: BpmLabModelOptions): SMatrixCompactModel {
  const portCount = opts.ports ?? 3;
  const imbDb = opts.splitImbalanceDb ?? 0;
  const ratioTopToBot = Math.pow(10, imbDb / 10);
  const splitTop = ratioTopToBot / (1 + ratioTopToBot);
  const splitBot = 1 - splitTop;

  const makeSample = (wavelengthNm: number, totalLossDb: number): SMatrixSample => {
    const trans = Math.pow(10, -Math.max(0, totalLossDb) / 10);
    if (portCount === 3) {
      const s21 = cFromPolar(Math.sqrt(Math.max(0, trans * splitTop)), 0);
      const s31 = cFromPolar(Math.sqrt(Math.max(0, trans * splitBot)), 0);
      return {
        wavelengthNm,
        matrix: [
          [{ re: 0, im: 0 }, s21, s31],
          [s21, { re: 0, im: 0 }, { re: 0, im: 0 }],
          [s31, { re: 0, im: 0 }, { re: 0, im: 0 }],
        ],
      };
    }
    const s21 = cFromPolar(Math.sqrt(Math.max(0, trans)), 0);
    return {
      wavelengthNm,
      matrix: [
        [{ re: 0, im: 0 }, s21],
        [s21, { re: 0, im: 0 }],
      ],
    };
  };

  let samples: SMatrixSample[];
  if (
    opts.wavelengthsNm &&
    opts.transmissionDbByLambda &&
    opts.wavelengthsNm.length > 0 &&
    opts.wavelengthsNm.length === opts.transmissionDbByLambda.length
  ) {
    samples = opts.wavelengthsNm
      .map((wl, i) => makeSample(wl, Math.max(0, -opts.transmissionDbByLambda![i])))
      .sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  } else {
    samples = [makeSample(opts.wavelengthNm, opts.excessLossDb)];
  }

  const diagnostics = computeSMatrixDiagnostics(portCount, samples);

  return {
    id: makeModelId('lab-bpm'),
    name: opts.label,
    kind: 's-matrix',
    source: 'simuview-bpm',
    originDetail: `Physics Lab 2.5D BPM (${portCount}-port, ${samples.length} λ pt${samples.length === 1 ? '' : 's'})`,
    portCount,
    portNames: portCount === 3 ? ['in', 'out-top', 'out-bot'] : ['in', 'out'],
    samples,
    wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
    diagnostics,
    createdAt: Date.now(),
  };
}

/**
 * Build a 2-port `SMatrixCompactModel` (insertion & return loss, broadband when available)
 * from a Physics Lab 2D/3D FDTD run — ideal for edge couplers, grating couplers, tapers, and inline blocks.
 */
export function buildFdtdSMatrixModel(opts: FdtdLabModelOptions): SMatrixCompactModel {
  const { ntff, engine, structure, wavelengthNm } = opts;
  const engineLabel = engine === 'webgpu-3d' ? '3D WebGPU FDTD' : '2D CPU FDTD';

  const make2Port = (wl: number, transFrac: number, reflFrac: number): SMatrixSample => {
    const tMag = Math.sqrt(Math.max(0, Math.min(1, transFrac)));
    const rMag = Math.sqrt(Math.max(0, Math.min(1, reflFrac)));
    const s11 = { re: rMag, im: 0 };
    const s21 = { re: tMag, im: 0 };
    return {
      wavelengthNm: wl,
      matrix: [
        [s11, s21],
        [s21, s11],
      ],
    };
  };

  let samples: SMatrixSample[];
  if (ntff.broadbandSpectrum && ntff.broadbandSpectrum.points.length > 0) {
    samples = ntff.broadbandSpectrum.points
      .map((pt) => make2Port(pt.wavelengthNm, pt.transmissionFrac, pt.reflectionFrac))
      .sort((a, b) => a.wavelengthNm - b.wavelengthNm);
  } else {
    samples = [make2Port(wavelengthNm, ntff.transmissionFrac, ntff.reflectionFrac)];
  }

  const diagnostics = computeSMatrixDiagnostics(2, samples);

  return {
    id: makeModelId('lab-fdtd-s'),
    name: opts.label,
    kind: 's-matrix',
    source: 'simuview-fdtd',
    originDetail: `Physics Lab ${engineLabel} (${structure}, ${ntff.steps} steps, ${samples.length} λ pt${samples.length === 1 ? '' : 's'})`,
    portCount: 2,
    portNames: ['in', 'out'],
    samples,
    wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
    diagnostics,
    createdAt: Date.now(),
  };
}

/**
 * Build a `FarFieldCompactModel` (angular NTFF radiation pattern + insertion/return loss)
 * from a Physics Lab 2D/3D FDTD emitter run.
 */
export function buildFdtdFarFieldModel(opts: FdtdLabModelOptions): FarFieldCompactModel {
  const { ntff, engine, structure, wavelengthNm } = opts;
  const engineLabel = engine === 'webgpu-3d' ? '3D WebGPU FDTD' : '2D CPU FDTD';
  const pattern121 =
    ntff.fdtdPattern.length === 121
      ? [...ntff.fdtdPattern]
      : resampleFarFieldTo121(ntff.anglesDeg, ntff.fdtdPattern);

  return {
    id: makeModelId('lab-fdtd-ff'),
    name: opts.label,
    kind: 'far-field',
    source: 'simuview-fdtd',
    originDetail: `Physics Lab ${engineLabel} (${structure}, ${ntff.steps} steps)`,
    wavelengthNm,
    anglesDeg: [...ntff.anglesDeg],
    intensityLinear: [...ntff.fdtdPattern],
    pattern121,
    transmissionLinear: ntff.transmissionFrac,
    returnLossDb: ntff.returnLossDb,
    emitterWidthUm: opts.emitterWidthUm,
    wavelengthRangeNm: [wavelengthNm, wavelengthNm],
    diagnostics: computeFarFieldDiagnostics(pattern121, ntff.transmissionFrac, ntff.returnLossDb),
    createdAt: Date.now(),
  };
}

/**
 * Convenience dispatcher: returns a `FarFieldCompactModel` for emitter structures
 * or a 2-port `SMatrixCompactModel` for edge couplers, gratings, and inline devices.
 */
export function buildFdtdLabCompactModel(
  opts: FdtdLabModelOptions,
): SMatrixCompactModel | FarFieldCompactModel {
  if (EMITTER_FDTD_STRUCTURES.has(opts.structure)) {
    return buildFdtdFarFieldModel(opts);
  }
  return buildFdtdSMatrixModel(opts);
}
