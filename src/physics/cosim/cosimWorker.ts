/**
 * Dedicated Web Worker for Non-Blocking Tier-1 Maxwell Solvers.
 *
 * Runs 2D FDE + Electrostatic Laplace, 2.5D Crank-Nicolson BPM, and 2D Yee-Grid FDTD + NTFF
 * completely off the browser's main UI thread so the 3D Three.js optical bench stays locked
 * at 60 fps during "One Button Sims All" co-simulation.
 */
import { solveBpmDevice, type BpmConfig } from '../solvers/bpmMmiSolver';
import { solveFdeCrossSection, type FdeCrossSectionConfig } from '../solvers/fdeModeSolver';
import { CalibratedFdtdSolver, type FdtdLabConfig } from '../solvers/fdtdEmitterSolver';
import {
  runEmParameterSweep,
  type EmSweepConfig,
  type EmSweepPoint,
  type EmSweepResult,
} from '../solvers/emSceneModel';
import type { ChipMaterialStack } from '../materials/materialLibrary';
import { cFromPolar } from '../solver/complex';
import {
  computeFarFieldDiagnostics,
  computeSMatrixDiagnostics,
  type CanonicalCompactModel,
  type FarFieldCompactModel,
  type ModeFdeCompactModel,
  type SMatrixCompactModel,
  type SMatrixSample,
} from './compactModel';

export type CoSimWorkerJob =
  | {
      jobId: string;
      geometryHash: string;
      label: string;
      kind: 'fde';
      config: FdeCrossSectionConfig;
      associatedNodeIds: string[];
      tflnRole?: 'tfln-eo' | 'upper-wg' | 'buried-wg';
    }
  | {
      jobId: string;
      geometryHash: string;
      label: string;
      kind: 'bpm';
      config: BpmConfig;
      associatedNodeIds: string[];
      tflnRole?: 'mmi-1x2';
    }
  | {
      jobId: string;
      geometryHash: string;
      label: string;
      kind: 'fdtd';
      config: FdtdLabConfig;
      steps: number;
      associatedNodeIds: string[];
      tflnRole?: 'emitter-farfield';
    };

export interface CoSimWorkerRequest {
  runId: string;
  jobs: CoSimWorkerJob[];
}

export type CoSimWorkerMessage =
  | {
      type: 'progress';
      runId: string;
      completed: number;
      total: number;
      currentLabel: string;
      lastElapsedMs: number;
    }
  | {
      type: 'job-done';
      runId: string;
      jobId: string;
      geometryHash: string;
      associatedNodeIds: string[];
      tflnRole?: string;
      model: CanonicalCompactModel;
      elapsedMs: number;
    }
  | {
      type: 'done';
      runId: string;
      totalElapsedMs: number;
    }
  | {
      type: 'error';
      runId: string;
      message: string;
    };

export type SweepWorkerRequest =
  | {
      type: 'run-sweep';
      runId: string;
      config: EmSweepConfig;
      materialStack: ChipMaterialStack;
      wavelengthNm: number;
      baseFdeConfig: FdeCrossSectionConfig;
      baseBpmConfig: BpmConfig;
    }
  | {
      type: 'cancel-sweep';
      runId: string;
    };

export type SweepWorkerMessage =
  | {
      type: 'sweep-progress';
      runId: string;
      done: number;
      total: number;
      latest: EmSweepPoint;
    }
  | {
      type: 'sweep-complete';
      runId: string;
      result: EmSweepResult;
    }
  | {
      type: 'sweep-error';
      runId: string;
      message: string;
    };

/**
 * Pure synchronous execution of a single Tier-1 Maxwell job into a `CanonicalCompactModel`.
 * Shared by both the Web Worker and headless/fallback callers.
 */
export function executeTier1MaxwellJob(job: CoSimWorkerJob): {
  model: CanonicalCompactModel;
  elapsedMs: number;
} {
  const t0 = typeof performance !== 'undefined' ? performance.now() : Date.now();

  if (job.kind === 'fde') {
    const sol = solveFdeCrossSection(job.config);
    const te0 = sol.modes[0];
    const lam0 = job.config.wavelengthNm;
    const nEff0 = te0?.nEff ?? 1.62;
    const nGroup = sol.nGroup;
    const dnDlam = -(nGroup - nEff0) / Math.max(200, lam0);

    // Synthesize 5-point C-band dispersion curve around lam0 using solved n_eff & n_g
    const offsets = [-30, -15, 0, 15, 30];
    const estLoss =
      job.config.kind === 'tfln-hybrid-eo'
        ? 0.42
        : job.config.kind === 'sin-buried-strip'
          ? 0.55
          : 0.25;
    const samples = offsets.map((dLam) => ({
      wavelengthNm: lam0 + dLam,
      nEff: nEff0 + dnDlam * dLam,
      nGroup,
      dispersionPsNmKm: sol.dispersionPsNmKm,
      lossDbPerCm: estLoss,
      teFraction: 0.96,
      effectiveAreaUm2: te0?.effectiveAreaUm2,
    }));

    const model: ModeFdeCompactModel = {
      id: `cosim-fde-${job.geometryHash}`,
      name: job.label,
      kind: 'mode-fde',
      source: 'simuview-fde',
      geometryHash: job.geometryHash,
      originDetail: `2D FDE (${sol.nx}×${sol.ny})${sol.electrostatic ? ' + Laplace EO' : ''}`,
      polarization: 'TE',
      samples,
      eo: sol.electrostatic
        ? {
            vPiL_Vcm: sol.electrostatic.vPiLCm,
            vPiVolts: sol.electrostatic.vPiVolts,
            shifterLengthMm: job.config.eoLengthMm,
            electrodeGapUm: job.config.electrodeGapUm,
            gammaEo: sol.electrostatic.eoOverlapGamma,
            tflnConfinementPct: te0?.confinementTflnPct,
          }
        : undefined,
      fiberOverlap: {
        couplingLossDb: sol.fiberOverlap.totalCouplingLossDb,
        overlapPct: sol.fiberOverlap.overlapEfficiency * 100,
        returnLossDb: -10 * Math.log10(Math.max(1e-5, 1 - sol.fiberOverlap.fresnelTransmission)),
        fpMinLossDb: sol.fiberOverlap.fpMinLossDb,
        fpMaxLossDb: sol.fiberOverlap.fpMaxLossDb,
        mfdUm: sol.fiberOverlap.fiberMfdUm,
      },
      wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
      diagnostics: {
        lossAt1550Db: estLoss,
        warnings: [],
      },
      createdAt: Date.now(),
    };
    const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return { model, elapsedMs };
  }

  if (job.kind === 'bpm') {
    const sol = solveBpmDevice(job.config);
    const is3Port = job.config.device !== 'mode-taper';
    const portCount = is3Port ? 3 : 2;
    const activeLenUm =
      job.config.device === 'mmi-1x2' ? job.config.mmiLengthUm : job.config.branchLengthUm;

    const samples: SMatrixSample[] = sol.sweep.map((pt) => {
      const lamUm = pt.wavelengthNm * 1e-3;
      const phiBase = (2 * Math.PI * job.config.nCore * activeLenUm) / Math.max(0.3, lamUm);
      const dPhiRad = (pt.phaseDiffDeg * Math.PI) / 180;
      const s21 = cFromPolar(Math.sqrt(Math.max(0, pt.topPower)), phiBase);
      const s31 = cFromPolar(Math.sqrt(Math.max(0, pt.botPower)), phiBase - dPhiRad);

      if (portCount === 3) {
        const matrix = [
          [{ re: 0, im: 0 }, s21, s31],
          [s21, { re: 0, im: 0 }, { re: 0, im: 0 }],
          [s31, { re: 0, im: 0 }, { re: 0, im: 0 }],
        ];
        return { wavelengthNm: pt.wavelengthNm, matrix };
      }
      const sThru = cFromPolar(Math.sqrt(Math.max(0, pt.topPower + pt.botPower)), phiBase);
      return {
        wavelengthNm: pt.wavelengthNm,
        matrix: [
          [{ re: 0, im: 0 }, sThru],
          [sThru, { re: 0, im: 0 }],
        ],
      };
    });

    samples.sort((a, b) => a.wavelengthNm - b.wavelengthNm);
    const diagnostics = computeSMatrixDiagnostics(portCount, samples);

    const model: SMatrixCompactModel = {
      id: `cosim-bpm-${job.geometryHash}`,
      name: job.label,
      kind: 's-matrix',
      source: 'simuview-bpm',
      geometryHash: job.geometryHash,
      originDetail: `2.5D Crank-Nicolson BPM (${sol.nx}×${sol.nz}, ${samples.length} λ pts)`,
      portCount,
      portNames: portCount === 3 ? ['in', 'out-top', 'out-bot'] : ['in', 'out'],
      samples,
      wavelengthRangeNm: [samples[0].wavelengthNm, samples[samples.length - 1].wavelengthNm],
      diagnostics,
      createdAt: Date.now(),
    };
    const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
    return { model, elapsedMs };
  }

  // FDTD job
  const solver = new CalibratedFdtdSolver(job.config);
  solver.step(job.steps);
  const ntff = solver.extractNtffAndMetrics();
  const model: FarFieldCompactModel = {
    id: `cosim-fdtd-${job.geometryHash}`,
    name: job.label,
    kind: 'far-field',
    source: 'simuview-fdtd',
    geometryHash: job.geometryHash,
    originDetail: `2D Yee FDTD (${solver.nx}×${solver.ny}, ${ntff.steps} steps, Δx=60nm)`,
    wavelengthNm: job.config.wavelengthNm,
    anglesDeg: ntff.anglesDeg,
    intensityLinear: ntff.fdtdPattern,
    pattern121: ntff.fdtdPattern,
    transmissionLinear: ntff.transmissionFrac,
    returnLossDb: ntff.returnLossDb,
    emitterWidthUm: job.config.emitterWidthUm,
    wavelengthRangeNm: [job.config.wavelengthNm, job.config.wavelengthNm],
    diagnostics: computeFarFieldDiagnostics(
      ntff.fdtdPattern,
      ntff.transmissionFrac,
      ntff.returnLossDb,
    ),
    createdAt: Date.now(),
  };
  const elapsedMs = (typeof performance !== 'undefined' ? performance.now() : Date.now()) - t0;
  return { model, elapsedMs };
}

// Web Worker message handler (guards against non-Worker module imports)
if (
  typeof self !== 'undefined' &&
  typeof (self as unknown as { postMessage?: unknown }).postMessage === 'function' &&
  typeof window === 'undefined'
) {
  const cancelledSweepRuns = new Set<string>();

  self.onmessage = (ev: MessageEvent<CoSimWorkerRequest | SweepWorkerRequest>) => {
    const data = ev.data;

    if (data && typeof data === 'object' && 'type' in data) {
      if (data.type === 'cancel-sweep') {
        cancelledSweepRuns.add(data.runId);
        return;
      }

      if (data.type === 'run-sweep') {
        const { runId, config, materialStack, wavelengthNm, baseFdeConfig, baseBpmConfig } = data;
        cancelledSweepRuns.delete(runId);
        void runEmParameterSweep(
          config,
          { materialStack, wavelengthNm, baseFdeConfig, baseBpmConfig },
          {
            shouldCancel: () => cancelledSweepRuns.has(runId),
            onProgress: (done, total, latest) => {
              (self as unknown as Worker).postMessage({
                type: 'sweep-progress',
                runId,
                done,
                total,
                latest,
              } satisfies SweepWorkerMessage);
            },
          },
        )
          .then((result) => {
            cancelledSweepRuns.delete(runId);
            (self as unknown as Worker).postMessage({
              type: 'sweep-complete',
              runId,
              result,
            } satisfies SweepWorkerMessage);
          })
          .catch((err) => {
            cancelledSweepRuns.delete(runId);
            (self as unknown as Worker).postMessage({
              type: 'sweep-error',
              runId,
              message: err instanceof Error ? err.message : String(err),
            } satisfies SweepWorkerMessage);
          });
        return;
      }
    }

    const { runId, jobs } = data as CoSimWorkerRequest;
    const tRun0 = performance.now();
    try {
      for (let i = 0; i < jobs.length; i += 1) {
        const job = jobs[i];
        (self as unknown as Worker).postMessage({
          type: 'progress',
          runId,
          completed: i,
          total: jobs.length,
          currentLabel: job.label,
          lastElapsedMs: 0,
        } satisfies CoSimWorkerMessage);

        const { model, elapsedMs } = executeTier1MaxwellJob(job);

        (self as unknown as Worker).postMessage({
          type: 'job-done',
          runId,
          jobId: job.jobId,
          geometryHash: job.geometryHash,
          associatedNodeIds: job.associatedNodeIds,
          tflnRole: job.tflnRole,
          model,
          elapsedMs,
        } satisfies CoSimWorkerMessage);

        (self as unknown as Worker).postMessage({
          type: 'progress',
          runId,
          completed: i + 1,
          total: jobs.length,
          currentLabel: job.label,
          lastElapsedMs: elapsedMs,
        } satisfies CoSimWorkerMessage);
      }

      (self as unknown as Worker).postMessage({
        type: 'done',
        runId,
        totalElapsedMs: performance.now() - tRun0,
      } satisfies CoSimWorkerMessage);
    } catch (err) {
      (self as unknown as Worker).postMessage({
        type: 'error',
        runId,
        message: err instanceof Error ? err.message : String(err),
      } satisfies CoSimWorkerMessage);
    }
  };
}
