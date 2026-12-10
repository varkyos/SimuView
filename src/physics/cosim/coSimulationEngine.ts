/**
 * Two-Tier Hierarchical Co-Simulation Orchestrator ("One Button Sims All").
 *
 * Bridges Tier-1 on-chip Maxwell solvers (2D FDE+Laplace, 2.5D BPM, 2D Yee FDTD) and
 * external Lumerical/Tidy3D imports with Tier-2 system-level optical bench simulation
 * (`circuitSolver.ts` + `tflnOpa4x4.ts` + 3D VRC4 Far-Field projection).
 *
 * Key design principles:
 *   1. Geometry-Hashed Deduplication: Identical microstructures (e.g., 15 identical 1x2 MMIs
 *      or 16 identical TFLN EO phase shifters) share a single Tier-1 solve.
 *   2. External Model Precedence: Any node or TFLN role bound to an imported Lumerical/Tidy3D
 *      model skips the built-in solver and injects the external 3D result directly.
 *   3. Non-Blocking Web Worker Execution: Runs FDE/BPM/FDTD off the main thread while streaming
 *      live progress to the HUD, with automatic synchronous fallback for headless tests.
 */
import { getCatalogItem } from '../../catalog';
import { resolveNodePhysics } from '../../catalog/skinPresets';
import type { CircuitNode, SimuViewCircuit } from '../../circuit/circuitSchema';
import type { OpticalParams, TflnOpaConfig } from '../../types/optics';
import type { PhysicsPrimitiveType } from '../primitives';
import { createDefaultBpmConfig } from '../solvers/bpmMmiSolver';
import { createDefaultFdeConfig } from '../solvers/fdeModeSolver';
import { createDefaultFdtdLabConfig } from '../solvers/fdtdEmitterSolver';
import { createDefaultTflnOpaConfig } from '../tflnOpa4x4';
import {
  evaluateModeFdeAtWavelength,
  evaluateSMatrixAtWavelength,
  type CanonicalCompactModel,
  type FarFieldCompactModel,
  type ModeFdeCompactModel,
  type SMatrixCompactModel,
} from './compactModel';
import {
  getCompiledCompactModelByHash,
  getNodeBoundModelId,
  getTflnRoleBoundModel,
  resolveActiveNodeCompactModel,
  storeCompiledCompactModel,
} from './compactModelRegistry';
import {
  executeTier1MaxwellJob,
  type CoSimWorkerJob,
  type CoSimWorkerMessage,
} from './cosimWorker';

export const TIER1_CHIP_PRIMITIVES: ReadonlySet<PhysicsPrimitiveType> = new Set([
  'mmi-splitter',
  'y-junction',
  'eo-phase-shifter',
  'waveguide',
  'opa-array',
]);

export interface CoSimProgress {
  running: boolean;
  paused?: boolean;
  cancelled?: boolean;
  completed: number;
  total: number;
  currentLabel: string;
  elapsedMs: number;
  estimatedRemainingMs?: number | null;
}

export interface CoSimControl {
  isPaused: () => boolean;
  waitWhilePaused: () => Promise<boolean>;
  isCancelled: () => boolean;
  onRegisterAbort?: (abortFn: () => void) => void;
}

export interface CoSimStageSummary {
  label: string;
  source: 'solved' | 'cache-hit' | 'external-import';
  modelKind: CanonicalCompactModel['kind'];
  elapsedMs: number;
  summaryMetric: string;
}

export interface CoSimRunReport {
  timestamp: number;
  totalElapsedMs: number;
  solvedCount: number;
  cacheHitCount: number;
  externalCount: number;
  cancelled?: boolean;
  stages: CoSimStageSummary[];
  tflnConfigPatch: Partial<TflnOpaConfig> | null;
}

export interface CircuitCoSimStatus {
  state: 'synced' | 'stale' | 'analytic';
  totalChipNodes: number;
  maxwellCachedCount: number;
  externalImportCount: number;
  staleCount: number;
  analyticCount: number;
}

function numVal(
  bag: Record<string, number | string | boolean>,
  key: string,
  fallback: number,
): number {
  const v = bag[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function r2(n: number): string {
  return Number.isFinite(n) ? n.toFixed(2) : '0.00';
}

/**
 * Compute a deterministic physical geometry+stack fingerprint for any Tier-1 chip node.
 * Excludes dynamic tuning variables (like drive voltage or steering phase) so live slider
 * sweeps remain 60 fps cache hits!
 */
export function computeNodeGeometryHash(
  node: CircuitNode,
  primitiveType: PhysicsPrimitiveType,
  physics: Record<string, number | string | boolean>,
  params: { wavelengthNm: number; emitterPitchUm?: number; tflnConfig?: TflnOpaConfig },
): string | null {
  if (!TIER1_CHIP_PRIMITIVES.has(primitiveType)) return null;
  const lamBucket = Math.round(params.wavelengthNm / 5) * 5; // 5 nm bucket for broadband cache stability

  if (primitiveType === 'mmi-splitter') {
    const w = numVal(physics, 'mmiWidthUm', 6.0);
    const l = numVal(physics, 'mmiLengthUm', 22.8);
    const nc = numVal(physics, 'nCore', 1.794);
    const aw = numVal(physics, 'accessWidthUm', 1.0);
    return `mmi|w=${r2(w)}|l=${r2(l)}|nc=${nc.toFixed(3)}|aw=${r2(aw)}|lam=${lamBucket}`;
  }

  if (primitiveType === 'y-junction') {
    const bl = numVal(physics, 'branchLengthUm', 28.0);
    const bg = numVal(physics, 'bluntGapUm', 0.18);
    return `ybr|l=${r2(bl)}|bg=${bg.toFixed(3)}|lam=${lamBucket}`;
  }

  if (primitiveType === 'eo-phase-shifter') {
    const len = numVal(physics, 'lengthMm', 3.6);
    const gap = numVal(physics, 'electrodeGapUm', 4.5);
    const w = numVal(physics, 'widthUm', 1.0);
    return `eo|l=${r2(len)}|g=${r2(gap)}|w=${r2(w)}|lam=${lamBucket}`;
  }

  if (primitiveType === 'waveguide') {
    const w = numVal(physics, 'widthUm', 1.0);
    const h = numVal(physics, 'heightUm', 0.3);
    const kind = w <= 0.65 ? 'buried' : 'upper';
    return `wg|${kind}|w=${r2(w)}|h=${r2(h)}|lam=${lamBucket}`;
  }

  if (primitiveType === 'opa-array') {
    const cfg = params.tflnConfig ?? createDefaultTflnOpaConfig();
    const ew = numVal(physics, 'emitterWidthUm', cfg.emitterWidthUm);
    const pitch = numVal(physics, 'pitchUm', params.emitterPitchUm ?? 2.0);
    return `opa-em|ew=${r2(ew)}|p=${r2(pitch)}|lam=${lamBucket}`;
  }

  return `${primitiveType}|${node.partNumber}|lam=${lamBucket}`;
}

/**
 * Inspect the active circuit & registry to report whether Tier-1 physics is
 * fully synced, stale after geometry edits, or still analytic-only.
 */
export function computeCircuitCoSimStatus(
  circuit: SimuViewCircuit,
  params: OpticalParams,
): CircuitCoSimStatus {
  let totalChipNodes = 0;
  let maxwellCachedCount = 0;
  let externalImportCount = 0;
  let staleCount = 0;
  let analyticCount = 0;

  for (const node of circuit.nodes) {
    const item = getCatalogItem(node.partNumber);
    if (!item) continue;
    const resolved = resolveNodePhysics(node, item);
    if (!TIER1_CHIP_PRIMITIVES.has(resolved.primitiveType)) continue;

    totalChipNodes += 1;
    const hash = computeNodeGeometryHash(node, resolved.primitiveType, resolved.physics, params);
    const active = resolveActiveNodeCompactModel(node.id, hash);
    if (active.backing === 'external-import') externalImportCount += 1;
    else if (active.backing === 'maxwell-cached') maxwellCachedCount += 1;
    else if (active.backing === 'stale') staleCount += 1;
    else analyticCount += 1;
  }

  // Also check TFLN 4x4 implicit subsystems when in TFLN mode even if modeled as a single OPA node
  const state: CircuitCoSimStatus['state'] =
    totalChipNodes === 0
      ? 'synced'
      : staleCount > 0
        ? 'stale'
        : analyticCount === 0
          ? 'synced'
          : maxwellCachedCount + externalImportCount > 0
            ? 'stale'
            : 'analytic';

  return {
    state,
    totalChipNodes,
    maxwellCachedCount,
    externalImportCount,
    staleCount,
    analyticCount,
  };
}

/**
 * Extract a `Partial<TflnOpaConfig>` patch from any active TFLN role bindings (external Lumerical/Tidy3D)
 * or newly compiled Tier-1 Maxwell models. External bindings always take precedence!
 */
export function buildTflnConfigPatchFromModels(
  params: OpticalParams,
  compiledRoleModels?: Partial<Record<'mmi-1x2' | 'tfln-eo' | 'upper-wg' | 'buried-wg' | 'emitter-farfield', CanonicalCompactModel>>,
): Partial<TflnOpaConfig> {
  const lamNm = params.wavelengthNm;
  const patch: Partial<TflnOpaConfig> = {};

  const pickModel = (
    role: 'mmi-1x2' | 'tfln-eo' | 'upper-wg' | 'buried-wg' | 'emitter-farfield',
  ): CanonicalCompactModel | undefined => {
    return getTflnRoleBoundModel(role) ?? compiledRoleModels?.[role];
  };

  // 1. MMI 1x2 S-matrix -> per-stage excess loss & imbalance
  const mmiModel = pickModel('mmi-1x2');
  if (mmiModel && mmiModel.kind === 's-matrix') {
    const mat = evaluateSMatrixAtWavelength(mmiModel as SMatrixCompactModel, lamNm);
    const s21 = mat[1]?.[0] ?? { re: 0.68, im: 0 };
    const s31 = mat[2]?.[0] ?? s21;
    const pTop = s21.re * s21.re + s21.im * s21.im;
    const pBot = s31.re * s31.re + s31.im * s31.im;
    const totalT = Math.max(1e-4, pTop + pBot);
    patch.mmiExcessLossDbPerStage = Number((-10 * Math.log10(totalT)).toFixed(3));
    if (pTop > 1e-6 && pBot > 1e-6) {
      patch.mmiSplitImbalanceDb = Number(Math.abs(10 * Math.log10(pTop / pBot)).toFixed(3));
    }
  }

  // 2. TFLN Hybrid EO Mode + Laplace -> nEffHybridEo + V_pi
  const eoModel = pickModel('tfln-eo');
  if (eoModel && eoModel.kind === 'mode-fde') {
    const ev = evaluateModeFdeAtWavelength(eoModel as ModeFdeCompactModel, lamNm);
    patch.fdeNEffHybridEoOverride = Number(ev.nEff.toFixed(4));
    if (ev.vPiVolts !== undefined && Number.isFinite(ev.vPiVolts)) {
      patch.eoVpiVolts = Number(ev.vPiVolts.toFixed(2));
    }
    if (Number.isFinite(ev.lossDbPerCm)) {
      patch.eoPropagationLossDbPerCm = Number(ev.lossDbPerCm.toFixed(2));
    }
  }

  // 3. Upper 1.0 um Si3N4 routing waveguide
  const upModel = pickModel('upper-wg');
  if (upModel && upModel.kind === 'mode-fde') {
    const ev = evaluateModeFdeAtWavelength(upModel as ModeFdeCompactModel, lamNm);
    patch.fdeNEffUpperOverride = Number(ev.nEff.toFixed(4));
  }

  // 4. Lower buried 0.5 um Si3N4 corridor waveguide
  const burModel = pickModel('buried-wg');
  if (burModel && burModel.kind === 'mode-fde') {
    const ev = evaluateModeFdeAtWavelength(burModel as ModeFdeCompactModel, lamNm);
    patch.fdeNEffBuriedOverride = Number(ev.nEff.toFixed(4));
  }

  // 5. Emitter Far-Field NTFF -> 121-point element pattern on 3D VRC4 + Far-Field Monitor
  const ffModel = pickModel('emitter-farfield');
  if (ffModel && ffModel.kind === 'far-field') {
    const ff = ffModel as FarFieldCompactModel;
    patch.fdtdElementPattern121 = [...ff.pattern121];
    const tag =
      ff.source === 'simuview-fdtd'
        ? `Co-Sim FDTD (${ff.diagnostics.bandwidth3dB ?? 70}° BW)`
        : `${ff.source.toUpperCase()}: ${ff.name} (${ff.diagnostics.bandwidth3dB ?? 70}° BW)`;
    patch.fdtdElementLabel = tag;
  }

  return patch;
}

function summarizeModelMetric(model: CanonicalCompactModel): string {
  if (model.kind === 's-matrix') {
    const el = model.diagnostics.lossAt1550Db;
    const imb = model.diagnostics.splitImbalanceDb;
    return `EL ${el !== undefined ? el.toFixed(2) : '—'} dB${imb !== undefined ? ` · Imb ${imb.toFixed(2)} dB` : ''}`;
  }
  if (model.kind === 'mode-fde') {
    const nEff = model.samples[Math.floor(model.samples.length / 2)]?.nEff;
    const vpi = model.eo?.vPiVolts;
    return `n_eff ${nEff !== undefined ? nEff.toFixed(4) : '—'}${vpi !== undefined ? ` · Vπ ${vpi.toFixed(2)} V` : ''}`;
  }
  if (model.kind === 'far-field') {
    return `3-dB BW ${model.diagnostics.bandwidth3dB ?? '—'}° · RL ${model.diagnostics.returnLossAt1550Db?.toFixed(1) ?? '—'} dB`;
  }
  return `Loss ${model.diagnostics.lossAt1550Db?.toFixed(2) ?? '—'} dB`;
}

// Reusable singleton Web Worker (lazy-initialized in browser environments)
let sharedWorker: Worker | null = null;
function getCoSimWorker(): Worker | null {
  if (typeof Worker === 'undefined' || typeof window === 'undefined') return null;
  if (!sharedWorker) {
    try {
      sharedWorker = new Worker(new URL('./cosimWorker.ts', import.meta.url), {
        type: 'module',
      });
    } catch {
      return null;
    }
  }
  return sharedWorker;
}

function terminateCoSimWorker(): void {
  if (sharedWorker) {
    try {
      sharedWorker.terminate();
    } catch {
      // ignore termination errors
    }
    sharedWorker = null;
  }
}

function priorJobDurationMs(job: CoSimWorkerJob): number {
  if (job.kind === 'fdtd') return 780;
  if (job.kind === 'bpm') return 320;
  return 210;
}

/**
 * Execute "One Button Sims All" Two-Tier Co-Simulation across the entire active circuit.
 *
 * 1. Scans all Tier-1 on-chip nodes (plus the 4×4 TFLN OPA sub-blocks if present).
 * 2. Deduplicates identical geometries by hash and honors pinned Lumerical/Tidy3D imports.
 * 3. Runs uncached Maxwell jobs in a dedicated Web Worker with live progress, ETA, pause, and cancel support.
 * 4. Populates `compactModelRegistry` and returns the TFLN patch + run telemetry report.
 */
export async function runFullCoSimulation(
  circuit: SimuViewCircuit,
  params: OpticalParams,
  options: {
    forceRecompute?: boolean;
    onProgress?: (progress: CoSimProgress) => void;
    control?: CoSimControl;
  } = {},
): Promise<CoSimRunReport> {
  const { forceRecompute = false, onProgress, control } = options;
  const tStart = typeof performance !== 'undefined' ? performance.now() : Date.now();
  const stages: CoSimStageSummary[] = [];
  const jobsByHash = new Map<string, CoSimWorkerJob>();
  const compiledRoleModels: Partial<
    Record<'mmi-1x2' | 'tfln-eo' | 'upper-wg' | 'buried-wg' | 'emitter-farfield', CanonicalCompactModel>
  > = {};

  let cacheHitCount = 0;
  let externalCount = 0;
  let hasOpaNode = false;

  const enqueueOrReuse = (job: CoSimWorkerJob) => {
    const existingQueued = jobsByHash.get(job.geometryHash);
    if (existingQueued) {
      for (const nid of job.associatedNodeIds) {
        if (!existingQueued.associatedNodeIds.includes(nid)) {
          existingQueued.associatedNodeIds.push(nid);
        }
      }
      if (job.tflnRole && !existingQueued.tflnRole) {
        (existingQueued as { tflnRole?: string }).tflnRole = job.tflnRole;
      }
      return;
    }

    if (!forceRecompute) {
      const cached = getCompiledCompactModelByHash(job.geometryHash);
      if (cached) {
        // Refresh node association in case a newly placed node shares an existing geometry hash
        storeCompiledCompactModel(job.geometryHash, cached, job.associatedNodeIds);
        if (job.tflnRole) compiledRoleModels[job.tflnRole] = cached;
        cacheHitCount += 1;
        stages.push({
          label: job.label,
          source: 'cache-hit',
          modelKind: cached.kind,
          elapsedMs: 0,
          summaryMetric: summarizeModelMetric(cached),
        });
        return;
      }
    }

    jobsByHash.set(job.geometryHash, job);
  };

  // ── 1. Scan all circuit nodes for Tier-1 chip microstructures ──
  for (const node of circuit.nodes) {
    const item = getCatalogItem(node.partNumber);
    if (!item) continue;
    const resolved = resolveNodePhysics(node, item);
    const pType = resolved.primitiveType;
    if (!TIER1_CHIP_PRIMITIVES.has(pType)) continue;
    if (pType === 'opa-array') hasOpaNode = true;

    const hash = computeNodeGeometryHash(node, pType, resolved.physics, params);
    if (!hash) continue;

    // Respect pinned external import (Lumerical / Tidy3D)
    const boundId = getNodeBoundModelId(node.id);
    if (boundId) {
      const resolvedModel = resolveActiveNodeCompactModel(node.id, hash);
      if (resolvedModel.model) {
        externalCount += 1;
        stages.push({
          label: `${node.label ?? node.partNumber} (${resolvedModel.model.source.toUpperCase()})`,
          source: 'external-import',
          modelKind: resolvedModel.model.kind,
          elapsedMs: 0,
          summaryMetric: summarizeModelMetric(resolvedModel.model),
        });
        continue;
      }
    }

    if (pType === 'mmi-splitter') {
      const cfg = createDefaultBpmConfig('mmi-1x2');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.mmiWidthUm = numVal(resolved.physics, 'mmiWidthUm', 6.0);
      cfg.mmiLengthUm = numVal(resolved.physics, 'mmiLengthUm', 22.8);
      cfg.nCore = numVal(resolved.physics, 'nCore', 1.794);
      cfg.accessWidthUm = numVal(resolved.physics, 'accessWidthUm', 1.0);
      cfg.portOffsetUm = cfg.mmiWidthUm * 0.25;
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2.5D BPM · 1×2 MMI (${cfg.mmiWidthUm.toFixed(1)}×${cfg.mmiLengthUm.toFixed(1)} µm)`,
        kind: 'bpm',
        config: cfg,
        associatedNodeIds: [node.id],
        tflnRole: 'mmi-1x2',
      });
    } else if (pType === 'y-junction') {
      const cfg = createDefaultBpmConfig('y-junction');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.branchLengthUm = numVal(resolved.physics, 'branchLengthUm', 28.0);
      cfg.gapOrBluntUm = numVal(resolved.physics, 'bluntGapUm', 0.18);
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2.5D BPM · Y-Branch (blunt ${(cfg.gapOrBluntUm * 1000).toFixed(0)} nm)`,
        kind: 'bpm',
        config: cfg,
        associatedNodeIds: [node.id],
      });
    } else if (pType === 'eo-phase-shifter') {
      const cfg = createDefaultFdeConfig('tfln-hybrid-eo');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.eoLengthMm = numVal(resolved.physics, 'lengthMm', 3.6);
      cfg.electrodeGapUm = numVal(resolved.physics, 'electrodeGapUm', 4.5);
      cfg.coreWidthUm = numVal(resolved.physics, 'widthUm', 1.0);
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2D FDE+Laplace · TFLN EO (${cfg.eoLengthMm.toFixed(1)} mm)`,
        kind: 'fde',
        config: cfg,
        associatedNodeIds: [node.id],
        tflnRole: 'tfln-eo',
      });
    } else if (pType === 'waveguide') {
      const w = numVal(resolved.physics, 'widthUm', 1.0);
      const isBuried = w <= 0.65;
      const cfg = createDefaultFdeConfig(isBuried ? 'sin-buried-strip' : 'sin-upper-strip');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.coreWidthUm = w;
      cfg.coreHeightUm = numVal(resolved.physics, 'heightUm', 0.3);
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2D FDE · ${isBuried ? 'Buried' : 'Upper'} Si₃N₄ WG (${w.toFixed(2)} µm)`,
        kind: 'fde',
        config: cfg,
        associatedNodeIds: [node.id],
        tflnRole: isBuried ? 'buried-wg' : 'upper-wg',
      });
    } else if (pType === 'opa-array') {
      if (getTflnRoleBoundModel('emitter-farfield')) {
        // External Tidy3D/Lumerical emitter far-field takes precedence; skip FDTD job
        continue;
      }
      const tfln = params.tflnConfig ?? createDefaultTflnOpaConfig();
      const cfg = createDefaultFdtdLabConfig('nano-antenna-emitter');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.emitterWidthUm = numVal(resolved.physics, 'emitterWidthUm', tfln.emitterWidthUm);
      cfg.pitchUm = numVal(resolved.physics, 'pitchUm', params.emitterPitchUm);
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2D Yee FDTD · ${cfg.emitterWidthUm.toFixed(1)} µm Emitter NTFF`,
        kind: 'fdtd',
        config: cfg,
        steps: 360,
        associatedNodeIds: [node.id],
        tflnRole: 'emitter-farfield',
      });
    }
  }

  // ── 2. If the bench includes the integrated 4×4 TFLN OPA chip, ensure its internal subsystems are also solved ──
  if (hasOpaNode || params.opaArchitecture === 'tfln-4x4') {
    const tfln = params.tflnConfig ?? createDefaultTflnOpaConfig();
    const lamBucket = Math.round(params.wavelengthNm / 5) * 5;

    // 2a. Internal 1x2 MMI stage (unless externally bound or already queued)
    const extMmi = getTflnRoleBoundModel('mmi-1x2');
    if (extMmi) {
      externalCount += 1;
      stages.push({
        label: `TFLN 1×16 MMI Tree (${extMmi.source.toUpperCase()})`,
        source: 'external-import',
        modelKind: extMmi.kind,
        elapsedMs: 0,
        summaryMetric: summarizeModelMetric(extMmi),
      });
    } else if (!Array.from(jobsByHash.values()).some((j) => j.tflnRole === 'mmi-1x2') && !compiledRoleModels['mmi-1x2']) {
      const cfg = createDefaultBpmConfig('mmi-1x2');
      cfg.wavelengthNm = params.wavelengthNm;
      const hash = `tfln-mmi|w=6.00|l=22.80|lam=${lamBucket}`;
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: '2.5D BPM · TFLN 1×16 Tree MMI Stage',
        kind: 'bpm',
        config: cfg,
        associatedNodeIds: [],
        tflnRole: 'mmi-1x2',
      });
    }

    // 2b. Internal TFLN Hybrid EO Phase Shifter
    const extEo = getTflnRoleBoundModel('tfln-eo');
    if (extEo) {
      externalCount += 1;
      stages.push({
        label: `TFLN EO Shifter (${extEo.source.toUpperCase()})`,
        source: 'external-import',
        modelKind: extEo.kind,
        elapsedMs: 0,
        summaryMetric: summarizeModelMetric(extEo),
      });
    } else if (!Array.from(jobsByHash.values()).some((j) => j.tflnRole === 'tfln-eo') && !compiledRoleModels['tfln-eo']) {
      const cfg = createDefaultFdeConfig('tfln-hybrid-eo');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.eoLengthMm = tfln.eoShifterLengthMm;
      const hash = `tfln-eo|l=${r2(cfg.eoLengthMm)}|g=${r2(cfg.electrodeGapUm)}|lam=${lamBucket}`;
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2D FDE+Laplace · TFLN EO (${cfg.eoLengthMm.toFixed(1)} mm)`,
        kind: 'fde',
        config: cfg,
        associatedNodeIds: [],
        tflnRole: 'tfln-eo',
      });
    }

    // 2c. Upper & Buried Si3N4 Fan-Out Waveguides
    const extUpper = getTflnRoleBoundModel('upper-wg');
    if (!extUpper && !Array.from(jobsByHash.values()).some((j) => j.tflnRole === 'upper-wg') && !compiledRoleModels['upper-wg']) {
      const cfg = createDefaultFdeConfig('sin-upper-strip');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.coreWidthUm = tfln.upperWaveguideWidthUm;
      const hash = `tfln-up|w=${r2(cfg.coreWidthUm)}|lam=${lamBucket}`;
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2D FDE · Upper Si₃N₄ (${cfg.coreWidthUm.toFixed(2)} µm)`,
        kind: 'fde',
        config: cfg,
        associatedNodeIds: [],
        tflnRole: 'upper-wg',
      });
    }
    const extBuried = getTflnRoleBoundModel('buried-wg');
    if (!extBuried && !Array.from(jobsByHash.values()).some((j) => j.tflnRole === 'buried-wg') && !compiledRoleModels['buried-wg']) {
      const cfg = createDefaultFdeConfig('sin-buried-strip');
      cfg.wavelengthNm = params.wavelengthNm;
      cfg.coreWidthUm = tfln.buriedWaveguideWidthUm;
      const hash = `tfln-bur|w=${r2(cfg.coreWidthUm)}|lam=${lamBucket}`;
      enqueueOrReuse({
        jobId: `job-${hash}`,
        geometryHash: hash,
        label: `2D FDE · Buried Si₃N₄ (${cfg.coreWidthUm.toFixed(2)} µm)`,
        kind: 'fde',
        config: cfg,
        associatedNodeIds: [],
        tflnRole: 'buried-wg',
      });
    }

    // 2d. Emitter Far-Field NTFF
    const extFf = getTflnRoleBoundModel('emitter-farfield');
    if (extFf) {
      externalCount += 1;
      stages.push({
        label: `OPA Emitter NTFF (${extFf.source.toUpperCase()})`,
        source: 'external-import',
        modelKind: extFf.kind,
        elapsedMs: 0,
        summaryMetric: summarizeModelMetric(extFf),
      });
    }
  }

  const jobs = Array.from(jobsByHash.values());
  let solvedCount = 0;
  let wasCancelled = false;

  const totalPriorMs = jobs.reduce((acc, j) => acc + priorJobDurationMs(j), 0);
  let completedPriorMs = 0;
  let observedActualMs = 0;

  const estimateRemaining = (nextIdx: number): number => {
    let remPrior = 0;
    for (let k = nextIdx; k < jobs.length; k += 1) {
      remPrior += priorJobDurationMs(jobs[k]);
    }
    if (completedPriorMs > 0 && observedActualMs > 0) {
      const speedRatio = observedActualMs / completedPriorMs;
      // Blend prior with observed hardware speed ratio smoothly
      const w = Math.min(0.85, completedPriorMs / Math.max(1, totalPriorMs) + 0.25);
      return Math.max(0, remPrior * (1 - w + w * speedRatio));
    }
    return remPrior;
  };

  if (jobs.length > 0) {
    const canUseWorker = getCoSimWorker() !== null;

    for (let i = 0; i < jobs.length; i += 1) {
      if (control?.isCancelled()) {
        wasCancelled = true;
        break;
      }

      if (control?.isPaused()) {
        onProgress?.({
          running: true,
          paused: true,
          completed: i,
          total: jobs.length,
          currentLabel: `Paused before ${jobs[i].label}`,
          elapsedMs: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tStart,
          estimatedRemainingMs: estimateRemaining(i),
        });
        const keepGoing = await control.waitWhilePaused();
        if (!keepGoing || control.isCancelled()) {
          wasCancelled = true;
          break;
        }
      }

      const job = jobs[i];
      const remMs = estimateRemaining(i);
      onProgress?.({
        running: true,
        paused: false,
        completed: i,
        total: jobs.length,
        currentLabel: job.label,
        elapsedMs: (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tStart,
        estimatedRemainingMs: remMs,
      });

      if (canUseWorker) {
        const worker = getCoSimWorker();
        if (worker) {
          const runId = `cosim-${Date.now()}-${i}-${Math.random().toString(36).slice(2, 6)}`;
          const outcome = await new Promise<
            | { cancelled: true }
            | { cancelled: false; model: CanonicalCompactModel; elapsedMs: number }
          >((resolve, reject) => {
            let settled = false;
            const cleanup = () => {
              worker.removeEventListener('message', onMsg);
              worker.removeEventListener('error', onErr);
            };
            const abortNow = () => {
              if (settled) return;
              settled = true;
              cleanup();
              terminateCoSimWorker();
              resolve({ cancelled: true });
            };
            control?.onRegisterAbort?.(abortNow);

            const onMsg = (ev: MessageEvent<CoSimWorkerMessage>) => {
              const msg = ev.data;
              if (!msg || msg.runId !== runId || settled) return;
              if (msg.type === 'job-done') {
                settled = true;
                cleanup();
                resolve({ cancelled: false, model: msg.model, elapsedMs: msg.elapsedMs });
              } else if (msg.type === 'error') {
                settled = true;
                cleanup();
                reject(new Error(msg.message));
              }
            };
            const onErr = (err: ErrorEvent) => {
              if (settled) return;
              settled = true;
              cleanup();
              reject(new Error(err.message || 'Co-Simulation Worker error'));
            };
            worker.addEventListener('message', onMsg);
            worker.addEventListener('error', onErr);
            worker.postMessage({ runId, jobs: [job] });
          });

          if (outcome.cancelled || control?.isCancelled()) {
            wasCancelled = true;
            break;
          }

          storeCompiledCompactModel(job.geometryHash, outcome.model, job.associatedNodeIds);
          if (job.tflnRole) {
            compiledRoleModels[job.tflnRole] = outcome.model;
          }
          solvedCount += 1;
          completedPriorMs += priorJobDurationMs(job);
          observedActualMs += outcome.elapsedMs;
          stages.push({
            label: outcome.model.name,
            source: 'solved',
            modelKind: outcome.model.kind,
            elapsedMs: outcome.elapsedMs,
            summaryMetric: summarizeModelMetric(outcome.model),
          });
          continue;
        }
      }

      // Synchronous fallback (Node / non-Worker environments)
      const { model, elapsedMs } = executeTier1MaxwellJob(job);
      if (control?.isCancelled()) {
        wasCancelled = true;
        break;
      }
      storeCompiledCompactModel(job.geometryHash, model, job.associatedNodeIds);
      if (job.tflnRole) {
        compiledRoleModels[job.tflnRole] = model;
      }
      solvedCount += 1;
      completedPriorMs += priorJobDurationMs(job);
      observedActualMs += elapsedMs;
      stages.push({
        label: model.name,
        source: 'solved',
        modelKind: model.kind,
        elapsedMs,
        summaryMetric: summarizeModelMetric(model),
      });
    }
  }

  const totalElapsedMs =
    (typeof performance !== 'undefined' ? performance.now() : Date.now()) - tStart;

  const tflnPatch = buildTflnConfigPatchFromModels(params, compiledRoleModels);
  const hasTflnUpdates = Object.keys(tflnPatch).length > 0;

  onProgress?.({
    running: false,
    paused: false,
    cancelled: wasCancelled,
    completed: solvedCount,
    total: jobs.length,
    currentLabel: wasCancelled ? 'Cancelled' : 'Complete',
    elapsedMs: totalElapsedMs,
    estimatedRemainingMs: 0,
  });

  return {
    timestamp: Date.now(),
    totalElapsedMs,
    solvedCount,
    cacheHitCount,
    externalCount,
    cancelled: wasCancelled,
    stages,
    tflnConfigPatch: hasTflnUpdates ? tflnPatch : null,
  };
}
