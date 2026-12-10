import { getCatalogItem } from '../../catalog';
import { resolveNodePhysics } from '../../catalog/skinPresets';
import type {
  CircuitConnection,
  CircuitNode,
  ConnectionMedium,
  SimuViewCircuit,
} from '../../circuit/circuitSchema';
import type { OpticalParams } from '../../types/optics';
import {
  createFiberLinkConfig,
  getConnectorLossAndReturnLoss,
  type FiberLinkConfig,
  type PhysicsMode,
  type PhysicsPrimitiveType,
  type SpatialModeType,
} from '../primitives';
import { BUILTIN_UHNA3_TABLE_ID, type OpticalTransitionModel } from '../transitions';
import { evaluateUhna3Coupling } from '../numerical/uhna3CouplingPreset';
import { getLumericalCsv, getNumericalTable } from '../numerical/numericalTableRegistry';
import {
  evaluateLumericalCsvDataset,
  evaluateNumericalTableAtWavelength,
} from '../numerical/sParamParser';
import {
  evaluateModeFdeAtWavelength,
  evaluateSMatrixAtWavelength,
  type CanonicalCompactModel,
  type CouplingSweepCompactModel,
  type FarFieldCompactModel,
  type ModeFdeCompactModel,
  type NodePhysicsBacking,
  type SMatrixCompactModel,
} from '../cosim/compactModel';
import {
  getNodeBoundModelId,
  resolveActiveNodeCompactModel,
  resolveTransitionCompactModel,
  type TransitionEnd,
} from '../cosim/compactModelRegistry';
import { computeNodeGeometryHash } from '../cosim/coSimulationEngine';
import {
  C_I,
  C_ONE,
  C_ZERO,
  c,
  cAbs2,
  cAdd,
  cArg,
  cExpI,
  cFromPolar,
  cMul,
  cScale,
  cSub,
  type Complex,
} from './complex';
import { solveComplexLinearSystem } from './linearSolver';
import {
  jonesApply,
  jonesFromLaser,
  jonesIdentity,
  jonesMirror,
  jonesPbsReflected,
  jonesPbsTransmitted,
  jonesPolarizer,
  jonesScalar,
  jonesStokes,
  jonesWaveplate,
  type JonesMatrix,
  type JonesVector,
  type StokesParameters,
} from './jones';
import {
  abcdApplyQ,
  abcdFreeSpace,
  abcdThinLens,
  analyticGaussianCouplingEfficiency,
  apertureClippingTransmission,
  beamRadiusFromQ,
  createWaistQ,
  evaluateTransverseModeIntensity,
  sampleGaussianProfileMm,
} from './abcdGaussian';

const C_MPS = 299792458;
const POWER_FLOOR_MW = 1e-12;

export function mwToDbmSafe(mw: number): number {
  return 10 * Math.log10(Math.max(mw, POWER_FLOOR_MW));
}

export interface WaterfallStage {
  id: string;
  label: string;
  detail: string;
  modelTag: string;
  inputDbm: number;
  outputDbm: number;
  lossDb: number;
  te1Pct?: number;
}

export interface NodeMathSnapshot {
  nodeId: string;
  label: string;
  primitiveType: PhysicsPrimitiveType;
  backing?: NodePhysicsBacking;
  backingLabel?: string;
  jonesMatrix?: JonesMatrix;
  stokesOut?: StokesParameters;
  beamRadiusInMm?: number;
  beamRadiusOutMm?: number;
  equations: string[];
  summaryValues: Record<string, string>;
}

export interface LinkMathSnapshot {
  connectionId: string;
  label: string;
  medium: ConnectionMedium;
  lengthMm: number;
  lossDb: number;
  phaseRad: number;
  transitionMode?: string;
  te1Pct?: number;
  fpMinLossDb?: number;
  fpMaxLossDb?: number;
}

export interface NodeLossMetrics {
  nodeId: string;
  role: 'source' | 'inline' | 'sink';
  /** Total optical power arriving at the component's input port(s) (mW). */
  inputPowerMw: number;
  inputPowerDbm: number;
  /** Loss incurred entering this component (incoming link attenuation + input facet/coupling loss, dB). */
  inputLossDb: number;
  /** Effective optical power exiting this component after internal insertion & exit coupling losses (mW). */
  outputPowerMw: number;
  outputPowerDbm: number;
  /** Total output-side loss (internal insertion/polarization/propagation loss + exit coupling loss, dB). */
  outputLossDb: number;
  /** Pure internal component insertion loss (dB). */
  insertionLossDb: number;
  /** Outgoing interface / exit coupling loss (dB). */
  exitCouplingLossDb: number;
  /** Cumulative optical loss from source to this component's output (or input for sinks) (dB). */
  cumulativeLossDb: number;
  /** True when the component is unpowered (disconnected or upstream extinguished). */
  unpowered: boolean;
  /** Short physical mechanism tag for input loss. */
  inputMechanism: string;
  /** Short physical mechanism tag for output loss. */
  outputMechanism: string;
}

export interface CircuitSolverResult {
  physicsMode: PhysicsMode;
  wavelengthNm: number;
  spatialMode: SpatialModeType;
  nodePowerMw: Record<string, number>;
  nodeLossMetrics: Record<string, NodeLossMetrics>;
  nodeStokes: Record<string, StokesParameters>;
  connectionPowerMw: Record<string, number>;
  connectionPhaseRad: Record<string, number>;
  connectionLossDb: Record<string, number>;
  connectionRadiusProfileMm: Record<string, number[]>;
  primaryDetectorPowerMw: number;
  primaryDetectorPowerDbm: number;
  fpBestPowerDbm: number;
  fpWorstPowerDbm: number;
  totalFpUncertaintyDb: number;
  polarizerTransmission: number;
  detectedSpotRadiusMm: number;
  waterfall: WaterfallStage[];
  nodeSnapshots: Record<string, NodeMathSnapshot>;
  linkSnapshots: Record<string, LinkMathSnapshot>;
}

export interface SpectrumSweepResult {
  wavelengthsNm: number[];
  powerDbm: number[];
  peakDbm: number;
  minDbm: number;
  extinctionDb: number;
  estimatedFsrNm: number | null;
}

function numParam(
  physics: Record<string, number | string | boolean>,
  key: string,
  fallback: number
): number {
  const v = physics[key];
  return typeof v === 'number' && Number.isFinite(v) ? v : fallback;
}

function strParam(
  physics: Record<string, number | string | boolean>,
  key: string,
  fallback: string
): string {
  const v = physics[key];
  return typeof v === 'string' ? v : fallback;
}

function boolParam(
  physics: Record<string, number | string | boolean>,
  key: string,
  fallback: boolean
): boolean {
  const v = physics[key];
  return typeof v === 'boolean' ? v : fallback;
}

function evaluateCouplingSweepLossDb(
  model: CouplingSweepCompactModel,
  wavelengthNm: number,
  dxUm: number,
  dyUm: number,
  gapZUm: number,
): number {
  if (model.rows.length > 0 && model.lossColumns.length > 0) {
    const lossIdx = model.headers.indexOf(model.lossColumns[0]);
    if (lossIdx >= 0) {
      const targetByHeader = (h: string): number | null => {
        const low = h.toLowerCase();
        if (low.includes('lam') || low.includes('wave')) return wavelengthNm;
        if (low.includes('gap') || low.includes('dz') || low.includes('z_')) return gapZUm;
        if (low.includes('dy') || low.includes('y_')) return dyUm;
        if (low.includes('dx') || low.includes('offset') || low.includes('x_')) return dxUm;
        return null;
      };
      const axisPairs: Array<{ col: number; target: number }> = [];
      for (const axisName of model.axisColumns) {
        const col = model.headers.indexOf(axisName);
        const target = targetByHeader(axisName);
        if (col >= 0 && target !== null) {
          axisPairs.push({ col, target });
        }
      }
      if (axisPairs.length > 0) {
        let bestRow = model.rows[0];
        let bestDist = Infinity;
        for (const row of model.rows) {
          let d2 = 0;
          for (const ap of axisPairs) {
            const diff = (row[ap.col] ?? 0) - ap.target;
            d2 += diff * diff;
          }
          if (d2 < bestDist) {
            bestDist = d2;
            bestRow = row;
          }
        }
        const v = bestRow[lossIdx];
        if (typeof v === 'number' && Number.isFinite(v)) {
          return Math.max(0, Math.abs(v));
        }
      }
    }
  }
  return Math.max(0, model.nominalLossDb ?? model.diagnostics.lossAt1550Db ?? 0);
}

function evaluateTransitionLoss(
  connectionId: string,
  end: TransitionEnd,
  model: OpticalTransitionModel | undefined,
  physicsMode: PhysicsMode,
  wavelengthNm: number,
  globalOverrides?: Partial<OpticalParams>
): { lossDb: number; te1Pct?: number; fpMinLossDb?: number; fpMaxLossDb?: number; tag: string } {
  if (physicsMode === 'ideal-lossless') {
    return { lossDb: 0, tag: 'Ideal 0 dB' };
  }

  const dxOv = globalOverrides?.alignmentDxUm;
  const dyOv = globalOverrides?.alignmentDyUm;
  const dzOv = globalOverrides?.alignmentGapZUm;

  // Priority 1: Explicitly bound compact model (Physics Lab FDE/FDTD or external Lumerical/Tidy3D)
  const boundModel = resolveTransitionCompactModel(connectionId, end);
  if (boundModel) {
    if (boundModel.kind === 'mode-fde' && boundModel.fiberOverlap) {
      const fo = boundModel.fiberOverlap;
      return {
        lossDb: Math.max(0, fo.couplingLossDb),
        fpMinLossDb: fo.fpMinLossDb,
        fpMaxLossDb: fo.fpMaxLossDb,
        tag: `FDE: ${boundModel.name}`,
      };
    }
    if (boundModel.kind === 'coupling-sweep') {
      const lossDb = evaluateCouplingSweepLossDb(
        boundModel,
        wavelengthNm,
        dxOv ?? model?.numerical?.dxUm ?? model?.analytic?.dxUm ?? 0,
        dyOv ?? model?.numerical?.dyUm ?? model?.analytic?.dyUm ?? 0,
        dzOv ?? model?.numerical?.gapZUm ?? model?.analytic?.gapZUm ?? 0,
      );
      return {
        lossDb,
        tag: `Sim: ${boundModel.name}`,
      };
    }
    if (boundModel.kind === 's-matrix') {
      const mat = evaluateSMatrixAtWavelength(boundModel, wavelengthNm);
      const s21 = mat[1]?.[0] ?? { re: 1, im: 0 };
      const lossDb = Math.max(0, -10 * Math.log10(Math.max(1e-6, cAbs2(s21))));
      return {
        lossDb,
        tag: `FDTD/S: ${boundModel.name}`,
      };
    }
  }

  if (!model) {
    return { lossDb: 0, tag: 'Direct' };
  }

  if (model.mode === 'manual' && model.manual) {
    return {
      lossDb: Math.max(0, model.manual.insertionLossDb),
      tag: 'Manual dB',
    };
  }

  if (model.mode === 'numerical-table' && model.numerical) {
    const num = model.numerical;
    if (num.tableId === BUILTIN_UHNA3_TABLE_ID) {
      const res = evaluateUhna3Coupling({
        waveguideWidthUm: num.waveguideWidthUm,
        dxUm: dxOv !== undefined ? dxOv : num.dxUm,
        dyUm: dyOv !== undefined ? dyOv : num.dyUm,
        gapZUm: dzOv !== undefined ? dzOv : num.gapZUm,
        indexMedium: num.indexMedium,
        fpBound: num.fpBound,
      });
      return {
        lossDb: res.lossDb,
        te1Pct: res.te1ExcitationPct,
        fpMinLossDb: res.fpMinLossDb,
        fpMaxLossDb: res.fpMaxLossDb,
        tag: `Lumerical UHNA3 (${num.indexMedium})`,
      };
    }
    const csv = getLumericalCsv(num.tableId);
    if (csv) {
      const ev = evaluateLumericalCsvDataset(csv, {
        Width_um: num.waveguideWidthUm,
        Gap_z_um: dzOv !== undefined ? dzOv : num.gapZUm,
        Offset_um: dxOv !== undefined ? dxOv : num.dxUm,
        wavelength_nm: wavelengthNm,
      });
      return { lossDb: ev.lossDb, tag: `CSV: ${csv.name}` };
    }
    const table = getNumericalTable(num.tableId);
    if (table) {
      const ev = evaluateNumericalTableAtWavelength(table, wavelengthNm);
      return { lossDb: ev.lossDb, tag: `Table: ${table.name}` };
    }
  }

  if (model.analytic) {
    const a = model.analytic;
    const ev = analyticGaussianCouplingEfficiency({
      w1Um: (a.sourceMfdUm ?? 4.1) * 0.5,
      w2Um: (a.targetMfdUm ?? 4.1) * 0.5,
      wavelengthNm,
      dxUm: dxOv !== undefined ? dxOv : a.dxUm,
      dyUm: dyOv !== undefined ? dyOv : a.dyUm,
      gapZUm: dzOv !== undefined ? dzOv : a.gapZUm,
      tiltMrad: a.tiltMrad,
      nMedium: a.nMedium,
      nFacet: a.nFacet,
      arCoated: a.arCoated,
    });
    return { lossDb: ev.lossDb, tag: 'Analytic Overlap' };
  }

  return { lossDb: 0, tag: 'Direct' };
}

function computeFiberLinkLossDb(
  cfg: FiberLinkConfig,
  physicsMode: PhysicsMode
): number {
  if (physicsMode === 'ideal-lossless') return 0;
  const propLoss = cfg.attenuationDbPerM * Math.max(0, cfg.lengthM);
  const conn = getConnectorLossAndReturnLoss(cfg.connector).insertionLossDb;
  // Macro-bend loss rises exponentially below critical radius (~15 mm for SMF28, ~8 mm for UHNA3)
  const rCrit = cfg.preset === 'uhna3' ? 8 : 15;
  const bendLoss =
    cfg.bendRadiusMm < rCrit
      ? Math.min(20, 0.5 * Math.exp((rCrit - cfg.bendRadiusMm) * 0.55))
      : 0;
  return propLoss + conn + bendLoss;
}

export function solveOpticalCircuit(
  circuit: SimuViewCircuit,
  globalOverrides?: Partial<OpticalParams>
): CircuitSolverResult {
  const physicsMode: PhysicsMode =
    globalOverrides?.physicsMode ?? circuit.physicsMode ?? 'realistic';
  const isIdeal = physicsMode === 'ideal-lossless';

  // Resolve node physics
  const nodeMeta = new Map<
    string,
    {
      node: CircuitNode;
      primitiveType: PhysicsPrimitiveType;
      physics: Record<string, number | string | boolean>;
      ports: string[];
    }
  >();

  let wavelengthNm = globalOverrides?.wavelengthNm ?? 1550;
  let spatialMode: SpatialModeType = globalOverrides?.laserMode ?? 'TEM00';
  let linewidthMhz = globalOverrides?.laserLinewidthMhz ?? 0.1;

  const sourceNodes: string[] = [];
  let primaryPolarizerId: string | null = null;
  let primaryDetectorId: string | null = null;

  for (const node of circuit.nodes) {
    const item = getCatalogItem(node.partNumber);
    if (!item) continue;
    const resolved = resolveNodePhysics(node, item);
    let primitiveType = resolved.primitiveType;
    if (!node.primitiveType) {
      if (node.partNumber === 'GEN-MMI') {
        primitiveType = 'mmi-splitter';
      } else if (node.partNumber === 'GEN-EO-SHIFTER') {
        primitiveType = 'eo-phase-shifter';
      }
    }
    nodeMeta.set(node.id, {
      node,
      primitiveType,
      physics: resolved.physics,
      ports: item.ports.map((p) => p.id),
    });

    if (primitiveType === 'laser-source') {
      sourceNodes.push(node.id);
      if (sourceNodes.length === 1) {
        wavelengthNm = globalOverrides?.wavelengthNm ?? numParam(resolved.physics, 'wavelengthNm', 1550);
        spatialMode = (globalOverrides?.laserMode ??
          strParam(resolved.physics, 'spatialMode', 'TEM00')) as SpatialModeType;
        linewidthMhz =
          globalOverrides?.laserLinewidthMhz ??
          numParam(resolved.physics, 'linewidthMhz', 0.1);
      }
    } else if (primitiveType === 'polarizer' && !primaryPolarizerId) {
      primaryPolarizerId = node.id;
    } else if (
      (primitiveType === 'detector' ||
        primitiveType === 'beam-profiler' ||
        primitiveType === 'farfield-screen') &&
      !primaryDetectorId
    ) {
      primaryDetectorId = node.id;
    }
  }

  // Index every physical port as 2 polarization modes (H=0, V=1)
  const portIndexMap = new Map<string, number>();
  const portKeys: string[] = [];
  for (const [nodeId, meta] of nodeMeta.entries()) {
    for (const portId of meta.ports) {
      const key = `${nodeId}::${portId}`;
      portIndexMap.set(key, portKeys.length);
      portKeys.push(key);
    }
  }

  const dim = portKeys.length * 2;
  const A: Complex[][] = Array.from({ length: dim }, () =>
    Array.from({ length: dim }, () => ({ re: 0, im: 0 }))
  );
  for (let i = 0; i < dim; i += 1) {
    A[i][i] = { re: 1, im: 0 };
  }
  const bVec: Complex[] = Array.from({ length: dim }, () => ({ re: 0, im: 0 }));

  // Helper to stamp a 2x2 Jones block into S at (outPort -> inPort)
  const nodeSnapshots: Record<string, NodeMathSnapshot> = {};
  const sBlocks: Array<{
    fromKey: string;
    toKey: string;
    J: JonesMatrix;
  }> = [];

  const resolveGenericBoundLoss = (
    nodeId: string,
  ): {
    lossDb: number;
    backing: NodePhysicsBacking;
    label: string;
    model: CanonicalCompactModel;
    s21?: Complex;
    s12?: Complex;
  } | null => {
    if (isIdeal || !getNodeBoundModelId(nodeId)) return null;
    const resolvedCm = resolveActiveNodeCompactModel(nodeId, null);
    if (!resolvedCm.model) return null;
    const m = resolvedCm.model;
    if (m.kind === 's-matrix') {
      const mat = evaluateSMatrixAtWavelength(m, wavelengthNm);
      const s21 = mat[1]?.[0] ?? { re: 1, im: 0 };
      const s12 = mat[0]?.[1] ?? s21;
      const lossDb = Math.max(0, -10 * Math.log10(Math.max(1e-6, cAbs2(s21))));
      return { lossDb, backing: resolvedCm.backing, label: resolvedCm.label, model: m, s21, s12 };
    }
    if (m.kind === 'mode-fde' && m.fiberOverlap) {
      return {
        lossDb: Math.max(0, m.fiberOverlap.couplingLossDb),
        backing: resolvedCm.backing,
        label: resolvedCm.label,
        model: m,
      };
    }
    if (m.kind === 'coupling-sweep') {
      const lossDb = evaluateCouplingSweepLossDb(
        m,
        wavelengthNm,
        globalOverrides?.alignmentDxUm ?? 0,
        globalOverrides?.alignmentDyUm ?? 0,
        globalOverrides?.alignmentGapZUm ?? 0,
      );
      return { lossDb, backing: resolvedCm.backing, label: resolvedCm.label, model: m };
    }
    if (m.kind === 'far-field' && m.transmissionLinear !== undefined) {
      const lossDb = Math.max(0, -10 * Math.log10(Math.max(1e-6, m.transmissionLinear)));
      return { lossDb, backing: resolvedCm.backing, label: resolvedCm.label, model: m };
    }
    return null;
  };

  for (const [nodeId, meta] of nodeMeta.entries()) {
    const pType = meta.primitiveType;
    const ph = meta.physics;
    const ports = meta.ports;

    if (pType === 'laser-source') {
      const hasExplicitPowerMw =
        typeof meta.node.params?.powerMw === 'number' ||
        (meta.node.partNumber === 'GEN-SOURCE' && typeof ph.powerMw === 'number');
      const pMw =
        nodeId === sourceNodes[0] && globalOverrides?.laserPowerMw !== undefined
          ? Math.max(0, globalOverrides.laserPowerMw)
          : hasExplicitPowerMw
            ? Math.max(0, numParam(ph, 'powerMw', 10))
            : Math.max(0, numParam(ph, 'laserPowerMw', numParam(ph, 'powerMw', 10)));
      const sopDeg =
        typeof ph.polarizationDeg === 'number' && meta.node.params?.sopAngleDeg === undefined
          ? ph.polarizationDeg
          : numParam(ph, 'sopAngleDeg', 0);
      const ellDeg = numParam(ph, 'ellipticityDeg', 0);
      const jVec = jonesFromLaser(sopDeg, ellDeg);
      const amp = Math.sqrt(pMw);
      const outPort = ports[0] ?? 'out';
      const idx = portIndexMap.get(`${nodeId}::${outPort}`);
      if (idx !== undefined) {
        bVec[idx * 2] = cScale(jVec[0], amp);
        bVec[idx * 2 + 1] = cScale(jVec[1], amp);
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        stokesOut: jonesStokes([cScale(jVec[0], amp), cScale(jVec[1], amp)]),
        equations: ['\\mathbf{E}_0 = \\sqrt{P}\\begin{pmatrix}\\cos\\theta \\\\ \\sin\\theta\\,e^{i\\phi}\\end{pmatrix}'],
        summaryValues: {
          Power: `${pMw.toFixed(2)} mW`,
          Wavelength: `${wavelengthNm.toFixed(1)} nm`,
          Linewidth: `${linewidthMhz.toFixed(2)} MHz`,
        },
      };
      continue;
    }

    if (pType === 'polarizer') {
      const defaultPolAngle =
        typeof ph.angleDeg === 'number' && meta.node.params?.polarizerAngleDeg === undefined
          ? ph.angleDeg
          : numParam(ph, 'polarizerAngleDeg', 0);
      const angleDeg =
        nodeId === primaryPolarizerId && globalOverrides?.polarizerAngleDeg !== undefined
          ? globalOverrides.polarizerAngleDeg
          : defaultPolAngle;
      const erDb = isIdeal
        ? 50
        : typeof ph.extinctionDb === 'number' && meta.node.params?.extinctionRatioDb === undefined
          ? ph.extinctionDb
          : numParam(ph, 'extinctionRatioDb', 40);
      const bound = resolveGenericBoundLoss(nodeId);
      const ilDb = isIdeal ? 0 : (bound ? bound.lossDb : numParam(ph, 'insertionLossDb', 0.4));
      const J = jonesPolarizer(angleDeg, erDb, ilDb);
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: bound?.backing,
        backingLabel: bound?.label,
        jonesMatrix: J,
        equations: ['\\mathbf{J}(\\theta) = \\mathbf{R}(-\\theta)\\begin{pmatrix}1 & 0\\\\0 & 10^{-\\text{ER}/20}\\end{pmatrix}\\mathbf{R}(\\theta)'],
        summaryValues: {
          ...(bound ? { Source: bound.label } : {}),
          Angle: `${angleDeg.toFixed(1)} deg`,
          IL: `${ilDb.toFixed(2)} dB`,
        },
      };
      continue;
    }

    if (pType === 'waveplate') {
      const retDeg = numParam(ph, 'retardanceDeg', 180);
      const fastDeg = numParam(ph, 'fastAxisDeg', 0);
      const bound = resolveGenericBoundLoss(nodeId);
      const ilDb = isIdeal ? 0 : (bound ? bound.lossDb : numParam(ph, 'insertionLossDb', 0.1));
      const J = jonesWaveplate(retDeg, fastDeg, ilDb);
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: bound?.backing,
        backingLabel: bound?.label,
        jonesMatrix: J,
        equations: ['\\mathbf{J} = \\mathbf{R}(-\\theta)\\begin{pmatrix}1 & 0\\\\0 & e^{-i\\Gamma}\\end{pmatrix}\\mathbf{R}(\\theta)'],
        summaryValues: {
          ...(bound ? { Source: bound.label } : {}),
          Retardance: `${retDeg} deg`,
          FastAxis: `${fastDeg} deg`,
        },
      };
      continue;
    }

    if (pType === 'mirror') {
      const bound = resolveGenericBoundLoss(nodeId);
      const baseRefl =
        typeof ph.reflectancePct === 'number' && meta.node.params?.reflectivity === undefined
          ? Math.max(0, Math.min(1, ph.reflectancePct / 100))
          : numParam(ph, 'reflectivity', 0.995);
      const refl = isIdeal
        ? 1.0
        : bound
          ? Math.pow(10, -bound.lossDb / 10)
          : baseRefl;
      const J = jonesMirror(refl, Math.PI);
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: bound?.backing,
        backingLabel: bound?.label,
        jonesMatrix: J,
        equations: ['\\mathbf{J}_{\\text{mirror}} = \\sqrt{R}\\begin{pmatrix}-1 & 0\\\\0 & 1\\end{pmatrix}'],
        summaryValues: {
          ...(bound ? { Source: bound.label } : {}),
          Reflectivity: `${(refl * 100).toFixed(2)}%`,
        },
      };
      continue;
    }

    if (pType === 'beamsplitter') {
      const rawSplit =
        typeof ph.splitRatioPct === 'number' && meta.node.params?.splitRatio === undefined
          ? ph.splitRatioPct / 100
          : numParam(ph, 'splitRatio', 0.5);
      const split = Math.max(0.01, Math.min(0.99, rawSplit));
      const bound = resolveGenericBoundLoss(nodeId);
      const ilDb = isIdeal ? 0 : (bound ? bound.lossDb : numParam(ph, 'insertionLossDb', 0.15));
      const isPbs = boolParam(ph, 'isPolarizing', false);
      const ampLoss = Math.pow(10, -ilDb / 20);
      const tAmp = Math.sqrt(split) * ampLoss;
      const rAmp = Math.sqrt(1 - split) * ampLoss;

      const jT = isPbs ? jonesPbsTransmitted(ilDb) : jonesScalar(c(tAmp, 0));
      const jR = isPbs ? jonesPbsReflected(ilDb) : jonesScalar(cMul(C_I, c(rAmp, 0)));

      // Standard 4-port cube: in (-X), out-t (+X), out-r (+Z), in-b (-Z)
      if (ports.includes('in') && ports.includes('out-t')) {
        sBlocks.push({ fromKey: `${nodeId}::in`, toKey: `${nodeId}::out-t`, J: jT });
        sBlocks.push({ fromKey: `${nodeId}::out-t`, toKey: `${nodeId}::in`, J: jT });
      }
      if (ports.includes('in') && ports.includes('out-r')) {
        sBlocks.push({ fromKey: `${nodeId}::in`, toKey: `${nodeId}::out-r`, J: jR });
        sBlocks.push({ fromKey: `${nodeId}::out-r`, toKey: `${nodeId}::in`, J: jR });
      }
      if (ports.includes('in-b') && ports.includes('out-r')) {
        sBlocks.push({ fromKey: `${nodeId}::in-b`, toKey: `${nodeId}::out-r`, J: jT });
        sBlocks.push({ fromKey: `${nodeId}::out-r`, toKey: `${nodeId}::in-b`, J: jT });
      }
      if (ports.includes('in-b') && ports.includes('out-t')) {
        sBlocks.push({ fromKey: `${nodeId}::in-b`, toKey: `${nodeId}::out-t`, J: jR });
        sBlocks.push({ fromKey: `${nodeId}::out-t`, toKey: `${nodeId}::in-b`, J: jR });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: bound?.backing,
        backingLabel: bound?.label,
        jonesMatrix: jT,
        equations: ['|t|^2 + |r|^2 = 10^{-\\text{IL}/10}, \\quad r = i\\sqrt{1-T}'],
        summaryValues: {
          ...(bound ? { Source: bound.label } : {}),
          Split: `${(split * 100).toFixed(0)}/${((1 - split) * 100).toFixed(0)}`,
          Type: isPbs ? 'PBS' : 'NPBS',
        },
      };
      continue;
    }

    if (pType === 'fiber-coupler') {
      const split = Math.max(0.01, Math.min(0.99, numParam(ph, 'splitRatio', 0.5)));
      const bound = resolveGenericBoundLoss(nodeId);
      const ilDb = isIdeal ? 0 : (bound ? bound.lossDb : numParam(ph, 'excessLossDb', 0.2));
      const amp = Math.pow(10, -ilDb / 20);
      const j1 = jonesScalar(c(amp * Math.sqrt(split), 0));
      const j2 = jonesScalar(c(0, amp * Math.sqrt(1 - split)));
      if (ports.length >= 3) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J: j1 });
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[2]}`, J: j2 });
      }
      if (bound) {
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          backing: bound.backing,
          backingLabel: bound.label,
          jonesMatrix: j1,
          equations: ['S_{21} = 10^{-\\text{IL}/20}\\sqrt{\\kappa}'],
          summaryValues: { Source: bound.label, Loss: `${ilDb.toFixed(2)} dB` },
        };
      }
      continue;
    }

    if (pType === 'isolator') {
      const bound = resolveGenericBoundLoss(nodeId);
      const ilDb = isIdeal ? 0 : (bound ? bound.lossDb : numParam(ph, 'insertionLossDb', 0.6));
      const isoDb = isIdeal ? 60 : numParam(ph, 'isolationDb', 38);
      const jFwd = jonesScalar(c(Math.pow(10, -ilDb / 20), 0));
      const jRev = jonesScalar(c(Math.pow(10, -isoDb / 20), 0));
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J: jFwd });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J: jRev });
      }
      if (bound) {
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          backing: bound.backing,
          backingLabel: bound.label,
          jonesMatrix: jFwd,
          equations: ['S_{21} = 10^{-\\text{IL}/20}'],
          summaryValues: { Source: bound.label, Loss: `${ilDb.toFixed(2)} dB` },
        };
      }
      continue;
    }

    // Symmetric 1x2 MMI splitter / 2x1 combiner: uses compiled 2.5D BPM or imported
    // Lumerical/Tidy3D S-matrix compact model when available, falling back to Goos-Hanchen analytic.
    if (pType === 'mmi-splitter') {
      const pIn = ports[0] ?? 'in';
      const pTop = ports[1] ?? 'out-top';
      const pBot = ports[2] ?? 'out-bot';
      const geomHash = computeNodeGeometryHash(meta.node, pType, ph, {
        wavelengthNm,
        emitterPitchUm: globalOverrides?.emitterPitchUm,
        tflnConfig: globalOverrides?.tflnConfig,
      });
      const resolvedCm = resolveActiveNodeCompactModel(nodeId, geomHash);

      if (!isIdeal && resolvedCm.model && resolvedCm.model.kind === 's-matrix') {
        const sm = resolvedCm.model as SMatrixCompactModel;
        const mat = evaluateSMatrixAtWavelength(sm, wavelengthNm);
        const sTop = mat[1]?.[0] ?? { re: 0.68, im: 0 };
        const sBot = sm.portCount >= 3 ? (mat[2]?.[0] ?? sTop) : sTop;
        const sTopRecip = mat[0]?.[1] ?? sTop;
        const sBotRecip = sm.portCount >= 3 ? (mat[0]?.[2] ?? sBot) : sBot;
        const jTop = jonesScalar(sTop);
        const jBot = jonesScalar(sBot);
        if (ports.length >= 3) {
          sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pTop}`, J: jTop });
          sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pBot}`, J: jBot });
          sBlocks.push({ fromKey: `${nodeId}::${pTop}`, toKey: `${nodeId}::${pIn}`, J: jonesScalar(sTopRecip) });
          sBlocks.push({ fromKey: `${nodeId}::${pBot}`, toKey: `${nodeId}::${pIn}`, J: jonesScalar(sBotRecip) });
        }
        const pT = cAbs2(sTop);
        const pB = cAbs2(sBot);
        const tot = Math.max(1e-6, pT + pB);
        const elDb = -10 * Math.log10(tot);
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          backing: resolvedCm.backing,
          backingLabel: resolvedCm.label,
          jonesMatrix: jTop,
          equations: ['\\mathbf{b}(\\lambda) = \\mathbf{S}_{\\text{Maxwell}}(\\lambda)\\,\\mathbf{a}'],
          summaryValues: {
            Source: resolvedCm.label,
            ExcessLoss: `${elDb.toFixed(2)} dB`,
            Split: `${((pT / tot) * 100).toFixed(1)}/${((pB / tot) * 100).toFixed(1)}%`,
          },
        };
        continue;
      }

      const wUm = Math.max(2.0, numParam(ph, 'mmiWidthUm', 6.0));
      const lUm = Math.max(5.0, numParam(ph, 'mmiLengthUm', 22.8));
      const nCore = Math.max(1.45, numParam(ph, 'nCore', 1.794));
      const baseElDb = isIdeal ? 0 : Math.max(0, numParam(ph, 'excessLossDb', 0.25));
      const imbDb = isIdeal ? 0 : numParam(ph, 'imbalanceDb', 0.0);
      const lamUm = Math.max(0.5, wavelengthNm * 1e-3);
      const nClad = Math.max(1.0, numParam(ph, 'nClad', 1.444));
      const wEff = wUm + (lamUm / Math.PI) / Math.sqrt(Math.max(0.05, nCore * nCore - nClad * nClad));
      const lPiUm = (4 * nCore * wEff * wEff) / (3 * lamUm);
      const lOptUm = 0.375 * lPiUm;
      const detuneRatio = (lUm - lOptUm) / Math.max(2.0, lOptUm);
      const detuneLossDb = isIdeal ? 0 : Math.min(8.0, 22.0 * detuneRatio * detuneRatio);
      const totalElDb = baseElDb + detuneLossDb;
      const totalTrans = Math.pow(10, -totalElDb / 10);
      const ratioTopToBot = Math.pow(10, imbDb / 10);
      const splitTop = ratioTopToBot / (1 + ratioTopToBot);
      const splitBot = 1 - splitTop;
      const phiMmi = (2 * Math.PI * nCore * lUm) / lamUm;
      const sTop = cFromPolar(Math.sqrt(totalTrans * splitTop), phiMmi);
      const sBot = cFromPolar(Math.sqrt(totalTrans * splitBot), phiMmi);
      const jTop = jonesScalar(sTop);
      const jBot = jonesScalar(sBot);
      if (ports.length >= 3) {
        sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pTop}`, J: jTop });
        sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pBot}`, J: jBot });
        sBlocks.push({ fromKey: `${nodeId}::${pTop}`, toKey: `${nodeId}::${pIn}`, J: jTop });
        sBlocks.push({ fromKey: `${nodeId}::${pBot}`, toKey: `${nodeId}::${pIn}`, J: jBot });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: resolvedCm.backing,
        backingLabel: resolvedCm.label,
        jonesMatrix: jTop,
        equations: ['L_\\pi = \\frac{4 n_r W_e^2}{3 \\lambda}, \\quad L_{\\text{opt}} = \\frac{3}{8} L_\\pi'],
        summaryValues: {
          L_opt: `${lOptUm.toFixed(1)} um`,
          ExcessLoss: `${totalElDb.toFixed(2)} dB`,
          Split: `${(splitTop * 100).toFixed(1)}/${(splitBot * 100).toFixed(1)}%`,
        },
      };
      continue;
    }

    // Adiabatic Y-junction splitter / combiner: consumes compiled BPM or imported S-matrix when available.
    if (pType === 'y-junction') {
      const pIn = ports[0] ?? 'in';
      const pTop = ports[1] ?? 'out-top';
      const pBot = ports[2] ?? 'out-bot';
      const geomHash = computeNodeGeometryHash(meta.node, pType, ph, {
        wavelengthNm,
        emitterPitchUm: globalOverrides?.emitterPitchUm,
        tflnConfig: globalOverrides?.tflnConfig,
      });
      const resolvedCm = resolveActiveNodeCompactModel(nodeId, geomHash);

      if (!isIdeal && resolvedCm.model && resolvedCm.model.kind === 's-matrix') {
        const sm = resolvedCm.model as SMatrixCompactModel;
        const mat = evaluateSMatrixAtWavelength(sm, wavelengthNm);
        const sTop = mat[1]?.[0] ?? { re: 0.68, im: 0 };
        const sBot = sm.portCount >= 3 ? (mat[2]?.[0] ?? sTop) : sTop;
        const jTop = jonesScalar(sTop);
        const jBot = jonesScalar(sBot);
        if (ports.length >= 3) {
          sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pTop}`, J: jTop });
          sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pBot}`, J: jBot });
          sBlocks.push({ fromKey: `${nodeId}::${pTop}`, toKey: `${nodeId}::${pIn}`, J: jTop });
          sBlocks.push({ fromKey: `${nodeId}::${pBot}`, toKey: `${nodeId}::${pIn}`, J: jBot });
        }
        const pT = cAbs2(sTop);
        const pB = cAbs2(sBot);
        const tot = Math.max(1e-6, pT + pB);
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          backing: resolvedCm.backing,
          backingLabel: resolvedCm.label,
          jonesMatrix: jTop,
          equations: ['\\mathbf{b}(\\lambda) = \\mathbf{S}_{\\text{Maxwell}}(\\lambda)\\,\\mathbf{a}'],
          summaryValues: {
            Source: resolvedCm.label,
            ExcessLoss: `${(-10 * Math.log10(tot)).toFixed(2)} dB`,
            Split: `${((pT / tot) * 100).toFixed(1)}/${((pB / tot) * 100).toFixed(1)}%`,
          },
        };
        continue;
      }

      const branchLenUm = Math.max(5.0, numParam(ph, 'branchLengthUm', 28.0));
      const bluntUm = Math.max(0.02, numParam(ph, 'bluntGapUm', 0.18));
      const split = Math.max(0.05, Math.min(0.95, numParam(ph, 'splitRatio', 0.5)));
      const baseElDb = isIdeal ? 0 : Math.max(0, numParam(ph, 'excessLossDb', 0.22));
      const bluntLossDb = isIdeal ? 0 : Math.min(6.0, 2.8 * Math.pow(bluntUm / 1.0, 2));
      const bendLossDb = isIdeal ? 0 : Math.max(0, 0.35 * Math.pow(18 / Math.max(8, branchLenUm), 2) - 0.1);
      const totalElDb = baseElDb + bluntLossDb + bendLossDb;
      const totalTrans = Math.pow(10, -totalElDb / 10);
      const lamUm = Math.max(0.5, wavelengthNm * 1e-3);
      const phiY = (2 * Math.PI * 1.72 * branchLenUm) / lamUm;
      const jTop = jonesScalar(cFromPolar(Math.sqrt(totalTrans * split), phiY));
      const jBot = jonesScalar(cFromPolar(Math.sqrt(totalTrans * (1 - split)), phiY));
      if (ports.length >= 3) {
        sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pTop}`, J: jTop });
        sBlocks.push({ fromKey: `${nodeId}::${pIn}`, toKey: `${nodeId}::${pBot}`, J: jBot });
        sBlocks.push({ fromKey: `${nodeId}::${pTop}`, toKey: `${nodeId}::${pIn}`, J: jTop });
        sBlocks.push({ fromKey: `${nodeId}::${pBot}`, toKey: `${nodeId}::${pIn}`, J: jBot });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: resolvedCm.backing,
        backingLabel: resolvedCm.label,
        jonesMatrix: jTop,
        equations: ['L_{\\text{blunt}} \\propto (g_{\\text{blunt}}/w)^2, \\quad S_{21} = \\sqrt{\\eta\\kappa}'],
        summaryValues: {
          BluntGap: `${(bluntUm * 1000).toFixed(0)} nm`,
          ExcessLoss: `${totalElDb.toFixed(2)} dB`,
          Split: `${(split * 100).toFixed(0)}/${((1 - split) * 100).toFixed(0)}%`,
        },
      };
      continue;
    }

    // Heterogeneous TFLN / Si3N4 electro-optic phase shifter: uses compiled FDE+Laplace or
    // imported Lumerical/Tidy3D ModeSolver dispersion & V_pi when available.
    if (pType === 'eo-phase-shifter') {
      const geomHash = computeNodeGeometryHash(meta.node, pType, ph, {
        wavelengthNm,
        emitterPitchUm: globalOverrides?.emitterPitchUm,
        tflnConfig: globalOverrides?.tflnConfig,
      });
      const resolvedCm = resolveActiveNodeCompactModel(nodeId, geomHash);
      const driveV =
        typeof ph.voltageV === 'number' && meta.node.params?.driveVoltageV === undefined
          ? ph.voltageV
          : numParam(ph, 'driveVoltageV', 0.0);
      const lenMm = Math.max(0.2, numParam(ph, 'lengthMm', 3.6));
      const gapUm = Math.max(2.0, numParam(ph, 'electrodeGapUm', 4.5));

      let nEff =
        typeof ph.nEff === 'number'
          ? ph.nEff
          : numParam(ph, 'nExtraordinary', 1.897);
      let lossCm = isIdeal ? 0 : numParam(ph, 'lossDbPerCm', 0.45);
      let vPiEff = Math.max(1.0, numParam(ph, 'vPiVolts', 10.0)) * (wavelengthNm / 1550.0) * (gapUm / 4.5) * (3.6 / lenMm);

      if (resolvedCm.model && resolvedCm.model.kind === 'mode-fde') {
        const ev = evaluateModeFdeAtWavelength(resolvedCm.model as ModeFdeCompactModel, wavelengthNm);
        nEff = ev.nEff;
        if (!isIdeal) lossCm = ev.lossDbPerCm;
        if (ev.vPiVolts !== undefined && Number.isFinite(ev.vPiVolts)) {
          vPiEff = ev.vPiVolts * (wavelengthNm / 1550.0);
        }
      }

      const ilDb =
        isIdeal
          ? 0
          : typeof ph.insertionLossDb === 'number' && meta.node.params?.lossDbPerCm === undefined
            ? Math.max(0, ph.insertionLossDb)
            : (lenMm / 10) * lossCm;
      const pockelsPhase = (Math.PI * driveV) / Math.max(0.5, vPiEff);
      const extraPhase = globalOverrides?.phaseShiftRad ?? 0;
      const beta = (2 * Math.PI * nEff) / Math.max(0.4e-3, wavelengthNm * 1e-6);
      const amp = Math.pow(10, -ilDb / 20);
      const J = jonesScalar(cFromPolar(amp, beta * lenMm + pockelsPhase + extraPhase));
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: resolvedCm.backing,
        backingLabel: resolvedCm.label,
        jonesMatrix: J,
        equations: ['\\Delta\\phi = \\pi \\frac{V}{V_\\pi(\\lambda)}, \\quad V_\\pi L = ' + (vPiEff * lenMm / 10).toFixed(2) + '\\;\\text{V}\\cdot\\text{cm}'],
        summaryValues: {
          Source: resolvedCm.label,
          n_eff: nEff.toFixed(4),
          V_pi: `${vPiEff.toFixed(2)} V`,
          DeltaPhi: `${(pockelsPhase / Math.PI).toFixed(2)} pi`,
          Loss: `${ilDb.toFixed(2)} dB`,
        },
      };
      continue;
    }

    if (pType === 'waveguide' || pType === 'opa-array' || pType === 'phase-shifter' || pType === 'smatrix-blackbox') {
      const geomHash = computeNodeGeometryHash(meta.node, pType, ph, {
        wavelengthNm,
        emitterPitchUm: globalOverrides?.emitterPitchUm,
        tflnConfig: globalOverrides?.tflnConfig,
      });
      const resolvedCm = resolveActiveNodeCompactModel(nodeId, geomHash);

      // Direct S-matrix override for any 2-port chip block or blackbox
      if (!isIdeal && resolvedCm.model && resolvedCm.model.kind === 's-matrix') {
        const mat = evaluateSMatrixAtWavelength(resolvedCm.model as SMatrixCompactModel, wavelengthNm);
        const s21 = mat[1]?.[0] ?? { re: 1, im: 0 };
        const s12 = mat[0]?.[1] ?? s21;
        if (ports.length >= 2) {
          sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J: jonesScalar(s21) });
          sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J: jonesScalar(s12) });
        }
        const ilDb = -10 * Math.log10(Math.max(1e-6, cAbs2(s21)));
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          backing: resolvedCm.backing,
          backingLabel: resolvedCm.label,
          jonesMatrix: jonesScalar(s21),
          equations: ['S_{21}(\\lambda) = \\text{Tabulated / Maxwell}'],
          summaryValues: { Source: resolvedCm.label, Loss: `${ilDb.toFixed(2)} dB` },
        };
        continue;
      }

      const lenMm = numParam(ph, 'lengthMm', 10);
      let lossCm = isIdeal
        ? 0
        : numParam(
            ph,
            'propagationLossDbPerCm',
            numParam(ph, 'lossDbPerCm', pType === 'opa-array' ? 1.5 : 0.3)
          );
      let nEff =
        typeof ph.nEff === 'number'
          ? ph.nEff
          : typeof ph.nCore === 'number'
            ? numParam(ph, 'nClad', 1.444) +
              0.65 * Math.max(0, ph.nCore - numParam(ph, 'nClad', 1.444)) +
              0.5 * numParam(ph, 'birefringenceDeltaN', 0)
            : 1.62;

      if (resolvedCm.model && resolvedCm.model.kind === 'mode-fde') {
        const ev = evaluateModeFdeAtWavelength(resolvedCm.model as ModeFdeCompactModel, wavelengthNm);
        nEff = ev.nEff;
        if (!isIdeal) lossCm = ev.lossDbPerCm;
      }

      let ilDb = pType === 'opa-array' ? (isIdeal ? 0 : numParam(ph, 'insertionLossDb', 1.5)) : (lenMm / 10) * lossCm;
      if (!isIdeal && resolvedCm.model && resolvedCm.model.kind === 'far-field') {
        const ff = resolvedCm.model as FarFieldCompactModel;
        if (ff.transmissionLinear !== undefined && Number.isFinite(ff.transmissionLinear)) {
          ilDb = Math.max(0, -10 * Math.log10(Math.max(1e-6, ff.transmissionLinear)));
        }
      }
      const phaseUser =
        (globalOverrides?.phaseShiftRad ?? 0) + numParam(ph, 'phaseShiftRad', 0);
      const beta = (2 * Math.PI * nEff) / Math.max(0.4e-3, wavelengthNm * 1e-6);
      const amp = Math.pow(10, -ilDb / 20);
      const J = jonesScalar(cFromPolar(amp, beta * lenMm + phaseUser));
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J });
      }
      nodeSnapshots[nodeId] = {
        nodeId,
        label: meta.node.label ?? meta.node.partNumber,
        primitiveType: pType,
        backing: resolvedCm.backing,
        backingLabel: resolvedCm.label,
        jonesMatrix: J,
        equations: ['S_{21} = 10^{-\\alpha L/20}\\,e^{i\\beta L}'],
        summaryValues: {
          Source: resolvedCm.label,
          n_eff: nEff.toFixed(4),
          Loss: `${ilDb.toFixed(2)} dB`,
        },
      };
      continue;
    }

    // Pass-through: thin-lens, fiber-port, stage-alignment (honors explicit bound compact models and GEN-FIBER)
    if (
      pType === 'thin-lens' ||
      pType === 'fiber-port' ||
      pType === 'stage-alignment'
    ) {
      const bound = resolveGenericBoundLoss(nodeId);
      const isGenericFiber =
        meta.node.partNumber === 'GEN-FIBER' || typeof ph.attenuationDbPerKm === 'number';
      let ilDb = 0;
      let phaseRad = 0;
      if (!isIdeal) {
        if (bound) {
          ilDb = bound.lossDb;
        } else if (isGenericFiber) {
          const lengthM = Math.max(0, numParam(ph, 'lengthM', 2.0));
          const attenDbPerKm = Math.max(0, numParam(ph, 'attenuationDbPerKm', 0.2));
          const extraIlDb = Math.max(0, numParam(ph, 'insertionLossDb', 0.15));
          ilDb = (attenDbPerKm * lengthM) / 1000 + extraIlDb;
        } else if (pType === 'thin-lens') {
          const r =
            typeof ph.arReflectancePct === 'number' &&
            meta.node.params?.arCoatingReflectivity === undefined
              ? Math.max(0, Math.min(0.49, ph.arReflectancePct / 100))
              : numParam(ph, 'arCoatingReflectivity', 0.0025);
          ilDb = -10 * Math.log10(Math.max(0.5, 1 - 2 * r));
        } else if (pType === 'fiber-port') {
          if (
            meta.node.partNumber === 'GEN-COUPLER' ||
            typeof ph.offsetXUm === 'number' ||
            typeof ph.offsetYUm === 'number' ||
            typeof ph.gapZUm === 'number'
          ) {
            const wUm = numParam(ph, 'fiberMfdUm', 4.1) * 0.5;
            const ev = analyticGaussianCouplingEfficiency({
              w1Um: wUm,
              w2Um: wUm,
              wavelengthNm,
              dxUm: numParam(ph, 'offsetXUm', 0),
              dyUm: numParam(ph, 'offsetYUm', 0),
              gapZUm: numParam(ph, 'gapZUm', 2),
              tiltMrad: 0,
              nMedium: numParam(ph, 'gapIndex', 1.0),
              nFacet: 1.45,
              arCoated: true,
            });
            ilDb = ev.lossDb;
          } else {
            ilDb = numParam(ph, 'arLossDb', 0.15);
          }
        }
      }
      if (isGenericFiber) {
        const lengthM = Math.max(0, numParam(ph, 'lengthM', 2.0));
        const nCore = numParam(ph, 'nCore', 1.45);
        phaseRad = (2 * Math.PI * nCore * lengthM * 1e3) / Math.max(0.4e-3, wavelengthNm * 1e-6);
      }
      const J =
        bound?.s21 && !isIdeal
          ? jonesScalar(bound.s21)
          : jonesScalar(cFromPolar(Math.pow(10, -ilDb / 20), phaseRad));
      const JRev = bound?.s12 && !isIdeal ? jonesScalar(bound.s12) : J;
      if (ports.length >= 2) {
        sBlocks.push({ fromKey: `${nodeId}::${ports[0]}`, toKey: `${nodeId}::${ports[1]}`, J });
        sBlocks.push({ fromKey: `${nodeId}::${ports[1]}`, toKey: `${nodeId}::${ports[0]}`, J: JRev });
      }
      if (bound) {
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          backing: bound.backing,
          backingLabel: bound.label,
          jonesMatrix: J,
          equations: ['\\text{IL} = -10\\log_{10}|S_{21}(\\lambda)|^2'],
          summaryValues: {
            Source: bound.label,
            Loss: `${ilDb.toFixed(2)} dB`,
          },
        };
      } else if (isGenericFiber) {
        nodeSnapshots[nodeId] = {
          nodeId,
          label: meta.node.label ?? meta.node.partNumber,
          primitiveType: pType,
          jonesMatrix: J,
          equations: ['\\text{IL} = \\alpha_{\\text{dB/km}} \\frac{L}{1000} + \\text{IL}_{\\text{conn}}'],
          summaryValues: {
            Length: `${numParam(ph, 'lengthM', 2.0).toFixed(2)} m`,
            CoreClad: `${numParam(ph, 'coreDiameterUm', 8.2).toFixed(1)}/${numParam(ph, 'claddingDiameterUm', 125).toFixed(0)} um`,
            Loss: `${ilDb.toFixed(3)} dB`,
          },
        };
      }
    }
  }

  // Build C * S into A = I - C * S
  // First map outgoing node ports -> incoming target ports via connections
  const connAmpMap = new Map<
    string,
    {
      conn: CircuitConnection;
      amp: Complex;
      lossDb: number;
      startLossDb: number;
      endLossDb: number;
      startTag: string;
      endTag: string;
      phaseRad: number;
      lengthMm: number;
      te1Pct?: number;
      fpMinLossDb?: number;
      fpMaxLossDb?: number;
      transitionTag: string;
    }
  >();

  for (const conn of circuit.connections) {
    const nFrom = nodeMeta.get(conn.fromNodeId);
    const nTo = nodeMeta.get(conn.toNodeId);
    if (!nFrom || !nTo) continue;

    const dx = nTo.node.positionMm.x - nFrom.node.positionMm.x;
    const dz = nTo.node.positionMm.z - nFrom.node.positionMm.z;
    const geomLengthMm = Math.max(1, Math.hypot(dx, dz));

    let totalLossDb = 0;
    let physLengthMm = geomLengthMm + (conn.extraLengthMm ?? 0);
    let nEff = 1.00027;

    if (conn.medium !== 'free-space') {
      const fCfg = conn.fiberConfig ?? createFiberLinkConfig(conn.medium);
      totalLossDb += computeFiberLinkLossDb(fCfg, physicsMode);
      physLengthMm = fCfg.lengthM * 1000 + (conn.extraLengthMm ?? 0);
      nEff = 1.468;
    }

    const tStart = evaluateTransitionLoss(
      conn.id,
      'start',
      conn.transitionStart,
      physicsMode,
      wavelengthNm,
      globalOverrides
    );
    const tEnd = evaluateTransitionLoss(
      conn.id,
      'end',
      conn.transitionEnd,
      physicsMode,
      wavelengthNm,
      globalOverrides
    );
    totalLossDb += tStart.lossDb + tEnd.lossDb;

    // Optional phase shift override on lower MZI arm if connection id contains 'lower'
    const extraPhase =
      conn.id.includes('lower') && globalOverrides?.phaseShiftRad !== undefined
        ? globalOverrides.phaseShiftRad
        : 0;

    const k0Mm = (2 * Math.PI) / Math.max(0.4e-3, wavelengthNm * 1e-6);
    const phaseRad = k0Mm * nEff * physLengthMm + extraPhase;
    const mag = Math.pow(10, -totalLossDb / 20);
    const amp = cFromPolar(mag, phaseRad);

    connAmpMap.set(conn.id, {
      conn,
      amp,
      lossDb: totalLossDb,
      startLossDb: tStart.lossDb,
      endLossDb: tEnd.lossDb,
      startTag: tStart.tag,
      endTag: tEnd.tag,
      phaseRad,
      lengthMm: physLengthMm,
      te1Pct: tEnd.te1Pct ?? tStart.te1Pct,
      fpMinLossDb: tEnd.fpMinLossDb ?? tStart.fpMinLossDb,
      fpMaxLossDb: tEnd.fpMaxLossDb ?? tStart.fpMaxLossDb,
      transitionTag:
        tEnd.tag !== 'Direct' ? tEnd.tag : tStart.tag !== 'Direct' ? tStart.tag : conn.medium,
    });
  }

  // Stamp C * S: for every S block (inKey -> outKey) and every connection (outKey -> nextInKey)
  const connByFrom = new Map<string, CircuitConnection[]>();
  for (const conn of circuit.connections) {
    const k = `${conn.fromNodeId}::${conn.fromPortId}`;
    const list = connByFrom.get(k) ?? [];
    list.push(conn);
    connByFrom.set(k, list);
  }

  for (const blk of sBlocks) {
    const inIdx = portIndexMap.get(blk.fromKey);
    if (inIdx === undefined) continue;
    const outConns = connByFrom.get(blk.toKey) ?? [];
    for (const conn of outConns) {
      const cInfo = connAmpMap.get(conn.id);
      const nextInIdx = portIndexMap.get(`${conn.toNodeId}::${conn.toPortId}`);
      if (!cInfo || nextInIdx === undefined) continue;
      // Subtract C * S from A[nextInIdx, inIdx]
      for (let r = 0; r < 2; r += 1) {
        for (let col = 0; col < 2; col += 1) {
          const cs = cMul(cInfo.amp, blk.J[r][col]);
          A[nextInIdx * 2 + r][inIdx * 2 + col] = cSub(
            A[nextInIdx * 2 + r][inIdx * 2 + col],
            cs
          );
        }
      }
    }
  }

  // Propagate source excitation bVec through outgoing connections into rhs[toPort]
  const rhs: Complex[] = Array.from({ length: dim }, () => ({ re: 0, im: 0 }));
  for (const conn of circuit.connections) {
    const fromIdx = portIndexMap.get(`${conn.fromNodeId}::${conn.fromPortId}`);
    const toIdx = portIndexMap.get(`${conn.toNodeId}::${conn.toPortId}`);
    const cInfo = connAmpMap.get(conn.id);
    if (fromIdx === undefined || toIdx === undefined || !cInfo) continue;
    const sH = bVec[fromIdx * 2];
    const sV = bVec[fromIdx * 2 + 1];
    if (sH.re !== 0 || sH.im !== 0 || sV.re !== 0 || sV.im !== 0) {
      rhs[toIdx * 2] = cAdd(rhs[toIdx * 2], cMul(cInfo.amp, sH));
      rhs[toIdx * 2 + 1] = cAdd(rhs[toIdx * 2 + 1], cMul(cInfo.amp, sV));
    }
  }

  const bSolvedInput = solveComplexLinearSystem(A, rhs);

  // Compute outgoing waves at every port: bOut = S * a + bSrc
  const portOutWaves: JonesVector[] = Array.from({ length: portKeys.length }, (_, i) => [
    bVec[i * 2],
    bVec[i * 2 + 1],
  ]);

  for (const blk of sBlocks) {
    const inIdx = portIndexMap.get(blk.fromKey);
    const outIdx = portIndexMap.get(blk.toKey);
    if (inIdx === undefined || outIdx === undefined) continue;
    const aIn: JonesVector = [bSolvedInput[inIdx * 2], bSolvedInput[inIdx * 2 + 1]];
    const contrib = jonesApply(blk.J, aIn);
    portOutWaves[outIdx] = [
      cAdd(portOutWaves[outIdx][0], contrib[0]),
      cAdd(portOutWaves[outIdx][1], contrib[1]),
    ];
  }

  // Connection & node powers
  const nodePowerMw: Record<string, number> = {};
  const nodeStokes: Record<string, StokesParameters> = {};
  const connectionPowerMw: Record<string, number> = {};
  const connectionPhaseRad: Record<string, number> = {};
  const connectionLossDb: Record<string, number> = {};
  const linkSnapshots: Record<string, LinkMathSnapshot> = {};

  for (const node of circuit.nodes) {
    nodePowerMw[node.id] = 0;
  }

  for (const [nodeId, meta] of nodeMeta.entries()) {
    if (meta.primitiveType === 'laser-source') {
      const outIdx = portIndexMap.get(`${nodeId}::${meta.ports[0] ?? 'out'}`);
      if (outIdx !== undefined) {
        const w = portOutWaves[outIdx];
        nodePowerMw[nodeId] = cAbs2(w[0]) + cAbs2(w[1]);
        nodeStokes[nodeId] = jonesStokes(w);
      }
    }
  }

  for (const [connId, info] of connAmpMap.entries()) {
    const fromIdx = portIndexMap.get(`${info.conn.fromNodeId}::${info.conn.fromPortId}`);
    const toIdx = portIndexMap.get(`${info.conn.toNodeId}::${info.conn.toPortId}`);
    let pConn = 0;
    let phConn = info.phaseRad;
    if (fromIdx !== undefined && toIdx !== undefined) {
      const wFrom = portOutWaves[fromIdx];
      const wDelivered: JonesVector = [cMul(info.amp, wFrom[0]), cMul(info.amp, wFrom[1])];
      pConn = cAbs2(wDelivered[0]) + cAbs2(wDelivered[1]);
      phConn = cArg(wDelivered[0]);
      nodePowerMw[info.conn.toNodeId] = (nodePowerMw[info.conn.toNodeId] ?? 0) + pConn;
      nodeStokes[info.conn.toNodeId] = jonesStokes(wDelivered);
    }
    connectionPowerMw[connId] = pConn;
    connectionPhaseRad[connId] = phConn;
    connectionLossDb[connId] = info.lossDb;
    linkSnapshots[connId] = {
      connectionId: connId,
      label: `${info.conn.fromNodeId} -> ${info.conn.toNodeId}`,
      medium: info.conn.medium,
      lengthMm: info.lengthMm,
      lossDb: info.lossDb,
      phaseRad: phConn,
      transitionMode: info.transitionTag,
      te1Pct: info.te1Pct,
      fpMinLossDb: info.fpMinLossDb,
      fpMaxLossDb: info.fpMaxLossDb,
    };
  }

  // Per-component Input & Output Loss breakdown for every node
  const nodeLossMetrics: Record<string, NodeLossMetrics> = {};
  const sourceRefMw =
    sourceNodes.length > 0
      ? sourceNodes.reduce((acc, sid) => acc + (nodePowerMw[sid] ?? 0), 0)
      : globalOverrides?.laserPowerMw ?? 10;

  const inConnsByNode = new Map<string, CircuitConnection[]>();
  const outConnsByNode = new Map<string, CircuitConnection[]>();
  for (const conn of circuit.connections) {
    const inList = inConnsByNode.get(conn.toNodeId) ?? [];
    inList.push(conn);
    inConnsByNode.set(conn.toNodeId, inList);
    const outList = outConnsByNode.get(conn.fromNodeId) ?? [];
    outList.push(conn);
    outConnsByNode.set(conn.fromNodeId, outList);
  }

  for (const node of circuit.nodes) {
    const meta = nodeMeta.get(node.id);
    const pType = meta?.primitiveType ?? 'waveguide';
    const inConns = inConnsByNode.get(node.id) ?? [];
    const outConns = outConnsByNode.get(node.id) ?? [];
    const role: NodeLossMetrics['role'] =
      pType === 'laser-source'
        ? 'source'
        : pType === 'detector'
          ? 'sink'
          : 'inline';

    // 1. Incoming optical power & input loss (incoming link attenuation + input facet/coupling loss)
    let inputPowerMw = 0;
    let preInputLinkMw = 0;
    const inMechs: string[] = [];

    for (const conn of inConns) {
      const info = connAmpMap.get(conn.id);
      const fromIdx = portIndexMap.get(`${conn.fromNodeId}::${conn.fromPortId}`);
      if (!info || fromIdx === undefined) continue;
      const wFrom = portOutWaves[fromIdx];
      const pFrom = cAbs2(wFrom[0]) + cAbs2(wFrom[1]);
      // Exclude upstream component's own exit coupling (startLossDb) to avoid double-counting
      const pAfterUpstreamExit = pFrom * Math.pow(10, -info.startLossDb / 10);
      const pArrived = connectionPowerMw[conn.id] ?? 0;
      preInputLinkMw += pAfterUpstreamExit;
      inputPowerMw += pArrived;
      if (info.endTag && info.endTag !== 'Direct') {
        inMechs.push(info.endTag);
      } else if (conn.medium !== 'free-space') {
        inMechs.push(conn.medium === 'fiber-uhna3' ? 'UHNA3 Fiber' : 'SMF-28 Fiber');
      }
    }

    // 2. Outgoing optical power & internal/exit losses
    const inPortIds = new Set(inConns.map((c) => c.toPortId));
    const outPortIds = new Set<string>();
    if (outConns.length > 0) {
      for (const c of outConns) outPortIds.add(c.fromPortId);
    } else if (role === 'source' && meta && meta.ports.length > 0) {
      outPortIds.add(meta.ports[0]);
    } else if (role === 'inline' && meta) {
      for (const p of meta.ports) {
        if (!inPortIds.has(p)) outPortIds.add(p);
      }
    }

    let outputPowerMw = 0;
    for (const pId of outPortIds) {
      const outIdx = portIndexMap.get(`${node.id}::${pId}`);
      if (outIdx !== undefined) {
        const wOut = portOutWaves[outIdx];
        outputPowerMw += cAbs2(wOut[0]) + cAbs2(wOut[1]);
      }
    }

    if (role === 'source') {
      inputPowerMw = outputPowerMw;
      preInputLinkMw = outputPowerMw;
    } else if (role === 'sink') {
      outputPowerMw = inputPowerMw;
    }

    // Outgoing exit coupling loss (transitionStart on connections departing this node)
    let outBeforeExitMw = 0;
    let outAfterExitMw = 0;
    const outMechs: string[] = [];
    for (const conn of outConns) {
      const info = connAmpMap.get(conn.id);
      const fromIdx = portIndexMap.get(`${conn.fromNodeId}::${conn.fromPortId}`);
      if (!info || fromIdx === undefined) continue;
      const wFrom = portOutWaves[fromIdx];
      const pFrom = cAbs2(wFrom[0]) + cAbs2(wFrom[1]);
      outBeforeExitMw += pFrom;
      outAfterExitMw += pFrom * Math.pow(10, -info.startLossDb / 10);
      if (info.startLossDb > 1e-4 && info.startTag && info.startTag !== 'Direct') {
        outMechs.push(info.startTag);
      }
    }

    const exitCouplingLossDb =
      outBeforeExitMw > POWER_FLOOR_MW
        ? Math.max(0, 10 * Math.log10(outBeforeExitMw / Math.max(outAfterExitMw, POWER_FLOOR_MW)))
        : 0;

    const effectiveOutputPowerMw =
      role === 'sink'
        ? inputPowerMw
        : exitCouplingLossDb > 1e-5
          ? outputPowerMw * Math.pow(10, -exitCouplingLossDb / 10)
          : outputPowerMw;

    const unpowered =
      role !== 'source' &&
      preInputLinkMw <= POWER_FLOOR_MW * 10 &&
      inputPowerMw <= POWER_FLOOR_MW * 10;

    const inputLossDb =
      role === 'source' || unpowered
        ? 0
        : Math.max(0, 10 * Math.log10(preInputLinkMw / Math.max(inputPowerMw, POWER_FLOOR_MW)));

    const insertionLossDb =
      role !== 'inline' || unpowered || inputPowerMw <= POWER_FLOOR_MW
        ? 0
        : Math.max(0, 10 * Math.log10(inputPowerMw / Math.max(outputPowerMw, POWER_FLOOR_MW)));

    const outputLossDb =
      role === 'sink' || unpowered
        ? 0
        : insertionLossDb + exitCouplingLossDb;

    const refEndPowerMw = role === 'sink' ? inputPowerMw : effectiveOutputPowerMw;
    const cumulativeLossDb =
      unpowered || sourceRefMw <= POWER_FLOOR_MW
        ? 0
        : Math.max(0, 10 * Math.log10(sourceRefMw / Math.max(refEndPowerMw, POWER_FLOOR_MW)));

    const snap = nodeSnapshots[node.id];
    let outputMechanism = 'Direct';
    if (role === 'sink') {
      outputMechanism = 'Terminated';
    } else if (role === 'source') {
      outputMechanism = outMechs[0] ?? 'Emitted';
    } else if (snap?.backing === 'external-import' && snap.backingLabel) {
      outputMechanism = outMechs.length > 0 ? `${snap.backingLabel} + ${outMechs[0]}` : snap.backingLabel;
    } else if (outMechs.length > 0 && insertionLossDb > 0.005) {
      outputMechanism = `IL + ${outMechs[0]}`;
    } else if (outMechs.length > 0) {
      outputMechanism = outMechs[0];
    } else if (pType === 'polarizer') {
      outputMechanism = 'Malus + IL';
    } else if (pType === 'thin-lens' || pType === 'fiber-port') {
      outputMechanism = isIdeal ? 'Ideal AR' : 'AR Coating';
    } else if (pType === 'opa-array') {
      outputMechanism = isIdeal ? 'Ideal OPA' : 'On-Chip OPA';
    } else if (pType === 'waveguide' || pType === 'eo-phase-shifter' || pType === 'phase-shifter') {
      outputMechanism = isIdeal ? 'Ideal WG' : 'Propagation';
    } else if (
      pType === 'beamsplitter' ||
      pType === 'fiber-coupler' ||
      pType === 'mmi-splitter' ||
      pType === 'y-junction'
    ) {
      outputMechanism = isIdeal ? 'Ideal Split' : 'Excess Loss';
    } else if (pType === 'isolator') {
      outputMechanism = isIdeal ? 'Ideal Iso' : 'Insertion';
    } else if (insertionLossDb <= 0.005) {
      outputMechanism = 'Pass-Thru';
    }

    const inputMechanism =
      role === 'source'
        ? 'Source'
        : inMechs[0] ?? (inConns.length > 0 ? 'Free-Space' : 'Unconnected');

    nodeLossMetrics[node.id] = {
      nodeId: node.id,
      role,
      inputPowerMw,
      inputPowerDbm: mwToDbmSafe(inputPowerMw),
      inputLossDb,
      outputPowerMw: effectiveOutputPowerMw,
      outputPowerDbm: mwToDbmSafe(effectiveOutputPowerMw),
      outputLossDb,
      insertionLossDb,
      exitCouplingLossDb,
      cumulativeLossDb,
      unpowered,
      inputMechanism,
      outputMechanism,
    };
  }

  // ABCD Gaussian beam radius propagation along free-space segments
  const connectionRadiusProfileMm: Record<string, number[]> = {};
  let detectedSpotRadiusMm = 0.45;
  if (sourceNodes.length > 0) {
    const srcMeta = nodeMeta.get(sourceNodes[0]);
    const w0Mm = srcMeta
      ? typeof srcMeta.physics.beamWaistMm === 'number' && srcMeta.node.params?.waistMm === undefined
        ? srcMeta.physics.beamWaistMm
        : numParam(srcMeta.physics, 'waistMm', 0.45)
      : 0.45;
    const m2 = srcMeta ? numParam(srcMeta.physics, 'm2', 1.05) : 1.05;
    const qMap = new Map<string, Complex>();
    qMap.set(sourceNodes[0], createWaistQ(w0Mm, wavelengthNm, m2));

    const visitedQ = new Set<string>();
    const qQueue = [sourceNodes[0]];
    while (qQueue.length > 0) {
      const curId = qQueue.shift()!;
      if (visitedQ.has(curId)) continue;
      visitedQ.add(curId);
      let qCur = qMap.get(curId);
      if (!qCur) continue;

      const curMeta = nodeMeta.get(curId);
      if (curMeta?.primitiveType === 'thin-lens') {
        const fMm = numParam(curMeta.physics, 'focalLengthMm', 50);
        const apMm = numParam(curMeta.physics, 'apertureMm', numParam(curMeta.physics, 'diameterMm', 22.8));
        const wAtLens = beamRadiusFromQ(qCur, wavelengthNm, m2);
        const tAp = isIdeal ? 1.0 : apertureClippingTransmission(wAtLens, apMm);
        qCur = abcdApplyQ(abcdThinLens(fMm), qCur);
        const wAfter = beamRadiusFromQ(qCur, wavelengthNm, m2);
        nodeSnapshots[curId] = {
          nodeId: curId,
          label: curMeta.node.label ?? curMeta.node.partNumber,
          primitiveType: 'thin-lens',
          beamRadiusInMm: wAtLens,
          beamRadiusOutMm: wAfter,
          equations: ['\\mathbf{M} = \\begin{pmatrix}1 & 0\\\\-1/f & 1\\end{pmatrix}, \\quad q_{\\text{out}} = \\frac{Aq_{\\text{in}}+B}{Cq_{\\text{in}}+D}'],
          summaryValues: {
            f: `${fMm} mm`,
            w_in: `${wAtLens.toFixed(3)} mm`,
            ApertureT: `${(tAp * 100).toFixed(1)}%`,
          },
        };
      }

      for (const conn of circuit.connections) {
        if (conn.fromNodeId !== curId) continue;
        const cInfo = connAmpMap.get(conn.id);
        if (!cInfo) continue;
        if (conn.medium === 'free-space') {
          const prof = sampleGaussianProfileMm(qCur, cInfo.lengthMm, wavelengthNm, m2, 10);
          connectionRadiusProfileMm[conn.id] = prof;
          const qEnd = abcdApplyQ(abcdFreeSpace(cInfo.lengthMm), qCur);
          qMap.set(conn.toNodeId, qEnd);
          if (conn.toNodeId === primaryDetectorId) {
            detectedSpotRadiusMm = beamRadiusFromQ(qEnd, wavelengthNm, m2);
          }
        }
        qQueue.push(conn.toNodeId);
      }
    }
  }

  // Primary detector & polarizer readout
  let primaryDetectorPowerMw = 0;
  if (primaryDetectorId && nodePowerMw[primaryDetectorId] !== undefined) {
    primaryDetectorPowerMw = nodePowerMw[primaryDetectorId];
  } else {
    for (const [id, meta] of nodeMeta.entries()) {
      if (meta.primitiveType === 'opa-array') {
        primaryDetectorPowerMw = nodePowerMw[id] ?? 0;
        break;
      }
    }
  }

  let polarizerTransmission = 1.0;
  if (primaryPolarizerId) {
    const pMeta = nodeMeta.get(primaryPolarizerId);
    const defaultPolAngle = pMeta
      ? typeof pMeta.physics.angleDeg === 'number' && pMeta.node.params?.polarizerAngleDeg === undefined
        ? pMeta.physics.angleDeg
        : numParam(pMeta.physics, 'polarizerAngleDeg', 0)
      : 0;
    const ang = globalOverrides?.polarizerAngleDeg ?? defaultPolAngle;
    const cosP = Math.cos((ang * Math.PI) / 180);
    polarizerTransmission = Math.max(1e-5, cosP * cosP);
  }

  // Build per-transition dB waterfall along primary chain
  const waterfall: WaterfallStage[] = [];
  if (sourceNodes.length > 0) {
    let curId = sourceNodes[0];
    const seen = new Set<string>([curId]);
    let prevPowerMw = nodePowerMw[curId] ?? 10;
    let steps = 0;
    while (steps < 16) {
      steps += 1;
      const nextConn = circuit.connections.find(
        (c) => c.fromNodeId === curId && !seen.has(c.toNodeId)
      );
      if (!nextConn) break;
      const cInfo = connAmpMap.get(nextConn.id);
      const nextPowerMw = nodePowerMw[nextConn.toNodeId] ?? 0;
      const inDbm = mwToDbmSafe(prevPowerMw);
      const outDbm = mwToDbmSafe(nextPowerMw);
      const toMeta = nodeMeta.get(nextConn.toNodeId);
      const toSnap = nodeSnapshots[nextConn.toNodeId];
      const stageTag =
        cInfo && cInfo.transitionTag !== nextConn.medium && cInfo.transitionTag !== 'Direct'
          ? cInfo.transitionTag
          : toSnap?.backing === 'external-import' && toSnap.backingLabel
            ? toSnap.backingLabel
            : cInfo?.transitionTag ?? nextConn.medium;
      waterfall.push({
        id: nextConn.id,
        label: toMeta?.node.label ?? toMeta?.node.partNumber ?? nextConn.toNodeId,
        detail: stageTag,
        modelTag: isIdeal ? 'Ideal' : stageTag,
        inputDbm: inDbm,
        outputDbm: outDbm,
        lossDb: Math.max(0, inDbm - outDbm),
        te1Pct: cInfo?.te1Pct,
      });
      seen.add(nextConn.toNodeId);
      curId = nextConn.toNodeId;
      prevPowerMw = nextPowerMw;
    }
  }

  // Track Fabry-Perot uncertainty margin across Air-gap UHNA3 transitions
  let fpMinDeltaDb = 0;
  let fpMaxDeltaDb = 0;
  for (const info of connAmpMap.values()) {
    if (info.fpMinLossDb !== undefined && info.fpMaxLossDb !== undefined) {
      fpMinDeltaDb += Math.max(0, info.lossDb - info.fpMinLossDb);
      fpMaxDeltaDb += Math.max(0, info.fpMaxLossDb - info.lossDb);
    }
  }
  const primaryDbm = mwToDbmSafe(primaryDetectorPowerMw);
  const fpBestPowerDbm = primaryDbm + fpMinDeltaDb;
  const fpWorstPowerDbm = primaryDbm - fpMaxDeltaDb;
  const totalFpUncertaintyDb = (fpMinDeltaDb + fpMaxDeltaDb) * 0.5;

  return {
    physicsMode,
    wavelengthNm,
    spatialMode,
    nodePowerMw,
    nodeLossMetrics,
    nodeStokes,
    connectionPowerMw,
    connectionPhaseRad,
    connectionLossDb,
    connectionRadiusProfileMm,
    primaryDetectorPowerMw,
    primaryDetectorPowerDbm: primaryDbm,
    fpBestPowerDbm,
    fpWorstPowerDbm,
    totalFpUncertaintyDb,
    polarizerTransmission,
    detectedSpotRadiusMm,
    waterfall,
    nodeSnapshots,
    linkSnapshots,
  };
}

export function solveSpectrumSweep(
  circuit: SimuViewCircuit,
  globalOverrides: Partial<OpticalParams> | undefined,
  lambdaStartNm = 1520,
  lambdaEndNm = 1580,
  points = 97
): SpectrumSweepResult {
  const wavelengthsNm: number[] = [];
  const powerDbm: number[] = [];
  let peakDbm = -Infinity;
  let minDbm = Infinity;

  for (let i = 0; i < points; i += 1) {
    const lam = lambdaStartNm + (i / (points - 1)) * (lambdaEndNm - lambdaStartNm);
    const res = solveOpticalCircuit(circuit, { ...globalOverrides, wavelengthNm: lam });
    wavelengthsNm.push(lam);
    powerDbm.push(res.primaryDetectorPowerDbm);
    if (res.primaryDetectorPowerDbm > peakDbm) peakDbm = res.primaryDetectorPowerDbm;
    if (res.primaryDetectorPowerDbm < minDbm) minDbm = res.primaryDetectorPowerDbm;
  }

  // Estimate FSR from local maxima
  const peaks: number[] = [];
  for (let i = 1; i < powerDbm.length - 1; i += 1) {
    if (powerDbm[i] > powerDbm[i - 1] && powerDbm[i] >= powerDbm[i + 1] && powerDbm[i] > peakDbm - 6) {
      peaks.push(wavelengthsNm[i]);
    }
  }
  const estimatedFsrNm =
    peaks.length >= 2 ? Math.abs(peaks[1] - peaks[0]) : null;

  return {
    wavelengthsNm,
    powerDbm,
    peakDbm: Number.isFinite(peakDbm) ? peakDbm : -60,
    minDbm: Number.isFinite(minDbm) ? minDbm : -60,
    extinctionDb: Number.isFinite(peakDbm - minDbm) ? Math.max(0, peakDbm - minDbm) : 0,
    estimatedFsrNm,
  };
}

export function evaluateBeamProfilerGrid(
  solverResult: CircuitSolverResult,
  gridSize = 64,
  windowHalfMm = 2.0
): Float32Array {
  const out = new Float32Array(gridSize * gridSize);
  const wMm = Math.max(0.05, solverResult.detectedSpotRadiusMm);
  const mode = solverResult.spatialMode;
  for (let y = 0; y < gridSize; y += 1) {
    const yMm = ((y / (gridSize - 1)) * 2 - 1) * windowHalfMm;
    for (let x = 0; x < gridSize; x += 1) {
      const xMm = ((x / (gridSize - 1)) * 2 - 1) * windowHalfMm;
      out[y * gridSize + x] = evaluateTransverseModeIntensity(mode, xMm, yMm, wMm);
    }
  }
  return out;
}
