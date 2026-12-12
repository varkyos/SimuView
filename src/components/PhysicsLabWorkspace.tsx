/**
 * PhysicsLabWorkspace — Full-Viewport In-Browser Maxwell & Photonic Numerical Workbench.
 *
 * Bridges component-level electromagnetic solvers directly into the system-level
 * Fiber -> Chip -> Free-Space optical bench and 4x4 TFLN OPA Far-Field monitors:
 *   1. 2D FDE & Electrostatic Laplace: waveguide n_eff(lambda), n_g, dispersion, 2D fiber
 *      coupling overlap, bi-level crosstalk, and TFLN coplanar GSG V_pi * L / V_pi.
 *   2. 2.5D Crank-Nicolson BPM: 1x2 MMI splitter (+ 4-stage 1x16 tree cascade), adiabatic
 *      Y-junction with fabrication bluntness, directional coupler, and mode taper.
 *   3. 2D Maxwell Yee-Grid FDTD & NTFF: time-domain wave propagation with graded PML,
 *      complex DFT monitors, and Angular-Spectrum NTFF element radiation pattern extraction.
 *   4. Catalog Circuit S-Matrix: live multi-port complex wave solver & C-band spectrum sweep
 *      over arbitrary connected catalog components.
 */
import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  Box,
  Check,
  Cpu,
  Crop,
  Download,
  FastForward,
  Film,
  FlaskConical,
  Layers,
  Link2,
  Pause,
  PenTool,
  Play,
  Radio,
  RotateCcw,
  Save,
  Sliders,
  Sparkles,
  Target,
  TrendingUp,
  Unlink,
  Waves,
  Zap,
} from 'lucide-react';
import { getCatalogItem } from '../catalog';
import { resolveNodePhysics } from '../catalog/skinPresets';
import type { CircuitNode, SimuViewCircuit } from '../circuit';
import { triggerTextDownload } from '../circuit/labExports';
import type { CanonicalCompactModel, TflnBindingRole } from '../physics/cosim/compactModel';
import {
  bindCompactModelToNode,
  bindCompactModelToTflnRole,
  bindCompactModelToTransition,
  getCompactModelById,
  getCompactRegistryVersion,
  getNodeBoundModelId,
  getTflnRoleBoundModel,
  getTransitionBoundModelId,
  registerExternalCompactModel,
  subscribeCompactModelRegistry,
  unbindCompactModelFromTransition,
  type TransitionEnd,
} from '../physics/cosim/compactModelRegistry';
import {
  buildBpmLabCompactModel,
  buildFdeLabCompactModel,
  buildFdtdFarFieldModel,
  buildFdtdLabCompactModel,
  buildFdtdSMatrixModel,
} from '../physics/cosim/labModelBuilders';
import { generatePreSimFromEmScene } from '../physics/cosim/preSimPackageGenerator';
import { publishFieldOverlay } from '../physics/cosim/fieldOverlayStore';
import {
  createDefaultChipMaterialStack,
  evaluateLayerIndex,
  evaluateLayerScalarForPolarization,
  getMaterialById,
  getMaterialLibraryVersion,
  subscribeMaterialLibrary,
} from '../physics/materials/materialLibrary';
import {
  buildEmSceneFromContext,
  type EmSceneObject,
  type EmSolverRegionObject,
  type EmSweepParamKey,
} from '../physics/solvers/emSceneModel';
import { PRIMITIVE_SPECS } from '../physics/primitives';
import {
  solveSpectrumSweep,
  type CircuitSolverResult,
} from '../physics/solver/circuitSolver';
import {
  createDefaultFdeConfig,
  sellmeierMaterials,
  solveFdeCrossSection,
  type CrossSectionKind,
  type CrossSectionRoiUm,
  type FdeCrossSectionConfig,
  type FiberCouplingPreset,
} from '../physics/solvers/fdeModeSolver';
import {
  createDefaultBpmConfig,
  solveBpmDevice,
  type BpmConfig,
  type BpmDeviceKind,
} from '../physics/solvers/bpmMmiSolver';
import {
  DISPERSIVE_METALS,
  evaluateDrudeLorentz,
  MAT_ID_AU,
  MAT_ID_TIN,
  type DispersiveMetalKind,
} from '../physics/solvers/dispersiveMaterials';
import {
  CalibratedFdtdSolver,
  createDefaultFdtdLabConfig,
  resolveEffectiveMetalMode,
  type FdtdLabConfig,
  type FdtdLabStructure,
  type FdtdNtffResult,
  type FdtdSourceMode,
} from '../physics/solvers/fdtdEmitterSolver';
import {
  buildFdtd3dGeometry,
  compute3dCourantStep,
  extract2dMetalSlice,
  extract2dRefractiveSlice,
  type Fdtd3dGridSpec,
  type FdtdSliceAxis,
} from '../physics/solvers/fdtd3dGeometry';
import {
  autoDownscaleToSafeVram,
  autoFitGridToGpu,
  DEFAULT_FDTD_GPU_LIMITS,
  DEFAULT_VRAM_CONFIRM_THRESHOLD_MB,
  estimateFdtd3dMemory,
  requestWebGpuFdtdContext,
  type WebGpuFdtdContextInfo,
} from '../physics/solvers/webgpuFdtdContext';
import {
  WebGpuFdtd3dSolver,
  type Fdtd3dSliceFrame,
  type FdtdConvergenceSample,
} from '../physics/solvers/webgpuFdtdSolver';
import { computeFdtdBoxFitPreset } from '../scene/hardware/fibersAndChip';
import type { FdtdFitPreset, OpticalParams, OpticalTelemetry } from '../types/optics';
import { sampleColormapRgb } from '../utils/farFieldRenderer';
import { encodeFramesToGif } from '../utils/gifEncoder';
import { formatEta, taskManager } from '../utils/taskManager';
import { EmCadWorkbenchPanel } from './EmCadWorkbenchPanel';
import { EmSweepPanel } from './EmSweepPanel';
import { FdtdConfirmModal } from './FdtdConfirmModal';
import { FdtdStoreResultsModal } from './FdtdStoreResultsModal';
import { FdtdMemoryBar } from './FdtdMemoryBar';
import { InteractiveChartCanvas } from './InteractiveChartCanvas';

export type PhysicsLabTab = 'fde' | 'bpm' | 'fdtd' | 'circuit' | 'cad' | 'sweep';

export interface PhysicsLabWorkspaceProps {
  initialTab?: PhysicsLabTab;
  focusNode?: CircuitNode | null;
  focusConnectionId?: string | null;
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  activeCircuit: SimuViewCircuit;
  solverResult: CircuitSolverResult;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onUpdateCircuitNode: (nodeId: string, patch: Partial<CircuitNode>) => void;
  onLoadPreset: (presetId: string) => void;
  onOpenDesigner: () => void;
  onOpenFarField: () => void;
  onPlaceFdtdBoxIn3D?: () => void;
  onOpenPreSimStudio?: () => void;
}

type LabLinkTarget =
  | { kind: 'node'; nodeId: string }
  | { kind: 'conn'; connectionId: string; end: TransitionEnd }
  | { kind: 'tfln-global' };

interface LabTargetOption {
  id: string;
  label: string;
  shortLabel: string;
  group: 'connections' | 'nodes' | 'global';
  isFiberToChip?: boolean;
  target: LabLinkTarget;
}

function parseLabTargetId(targetId: string): LabLinkTarget {
  if (targetId === 'tfln-global') return { kind: 'tfln-global' };
  if (targetId.startsWith('node:')) {
    return { kind: 'node', nodeId: targetId.slice(5) };
  }
  if (targetId.startsWith('conn:')) {
    const rest = targetId.slice(5);
    const lastColon = rest.lastIndexOf(':');
    if (lastColon > 0) {
      const connectionId = rest.slice(0, lastColon);
      const end = rest.slice(lastColon + 1) === 'start' ? 'start' : 'end';
      return { kind: 'conn', connectionId, end };
    }
  }
  return { kind: 'tfln-global' };
}

function formatMediumLabel(medium: string): string {
  switch (medium) {
    case 'fiber-uhna3':
      return 'UHNA3 Fiber';
    case 'fiber-smf28':
      return 'SMF-28 Fiber';
    case 'fiber-pm':
      return 'PM Fiber';
    default:
      return 'Free-Space';
  }
}

function pickBestFiberConnectionTargetId(circuit: SimuViewCircuit): string | null {
  const nodeById = new Map(circuit.nodes.map((n) => [n.id, n]));
  const fiberConns = circuit.connections.filter((c) => c.medium.startsWith('fiber-'));
  if (fiberConns.length === 0) return null;
  // Prefer a fiber connection entering a chip/waveguide/opa/stage node
  const chipMatch = fiberConns.find((c) => {
    const toNode = nodeById.get(c.toNodeId);
    if (!toNode) return false;
    const item = getCatalogItem(toNode.partNumber);
    const pType = item ? resolveNodePhysics(toNode, item).primitiveType : toNode.primitiveType;
    return (
      pType === 'waveguide' ||
      pType === 'mmi-splitter' ||
      pType === 'y-junction' ||
      pType === 'eo-phase-shifter' ||
      pType === 'opa-array' ||
      pType === 'stage-alignment' ||
      toNode.partNumber.startsWith('PIC-')
    );
  });
  return `conn:${(chipMatch ?? fiberConns[0]).id}:end`;
}

function pickDefaultTargetId(
  circuit: SimuViewCircuit,
  tab: PhysicsLabTab,
  fdtdStruct: FdtdLabStructure,
): string {
  if (tab === 'fdtd' && fdtdStruct === 'edge-coupler') {
    const fiberTarget = pickBestFiberConnectionTargetId(circuit);
    if (fiberTarget) return fiberTarget;
  }
  if (tab === 'bpm') {
    const splitterNode = circuit.nodes.find((n) => {
      const item = getCatalogItem(n.partNumber);
      const pType = item ? resolveNodePhysics(n, item).primitiveType : n.primitiveType;
      return pType === 'mmi-splitter' || pType === 'y-junction';
    });
    if (splitterNode) return `node:${splitterNode.id}`;
  }
  if (tab === 'fde') {
    const wgOrEoNode = circuit.nodes.find((n) => {
      const item = getCatalogItem(n.partNumber);
      const pType = item ? resolveNodePhysics(n, item).primitiveType : n.primitiveType;
      return pType === 'eo-phase-shifter' || pType === 'waveguide';
    });
    if (wgOrEoNode) return `node:${wgOrEoNode.id}`;
  }
  if (tab === 'fdtd') {
    const opaNode = circuit.nodes.find((n) => {
      const item = getCatalogItem(n.partNumber);
      const pType = item ? resolveNodePhysics(n, item).primitiveType : n.primitiveType;
      return pType === 'opa-array';
    });
    if (opaNode) return `node:${opaNode.id}`;
  }
  return 'tfln-global';
}

type FdeViewMode = 'te0' | 'te1' | 'rf-ex' | 'fiber' | 'index';
type FdtdDisplayMode = 'ez' | 'intensity';
type FdtdEngineMode = 'webgpu-3d' | 'cpu-2d';
type FdtdNtffViewMode = '1d' | '2d' | 'spectrum';

interface RoiDraftNorm {
  cx: number;
  cy: number;
  w: number;
  h: number;
}

function readNodeNumericParam(
  node: CircuitNode,
  keys: string[],
  fallback: number,
): number {
  const item = getCatalogItem(node.partNumber);
  const sources = [node.params, node.physics, item?.defaultParams];
  for (const src of sources) {
    if (!src) continue;
    for (const k of keys) {
      const v = src[k];
      if (typeof v === 'number' && Number.isFinite(v)) return v;
    }
  }
  return fallback;
}

const FDTD_STRUCTURE_OPTIONS: Array<{ value: FdtdLabStructure; label: string; group: string }> = [
  { value: 'bilevel-endfire-facet', label: 'End-Fire (+X) Bi-Level Cleaved Facet', group: '3D Photonic Structures' },
  { value: 'surface-grating-emitter', label: 'Upward Surface-Grating (+Y) Emitter', group: '3D Photonic Structures' },
  { value: 'vertical-interlayer-coupler', label: '3D Vertical Interlayer Coupler / Taper', group: '3D Photonic Structures' },
  { value: 'fresnel-slab-benchmark', label: 'Fresnel Slab Benchmark (Analytical Validation)', group: 'Benchmarks' },
  { value: 'nano-antenna-emitter', label: '1.2 µm Nano-Antenna Emitter', group: 'Standard Emitters & PICs' },
  { value: 'emitter-unit-cell-3x', label: '3× Unit Cell Mutual Coupling (2.0 µm)', group: 'Standard Emitters & PICs' },
  { value: 'edge-coupler', label: 'Fiber-to-Chip Edge Coupler', group: 'Standard Emitters & PICs' },
];

function mapNodeToLabConfig(
  node: CircuitNode,
): {
  tab: PhysicsLabTab;
  fdeKind?: CrossSectionKind;
  bpmDevice?: BpmDeviceKind;
  fdtdStruct?: FdtdLabStructure;
} {
  const item = getCatalogItem(node.partNumber);
  if (!item) return { tab: 'fde' };
  const resolved = resolveNodePhysics(node, item);
  if (resolved.primitiveType === 'mmi-splitter') {
    return { tab: 'bpm', bpmDevice: 'mmi-1x2' };
  }
  if (resolved.primitiveType === 'y-junction') {
    return { tab: 'bpm', bpmDevice: 'y-junction' };
  }
  if (resolved.primitiveType === 'eo-phase-shifter') {
    return { tab: 'fde', fdeKind: 'tfln-hybrid-eo' };
  }
  if (resolved.primitiveType === 'opa-array') {
    return { tab: 'fdtd', fdtdStruct: 'nano-antenna-emitter' };
  }
  if (resolved.primitiveType === 'waveguide') {
    const w = typeof resolved.physics.widthUm === 'number' ? resolved.physics.widthUm : 1.0;
    return { tab: 'fde', fdeKind: w <= 0.65 ? 'sin-buried-strip' : 'sin-upper-strip' };
  }
  if (resolved.primitiveType === 'stage-alignment' || resolved.primitiveType === 'fiber-port') {
    return { tab: 'fdtd', fdtdStruct: 'edge-coupler' };
  }
  return { tab: 'circuit' };
}

function bipolarColor(v: number): [number, number, number] {
  // v in [-1, 1] -> deep cyan (-) -> obsidian dark (0) -> vibrant magenta/amber (+)
  const c = Math.max(-1, Math.min(1, v));
  if (c >= 0) {
    const t = Math.pow(c, 0.72);
    return [
      Math.round(12 + 243 * t),
      Math.round(18 + 72 * t + 110 * t * t),
      Math.round(30 + 98 * t * (1 - 0.5 * t)),
    ];
  }
  const t = Math.pow(-c, 0.72);
  return [
    Math.round(12 + 28 * t),
    Math.round(18 + 188 * t),
    Math.round(30 + 225 * t),
  ];
}

export function PhysicsLabWorkspace({
  initialTab = 'fde',
  focusNode,
  focusConnectionId,
  params,
  telemetry,
  activeCircuit,
  solverResult,
  onUpdateParams,
  onUpdateCircuitNode,
  onLoadPreset,
  onOpenDesigner,
  onPlaceFdtdBoxIn3D,
  onOpenPreSimStudio,
}: PhysicsLabWorkspaceProps) {
  const [activeTab, setActiveTab] = useState<PhysicsLabTab>(initialTab);
  useEffect(() => {
    setActiveTab(initialTab);
  }, [initialTab]);
  const [fdeFitPreset, setFdeFitPreset] = useState<string>('whole');
  const [fdtdFitPreset, setFdtdFitPreset] = useState<FdtdFitPreset>(
    () => params.fdtdBox3D?.fitPreset ?? 'full-chip',
  );
  const [statusNotice, setStatusNotice] = useState<string | null>(null);
  const [regVersion, setRegVersion] = useState<number>(() => getCompactRegistryVersion());
  const [matLibVersion, setMatLibVersion] = useState<number>(() => getMaterialLibraryVersion());

  useEffect(() => {
    return subscribeCompactModelRegistry(() => {
      setRegVersion(getCompactRegistryVersion());
    });
  }, []);

  useEffect(() => {
    return subscribeMaterialLibrary(() => {
      setMatLibVersion(getMaterialLibraryVersion());
    });
  }, []);

  const activeMaterialStack = useMemo(
    () => params.chipMaterialStack ?? createDefaultChipMaterialStack('sin-tfln-hybrid'),
    [params.chipMaterialStack],
  );

  const activeStackSummary = useMemo(() => {
    void matLibVersion;
    const wl = params.wavelengthNm;
    const pol = activeMaterialStack.polarization;
    const coreSpec = getMaterialById(activeMaterialStack.core.materialId);
    const coreIdx = evaluateLayerIndex(activeMaterialStack.core, wl);
    const coreText = coreIdx.isBirefringent && coreIdx.no && coreIdx.ne
      ? `${coreSpec?.shortLabel ?? activeMaterialStack.core.materialId} (n_o=${coreIdx.no.toFixed(3)}, n_e=${coreIdx.ne.toFixed(3)})`
      : `${coreSpec?.shortLabel ?? activeMaterialStack.core.materialId} (n=${evaluateLayerScalarForPolarization(activeMaterialStack.core, wl, pol).toFixed(3)})`;

    const eoSpec = getMaterialById(activeMaterialStack.eoFilm.materialId);
    const hasEo =
      activeMaterialStack.eoFilm.materialId !== activeMaterialStack.box.materialId &&
      activeMaterialStack.eoFilm.materialId !== 'air' &&
      (activeMaterialStack.eoFilm.thicknessUm ?? 0.3) > 0.01;
    let eoText = '';
    if (hasEo) {
      const eoIdx = evaluateLayerIndex(activeMaterialStack.eoFilm, wl);
      const cutPrefix = activeMaterialStack.eoFilm.crystalCut
        ? `${activeMaterialStack.eoFilm.crystalCut.toUpperCase()} `
        : '';
      eoText =
        eoIdx.isBirefringent && eoIdx.no && eoIdx.ne
          ? ` / ${cutPrefix}${eoSpec?.shortLabel ?? activeMaterialStack.eoFilm.materialId} (n_o=${eoIdx.no.toFixed(3)}, n_e=${eoIdx.ne.toFixed(3)})`
          : ` / ${eoSpec?.shortLabel ?? activeMaterialStack.eoFilm.materialId} (n=${eoIdx.nz.toFixed(3)})`;
    }
    const polText = pol === 'dual' ? 'TE+TM' : pol;
    return `Stack: ${coreText}${eoText} · ${polText}`;
  }, [activeMaterialStack, params.wavelengthNm, matLibVersion]);

  const flashNotice = useCallback((msg: string) => {
    setStatusNotice(msg);
    window.setTimeout(() => {
      setStatusNotice((cur) => (cur === msg ? null : cur));
    }, 3200);
  }, []);

  // ── 1. FDE Mode + Electrostatic State ─────────────────────────────────────
  const [fdeConfig, setFdeConfig] = useState<FdeCrossSectionConfig>(() => ({
    ...createDefaultFdeConfig('tfln-hybrid-eo'),
    wavelengthNm: params.wavelengthNm,
  }));
  const [fdeView, setFdeView] = useState<FdeViewMode>('te0');
  const [fdeRoiEnabled, setFdeRoiEnabled] = useState(false);
  const [fdeRoiDraft, setFdeRoiDraft] = useState<RoiDraftNorm>({
    cx: 0.5,
    cy: 0.5,
    w: 0.48,
    h: 0.48,
  });
  const fdeRoiWrapRef = useRef<HTMLDivElement | null>(null);
  const fdeRoiDragRef = useRef<{
    mode: 'move' | 'resize';
    startX: number;
    startY: number;
    orig: RoiDraftNorm;
  } | null>(null);

  const [fdtdRoiEnabled, setFdtdRoiEnabled] = useState(false);
  const [fdtdRoiDraft, setFdtdRoiDraft] = useState<RoiDraftNorm>({
    cx: 0.5,
    cy: 0.5,
    w: 0.48,
    h: 0.48,
  });
  const fdtdRoiWrapRef = useRef<HTMLDivElement | null>(null);
  const fdtdRoiDragRef = useRef<{
    mode: 'move' | 'resize';
    startX: number;
    startY: number;
    orig: RoiDraftNorm;
  } | null>(null);

  const fdeSolution = useMemo(() => {
    void matLibVersion;
    return solveFdeCrossSection({
      ...fdeConfig,
      materialStack: activeMaterialStack,
    });
  }, [fdeConfig, activeMaterialStack, matLibVersion]);

  // Publish live 2D FDE cross-section mode to 3D chip facet overlay
  useEffect(() => {
    const m0 = fdeSolution.modes[0];
    if (!m0) return;
    publishFieldOverlay({
      id: `lab-fde-${fdeConfig.kind}`,
      source: 'fde-mode',
      targetSurface: 'waveguide-cross-section',
      width: fdeSolution.nx,
      height: fdeSolution.ny,
      intensity: m0.intensity,
      signedFieldOrPhase: m0.field,
      wavelengthNm: fdeConfig.wavelengthNm,
      nEff: m0.nEff,
      polarization: activeMaterialStack.polarization,
      timestamp: Date.now(),
    });
  }, [fdeSolution, fdeConfig.kind, fdeConfig.wavelengthNm, activeMaterialStack.polarization]);

  // ── 2. BPM MMI / Y-Branch State ───────────────────────────────────────────
  const [bpmConfig, setBpmConfig] = useState<BpmConfig>(() => {
    const base = createDefaultBpmConfig('mmi-1x2');
    const initStack = params.chipMaterialStack ?? createDefaultChipMaterialStack('sin-tfln-hybrid');
    const nCoreInit = evaluateLayerScalarForPolarization(initStack.core, params.wavelengthNm, initStack.polarization);
    const nCladInit = evaluateLayerScalarForPolarization(initStack.box, params.wavelengthNm, initStack.polarization);
    return {
      ...base,
      wavelengthNm: params.wavelengthNm,
      nCore: Number(Math.min(3.6, Math.max(1.4, nCoreInit)).toFixed(3)),
      nClad: Number(Math.min(2.2, Math.max(1.0, nCladInit)).toFixed(3)),
    };
  });

  // Auto-sync BPM core/cladding indices when 3D Chip Material Stack changes
  useEffect(() => {
    void matLibVersion;
    const nCoreStack = evaluateLayerScalarForPolarization(
      activeMaterialStack.core,
      bpmConfig.wavelengthNm,
      activeMaterialStack.polarization,
    );
    const nCladStack = evaluateLayerScalarForPolarization(
      activeMaterialStack.box,
      bpmConfig.wavelengthNm,
      activeMaterialStack.polarization,
    );
    setBpmConfig((prev) => ({
      ...prev,
      nCore: Number(Math.min(3.6, Math.max(1.4, nCoreStack)).toFixed(3)),
      nClad: Number(Math.min(2.2, Math.max(1.0, nCladStack)).toFixed(3)),
    }));
  }, [activeMaterialStack, matLibVersion]); // eslint-disable-line react-hooks/exhaustive-deps

  const bpmSolution = useMemo(() => solveBpmDevice(bpmConfig), [bpmConfig]);

  // Publish live 2.5D BPM MMI field & phase to 3D chip MMI-tree overlay
  useEffect(() => {
    publishFieldOverlay({
      id: `lab-bpm-${bpmConfig.device}`,
      source: 'bpm-mmi',
      targetSurface: 'mmi-tree',
      width: bpmSolution.nx,
      height: bpmSolution.nz,
      intensity: bpmSolution.intensityMap,
      signedFieldOrPhase: bpmSolution.phaseMap,
      wavelengthNm: bpmConfig.wavelengthNm,
      nEff: bpmConfig.nCore,
      polarization: activeMaterialStack.polarization,
      timestamp: Date.now(),
    });
  }, [bpmSolution, bpmConfig.device, bpmConfig.wavelengthNm, bpmConfig.nCore, activeMaterialStack.polarization]);

  // ── 3. 3D WebGPU WGSL FDTD + CPU 2D Fallback State ────────────────────────
  const [fdtdConfig, setFdtdConfig] = useState<FdtdLabConfig>(() => ({
    ...createDefaultFdtdLabConfig('bilevel-endfire-facet'),
    wavelengthNm: params.wavelengthNm,
    emitterWidthUm: params.tflnConfig.emitterWidthUm,
    pitchUm: params.emitterPitchUm,
  }));
  const [fdtdGrid, setFdtdGrid] = useState<Fdtd3dGridSpec>({
    nx: 128,
    ny: 96,
    nz: 64,
    dxUm: 0.06,
    dyUm: 0.06,
    dzUm: 0.06,
    pmlCells: 12,
  });
  const [vramThresholdMb, setVramThresholdMb] = useState<number>(DEFAULT_VRAM_CONFIRM_THRESHOLD_MB);
  const [webgpuCtx, setWebgpuCtx] = useState<WebGpuFdtdContextInfo | null>(null);
  const [fdtdEngine, setFdtdEngine] = useState<FdtdEngineMode>('cpu-2d');
  const [fdtdDisplay, setFdtdDisplay] = useState<FdtdDisplayMode>('ez');
  const [fdtdSliceAxis, setFdtdSliceAxis] = useState<FdtdSliceAxis>('xy');
  const [fdtdSliceFrac, setFdtdSliceFrac] = useState<number>(0.5);
  const [fdtdNtffView, setFdtdNtffView] = useState<FdtdNtffViewMode>('1d');
  const [selectedFreqBin, setSelectedFreqBin] = useState<number>(6);
  const [spectrumUnits, setSpectrumUnits] = useState<'pct' | 'db'>('pct');
  const [fdtdPlaying, setFdtdPlaying] = useState(true);
  const [fdtdTargetSteps, setFdtdTargetSteps] = useState<number>(1200);
  const [fdtdRunHud, setFdtdRunHud] = useState<{
    step: number;
    target: number;
    etaText: string;
    status: 'running' | 'paused' | 'completed' | 'cancelled';
  }>({
    step: 360,
    target: 1200,
    etaText: '~3.5 s left',
    status: 'running',
  });
  const [fdtdNtff, setFdtdNtff] = useState<FdtdNtffResult | null>(null);
  const [confirmModalOpen, setConfirmModalOpen] = useState(false);
  const [storeModalOpen, setStoreModalOpen] = useState(false);
  const [gpuRecoveryBanner, setGpuRecoveryBanner] = useState<string | null>(null);
  const [gpuRunRevision, setGpuRunRevision] = useState(0);
  const [activeCustomEmScene, setActiveCustomEmScene] = useState<EmSceneObject[] | null>(null);
  const [fdtdConvergence, setFdtdConvergence] = useState<FdtdConvergenceSample[]>([]);
  const [liveSliceFrame, setLiveSliceFrame] = useState<Fdtd3dSliceFrame | null>(null);
  const [sliceHistory, setSliceHistory] = useState<Fdtd3dSliceFrame[]>([]);
  const [sliceScrubIdx, setSliceScrubIdx] = useState<number | null>(null);
  const [exportingGif, setExportingGif] = useState(false);

  const fdtdSolverRef = useRef<CalibratedFdtdSolver | null>(null);
  const webgpuSolverRef = useRef<WebGpuFdtd3dSolver | null>(null);
  const gpuBusyRef = useRef(false);
  const fdtdTargetStepsRef = useRef<number>(1200);
  fdtdTargetStepsRef.current = fdtdTargetSteps;
  const sliceConfigRef = useRef<{ axis: FdtdSliceAxis; sliceIndex: number; mode: 'ez' | 'intensity' }>({
    axis: fdtdSliceAxis,
    sliceIndex: 0,
    mode: fdtdDisplay,
  });
  const fdtdNtffRef = useRef<FdtdNtffResult | null>(fdtdNtff);
  fdtdNtffRef.current = fdtdNtff;
  const fdtdCancelledRef = useRef<boolean>(false);
  const lastFdtdOverlayPublishRef = useRef<number>(0);
  const fdtdCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const ntffCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Initialize WebGPU adapter/device with explicit high-limit request + device.lost listener
  useEffect(() => {
    let cancelled = false;
    let activeCtx: WebGpuFdtdContextInfo | null = null;
    let unsubLost: (() => void) | null = null;

    void requestWebGpuFdtdContext().then((ctx) => {
      if (cancelled) {
        ctx.destroyDevice();
        return;
      }
      activeCtx = ctx;
      setWebgpuCtx(ctx);
      if (ctx.available) {
        setFdtdEngine('webgpu-3d');
      }
      unsubLost = ctx.onDeviceLost((msg) => {
        if (cancelled) return;
        webgpuSolverRef.current?.dispose();
        webgpuSolverRef.current = null;
        setGpuRecoveryBanner(msg);
        setFdtdEngine('cpu-2d');
      });
    });

    return () => {
      cancelled = true;
      unsubLost?.();
      webgpuSolverRef.current?.dispose();
      webgpuSolverRef.current = null;
      activeCtx?.destroyDevice();
    };
  }, []);

  const activeGpuLimits = webgpuCtx?.limits ?? DEFAULT_FDTD_GPU_LIMITS;
  const effectiveMetalMode = useMemo(() => resolveEffectiveMetalMode(fdtdConfig), [fdtdConfig]);
  const isBroadbandPulse = (fdtdConfig.sourceMode ?? 'cw') === 'broadband-pulse';
  const activeFreqCount = isBroadbandPulse ? (fdtdConfig.broadbandFreqCount ?? 13) : 1;
  const clampedFreqBin = Math.max(0, Math.min(Math.max(0, activeFreqCount - 1), selectedFreqBin));
  const dftMonitorCount =
    fdtdConfig.structure === 'surface-grating-emitter'
      ? 4
      : 3;

  const fdtdMemoryEstimate = useMemo(
    () =>
      estimateFdtd3dMemory(
        {
          nx: fdtdGrid.nx,
          ny: fdtdGrid.ny,
          nz: fdtdGrid.nz,
          pmlCells: fdtdGrid.pmlCells,
          dftMonitorCount,
          freqCount: activeFreqCount,
          hasDispersiveMetal: effectiveMetalMode !== 'none',
          targetSteps: isBroadbandPulse ? 750 : 1000,
          confirmThresholdMb: vramThresholdMb,
        },
        activeGpuLimits,
      ),
    [
      fdtdGrid,
      dftMonitorCount,
      activeFreqCount,
      effectiveMetalMode,
      isBroadbandPulse,
      vramThresholdMb,
      activeGpuLimits,
    ],
  );

  const safePresetDims = useMemo(
    () =>
      autoDownscaleToSafeVram(
        fdtdGrid.nx,
        fdtdGrid.ny,
        fdtdGrid.nz,
        fdtdGrid.pmlCells,
        dftMonitorCount,
        vramThresholdMb,
        activeGpuLimits,
        activeFreqCount,
        effectiveMetalMode !== 'none',
      ),
    [
      fdtdGrid.nx,
      fdtdGrid.ny,
      fdtdGrid.nz,
      fdtdGrid.pmlCells,
      dftMonitorCount,
      vramThresholdMb,
      activeGpuLimits,
      activeFreqCount,
      effectiveMetalMode,
    ],
  );

  const courant3d = useMemo(
    () => compute3dCourantStep(fdtdGrid.dxUm, fdtdGrid.dyUm, fdtdGrid.dzUm),
    [fdtdGrid.dxUm, fdtdGrid.dyUm, fdtdGrid.dzUm],
  );

  const inspectedWavelengthNm =
    isBroadbandPulse && fdtdNtff?.broadbandSpectrum?.wavelengthsNm[clampedFreqBin]
      ? fdtdNtff.broadbandSpectrum.wavelengthsNm[clampedFreqBin]
      : fdtdConfig.wavelengthNm;

  const sellmeierAtLambda = useMemo(
    () => sellmeierMaterials(inspectedWavelengthNm),
    [inspectedWavelengthNm],
  );

  const tinOpticsAtLambda = useMemo(
    () => evaluateDrudeLorentz(DISPERSIVE_METALS.tin, inspectedWavelengthNm),
    [inspectedWavelengthNm],
  );

  const auOpticsAtLambda = useMemo(
    () => evaluateDrudeLorentz(DISPERSIVE_METALS.au, inspectedWavelengthNm),
    [inspectedWavelengthNm],
  );

  const maxSliceIndex = useMemo(() => {
    if (fdtdSliceAxis === 'xy') return Math.max(0, fdtdGrid.nz - 1);
    if (fdtdSliceAxis === 'xz') return Math.max(0, fdtdGrid.ny - 1);
    return Math.max(0, fdtdGrid.nx - 1);
  }, [fdtdSliceAxis, fdtdGrid.nx, fdtdGrid.ny, fdtdGrid.nz]);

  const activeSliceIndex = Math.round(fdtdSliceFrac * maxSliceIndex);

  // Lightweight 3D dielectric preview for XZ / YZ slices when in CPU 2D fallback mode
  const fallback3dGeomPreview = useMemo(() => {
    if (activeTab !== 'fdtd' || fdtdEngine === 'webgpu-3d' || fdtdSliceAxis === 'xy') return null;
    const previewGrid: Fdtd3dGridSpec = {
      nx: 96,
      ny: 72,
      nz: 64,
      dxUm: fdtdGrid.dxUm,
      dyUm: fdtdGrid.dyUm,
      dzUm: fdtdGrid.dzUm,
      pmlCells: 8,
    };
    return buildFdtd3dGeometry(fdtdConfig, previewGrid, activeMaterialStack);
  }, [activeTab, fdtdEngine, fdtdSliceAxis, fdtdConfig, fdtdGrid.dxUm, fdtdGrid.dyUm, fdtdGrid.dzUm, activeMaterialStack]);

  // ── Target Component / Interface Selector State ───────────────────────────
  const linkTargetOptions = useMemo<LabTargetOption[]>(() => {
    const nodeById = new Map(activeCircuit.nodes.map((n) => [n.id, n]));
    const connOptions: LabTargetOption[] = [];

    // Sort fiber connections first so Fiber -> Chip links are immediately visible
    const sortedConns = [...activeCircuit.connections].sort((a, b) => {
      const aFiber = a.medium.startsWith('fiber-') ? 0 : 1;
      const bFiber = b.medium.startsWith('fiber-') ? 0 : 1;
      return aFiber - bFiber;
    });

    for (const conn of sortedConns) {
      const fromNode = nodeById.get(conn.fromNodeId);
      const toNode = nodeById.get(conn.toNodeId);
      const fromLabel = fromNode?.label ?? fromNode?.partNumber ?? conn.fromNodeId;
      const toLabel = toNode?.label ?? toNode?.partNumber ?? conn.toNodeId;
      const medLabel = formatMediumLabel(conn.medium);
      const isFiber = conn.medium.startsWith('fiber-');
      connOptions.push({
        id: `conn:${conn.id}:end`,
        label: `Link: ${fromLabel} → ${toLabel} (${medLabel}) · Entry`,
        shortLabel: `${fromLabel} → ${toLabel} (Entry)`,
        group: 'connections',
        isFiberToChip: isFiber,
        target: { kind: 'conn', connectionId: conn.id, end: 'end' },
      });
      connOptions.push({
        id: `conn:${conn.id}:start`,
        label: `Link: ${fromLabel} → ${toLabel} (${medLabel}) · Exit`,
        shortLabel: `${fromLabel} → ${toLabel} (Exit)`,
        group: 'connections',
        isFiberToChip: isFiber,
        target: { kind: 'conn', connectionId: conn.id, end: 'start' },
      });
    }

    const nodeOptions: LabTargetOption[] = activeCircuit.nodes.map((node) => ({
      id: `node:${node.id}`,
      label: `${node.label ?? node.id} (${node.partNumber})`,
      shortLabel: node.label ?? node.partNumber,
      group: 'nodes',
      target: { kind: 'node', nodeId: node.id },
    }));

    const globalOptions: LabTargetOption[] = [
      {
        id: 'tfln-global',
        label: 'Global TFLN 4×4 OPA Calibration',
        shortLabel: 'TFLN 4×4 OPA (Global)',
        group: 'global',
        target: { kind: 'tfln-global' },
      },
    ];

    return [...connOptions, ...nodeOptions, ...globalOptions];
  }, [activeCircuit]);

  const userPinnedTargetRef = useRef(false);
  const [selectedTargetId, setSelectedTargetId] = useState<string>(() => {
    if (focusConnectionId) return `conn:${focusConnectionId}:end`;
    if (focusNode) return `node:${focusNode.id}`;
    return pickDefaultTargetId(activeCircuit, initialTab, fdtdConfig.structure);
  });

  // Sync incoming focusConnectionId
  useEffect(() => {
    if (!focusConnectionId) return;
    const exists = activeCircuit.connections.some((c) => c.id === focusConnectionId);
    if (exists) {
      userPinnedTargetRef.current = false;
      setSelectedTargetId(`conn:${focusConnectionId}:end`);
    }
  }, [focusConnectionId, activeCircuit.connections]);

  // Smart auto-selection when FDTD structure is edge-coupler / grating-coupler (unless user pinned)
  useEffect(() => {
    if (userPinnedTargetRef.current) return;
    if (
      activeTab === 'fdtd' &&
      fdtdConfig.structure === 'edge-coupler'
    ) {
      const fiberTarget = pickBestFiberConnectionTargetId(activeCircuit);
      if (fiberTarget) {
        setSelectedTargetId(fiberTarget);
      }
    }
  }, [activeTab, fdtdConfig.structure, activeCircuit]);

  // Keep selectedTargetId valid if activeCircuit changes
  useEffect(() => {
    const valid = linkTargetOptions.some((opt) => opt.id === selectedTargetId);
    if (!valid) {
      userPinnedTargetRef.current = false;
      setSelectedTargetId(pickDefaultTargetId(activeCircuit, activeTab, fdtdConfig.structure));
    }
  }, [linkTargetOptions, selectedTargetId, activeCircuit, activeTab, fdtdConfig.structure]);

  const selectedTarget = useMemo(() => parseLabTargetId(selectedTargetId), [selectedTargetId]);
  const selectedTargetOption = useMemo(
    () => linkTargetOptions.find((o) => o.id === selectedTargetId) ?? linkTargetOptions[linkTargetOptions.length - 1],
    [linkTargetOptions, selectedTargetId],
  );

  const selectedTargetBoundModel = useMemo<CanonicalCompactModel | null>(() => {
    void regVersion;
    if (selectedTarget.kind === 'node') {
      const id = getNodeBoundModelId(selectedTarget.nodeId);
      return id ? (getCompactModelById(id) ?? null) : null;
    }
    if (selectedTarget.kind === 'conn') {
      const id = getTransitionBoundModelId(selectedTarget.connectionId, selectedTarget.end);
      return id ? (getCompactModelById(id) ?? null) : null;
    }
    // tfln-global: inspect the relevant TFLN role for the active tab
    if (activeTab === 'fde') {
      const role: Exclude<TflnBindingRole, 'none'> =
        fdeConfig.kind === 'tfln-hybrid-eo'
          ? 'tfln-eo'
          : fdeConfig.kind === 'sin-buried-strip'
            ? 'buried-wg'
            : 'upper-wg';
      return getTflnRoleBoundModel(role) ?? null;
    }
    if (activeTab === 'bpm') {
      return getTflnRoleBoundModel('mmi-1x2') ?? null;
    }
    return getTflnRoleBoundModel('emitter-farfield') ?? null;
  }, [selectedTarget, regVersion, activeTab, fdeConfig.kind]);

  // Sync incoming focusNode from 2D Designer
  useEffect(() => {
    if (!focusNode) return;
    userPinnedTargetRef.current = false;
    setSelectedTargetId(`node:${focusNode.id}`);
    const mapped = mapNodeToLabConfig(focusNode);
    setActiveTab(mapped.tab);
    const item = getCatalogItem(focusNode.partNumber);
    const ph = item ? resolveNodePhysics(focusNode, item).physics : {};
    if (mapped.fdeKind) {
      setFdeConfig((prev) => ({
        ...createDefaultFdeConfig(mapped.fdeKind!),
        wavelengthNm: params.wavelengthNm,
        coreWidthUm:
          typeof ph.widthUm === 'number'
            ? Math.min(2.2, Math.max(0.35, ph.widthUm))
            : createDefaultFdeConfig(mapped.fdeKind!).coreWidthUm,
        eoLengthMm:
          typeof ph.lengthMm === 'number'
            ? Math.min(8.0, Math.max(0.8, ph.lengthMm))
            : prev.eoLengthMm,
        electrodeGapUm:
          typeof ph.electrodeGapUm === 'number'
            ? Math.min(12.0, Math.max(3.5, ph.electrodeGapUm))
            : prev.electrodeGapUm,
      }));
    }
    if (mapped.bpmDevice) {
      setBpmConfig((prev) => ({
        ...createDefaultBpmConfig(mapped.bpmDevice!),
        wavelengthNm: params.wavelengthNm,
        mmiWidthUm: typeof ph.mmiWidthUm === 'number' ? ph.mmiWidthUm : prev.mmiWidthUm,
        mmiLengthUm: typeof ph.mmiLengthUm === 'number' ? ph.mmiLengthUm : prev.mmiLengthUm,
        branchLengthUm: typeof ph.branchLengthUm === 'number' ? ph.branchLengthUm : prev.branchLengthUm,
        gapOrBluntUm: typeof ph.bluntGapUm === 'number' ? ph.bluntGapUm : prev.gapOrBluntUm,
      }));
    }
    if (mapped.fdtdStruct) {
      setFdtdConfig((prev) => ({
        ...createDefaultFdtdLabConfig(mapped.fdtdStruct!),
        wavelengthNm: params.wavelengthNm,
        emitterWidthUm:
          typeof ph.widthUm === 'number' && ph.widthUm <= 2.4
            ? ph.widthUm
            : params.tflnConfig.emitterWidthUm,
        pitchUm:
          typeof ph.emitterPitchUm === 'number' ? ph.emitterPitchUm : params.emitterPitchUm,
      }));
    }
  }, [focusNode, params.wavelengthNm, params.tflnConfig.emitterWidthUm, params.emitterPitchUm]);

  // ── 4. Circuit C-Band Spectrum Sweep ──────────────────────────────────────
  const circuitSweep = useMemo(() => {
    if (activeTab !== 'circuit') return null;
    const t0 = performance.now();
    const res = solveSpectrumSweep(activeCircuit, params, 1520, 1580, 73);
    const dt = performance.now() - t0;
    taskManager.recordCompletedBurst({
      id: 'solver-circuit-sweep',
      name: 'Circuit S-Matrix C-Band Sweep',
      detail: `${activeCircuit.nodes.length} nodes · 73 λ bins (1520–1580 nm)`,
      engine: 'Transfer Matrix',
      elapsedMs: Math.max(1, dt),
    });
    return res;
  }, [activeTab, activeCircuit, params]);

  // ── Canvas Renderers ──────────────────────────────────────────────────────
  const fdeCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bpmFieldCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const bpmSweepCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const circuitSweepCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // Draw FDE 2D Field Canvas
  useEffect(() => {
    if (activeTab !== 'fde') return;
    const canvas = fdeCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const padL = 44;
    const padR = 16;
    const padT = 18;
    const padB = 34;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;

    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, W, H);

    const { nx, ny, xMinUm, xMaxUm, yMinUm, yMaxUm, modes, electrostatic, fiberOverlap, nMap, regions } = fdeSolution;
    const mode0 = modes[0];
    const mode1 = modes[1];

    const img = ctx.createImageData(plotW, plotH);
    const data = img.data;
    const rgb: [number, number, number] = [0, 0, 0];

    let maxEx = 1e-6;
    if (fdeView === 'rf-ex' && electrostatic) {
      for (let i = 0; i < electrostatic.exFieldVPerUm.length; i += 1) {
        const a = Math.abs(electrostatic.exFieldVPerUm[i]);
        if (a > maxEx) maxEx = a;
      }
    }

    for (let py = 0; py < plotH; py += 1) {
      // y increases upwards
      const fy = (1 - (py + 0.5) / plotH) * (ny - 1);
      const iy = Math.max(0, Math.min(ny - 1, Math.round(fy)));
      for (let px = 0; px < plotW; px += 1) {
        const fx = ((px + 0.5) / plotW) * (nx - 1);
        const ix = Math.max(0, Math.min(nx - 1, Math.round(fx)));
        const idx = iy * nx + ix;
        const p = (py * plotW + px) * 4;

        if (fdeView === 'index') {
          const nNorm = Math.max(0, Math.min(1, (nMap[idx] - 1.0) / 2.5));
          sampleColormapRgb(nNorm, 'ir-phosphor', -0.4, rgb);
          data[p] = Math.round(rgb[0] * 255);
          data[p + 1] = Math.round(rgb[1] * 255);
          data[p + 2] = Math.round(rgb[2] * 255);
          data[p + 3] = 255;
        } else if (fdeView === 'rf-ex' && electrostatic) {
          const val = electrostatic.exFieldVPerUm[idx] / maxEx;
          const [r, g, b] = bipolarColor(val);
          data[p] = r;
          data[p + 1] = g;
          data[p + 2] = b;
          data[p + 3] = 255;
        } else if (fdeView === 'fiber') {
          const fVal = Math.pow(Math.max(0, fiberOverlap.fiberIntensity[idx]), 0.55);
          const mVal = mode0 ? Math.pow(Math.max(0, mode0.intensity[idx]), 0.55) : 0;
          // Fiber in cool cyan, WG mode in magenta/gold -> overlapping white
          data[p] = Math.min(255, Math.round(10 + 240 * mVal + 30 * fVal));
          data[p + 1] = Math.min(255, Math.round(14 + 90 * mVal + 195 * fVal));
          data[p + 2] = Math.min(255, Math.round(24 + 130 * mVal + 230 * fVal));
          data[p + 3] = 255;
        } else {
          const srcMode = fdeView === 'te1' && mode1 ? mode1 : mode0;
          const val = srcMode ? Math.pow(Math.max(0, srcMode.intensity[idx]), 0.5) : 0;
          sampleColormapRgb(val, 'ir-phosphor', 0, rgb);
          // Blend subtle 3D-matched physical chip material backdrop underneath low-field regions
          const nHere = nMap[idx];
          let bgR = 7;
          let bgG = 11;
          let bgB = 20;
          if (nHere > 3.0) {
            // Silicon handle (terracotta)
            bgR = 96;
            bgG = 52;
            bgB = 38;
          } else if (nHere > 2.08) {
            // TFLN EO film (pale gold)
            bgR = 118;
            bgG = 98;
            bgB = 56;
          } else if (nHere > 1.72) {
            // Waveguide core (lavender-violet)
            bgR = 82;
            bgG = 72;
            bgB = 132;
          } else if (nHere > 1.25) {
            // BOX / SiO2 cladding (dark slate)
            bgR = 28;
            bgG = 38;
            bgB = 56;
          }
          const mix = Math.min(1, val * 1.15);
          data[p] = Math.round(bgR * (1 - mix) + rgb[0] * 255 * mix);
          data[p + 1] = Math.round(bgG * (1 - mix) + rgb[1] * 255 * mix);
          data[p + 2] = Math.round(bgB * (1 - mix) + rgb[2] * 255 * mix);
          data[p + 3] = 255;
        }
      }
    }
    ctx.putImageData(img, padL, padT);

    // Draw 3D-matched multi-layer physical chip regions & outlines
    const toX = (xUm: number) => padL + ((xUm - xMinUm) / (xMaxUm - xMinUm)) * plotW;
    const toY = (yUm: number) => padT + (1 - (yUm - yMinUm) / (yMaxUm - yMinUm)) * plotH;

    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    for (const reg of regions) {
      const rx0 = toX(reg.x0Um);
      const rx1 = toX(reg.x1Um);
      const ry0 = toY(reg.y1Um);
      const ry1 = toY(reg.y0Um);
      const isMetal = /au|tin|gsg|electrode|metal/i.test(reg.label);
      ctx.save();
      ctx.globalAlpha = isMetal ? 0.32 : 0.12;
      ctx.fillStyle = reg.color;
      ctx.fillRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
      ctx.restore();

      ctx.strokeStyle = reg.color;
      ctx.lineWidth = isMetal ? 1.8 : 1.4;
      ctx.strokeRect(rx0, ry0, rx1 - rx0, ry1 - ry0);
      ctx.fillStyle = reg.color;
      ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
      ctx.fillText(reg.label, Math.max(padL + 4, rx0 + 4), Math.max(padT + 12, ry0 + 12));
    }
    ctx.restore();

    // Axes & border
    ctx.strokeStyle = 'rgba(148,163,184,0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(padL, padT, plotW, plotH);

    ctx.fillStyle = '#94a3b8';
    ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
    ctx.textAlign = 'center';
    for (let t = 0; t <= 4; t += 1) {
      const xUm = xMinUm + (t / 4) * (xMaxUm - xMinUm);
      const px = padL + (t / 4) * plotW;
      ctx.fillText(`${xUm.toFixed(1)}`, px, H - 18);
    }
    ctx.fillText('x (µm)', padL + plotW / 2, H - 5);

    ctx.textAlign = 'right';
    for (let t = 0; t <= 4; t += 1) {
      const yUm = yMinUm + (t / 4) * (yMaxUm - yMinUm);
      const py = padT + (1 - t / 4) * plotH;
      ctx.fillText(`${yUm.toFixed(1)}`, padL - 6, py + 3);
    }
  }, [activeTab, fdeSolution, fdeView]);

  // Draw BPM 2D Propagation Field + C-Band Passband Chart
  useEffect(() => {
    if (activeTab !== 'bpm') return;
    const canvas = bpmFieldCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      if (ctx) {
        const W = canvas.width;
        const H = canvas.height;
        const padL = 44;
        const padR = 16;
        const padT = 16;
        const padB = 32;
        const plotW = W - padL - padR;
        const plotH = H - padT - padB;

        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, W, H);

        const { nx, nz, xMinUm, xMaxUm, zMaxUm, intensityMap, nMap } = bpmSolution;
        const nMid = 0.5 * (bpmSolution.config.nCore + bpmSolution.config.nClad);
        const img = ctx.createImageData(plotW, plotH);
        const data = img.data;
        const rgb: [number, number, number] = [0, 0, 0];

        for (let py = 0; py < plotH; py += 1) {
          // Transverse x along vertical axis
          const ix = Math.max(0, Math.min(nx - 1, Math.round((1 - (py + 0.5) / plotH) * (nx - 1))));
          for (let px = 0; px < plotW; px += 1) {
            // Propagation z left-to-right
            const iz = Math.max(0, Math.min(nz - 1, Math.round(((px + 0.5) / plotW) * (nz - 1))));
            const idx = iz * nx + ix;
            const rawI = Math.max(0, intensityMap[idx]);
            const val = Math.min(1, Math.pow(rawI, 0.45));
            sampleColormapRgb(val, 'ir-phosphor', 0, rgb);

            // Detect dielectric waveguide edge for crisp white outline
            const inCore = nMap[idx] > nMid;
            const edgeX = ix > 0 && (nMap[iz * nx + ix - 1] > nMid) !== inCore;
            const edgeZ = iz > 0 && (nMap[(iz - 1) * nx + ix] > nMid) !== inCore;
            const p = (py * plotW + px) * 4;
            if (edgeX || edgeZ) {
              data[p] = 220;
              data[p + 1] = 238;
              data[p + 2] = 255;
              data[p + 3] = 255;
            } else {
              data[p] = Math.round(rgb[0] * 255);
              data[p + 1] = Math.round(rgb[1] * 255);
              data[p + 2] = Math.round(rgb[2] * 255);
              data[p + 3] = 255;
            }
          }
        }
        ctx.putImageData(img, padL, padT);

        ctx.strokeStyle = 'rgba(148,163,184,0.35)';
        ctx.strokeRect(padL, padT, plotW, plotH);

        ctx.fillStyle = '#94a3b8';
        ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        for (let t = 0; t <= 4; t += 1) {
          const zUm = (t / 4) * zMaxUm;
          ctx.fillText(`${zUm.toFixed(0)}`, padL + (t / 4) * plotW, H - 17);
        }
        ctx.fillText('Propagation z (µm)', padL + plotW / 2, H - 4);

        ctx.textAlign = 'right';
        for (let t = 0; t <= 4; t += 1) {
          const xUm = xMinUm + (t / 4) * (xMaxUm - xMinUm);
          ctx.fillText(`${xUm.toFixed(1)}`, padL - 6, padT + (1 - t / 4) * plotH + 3);
        }
      }
    }

    // Draw BPM C-Band Sweep Chart
    const sweepCanvas = bpmSweepCanvasRef.current;
    if (sweepCanvas) {
      const ctx = sweepCanvas.getContext('2d');
      if (ctx) {
        const W = sweepCanvas.width;
        const H = sweepCanvas.height;
        const padL = 42;
        const padR = 14;
        const padT = 18;
        const padB = 26;
        const pW = W - padL - padR;
        const pH = H - padT - padB;

        ctx.fillStyle = '#070b14';
        ctx.fillRect(0, 0, W, H);

        const sweep = bpmSolution.sweep;
        const maxEl = Math.max(2.0, ...sweep.map((s) => s.excessLossDb)) * 1.15;

        // Grid
        ctx.strokeStyle = 'rgba(148,163,184,0.14)';
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g += 1) {
          const y = padT + (g / 4) * pH;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + pW, y);
          ctx.stroke();
          ctx.fillStyle = '#64748b';
          ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
          ctx.textAlign = 'right';
          ctx.fillText(`${(((4 - g) / 4) * maxEl).toFixed(1)}`, padL - 5, y + 3);
        }

        // Excess Loss curve (cyan)
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2;
        ctx.beginPath();
        sweep.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, sweep.length - 1)) * pW;
          const y = padT + (1 - Math.min(1, pt.excessLossDb / maxEl)) * pH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // Imbalance curve (amber)
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        sweep.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, sweep.length - 1)) * pW;
          const y = padT + (1 - Math.min(1, pt.imbalanceDb / maxEl)) * pH;
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);

        // Wavelength labels
        ctx.fillStyle = '#94a3b8';
        ctx.textAlign = 'center';
        ctx.fillText('1520 nm', padL + 16, H - 8);
        ctx.fillText('1550 nm', padL + pW / 2, H - 8);
        ctx.fillText('1580 nm', padL + pW - 18, H - 8);

        // Legend
        ctx.textAlign = 'left';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('— Excess Loss (dB)', padL + 6, padT - 5);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('-- Imbalance (dB)', padL + 130, padT - 5);
      }
    }
  }, [activeTab, bpmSolution]);

  // ── FDTD Canvas Renderers (3D WebGPU Slice + CPU 2D Fallback + 1D/2D NTFF) ─
  const drawNtffCanvas = useCallback(
    (ntff: FdtdNtffResult) => {
      const nCanvas = ntffCanvasRef.current;
      if (!nCanvas) return;
      const ctx = nCanvas.getContext('2d');
      if (!ctx) return;

      const W = nCanvas.width;
      const H = nCanvas.height;
      const padL = 40;
      const padR = 14;
      const padT = 20;
      const padB = 26;
      const pW = W - padL - padR;
      const pH = H - padT - padB;

      ctx.fillStyle = '#070b14';
      ctx.fillRect(0, 0, W, H);

      if (fdtdNtffView === 'spectrum' && ntff.broadbandSpectrum) {
        const spec = ntff.broadbandSpectrum;
        const pts = spec.points;
        const nPts = pts.length;
        const isDb = spectrumUnits === 'db';
        const yMin = isDb ? -30 : 0;
        const yMax = isDb ? 0 : 100;
        const ySpan = yMax - yMin;

        const mapY = (val: number) => {
          const clamped = Math.max(yMin, Math.min(yMax, val));
          return padT + (1 - (clamped - yMin) / ySpan) * pH;
        };

        // Horizontal grid & Y ticks
        ctx.strokeStyle = 'rgba(148,163,184,0.14)';
        ctx.lineWidth = 1;
        for (let g = 0; g <= 4; g += 1) {
          const y = padT + (g / 4) * pH;
          ctx.beginPath();
          ctx.moveTo(padL, y);
          ctx.lineTo(padL + pW, y);
          ctx.stroke();
          const tickVal = yMax - (g / 4) * ySpan;
          ctx.fillStyle = '#94a3b8';
          ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
          ctx.textAlign = 'right';
          ctx.fillText(isDb ? `${tickVal.toFixed(0)}dB` : `${tickVal.toFixed(0)}%`, padL - 5, y + 3);
        }

        // Translucent cyan area under T(lambda) in linear % mode
        if (!isDb && nPts > 1) {
          ctx.fillStyle = 'rgba(56, 189, 248, 0.11)';
          ctx.beginPath();
          pts.forEach((pt, idx) => {
            const x = padL + (idx / Math.max(1, nPts - 1)) * pW;
            const y = mapY(pt.transmissionFrac * 100);
            if (idx === 0) ctx.moveTo(x, padT + pH);
            ctx.lineTo(x, y);
          });
          ctx.lineTo(padL + pW, padT + pH);
          ctx.closePath();
          ctx.fill();
        }

        // 1. Transmission T(lambda) (solid cyan)
        ctx.strokeStyle = '#38bdf8';
        ctx.lineWidth = 2.2;
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, nPts - 1)) * pW;
          const y = mapY(isDb ? pt.transmissionDb : pt.transmissionFrac * 100);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // 2. Reflection |S11(lambda)|^2 (dashed amber)
        ctx.strokeStyle = '#fbbf24';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, nPts - 1)) * pW;
          const rDb = 10 * Math.log10(Math.max(1e-4, pt.reflectionFrac));
          const y = mapY(isDb ? rDb : pt.reflectionFrac * 100);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();

        // 3. Absorption / Radiation Loss A(lambda) (dotted rose)
        ctx.strokeStyle = '#f43f5e';
        ctx.lineWidth = 1.6;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        pts.forEach((pt, idx) => {
          const x = padL + (idx / Math.max(1, nPts - 1)) * pW;
          const aDb = 10 * Math.log10(Math.max(1e-4, pt.absorptionFrac));
          const y = mapY(isDb ? aDb : pt.absorptionFrac * 100);
          if (idx === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        });
        ctx.stroke();
        ctx.setLineDash([]);

        // Inspected wavelength bin vertical cursor + markers
        const binI = Math.max(0, Math.min(nPts - 1, clampedFreqBin));
        const activePt = pts[binI];
        if (activePt) {
          const cx = padL + (binI / Math.max(1, nPts - 1)) * pW;
          ctx.strokeStyle = 'rgba(226, 232, 240, 0.5)';
          ctx.lineWidth = 1;
          ctx.setLineDash([3, 3]);
          ctx.beginPath();
          ctx.moveTo(cx, padT);
          ctx.lineTo(cx, padT + pH);
          ctx.stroke();
          ctx.setLineDash([]);

          const ty = mapY(isDb ? activePt.transmissionDb : activePt.transmissionFrac * 100);
          ctx.fillStyle = '#38bdf8';
          ctx.beginPath();
          ctx.arc(cx, ty, 3.5, 0, Math.PI * 2);
          ctx.fill();
        }

        // X-axis wavelength ticks
        const minLam = spec.wavelengthsNm[0] ?? 1520;
        const maxLam = spec.wavelengthsNm[nPts - 1] ?? 1580;
        ctx.fillStyle = '#94a3b8';
        ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        for (let t = 0; t <= 4; t += 1) {
          const lam = minLam + (t / 4) * (maxLam - minLam);
          const x = padL + (t / 4) * pW;
          ctx.fillText(`${lam.toFixed(0)} nm`, Math.max(padL + 16, Math.min(padL + pW - 18, x)), H - 8);
        }

        // Compact header legend
        ctx.textAlign = 'left';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText('— T(λ)', padL + 6, padT - 6);
        ctx.fillStyle = '#fbbf24';
        ctx.fillText('-- |S₁₁(λ)|²', padL + 62, padT - 6);
        ctx.fillStyle = '#f43f5e';
        ctx.fillText('··· Loss A(λ)', padL + 148, padT - 6);
        if (activePt) {
          ctx.fillStyle = '#e2e8f0';
          ctx.textAlign = 'right';
          ctx.fillText(
            `λ=${activePt.wavelengthNm.toFixed(1)} nm · T=${(activePt.transmissionFrac * 100).toFixed(1)}% · R=${(activePt.reflectionFrac * 100).toFixed(1)}% · A=${(activePt.absorptionFrac * 100).toFixed(1)}%`,
            padL + pW,
            padT - 6,
          );
        }
        return;
      }

      if (fdtdNtffView === '2d' && ntff.ntff2D) {
        const { azAnglesDeg, elAnglesDeg, pattern2D, beamwidthAz3dBDeg, beamwidthEl3dBDeg } =
          ntff.ntff2D;
        const nAz = azAnglesDeg.length;
        const nEl = elAnglesDeg.length;
        const img = ctx.createImageData(pW, pH);
        const data = img.data;
        const rgb: [number, number, number] = [0, 0, 0];

        for (let py = 0; py < pH; py += 1) {
          const iEl = Math.min(nEl - 1, Math.max(0, Math.round((1 - (py + 0.5) / pH) * (nEl - 1))));
          for (let px = 0; px < pW; px += 1) {
            const iAz = Math.min(nAz - 1, Math.max(0, Math.round(((px + 0.5) / pW) * (nAz - 1))));
            const v = Math.pow(Math.max(0, Math.min(1, pattern2D[iEl * nAz + iAz])), 0.52);
            sampleColormapRgb(v, 'ir-phosphor', 0, rgb);
            const p = (py * pW + px) * 4;
            data[p] = Math.round(rgb[0] * 255);
            data[p + 1] = Math.round(rgb[1] * 255);
            data[p + 2] = Math.round(rgb[2] * 255);
            data[p + 3] = 255;
          }
        }
        ctx.putImageData(img, padL, padT);

        // Crosshair at 0,0
        ctx.strokeStyle = 'rgba(226,232,240,0.28)';
        ctx.lineWidth = 1;
        ctx.strokeRect(padL, padT, pW, pH);
        ctx.beginPath();
        ctx.moveTo(padL + pW / 2, padT);
        ctx.lineTo(padL + pW / 2, padT + pH);
        ctx.moveTo(padL, padT + pH / 2);
        ctx.lineTo(padL + pW, padT + pH / 2);
        ctx.stroke();

        ctx.fillStyle = '#94a3b8';
        ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
        ctx.textAlign = 'center';
        ctx.fillText('-50°', padL + 10, H - 8);
        ctx.fillText('-25°', padL + pW * 0.25, H - 8);
        ctx.fillText('0° AZ', padL + pW * 0.5, H - 8);
        ctx.fillText('+25°', padL + pW * 0.75, H - 8);
        ctx.fillText('+50°', padL + pW - 12, H - 8);

        ctx.textAlign = 'right';
        ctx.fillText('+40°', padL - 4, padT + 6);
        ctx.fillText('0°', padL - 4, padT + pH * 0.5 + 3);
        ctx.fillText('-40°', padL - 4, padT + pH);

        ctx.textAlign = 'left';
        ctx.fillStyle = '#38bdf8';
        ctx.fillText(
          `2D Huygens NTFF |E(θ_AZ, θ_EL)|² · 3-dB BW: ${beamwidthAz3dBDeg.toFixed(0)}° AZ × ${beamwidthEl3dBDeg.toFixed(0)}° EL`,
          padL + 6,
          padT - 6,
        );
        return;
      }

      // 1D Angular Cut comparison
      ctx.strokeStyle = 'rgba(148,163,184,0.14)';
      ctx.lineWidth = 1;
      for (let g = 0; g <= 4; g += 1) {
        const y = padT + (g / 4) * pH;
        ctx.beginPath();
        ctx.moveTo(padL, y);
        ctx.lineTo(padL + pW, y);
        ctx.stroke();
      }
      ctx.beginPath();
      ctx.moveTo(padL + pW / 2, padT);
      ctx.lineTo(padL + pW / 2, padT + pH);
      ctx.stroke();

      // Analytic sinc*cos curve (amber dashed)
      ctx.strokeStyle = '#fbbf24';
      ctx.lineWidth = 1.5;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ntff.analyticSincPattern.forEach((v, idx) => {
        const x = padL + (idx / Math.max(1, ntff.anglesDeg.length - 1)) * pW;
        const y = padT + (1 - Math.max(0, Math.min(1, v))) * pH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();
      ctx.setLineDash([]);

      // FDTD NTFF curve (cyan solid)
      ctx.strokeStyle = '#38bdf8';
      ctx.lineWidth = 2.2;
      ctx.beginPath();
      ntff.fdtdPattern.forEach((v, idx) => {
        const x = padL + (idx / Math.max(1, ntff.anglesDeg.length - 1)) * pW;
        const y = padT + (1 - Math.max(0, Math.min(1, v))) * pH;
        if (idx === 0) ctx.moveTo(x, y);
        else ctx.lineTo(x, y);
      });
      ctx.stroke();

      ctx.fillStyle = '#94a3b8';
      ctx.font = '9.5px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'center';
      ctx.fillText('-60°', padL + 10, H - 8);
      ctx.fillText('-30°', padL + pW * 0.25, H - 8);
      ctx.fillText('0°', padL + pW * 0.5, H - 8);
      ctx.fillText('+30°', padL + pW * 0.75, H - 8);
      ctx.fillText('+60°', padL + pW - 12, H - 8);

      ctx.textAlign = 'right';
      ctx.fillText('1.0', padL - 5, padT + 4);
      ctx.fillText('0.5', padL - 5, padT + pH * 0.5 + 3);
      ctx.fillText('0.0', padL - 5, padT + pH + 3);

      ctx.textAlign = 'left';
      ctx.fillStyle = '#38bdf8';
      ctx.fillText(
        `— FDTD Maxwell NTFF (${ntff.solverBackend === 'webgpu-3d' ? '3D WebGPU' : '2D CPU'})`,
        padL + 6,
        padT - 6,
      );
      ctx.fillStyle = '#fbbf24';
      ctx.fillText('-- Analytic sinc·cos', padL + 225, padT - 6);
    },
    [fdtdNtffView, spectrumUnits, clampedFreqBin],
  );

  const draw3dSliceFrame = useCallback(
    (frame: Fdtd3dSliceFrame, ntff: FdtdNtffResult) => {
      const canvas = fdtdCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const W = canvas.width;
          const H = canvas.height;
          const img = ctx.createImageData(W, H);
          const data = img.data;
          const rgb: [number, number, number] = [0, 0, 0];

          let peak = 1e-4;
          for (let i = 0; i < frame.fieldData.length; i += 1) {
            const a = Math.abs(frame.fieldData[i]);
            if (a > peak) peak = a;
          }

          const fw = frame.width;
          const fh = frame.height;
          for (let py = 0; py < H; py += 1) {
            const fy = Math.min(fh - 1, Math.floor(((H - 1 - py) / H) * fh));
            for (let px = 0; px < W; px += 1) {
              const fx = Math.min(fw - 1, Math.floor((px / W) * fw));
              const idx = fy * fw + fx;
              const p = (py * W + px) * 4;
              const nHere = frame.nSlice[idx] ?? 1.0;
              const mHere = frame.metalSlice?.[idx] ?? 0;
              const isMetalEdge =
                mHere > 0 &&
                ((fx > 0 && (frame.metalSlice?.[idx - 1] ?? 0) !== mHere) ||
                  (fy > 0 && (frame.metalSlice?.[idx - fw] ?? 0) !== mHere));
              const isEdge =
                (fx > 0 && Math.abs(nHere - (frame.nSlice[idx - 1] ?? nHere)) > 0.14) ||
                (fy > 0 && Math.abs(nHere - (frame.nSlice[idx - fw] ?? nHere)) > 0.14);

              if (isMetalEdge) {
                data[p] = mHere === MAT_ID_AU ? 254 : 251;
                data[p + 1] = mHere === MAT_ID_AU ? 240 : 191;
                data[p + 2] = mHere === MAT_ID_AU ? 138 : 36;
                data[p + 3] = 255;
                continue;
              }
              if (isEdge) {
                data[p] = 226;
                data[p + 1] = 240;
                data[p + 2] = 255;
                data[p + 3] = 255;
                continue;
              }

              if (fdtdDisplay === 'ez') {
                const [r, g, b] = bipolarColor((frame.fieldData[idx] / peak) * 1.45);
                if (mHere === MAT_ID_TIN) {
                  data[p] = Math.min(255, Math.round(r * 0.45 + 152));
                  data[p + 1] = Math.min(255, Math.round(g * 0.45 + 84));
                  data[p + 2] = Math.min(255, Math.round(b * 0.45 + 18));
                  data[p + 3] = 255;
                } else if (mHere === MAT_ID_AU) {
                  data[p] = Math.min(255, Math.round(r * 0.4 + 178));
                  data[p + 1] = Math.min(255, Math.round(g * 0.4 + 142));
                  data[p + 2] = Math.min(255, Math.round(b * 0.4 + 24));
                  data[p + 3] = 255;
                } else {
                  // 3D-matched chip material tints: Si terracotta, TFLN gold, core lavender, BOX slate
                  let tr = 0;
                  let tg = 0;
                  let tb = 0;
                  if (nHere > 3.0) {
                    tr = 44;
                    tg = 22;
                    tb = 14;
                  } else if (nHere > 2.08) {
                    tr = 38;
                    tg = 30;
                    tb = 14;
                  } else if (nHere > 1.72) {
                    tr = 24;
                    tg = 20;
                    tb = 44;
                  } else if (nHere > 1.25) {
                    tr = 10;
                    tg = 14;
                    tb = 22;
                  }
                  data[p] = Math.min(255, r + tr);
                  data[p + 1] = Math.min(255, g + tg);
                  data[p + 2] = Math.min(255, b + tb);
                  data[p + 3] = 255;
                }
              } else {
                const v = Math.min(1, Math.pow(Math.max(0, frame.fieldData[idx]) / peak, 0.45));
                sampleColormapRgb(v, 'ir-phosphor', 0, rgb);
                if (mHere === MAT_ID_TIN) {
                  data[p] = Math.min(255, Math.round(rgb[0] * 140 + 115));
                  data[p + 1] = Math.min(255, Math.round(rgb[1] * 140 + 62));
                  data[p + 2] = Math.min(255, Math.round(rgb[2] * 140 + 14));
                } else if (mHere === MAT_ID_AU) {
                  data[p] = Math.min(255, Math.round(rgb[0] * 130 + 145));
                  data[p + 1] = Math.min(255, Math.round(rgb[1] * 130 + 118));
                  data[p + 2] = Math.min(255, Math.round(rgb[2] * 130 + 20));
                } else {
                  data[p] = Math.round(rgb[0] * 255);
                  data[p + 1] = Math.round(rgb[1] * 255);
                  data[p + 2] = Math.round(rgb[2] * 255);
                }
                data[p + 3] = 255;
              }
            }
          }
          ctx.putImageData(img, 0, 0);

          const pml = fdtdGrid.pmlCells;
          const sx = W / fw;
          const sy = H / fh;
          ctx.strokeStyle = 'rgba(148,163,184,0.35)';
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(pml * sx, pml * sy, (fw - 2 * pml) * sx, (fh - 2 * pml) * sy);
          ctx.setLineDash([]);

          const modeTag = isBroadbandPulse ? `C-Band Pulse (${activeFreqCount}-λ)` : `CW ${fdtdConfig.wavelengthNm.toFixed(0)}nm`;
          const metalLabel =
            effectiveMetalMode === 'tin-heater'
              ? 'TiN Heater'
              : effectiveMetalMode === 'au-electrodes'
                ? 'Au GSG'
                : effectiveMetalMode === 'tin-and-au'
                  ? 'TiN + Au'
                  : '';
          const metalTag = metalLabel ? ` · ADE ${metalLabel}` : '';
          ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = '#e2e8f0';
          ctx.fillText(
            `WebGPU 3D · ${frame.axis.toUpperCase()} #${frame.sliceIndex} · ${modeTag}${metalTag} · Step ${frame.stepCount} · Δt=${courant3d.dtFs.toFixed(3)} fs`,
            14,
            H - 11,
          );
        }
      }
      // Publish normalized 3D FDTD slice to live 3D chip emitter-facet overlay (throttled ~8 Hz)
      const nowMs = performance.now();
      if (nowMs - lastFdtdOverlayPublishRef.current >= 120 && frame.fieldData.length > 0) {
        lastFdtdOverlayPublishRef.current = nowMs;
        let peakAbs = 1e-5;
        for (let i = 0; i < frame.fieldData.length; i += 1) {
          const a = Math.abs(frame.fieldData[i]);
          if (a > peakAbs) peakAbs = a;
        }
        const intensity = new Float32Array(frame.fieldData.length);
        const signed = new Float32Array(frame.fieldData.length);
        for (let i = 0; i < frame.fieldData.length; i += 1) {
          const v = frame.fieldData[i] / peakAbs;
          signed[i] = Math.max(-1, Math.min(1, v));
          intensity[i] = Math.min(1, v * v);
        }
        publishFieldOverlay({
          id: `lab-fdtd-3d-${fdtdConfig.structure}`,
          source: 'fdtd-slice',
          targetSurface: 'emitter-facet',
          width: frame.width,
          height: frame.height,
          intensity,
          signedFieldOrPhase: signed,
          wavelengthNm: fdtdConfig.wavelengthNm,
          nEff: evaluateLayerScalarForPolarization(
            activeMaterialStack.core,
            fdtdConfig.wavelengthNm,
            activeMaterialStack.polarization,
          ),
          polarization: activeMaterialStack.polarization,
          timestamp: Date.now(),
        });
      }
      drawNtffCanvas(ntff);
    },
    [
      fdtdDisplay,
      fdtdGrid,
      courant3d.dtFs,
      isBroadbandPulse,
      activeFreqCount,
      fdtdConfig.wavelengthNm,
      fdtdConfig.structure,
      activeMaterialStack,
      effectiveMetalMode,
      drawNtffCanvas,
    ],
  );

  const drawFdtdAndNtff = useCallback(
    (solver: CalibratedFdtdSolver, ntff: FdtdNtffResult) => {
      const canvas = fdtdCanvasRef.current;
      if (canvas) {
        const ctx = canvas.getContext('2d');
        if (ctx) {
          const W = canvas.width;
          const H = canvas.height;
          const img = ctx.createImageData(W, H);
          const data = img.data;
          const rgb: [number, number, number] = [0, 0, 0];

          // When user inspects XZ or YZ plane in CPU 2D fallback, render the exact 3D Sellmeier + ADE metal slice
          if (fdtdSliceAxis !== 'xy' && fallback3dGeomPreview) {
            const pg = fallback3dGeomPreview.grid;
            const maxIdx = fdtdSliceAxis === 'xz' ? pg.ny - 1 : pg.nx - 1;
            const idx3 = Math.round(fdtdSliceFrac * maxIdx);
            const slice = extract2dRefractiveSlice(
              fallback3dGeomPreview.nMap,
              pg.nx,
              pg.ny,
              pg.nz,
              fdtdSliceAxis,
              idx3,
            );
            const mSlice = extract2dMetalSlice(
              fallback3dGeomPreview.metalMap,
              pg.nx,
              pg.ny,
              pg.nz,
              fdtdSliceAxis,
              idx3,
            );
            const fw = slice.width;
            const fh = slice.height;
            for (let py = 0; py < H; py += 1) {
              const fy = Math.min(fh - 1, Math.floor(((H - 1 - py) / H) * fh));
              for (let px = 0; px < W; px += 1) {
                const fx = Math.min(fw - 1, Math.floor((px / W) * fw));
                const idx = fy * fw + fx;
                const nHere = slice.data[idx];
                const mHere = mSlice.data[idx];
                const isMetalEdge =
                  mHere > 0 &&
                  ((fx > 0 && mSlice.data[idx - 1] !== mHere) ||
                    (fy > 0 && mSlice.data[idx - fw] !== mHere));
                const isEdge =
                  (fx > 0 && Math.abs(nHere - slice.data[idx - 1]) > 0.14) ||
                  (fy > 0 && Math.abs(nHere - slice.data[idx - fw]) > 0.14);
                const p = (py * W + px) * 4;
                if (isMetalEdge) {
                  data[p] = mHere === MAT_ID_AU ? 254 : 251;
                  data[p + 1] = mHere === MAT_ID_AU ? 240 : 191;
                  data[p + 2] = mHere === MAT_ID_AU ? 138 : 36;
                  data[p + 3] = 255;
                } else if (isEdge) {
                  data[p] = 226;
                  data[p + 1] = 240;
                  data[p + 2] = 255;
                  data[p + 3] = 255;
                } else {
                  const sx2 = Math.min(solver.nx - 1, Math.floor((fx / fw) * solver.nx));
                  const sy2 = Math.min(solver.ny - 1, Math.floor(solver.ny * 0.5));
                  const fieldVal =
                    fdtdSliceAxis === 'xz'
                      ? solver.ez[sy2 * solver.nx + sx2] *
                        Math.exp(-Math.pow((fy - fh * 0.5) / Math.max(4, fh * 0.2), 2))
                      : solver.ez[
                          Math.min(solver.ny - 1, Math.floor((fx / fw) * solver.ny)) * solver.nx +
                            Math.min(solver.nx - 1, Math.round(fdtdSliceFrac * (solver.nx - 1)))
                        ] * Math.exp(-Math.pow((fy - fh * 0.5) / Math.max(4, fh * 0.22), 2));
                  const [r, g, b] = bipolarColor(fieldVal * 2.1);
                  if (mHere === MAT_ID_TIN) {
                    data[p] = Math.min(255, Math.round(r * 0.4 + 162));
                    data[p + 1] = Math.min(255, Math.round(g * 0.4 + 92));
                    data[p + 2] = Math.min(255, Math.round(b * 0.4 + 20));
                  } else if (mHere === MAT_ID_AU) {
                    data[p] = Math.min(255, Math.round(r * 0.35 + 190));
                    data[p + 1] = Math.min(255, Math.round(g * 0.35 + 154));
                    data[p + 2] = Math.min(255, Math.round(b * 0.35 + 26));
                  } else {
                    const tint = nHere > 3.0 ? 34 : nHere > 1.7 ? 20 : nHere > 1.25 ? 8 : 0;
                    data[p] = Math.min(255, r + tint);
                    data[p + 1] = Math.min(255, g + tint);
                    data[p + 2] = Math.min(255, b + tint + (nHere > 1.7 ? 18 : 0));
                  }
                  data[p + 3] = 255;
                }
              }
            }
            ctx.putImageData(img, 0, 0);
            ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
            const metalLabel3d =
              effectiveMetalMode === 'tin-heater'
                ? 'TiN Heater'
                : effectiveMetalMode === 'au-electrodes'
                  ? 'Au GSG'
                  : effectiveMetalMode === 'tin-and-au'
                    ? 'TiN + Au'
                    : '';
            const caption3d = `3D Sellmeier ${fdtdSliceAxis.toUpperCase()} Cross-Section (slice #${activeSliceIndex})${
              metalLabel3d ? ` · ADE ${metalLabel3d}` : ''
            } · Step ${solver.stepCount}`;
            const tw3 = ctx.measureText(caption3d).width;
            ctx.fillStyle = 'rgba(7, 11, 20, 0.82)';
            ctx.fillRect(10, H - 23, tw3 + 12, 16);
            ctx.fillStyle = '#e2e8f0';
            ctx.fillText(caption3d, 16, H - 11);
            drawNtffCanvas(ntff);
            return;
          }

          const { nx, ny, ez, intensityAvg, nMap, metalMap } = solver;
          let maxI = 1e-4;
          if (fdtdDisplay === 'intensity') {
            for (let k = 0; k < intensityAvg.length; k += 1) {
              if (intensityAvg[k] > maxI) maxI = intensityAvg[k];
            }
          }

          for (let py = 0; py < H; py += 1) {
            const iy = Math.min(ny - 1, Math.floor((py / H) * ny));
            for (let px = 0; px < W; px += 1) {
              const ix = Math.min(nx - 1, Math.floor((px / W) * nx));
              const idx = iy * nx + ix;
              const p = (py * W + px) * 4;

              const nHere = nMap[idx];
              const mHere = metalMap[idx];
              const isMetalEdge =
                mHere > 0 &&
                ((ix > 0 && metalMap[idx - 1] !== mHere) ||
                  (iy > 0 && metalMap[idx - nx] !== mHere));
              const isEdge =
                (ix > 0 && Math.abs(nHere - nMap[idx - 1]) > 0.14) ||
                (iy > 0 && Math.abs(nHere - nMap[idx - nx]) > 0.14);

              if (isMetalEdge) {
                data[p] = mHere === MAT_ID_AU ? 254 : 251;
                data[p + 1] = mHere === MAT_ID_AU ? 240 : 191;
                data[p + 2] = mHere === MAT_ID_AU ? 138 : 36;
                data[p + 3] = 255;
                continue;
              }
              if (isEdge) {
                data[p] = 226;
                data[p + 1] = 240;
                data[p + 2] = 255;
                data[p + 3] = 255;
                continue;
              }

              if (fdtdDisplay === 'ez') {
                const [r, g, b] = bipolarColor(ez[idx] * 2.2);
                if (mHere === MAT_ID_TIN) {
                  data[p] = Math.min(255, Math.round(r * 0.4 + 162));
                  data[p + 1] = Math.min(255, Math.round(g * 0.4 + 92));
                  data[p + 2] = Math.min(255, Math.round(b * 0.4 + 20));
                } else if (mHere === MAT_ID_AU) {
                  data[p] = Math.min(255, Math.round(r * 0.35 + 190));
                  data[p + 1] = Math.min(255, Math.round(g * 0.35 + 154));
                  data[p + 2] = Math.min(255, Math.round(b * 0.35 + 26));
                } else {
                  const tint = nHere > 3.0 ? 28 : nHere > 1.65 ? 16 : nHere > 1.2 ? 6 : 0;
                  data[p] = Math.min(255, r + tint);
                  data[p + 1] = Math.min(255, g + tint);
                  data[p + 2] = Math.min(255, b + tint + (nHere > 1.65 ? 12 : 0));
                }
                data[p + 3] = 255;
              } else {
                const v = Math.min(1, Math.pow(intensityAvg[idx] / maxI, 0.45));
                sampleColormapRgb(v, 'ir-phosphor', 0, rgb);
                if (mHere === MAT_ID_TIN) {
                  data[p] = Math.min(255, Math.round(rgb[0] * 140 + 115));
                  data[p + 1] = Math.min(255, Math.round(rgb[1] * 140 + 62));
                  data[p + 2] = Math.min(255, Math.round(rgb[2] * 140 + 14));
                } else if (mHere === MAT_ID_AU) {
                  data[p] = Math.min(255, Math.round(rgb[0] * 130 + 145));
                  data[p + 1] = Math.min(255, Math.round(rgb[1] * 130 + 118));
                  data[p + 2] = Math.min(255, Math.round(rgb[2] * 130 + 20));
                } else {
                  data[p] = Math.round(rgb[0] * 255);
                  data[p + 1] = Math.round(rgb[1] * 255);
                  data[p + 2] = Math.round(rgb[2] * 255);
                }
                data[p + 3] = 255;
              }
            }
          }
          ctx.putImageData(img, 0, 0);

          const sx = W / nx;
          const sy = H / ny;
          ctx.strokeStyle = 'rgba(148,163,184,0.35)';
          ctx.setLineDash([4, 4]);
          ctx.strokeRect(16 * sx, 16 * sy, (nx - 32) * sx, (ny - 32) * sy);
          ctx.setLineDash([]);

          ctx.strokeStyle = 'rgba(251,191,36,0.75)';
          ctx.lineWidth = 1.5;
          ctx.beginPath();
          ctx.moveTo(solver.srcX * sx, 16 * sy);
          ctx.lineTo(solver.srcX * sx, (ny - 16) * sy);
          ctx.stroke();

          const isUpward =
            solver.getConfig().structure === 'surface-grating-emitter';
          ctx.strokeStyle = 'rgba(56,189,248,0.85)';
          ctx.lineWidth = 1.8;
          if (isUpward) {
            ctx.beginPath();
            ctx.moveTo(16 * sx, solver.monTopY * sy);
            ctx.lineTo((nx - 16) * sx, solver.monTopY * sy);
            ctx.stroke();
          } else {
            ctx.beginPath();
            ctx.moveTo(solver.monX * sx, 16 * sy);
            ctx.lineTo(solver.monX * sx, (ny - 16) * sy);
            ctx.stroke();
          }

          ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
          ctx.fillStyle = '#fbbf24';
          ctx.fillText('SRC', solver.srcX * sx + 4, 28);
          ctx.fillStyle = '#38bdf8';
          ctx.fillText(
            'NTFF MON',
            isUpward ? 28 : solver.monX * sx - 56,
            isUpward ? solver.monTopY * sy - 5 : 28,
          );
          const modeTag = isBroadbandPulse ? `C-Band Pulse (${activeFreqCount}-λ)` : `CW ${fdtdConfig.wavelengthNm.toFixed(0)} nm`;
          const metalLabel2d =
            effectiveMetalMode === 'tin-heater'
              ? 'TiN Heater'
              : effectiveMetalMode === 'au-electrodes'
                ? 'Au GSG'
                : effectiveMetalMode === 'tin-and-au'
                  ? 'TiN + Au'
                  : '';
          const metalTag = metalLabel2d ? ` · ADE ${metalLabel2d}` : '';
          const caption = `CPU 2D Fallback · ${modeTag}${metalTag} · Step ${solver.stepCount} · Grid ${nx}×${ny} (60 nm/cell)`;
          ctx.font = '600 10px ui-monospace, SFMono-Regular, monospace';
          const tw = ctx.measureText(caption).width;
          ctx.fillStyle = 'rgba(7, 11, 20, 0.82)';
          ctx.fillRect(10, H - 23, tw + 12, 16);
          ctx.fillStyle = '#cbd5e1';
          ctx.fillText(caption, 16, H - 11);
        }
      }
      // Publish normalized CPU 2D FDTD slice to live 3D chip emitter-facet overlay (throttled ~8 Hz)
      const nowCpuMs = performance.now();
      if (nowCpuMs - lastFdtdOverlayPublishRef.current >= 120 && solver.ez.length > 0) {
        lastFdtdOverlayPublishRef.current = nowCpuMs;
        let peakEz = 1e-5;
        let peakI = 1e-5;
        for (let i = 0; i < solver.ez.length; i += 1) {
          const a = Math.abs(solver.ez[i]);
          if (a > peakEz) peakEz = a;
          const iv = solver.intensityAvg[i];
          if (iv > peakI) peakI = iv;
        }
        const intensity = new Float32Array(solver.ez.length);
        const signed = new Float32Array(solver.ez.length);
        for (let i = 0; i < solver.ez.length; i += 1) {
          signed[i] = Math.max(-1, Math.min(1, solver.ez[i] / peakEz));
          intensity[i] = Math.min(1, Math.max(0, solver.intensityAvg[i] / peakI));
        }
        publishFieldOverlay({
          id: `lab-fdtd-2d-${fdtdConfig.structure}`,
          source: 'fdtd-slice',
          targetSurface: 'emitter-facet',
          width: solver.nx,
          height: solver.ny,
          intensity,
          signedFieldOrPhase: signed,
          wavelengthNm: fdtdConfig.wavelengthNm,
          nEff: evaluateLayerScalarForPolarization(
            activeMaterialStack.core,
            fdtdConfig.wavelengthNm,
            activeMaterialStack.polarization,
          ),
          polarization: activeMaterialStack.polarization,
          timestamp: Date.now(),
        });
      }
      drawNtffCanvas(ntff);
    },
    [
      fdtdDisplay,
      fdtdSliceAxis,
      fdtdSliceFrac,
      activeSliceIndex,
      fallback3dGeomPreview,
      isBroadbandPulse,
      activeFreqCount,
      fdtdConfig.wavelengthNm,
      fdtdConfig.structure,
      activeMaterialStack,
      effectiveMetalMode,
      drawNtffCanvas,
    ],
  );

  const handleCancelFdtdFromTaskManager = useCallback(() => {
    fdtdCancelledRef.current = true;
    setFdtdPlaying(false);
    if (webgpuSolverRef.current) {
      webgpuSolverRef.current.dispose();
      webgpuSolverRef.current = null;
    }
    const stepNow = fdtdSolverRef.current?.stepCount ?? 0;
    setFdtdRunHud({
      step: stepNow,
      target: fdtdTargetStepsRef.current,
      etaText: 'Cancelled',
      status: 'cancelled',
    });
    flashNotice('Cancelled active Maxwell FDTD simulation');
  }, [flashNotice]);

  const handleResumeFdtdFromTaskManager = useCallback(() => {
    fdtdCancelledRef.current = false;
    const curStep =
      fdtdEngine === 'webgpu-3d' && webgpuSolverRef.current
        ? webgpuSolverRef.current.stepCount
        : (fdtdSolverRef.current?.stepCount ?? 0);
    if (curStep >= fdtdTargetStepsRef.current) {
      const nextTarget = curStep + 600;
      fdtdTargetStepsRef.current = nextTarget;
      setFdtdTargetSteps(nextTarget);
    }
    setFdtdPlaying(true);
  }, [fdtdEngine]);

  const syncFdtdTask = useCallback(
    (
      status: 'running' | 'paused' | 'completed' | 'cancelled',
      stepCount: number,
      targetSteps: number,
      resetClock = false,
    ) => {
      const modeLabel = isBroadbandPulse
        ? `C-Band ${activeFreqCount}-λ Pulse`
        : `CW ${fdtdConfig.wavelengthNm.toFixed(0)} nm`;
      const metalSuffix =
        effectiveMetalMode === 'tin-heater'
          ? ' · ADE TiN'
          : effectiveMetalMode === 'au-electrodes'
            ? ' · ADE Au'
            : effectiveMetalMode === 'tin-and-au'
              ? ' · ADE TiN+Au'
              : '';
      const engineLabel = fdtdEngine === 'webgpu-3d' ? 'WebGPU 3D WGSL' : 'CPU 2D Fallback';
      const priorTotalMs =
        fdtdEngine === 'webgpu-3d'
          ? Math.max(1200, fdtdMemoryEstimate.estimatedStepMs * targetSteps)
          : Math.max(2500, targetSteps * 4.5);

      const t = taskManager.upsertTask({
        id: 'fdtd-solver',
        name: 'Maxwell FDTD Solver',
        category: 'simulation',
        status,
        detail: `Step ${stepCount.toLocaleString()} / ${targetSteps.toLocaleString()} · ${modeLabel}${metalSuffix}`,
        engine: engineLabel,
        canPause: true,
        canCancel: true,
        unitsDone: Math.min(stepCount, targetSteps),
        unitsTotal: targetSteps,
        unitLabel: 'steps',
        initialEstimateMs: priorTotalMs,
        resetClock,
        handlers: {
          onPause: () => setFdtdPlaying(false),
          onResume: handleResumeFdtdFromTaskManager,
          onCancel: handleCancelFdtdFromTaskManager,
        },
      });
      setFdtdRunHud({
        step: stepCount,
        target: targetSteps,
        etaText: formatEta(t.etaMs, t.status),
        status: t.status === 'running' || t.status === 'paused' || t.status === 'completed' || t.status === 'cancelled'
          ? t.status
          : 'paused',
      });
    },
    [
      isBroadbandPulse,
      activeFreqCount,
      fdtdConfig.wavelengthNm,
      effectiveMetalMode,
      fdtdEngine,
      fdtdMemoryEstimate.estimatedStepMs,
      handleResumeFdtdFromTaskManager,
      handleCancelFdtdFromTaskManager,
    ],
  );

  // Rebuild CPU 2D fallback solver whenever config changes
  useEffect(() => {
    fdtdCancelledRef.current = false;
    const isBb = (fdtdConfig.sourceMode ?? 'cw') === 'broadband-pulse';
    const target = isBb ? 1600 : 1200;
    fdtdTargetStepsRef.current = target;
    setFdtdTargetSteps(target);

    const solver = new CalibratedFdtdSolver(fdtdConfig);
    const warmup = isBb
      ? 640
      : fdtdConfig.structure === 'fresnel-slab-benchmark'
        ? 480
        : 360;
    solver.step(warmup);
    fdtdSolverRef.current = solver;
    if (fdtdEngine === 'cpu-2d') {
      const midBin = Math.floor(((fdtdConfig.broadbandFreqCount ?? 13) - 1) / 2);
      const ntff = solver.extractNtffAndMetrics(isBb ? midBin : 0);
      setSelectedFreqBin(midBin);
      setFdtdNtff(ntff);
      setFdtdPlaying(true);
      if (activeTab === 'fdtd') {
        drawFdtdAndNtff(solver, ntff);
        syncFdtdTask('running', solver.stepCount, target, true);
      }
    }
  }, [fdtdConfig, fdtdEngine]); // eslint-disable-line react-hooks/exhaustive-deps

  // Re-extract NTFF & spectrum immediately when user scrubs inspected wavelength bin
  useEffect(() => {
    if (activeTab !== 'fdtd' || !isBroadbandPulse) return;
    if (fdtdEngine === 'webgpu-3d' && webgpuSolverRef.current && !webgpuSolverRef.current.isDisposed()) {
      const ntff = webgpuSolverRef.current.extractCachedNtffForBin(clampedFreqBin);
      setFdtdNtff(ntff);
      drawNtffCanvas(ntff);
    } else if (fdtdSolverRef.current) {
      const ntff = fdtdSolverRef.current.extractNtffAndMetrics(clampedFreqBin);
      setFdtdNtff(ntff);
      drawNtffCanvas(ntff);
    }
  }, [activeTab, isBroadbandPulse, clampedFreqBin, fdtdEngine]); // eslint-disable-line react-hooks/exhaustive-deps

  // Re-draw NTFF / C-band spectrum canvas when switching view mode or units
  useEffect(() => {
    if (activeTab === 'fdtd' && fdtdNtff) {
      drawNtffCanvas(fdtdNtff);
    }
  }, [activeTab, fdtdNtffView, spectrumUnits, fdtdNtff, drawNtffCanvas]);

  // Execute a confirmed / safe simulation launch (destroys previous GPUBuffers first)
  const executeSimulationLaunch = useCallback(
    async (gridToRun: Fdtd3dGridSpec) => {
      setGpuRecoveryBanner(null);
      fdtdCancelledRef.current = false;
      const target = isBroadbandPulse ? 1600 : 1200;
      fdtdTargetStepsRef.current = target;
      setFdtdTargetSteps(target);

      // Strictly destroy any previous WebGPU solver buffers before allocating new ones
      webgpuSolverRef.current?.dispose();
      webgpuSolverRef.current = null;

      if (fdtdEngine === 'webgpu-3d' && webgpuCtx?.available && webgpuCtx.device) {
        try {
          setFdtdConvergence([]);
          setSliceHistory([]);
          setSliceScrubIdx(null);
          const gpuSolver = new WebGpuFdtd3dSolver(
            webgpuCtx,
            fdtdConfig,
            gridToRun,
            activeMaterialStack,
            activeCustomEmScene && activeCustomEmScene.length > 0 ? activeCustomEmScene : undefined,
          );
          webgpuSolverRef.current = gpuSolver;
          const initSteps = isBroadbandPulse ? 340 : 180;
          syncFdtdTask('running', 0, target, true);
          const res = await gpuSolver.stepBatch(initSteps, fdtdSliceAxis, activeSliceIndex, fdtdDisplay);
          if (fdtdCancelledRef.current || gpuSolver.isDisposed()) return;
          if (res.diverged) {
            setGpuRecoveryBanner(
              'On-GPU field-energy stability guard detected numerical divergence and automatically freed all GPU VRAM.',
            );
            setFdtdPlaying(false);
            syncFdtdTask('cancelled', gpuSolver.stepCount, target, false);
            return;
          }
          const [sliceFrame, ntff] = await Promise.all([
            gpuSolver.extractLiveSlice(fdtdSliceAxis, activeSliceIndex, fdtdDisplay),
            gpuSolver.readDftAndExtractNtff(clampedFreqBin),
          ]);
          setFdtdNtff(ntff);
          setFdtdConvergence(gpuSolver.getConvergenceHistory());
          if (sliceFrame) {
            setLiveSliceFrame(sliceFrame);
            setSliceHistory([sliceFrame]);
            draw3dSliceFrame(sliceFrame, ntff);
          }
          setFdtdPlaying(true);
          syncFdtdTask('running', gpuSolver.stepCount, target, false);
          setGpuRunRevision((r) => r + 1);
          flashNotice(
            `Started 3D WebGPU WGSL FDTD (${gridToRun.nx}×${gridToRun.ny}×${gridToRun.nz}${
              isBroadbandPulse ? `, ${activeFreqCount}-λ C-band pulse` : ''
            }, Δt=${courant3d.dtFs.toFixed(3)} fs)`,
          );
          return;
        } catch (err) {
          const msg = err instanceof Error ? err.message : String(err);
          webgpuSolverRef.current?.dispose();
          webgpuSolverRef.current = null;
          setGpuRecoveryBanner(`WebGPU allocation failed (${msg}). Switched safely to CPU 2D fallback.`);
          setFdtdEngine('cpu-2d');
        }
      }

      // CPU 2D automatic fallback run
      const solver = new CalibratedFdtdSolver(fdtdConfig);
      const warmup = isBroadbandPulse
        ? 480
        : fdtdConfig.structure === 'fresnel-slab-benchmark'
          ? 320
          : 240;
      solver.step(warmup);
      fdtdSolverRef.current = solver;
      const ntff = solver.extractNtffAndMetrics(isBroadbandPulse ? clampedFreqBin : 0);
      setFdtdNtff(ntff);
      drawFdtdAndNtff(solver, ntff);
      setFdtdPlaying(true);
      syncFdtdTask('running', solver.stepCount, target, true);
      flashNotice(
        isBroadbandPulse
          ? `Running Broadband C-Band Pulse DFT Sweep (${activeFreqCount} λ bins, 1520–1580 nm)`
          : fdtdConfig.structure === 'fresnel-slab-benchmark'
            ? 'Running Fresnel Slab Benchmark (CPU 2D Fallback)'
            : `Running Maxwell FDTD (${fdtdEngine === 'webgpu-3d' ? '3D WebGPU' : 'CPU 2D Fallback'})`,
      );
    },
    [
      fdtdEngine,
      webgpuCtx,
      fdtdConfig,
      fdtdSliceAxis,
      activeSliceIndex,
      fdtdDisplay,
      isBroadbandPulse,
      activeFreqCount,
      clampedFreqBin,
      courant3d.dtFs,
      activeMaterialStack,
      activeCustomEmScene,
      draw3dSliceFrame,
      drawFdtdAndNtff,
      flashNotice,
      syncFdtdTask,
    ],
  );

  // Guarded "Run Simulation" button handler
  const handleRunFdtdSimulation = () => {
    if (fdtdMemoryEstimate.status === 'blocked') {
      return;
    }
    if (fdtdMemoryEstimate.status === 'confirm') {
      setConfirmModalOpen(true);
      return;
    }
    void executeSimulationLaunch(fdtdGrid);
  };

  const handleAutoFitGrid = () => {
    const fitted = autoFitGridToGpu(fdtdGrid.nx, fdtdGrid.ny, fdtdGrid.nz, activeGpuLimits);
    setFdtdGrid((g) => ({ ...g, ...fitted }));
    flashNotice(`Auto-fit 3D grid to GPU limits: ${fitted.nx}×${fitted.ny}×${fitted.nz}`);
  };

  const handleConfirmAutoDownscale = () => {
    const scaledGrid: Fdtd3dGridSpec = { ...fdtdGrid, ...safePresetDims };
    setFdtdGrid(scaledGrid);
    setConfirmModalOpen(false);
    void executeSimulationLaunch(scaledGrid);
  };

  const handleConfirmProceed = () => {
    setConfirmModalOpen(false);
    void executeSimulationLaunch(fdtdGrid);
  };

  // Animate active FDTD solver (3D WebGPU or CPU 2D fallback) while tab is active
  sliceConfigRef.current = { axis: fdtdSliceAxis, sliceIndex: activeSliceIndex, mode: fdtdDisplay };
  useEffect(() => {
    if (activeTab !== 'fdtd') {
      const existing = taskManager.getTask('fdtd-solver');
      if (existing && existing.status === 'running') {
        taskManager.upsertTask({ ...existing, status: 'paused' });
      }
      return;
    }

    if (fdtdEngine === 'webgpu-3d' && webgpuCtx?.available) {
      const gpuSolver = webgpuSolverRef.current;
      if (!gpuSolver || gpuSolver.isDisposed()) {
        // Auto-launch safe grids on initial entry into WebGPU 3D mode (unless cancelled by user)
        if (!fdtdCancelledRef.current && fdtdMemoryEstimate.status === 'ok' && !gpuBusyRef.current) {
          void executeSimulationLaunch(fdtdGrid);
        }
        return;
      }

      if (!fdtdPlaying) {
        const curStatus = fdtdCancelledRef.current
          ? 'cancelled'
          : gpuSolver.stepCount >= fdtdTargetStepsRef.current
            ? 'completed'
            : 'paused';
        syncFdtdTask(curStatus, gpuSolver.stepCount, fdtdTargetStepsRef.current, false);
        void (async () => {
          if (gpuBusyRef.current || gpuSolver.isDisposed()) return;
          gpuBusyRef.current = true;
          try {
            const [sliceFrame, ntff] = await Promise.all([
              gpuSolver.extractLiveSlice(fdtdSliceAxis, activeSliceIndex, fdtdDisplay),
              gpuSolver.readDftAndExtractNtff(clampedFreqBin),
            ]);
            setFdtdNtff(ntff);
            if (sliceFrame) draw3dSliceFrame(sliceFrame, ntff);
          } finally {
            gpuBusyRef.current = false;
          }
        })();
        return;
      }

      let cancelled = false;
      let batchCount = 0;
      syncFdtdTask('running', gpuSolver.stepCount, fdtdTargetStepsRef.current, false);
      gpuSolver.startAsyncLoop({
        targetSteps: fdtdTargetStepsRef.current,
        batchSize: WebGpuFdtd3dSolver.STEPS_PER_SUBMIT,
        getSliceConfig: () => sliceConfigRef.current,
        onSliceReady: (sliceFrame) => {
          if (cancelled || fdtdCancelledRef.current) return;
          setLiveSliceFrame(sliceFrame);
          setSliceHistory((prev) => [...prev.slice(-23), sliceFrame]);
          if (fdtdNtffRef.current) {
            draw3dSliceFrame(sliceFrame, fdtdNtffRef.current);
          }
        },
        onConvergenceUpdate: (history) => {
          if (cancelled || fdtdCancelledRef.current) return;
          setFdtdConvergence(history);
        },
        onBatchSubmitted: (stepCount) => {
          if (cancelled || fdtdCancelledRef.current) return;
          batchCount += 1;
          if (batchCount % 2 === 0) {
            syncFdtdTask('running', stepCount, fdtdTargetStepsRef.current, false);
          }
        },
        onDiverged: () => {
          if (cancelled) return;
          setGpuRecoveryBanner(
            'On-GPU field-energy stability guard detected numerical divergence and freed VRAM.',
          );
          setFdtdPlaying(false);
          syncFdtdTask('cancelled', gpuSolver.stepCount, fdtdTargetStepsRef.current, false);
        },
        onComplete: (stepCount) => {
          if (cancelled || fdtdCancelledRef.current || gpuSolver.isDisposed()) return;
          void (async () => {
            if (gpuBusyRef.current || gpuSolver.isDisposed()) return;
            gpuBusyRef.current = true;
            try {
              const { axis, sliceIndex, mode } = sliceConfigRef.current;
              const [sliceFrame, ntff] = await Promise.all([
                gpuSolver.extractLiveSlice(axis, sliceIndex, mode),
                gpuSolver.readDftAndExtractNtff(clampedFreqBin),
              ]);
              if (cancelled || fdtdCancelledRef.current) return;
              setFdtdNtff(ntff);
              setFdtdConvergence(gpuSolver.getConvergenceHistory());
              if (sliceFrame) {
                setLiveSliceFrame(sliceFrame);
                setSliceHistory((prev) => [...prev.slice(-23), sliceFrame]);
                draw3dSliceFrame(sliceFrame, ntff);
              }
              setFdtdPlaying(false);
              syncFdtdTask('completed', stepCount, fdtdTargetStepsRef.current, false);
              setStoreModalOpen(true);
            } finally {
              gpuBusyRef.current = false;
            }
          })();
        },
      });
      return () => {
        cancelled = true;
        gpuSolver.stopAsyncLoop();
      };
    }

    // CPU 2D fallback animation loop
    const solver = fdtdSolverRef.current;
    if (!solver) return;
    if (!fdtdPlaying) {
      const curStatus = fdtdCancelledRef.current
        ? 'cancelled'
        : solver.stepCount >= fdtdTargetStepsRef.current
          ? 'completed'
          : 'paused';
      syncFdtdTask(curStatus, solver.stepCount, fdtdTargetStepsRef.current, false);
      const ntff = solver.extractNtffAndMetrics(isBroadbandPulse ? clampedFreqBin : 0);
      setFdtdNtff(ntff);
      drawFdtdAndNtff(solver, ntff);
      return;
    }

    let raf = 0;
    let frame = 0;
    syncFdtdTask('running', solver.stepCount, fdtdTargetStepsRef.current, false);
    const loop = () => {
      solver.step(4);
      frame += 1;
      const reachedTarget = solver.stepCount >= fdtdTargetStepsRef.current;
      const ntff = solver.extractNtffAndMetrics(isBroadbandPulse ? clampedFreqBin : 0);
      if (frame % 4 === 0 || reachedTarget) {
        setFdtdNtff(ntff);
        // Record CPU 2D convergence + rolling slice snapshot for scrubber & GIF export
        let sumE2 = 0;
        let peakAbs = 0;
        for (let i = 0; i < solver.ez.length; i += 1) {
          const e = solver.ez[i];
          sumE2 += e * e;
          const a = Math.abs(e);
          if (a > peakAbs) peakAbs = a;
        }
        const energy = sumE2 / Math.max(1, solver.ez.length);
        const sample: FdtdConvergenceSample = {
          step: solver.stepCount,
          timeFs: solver.stepCount * courant3d.dtFs,
          energy,
          energyDb: 10 * Math.log10(Math.max(1e-12, energy)),
          peakSliceEz: peakAbs,
        };
        setFdtdConvergence((prev) => [...prev.slice(-399), sample]);

        const snap: Fdtd3dSliceFrame = {
          axis: 'xy',
          sliceIndex: 0,
          width: solver.nx,
          height: solver.ny,
          fieldData: new Float32Array(fdtdDisplay === 'ez' ? solver.ez : solver.intensityAvg),
          nSlice: new Float32Array(solver.nMap),
          metalSlice: new Uint8Array(solver.metalMap),
          stepCount: solver.stepCount,
        };
        setLiveSliceFrame(snap);
        setSliceHistory((prev) => [...prev.slice(-23), snap]);
      }
      drawFdtdAndNtff(solver, ntff);
      if (reachedTarget) {
        setFdtdPlaying(false);
        syncFdtdTask('completed', solver.stepCount, fdtdTargetStepsRef.current, false);
        setStoreModalOpen(true);
        return;
      }
      if (frame % 6 === 0) {
        syncFdtdTask('running', solver.stepCount, fdtdTargetStepsRef.current, false);
      }
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [
    activeTab,
    fdtdEngine,
    fdtdPlaying,
    fdtdSliceAxis,
    activeSliceIndex,
    fdtdDisplay,
    gpuRunRevision,
    isBroadbandPulse,
    clampedFreqBin,
    drawFdtdAndNtff,
    draw3dSliceFrame,
    syncFdtdTask,
  ]); // eslint-disable-line react-hooks/exhaustive-deps

  // Draw Circuit C-Band Transfer Function Canvas
  useEffect(() => {
    if (activeTab !== 'circuit' || !circuitSweep) return;
    const canvas = circuitSweepCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const W = canvas.width;
    const H = canvas.height;
    const padL = 48;
    const padR = 16;
    const padT = 18;
    const padB = 28;
    const pW = W - padL - padR;
    const pH = H - padT - padB;

    ctx.fillStyle = '#070b14';
    ctx.fillRect(0, 0, W, H);

    const { wavelengthsNm, powerDbm, peakDbm, minDbm } = circuitSweep;
    const yMax = Math.ceil(Math.max(peakDbm + 2, 10) / 5) * 5;
    const yMin = Math.max(-55, Math.floor((minDbm - 4) / 5) * 5);
    const ySpan = Math.max(10, yMax - yMin);

    ctx.strokeStyle = 'rgba(148,163,184,0.14)';
    ctx.lineWidth = 1;
    for (let g = 0; g <= 4; g += 1) {
      const y = padT + (g / 4) * pH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + pW, y);
      ctx.stroke();
      const val = yMax - (g / 4) * ySpan;
      ctx.fillStyle = '#64748b';
      ctx.font = '10px ui-monospace, SFMono-Regular, monospace';
      ctx.textAlign = 'right';
      ctx.fillText(`${val.toFixed(0)}`, padL - 6, y + 3);
    }

    // Current wavelength vertical marker
    const curFrac = (params.wavelengthNm - 1520) / 60;
    if (curFrac >= 0 && curFrac <= 1) {
      const cx = padL + curFrac * pW;
      ctx.strokeStyle = 'rgba(255,59,127,0.6)';
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, padT);
      ctx.lineTo(cx, padT + pH);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Spectrum trace
    ctx.strokeStyle = '#38bdf8';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    wavelengthsNm.forEach((_, idx) => {
      const x = padL + (idx / Math.max(1, wavelengthsNm.length - 1)) * pW;
      const clamped = Math.max(yMin, Math.min(yMax, powerDbm[idx]));
      const y = padT + (1 - (clamped - yMin) / ySpan) * pH;
      if (idx === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.stroke();

    ctx.fillStyle = '#94a3b8';
    ctx.textAlign = 'center';
    ctx.fillText('1520 nm', padL + 18, H - 8);
    ctx.fillText('1535 nm', padL + pW * 0.25, H - 8);
    ctx.fillText('1550 nm', padL + pW * 0.5, H - 8);
    ctx.fillText('1565 nm', padL + pW * 0.75, H - 8);
    ctx.fillText('1580 nm', padL + pW - 18, H - 8);

    ctx.textAlign = 'left';
    ctx.fillStyle = '#38bdf8';
    ctx.fillText('Primary Output Power (dBm)', padL + 6, padT - 5);
  }, [activeTab, circuitSweep, params.wavelengthNm]);

  // ── Push-to-Chip Bridge Handlers ──────────────────────────────────────────
  const handlePushFdeToChip = () => {
    const mode0 = fdeSolution.modes[0];
    if (!mode0) return;
    const patchTfln = { ...params.tflnConfig };
    if (fdeConfig.kind === 'tfln-hybrid-eo') {
      patchTfln.fdeNEffHybridEoOverride = mode0.nEff;
      if (fdeSolution.electrostatic) {
        patchTfln.eoVpiVolts = Number(fdeSolution.electrostatic.vPiVolts.toFixed(2));
        patchTfln.eoShifterLengthMm = fdeConfig.eoLengthMm;
      }
      flashNotice(
        `Pushed FDE TFLN Hybrid EO (n_eff=${mode0.nEff.toFixed(4)}, V_π=${patchTfln.eoVpiVolts.toFixed(2)} V) to TFLN 4×4 Chip`,
      );
    } else if (fdeConfig.kind === 'sin-buried-strip') {
      patchTfln.fdeNEffBuriedOverride = mode0.nEff;
      patchTfln.buriedWaveguideWidthUm = fdeConfig.coreWidthUm;
      flashNotice(`Pushed Buried WG FDE n_eff=${mode0.nEff.toFixed(4)} to TFLN 4×4 Chip`);
    } else {
      patchTfln.fdeNEffUpperOverride = mode0.nEff;
      patchTfln.upperWaveguideWidthUm = fdeConfig.coreWidthUm;
      flashNotice(`Pushed Upper WG FDE n_eff=${mode0.nEff.toFixed(4)} to TFLN 4×4 Chip`);
    }
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      tflnConfig: patchTfln,
    });
  };

  const handlePushBpmToChip = () => {
    const stageLoss = Number(Math.min(1.5, Math.max(0.05, bpmSolution.excessLossDb)).toFixed(3));
    const stageImb = Number(Math.min(0.8, Math.max(0, bpmSolution.imbalanceDb)).toFixed(3));
    const patchTfln = {
      ...params.tflnConfig,
      mmiExcessLossDbPerStage: stageLoss,
      mmiSplitImbalanceDb: stageImb,
    };
    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      tflnConfig: patchTfln,
    });
    flashNotice(
      `Pushed BPM 1×2 Loss (${stageLoss.toFixed(2)} dB/stage → ${bpmSolution.tree1x16ExcessLossDb.toFixed(2)} dB 1×16 tree) to TFLN 4×4 Chip`,
    );
  };

  const handlePushFdtdToFarField = () => {
    if (!fdtdNtff) return;
    const engineTag = fdtdNtff.solverBackend === 'webgpu-3d' ? '3D WebGPU' : '2D FDTD';
    const labelMap: Record<FdtdLabStructure, string> = {
      'bilevel-endfire-facet': `${engineTag} Bi-Level Facet (${fdtdConfig.emitterWidthUm.toFixed(2)} µm)`,
      'surface-grating-emitter': `${engineTag} Surface Grating (Λ=${fdtdConfig.gratingPeriodUm.toFixed(2)} µm)`,
      'vertical-interlayer-coupler': `${engineTag} 3D Vertical Coupler`,
      'fresnel-slab-benchmark': `${engineTag} Fresnel Slab`,
      'nano-antenna-emitter': `${engineTag} Nano-Antenna (${fdtdConfig.emitterWidthUm.toFixed(2)} µm)`,
      'emitter-unit-cell-3x': `${engineTag} 3× Unit Cell (${fdtdConfig.pitchUm.toFixed(2)} µm pitch)`,
      'edge-coupler': `${engineTag} Edge Coupler (gap=${fdtdConfig.gapZUm.toFixed(1)} µm)`,
    };

    const solvedIlDb = Number(
      Math.max(0.05, Math.min(8.0, -10 * Math.log10(Math.max(0.05, fdtdNtff.transmissionFrac)))).toFixed(2),
    );
    const isUpwardGrating = fdtdConfig.structure === 'surface-grating-emitter';

    const fdtdElementPattern2D = fdtdNtff.ntff2D
      ? {
          azCount: fdtdNtff.ntff2D.azAnglesDeg.length,
          elCount: fdtdNtff.ntff2D.elAnglesDeg.length,
          azSpanDeg: 100,
          elSpanDeg: 80,
          data: Array.from(fdtdNtff.ntff2D.pattern2D),
        }
      : undefined;

    onUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
      opaEmissionMode: isUpwardGrating ? 'surface-grating' : 'end-fire',
      tflnConfig: {
        ...params.tflnConfig,
        emitterWidthUm: fdtdConfig.emitterWidthUm,
        fdtdElementPattern121: [...fdtdNtff.fdtdPattern],
        fdtdElementPattern2D,
        fdtdInsertionLossDb: solvedIlDb,
        fdtdElementLabel: labelMap[fdtdConfig.structure],
        ...(fdtdConfig.structure === 'vertical-interlayer-coupler' ||
        fdtdConfig.structure === 'bilevel-endfire-facet'
          ? { buriedExtraLossDb: Math.min(3.5, Math.max(0.25, solvedIlDb)) }
          : {}),
      },
    });

    // Also push solved insertion loss & return loss into active S-matrix circuit nodes
    let updatedNodes = 0;
    for (const node of activeCircuit.nodes) {
      const item = getCatalogItem(node.partNumber);
      const pType = item ? resolveNodePhysics(node, item).primitiveType : null;
      if (
        node.partNumber === 'PIC-EMITTER-4X4' ||
        node.partNumber === 'PIC-TFLN-OPA-4X4' ||
        pType === 'opa-array'
      ) {
        onUpdateCircuitNode(node.id, {
          params: {
            ...(node.params ?? {}),
            insertionLossDb: solvedIlDb,
            widthUm: fdtdConfig.emitterWidthUm,
          },
          physics: {
            ...(node.physics ?? {}),
            insertionLossDb: solvedIlDb,
            returnLossDb: Number(fdtdNtff.returnLossDb.toFixed(1)),
            widthUm: fdtdConfig.emitterWidthUm,
          },
        });
        updatedNodes += 1;
      } else if (
        node.partNumber === 'PIC-WG-BURIED' &&
        (fdtdConfig.structure === 'bilevel-endfire-facet' ||
          fdtdConfig.structure === 'vertical-interlayer-coupler')
      ) {
        onUpdateCircuitNode(node.id, {
          params: {
            ...(node.params ?? {}),
            insertionLossDb: solvedIlDb,
          },
          physics: {
            ...(node.physics ?? {}),
            insertionLossDb: solvedIlDb,
            returnLossDb: Number(fdtdNtff.returnLossDb.toFixed(1)),
          },
        });
        updatedNodes += 1;
      }
    }

    flashNotice(
      `Pushed ${engineTag} NTFF (${fdtdNtff.beamwidth3dBDeg.toFixed(0)}° BW, -${solvedIlDb.toFixed(2)} dB IL) to TFLN 4×4 OPA, Far-Field screens${
        updatedNodes > 0 ? ` & ${updatedNodes} S-matrix node${updatedNodes > 1 ? 's' : ''}` : ''
      }`,
    );
  };

  const handleClearFdtdPattern = () => {
    onUpdateParams({
      tflnConfig: {
        ...params.tflnConfig,
        fdtdElementPattern121: undefined,
        fdtdElementPattern2D: undefined,
        fdtdInsertionLossDb: undefined,
        fdtdElementLabel: undefined,
      },
    });
    flashNotice('Reverted Far-Field element envelope to analytical sinc·cos aperture');
  };

  // ── 1-Click Link Result to Selected Target (Registry + Node/Connection/TFLN) ─
  const handleUnlinkSelectedTarget = () => {
    if (selectedTarget.kind === 'node') {
      bindCompactModelToNode(selectedTarget.nodeId, null);
      flashNotice(`Unlinked simulation model from ${selectedTargetOption.shortLabel} (reverted to Analytic)`);
    } else if (selectedTarget.kind === 'conn') {
      unbindCompactModelFromTransition(selectedTarget.connectionId, selectedTarget.end);
      flashNotice(`Unlinked simulation model from ${selectedTargetOption.shortLabel} (reverted to Analytic)`);
    } else {
      const role: Exclude<TflnBindingRole, 'none'> =
        activeTab === 'fde'
          ? fdeConfig.kind === 'tfln-hybrid-eo'
            ? 'tfln-eo'
            : fdeConfig.kind === 'sin-buried-strip'
              ? 'buried-wg'
              : 'upper-wg'
          : activeTab === 'bpm'
            ? 'mmi-1x2'
            : 'emitter-farfield';
      bindCompactModelToTflnRole(role, null);
      flashNotice(`Unlinked TFLN role "${role}" model`);
    }
  };

  const handleLinkFdeToTarget = () => {
    const m0 = fdeSolution.modes[0];
    if (!m0) return;
    const model = buildFdeLabCompactModel({
      label: `FDE ${fdeConfig.kind} (${fdeConfig.wavelengthNm.toFixed(0)} nm)`,
      wavelengthNm: fdeConfig.wavelengthNm,
      nEff: m0.nEff,
      nGroup: fdeSolution.nGroup,
      dispersionPsNmKm: fdeSolution.dispersionPsNmKm,
      polarization: 'TE',
      eoVpiVolts: fdeSolution.electrostatic?.vPiVolts,
      eoVpiLVcm: fdeSolution.electrostatic?.vPiLCm,
      eoShifterLengthMm: fdeConfig.eoLengthMm,
      eoElectrodeGapUm: fdeConfig.electrodeGapUm,
      eoGamma: fdeSolution.electrostatic?.eoOverlapGamma,
      tflnConfinementPct: m0.confinementTflnPct,
      fiberOverlap: {
        couplingLossDb: fdeSolution.fiberOverlap.totalCouplingLossDb,
        overlapPct: fdeSolution.fiberOverlap.overlapEfficiency * 100,
        fpMinLossDb: fdeSolution.fiberOverlap.fpMinLossDb,
        fpMaxLossDb: fdeSolution.fiberOverlap.fpMaxLossDb,
      },
    });
    registerExternalCompactModel(model);

    if (selectedTarget.kind === 'node') {
      bindCompactModelToNode(selectedTarget.nodeId, model.id);
      flashNotice(
        `Linked FDE (n_eff=${m0.nEff.toFixed(4)}, IL=${fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB) → ${selectedTargetOption.shortLabel}`,
      );
    } else if (selectedTarget.kind === 'conn') {
      bindCompactModelToTransition(selectedTarget.connectionId, selectedTarget.end, model.id);
      flashNotice(
        `Linked FDE Fiber Overlap (${fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB) → ${selectedTargetOption.shortLabel}`,
      );
    } else {
      const role: Exclude<TflnBindingRole, 'none'> =
        fdeConfig.kind === 'tfln-hybrid-eo'
          ? 'tfln-eo'
          : fdeConfig.kind === 'sin-buried-strip'
            ? 'buried-wg'
            : 'upper-wg';
      bindCompactModelToTflnRole(role, model.id);
      handlePushFdeToChip();
    }
  };

  const handleLinkBpmToTarget = () => {
    const is2Port = bpmConfig.device === 'mode-taper';
    const model = buildBpmLabCompactModel({
      label: `BPM ${bpmConfig.device} (${bpmConfig.wavelengthNm.toFixed(0)} nm)`,
      wavelengthNm: bpmConfig.wavelengthNm,
      excessLossDb: bpmSolution.excessLossDb,
      splitImbalanceDb: bpmSolution.imbalanceDb,
      ports: is2Port ? 2 : 3,
      wavelengthsNm: bpmSolution.sweep.map((s) => s.wavelengthNm),
      transmissionDbByLambda: bpmSolution.sweep.map((s) => -s.excessLossDb),
    });
    registerExternalCompactModel(model);

    if (selectedTarget.kind === 'node') {
      bindCompactModelToNode(selectedTarget.nodeId, model.id);
      flashNotice(
        `Linked BPM ${bpmConfig.device} (IL=${bpmSolution.excessLossDb.toFixed(2)} dB, imb=${bpmSolution.imbalanceDb.toFixed(2)} dB) → ${selectedTargetOption.shortLabel}`,
      );
    } else if (selectedTarget.kind === 'conn') {
      bindCompactModelToTransition(selectedTarget.connectionId, selectedTarget.end, model.id);
      flashNotice(
        `Linked BPM Loss (${bpmSolution.excessLossDb.toFixed(2)} dB) → ${selectedTargetOption.shortLabel}`,
      );
    } else {
      bindCompactModelToTflnRole('mmi-1x2', model.id);
      handlePushBpmToChip();
    }
  };

  const handleLinkFdtdToTarget = () => {
    if (!fdtdNtff) return;
    const engineTag = fdtdEngine === 'webgpu-3d' ? '3D FDTD' : '2D FDTD';
    const opts = {
      label: `${engineTag} ${fdtdConfig.structure} (${fdtdConfig.wavelengthNm.toFixed(0)} nm)`,
      structure: fdtdConfig.structure,
      engine: fdtdEngine,
      wavelengthNm: fdtdConfig.wavelengthNm,
      ntff: fdtdNtff,
      emitterWidthUm: fdtdConfig.emitterWidthUm,
    };
    // For connection transitions, always build a 2-port S-matrix so transition loss uses |S21(λ)|^2 directly
    const model =
      selectedTarget.kind === 'conn'
        ? buildFdtdSMatrixModel(opts)
        : selectedTarget.kind === 'tfln-global'
          ? buildFdtdFarFieldModel(opts)
          : buildFdtdLabCompactModel(opts);

    registerExternalCompactModel(model);

    const ilDb = -10 * Math.log10(Math.max(1e-6, fdtdNtff.transmissionFrac));
    if (selectedTarget.kind === 'node') {
      bindCompactModelToNode(selectedTarget.nodeId, model.id);
      flashNotice(
        `Linked ${engineTag} (IL=${ilDb.toFixed(2)} dB, RL=${fdtdNtff.returnLossDb.toFixed(1)} dB) → ${selectedTargetOption.shortLabel}`,
      );
    } else if (selectedTarget.kind === 'conn') {
      bindCompactModelToTransition(selectedTarget.connectionId, selectedTarget.end, model.id);
      flashNotice(
        `Linked ${engineTag} Coupling (IL=${ilDb.toFixed(2)} dB, RL=${fdtdNtff.returnLossDb.toFixed(1)} dB) → ${selectedTargetOption.shortLabel}`,
      );
    } else {
      bindCompactModelToTflnRole('emitter-farfield', model.id);
      handlePushFdtdToFarField();
    }
  };

  // ── Load Selected Component / Connection Geometry into Physics Lab Solver ─
  const handleLoadTargetIntoSolver = () => {
    if (selectedTarget.kind === 'node') {
      const node = activeCircuit.nodes.find((n) => n.id === selectedTarget.nodeId);
      if (!node) return;
      const item = getCatalogItem(node.partNumber);
      const pType = item ? resolveNodePhysics(node, item).primitiveType : node.primitiveType;
      const nodeLabel = node.label ?? node.partNumber;

      if (
        node.partNumber === 'GEN-FIBER' ||
        pType === 'fiber-coupler' ||
        pType === 'fiber-port'
      ) {
        const coreDiameterUm = readNodeNumericParam(node, ['coreDiameterUm', 'mfdUm', 'fiberMfdUm'], 8.2);
        const claddingDiameterUm = readNodeNumericParam(node, ['claddingDiameterUm'], 125);
        const nCore = readNodeNumericParam(node, ['nCore', 'refractiveIndex'], 1.45);
        const nClad = readNodeNumericParam(node, ['nClad'], 1.444);
        setActiveTab('fde');
        setFdeRoiEnabled(false);
        setFdeConfig({
          ...createDefaultFdeConfig('custom-fiber'),
          wavelengthNm: params.wavelengthNm,
          roi: undefined,
          customFiber: { coreDiameterUm, claddingDiameterUm, nCore, nClad },
        });
        flashNotice(
          `Loaded ${nodeLabel} into 2D FDE Fiber Solver (core ${coreDiameterUm.toFixed(1)} µm, clad ${claddingDiameterUm.toFixed(0)} µm, n=${nCore.toFixed(3)}/${nClad.toFixed(3)})`,
        );
        return;
      }

      if (node.partNumber === 'GEN-WAVEGUIDE' || pType === 'waveguide') {
        const coreWidthUm = readNodeNumericParam(node, ['coreWidthUm', 'widthUm'], 0.8);
        const coreThicknessUm = readNodeNumericParam(node, ['coreThicknessUm', 'thicknessUm', 'heightUm'], 0.4);
        const claddingThicknessUm = readNodeNumericParam(node, ['claddingThicknessUm'], 2.0);
        const nCore = readNodeNumericParam(node, ['nCore'], 1.996);
        const nClad = readNodeNumericParam(node, ['nClad'], 1.444);
        const birefringenceDeltaN = readNodeNumericParam(node, ['birefringenceDeltaN'], 0);
        setActiveTab('fde');
        setFdeRoiEnabled(false);
        setFdeConfig({
          ...createDefaultFdeConfig('custom-waveguide'),
          wavelengthNm: params.wavelengthNm,
          coreWidthUm,
          coreHeightUm: coreThicknessUm,
          roi: undefined,
          customWaveguide: {
            coreWidthUm,
            coreThicknessUm,
            claddingThicknessUm,
            nCore,
            nClad,
            birefringenceDeltaN,
          },
        });
        flashNotice(
          `Loaded ${nodeLabel} into 2D FDE Waveguide Solver (${coreWidthUm.toFixed(2)}×${coreThicknessUm.toFixed(2)} µm, n=${nCore.toFixed(3)}/${nClad.toFixed(3)})`,
        );
        return;
      }

      if (node.partNumber === 'GEN-EO-SHIFTER' || pType === 'eo-phase-shifter') {
        const electrodeGapUm = readNodeNumericParam(node, ['electrodeGapUm'], 6.5);
        const eoLengthMm = readNodeNumericParam(node, ['lengthMm'], 3.6);
        const coreWidthUm = readNodeNumericParam(node, ['coreWidthUm', 'widthUm'], 1.0);
        setActiveTab('fde');
        setFdeRoiEnabled(false);
        setFdeConfig({
          ...createDefaultFdeConfig('tfln-hybrid-eo'),
          wavelengthNm: params.wavelengthNm,
          roi: undefined,
          coreWidthUm: Math.min(2.2, Math.max(0.35, coreWidthUm)),
          electrodeGapUm: Math.min(12.0, Math.max(3.5, electrodeGapUm)),
          eoLengthMm: Math.min(8.0, Math.max(0.8, eoLengthMm)),
        });
        flashNotice(
          `Loaded ${nodeLabel} into 2D FDE + Laplace EO Solver (gap ${electrodeGapUm.toFixed(1)} µm, L=${eoLengthMm.toFixed(1)} mm)`,
        );
        return;
      }

      if (
        node.partNumber === 'GEN-MMI' ||
        pType === 'mmi-splitter' ||
        pType === 'y-junction'
      ) {
        const dev: BpmDeviceKind = pType === 'y-junction' ? 'y-junction' : 'mmi-1x2';
        const mmiWidthUm = readNodeNumericParam(node, ['mmiWidthUm'], 6.0);
        const mmiLengthUm = readNodeNumericParam(node, ['mmiLengthUm'], 38.5);
        const nCore = readNodeNumericParam(node, ['nCore'], 1.996);
        const nClad = readNodeNumericParam(node, ['nClad'], 1.444);
        setActiveTab('bpm');
        setBpmConfig({
          ...createDefaultBpmConfig(dev),
          wavelengthNm: params.wavelengthNm,
          mmiWidthUm: Math.min(12, Math.max(3.0, mmiWidthUm)),
          mmiLengthUm: Math.min(80, Math.max(8.0, mmiLengthUm)),
          nCore: Math.min(3.6, Math.max(1.4, nCore)),
          nClad: Math.min(2.2, Math.max(1.0, nClad)),
        });
        flashNotice(
          `Loaded ${nodeLabel} into 2.5D BPM Solver (W=${mmiWidthUm.toFixed(1)} µm, L=${mmiLengthUm.toFixed(1)} µm, n=${nCore.toFixed(3)})`,
        );
        return;
      }

      if (node.partNumber === 'GEN-OPA-CHIP' || pType === 'opa-array') {
        const coreWidthUm = readNodeNumericParam(node, ['coreWidthUm', 'widthUm'], 0.8);
        const coreThicknessUm = readNodeNumericParam(node, ['coreThicknessUm'], 0.4);
        const claddingThicknessUm = readNodeNumericParam(node, ['claddingThicknessUm'], 2.0);
        const nCore = readNodeNumericParam(node, ['nCore'], 1.996);
        const nClad = readNodeNumericParam(node, ['nClad'], 1.444);
        const pitchUm = readNodeNumericParam(node, ['emitterPitchUm'], params.emitterPitchUm);
        setActiveTab('fdtd');
        setFdtdRoiEnabled(false);
        setFdtdConfig({
          ...createDefaultFdtdLabConfig('nano-antenna-emitter'),
          wavelengthNm: params.wavelengthNm,
          emitterWidthUm: Math.min(2.4, Math.max(0.45, coreWidthUm)),
          pitchUm,
          nCore,
          nClad,
          roi: undefined,
          customWaveguide: {
            coreWidthUm,
            coreThicknessUm,
            claddingThicknessUm,
            nCore,
            nClad,
          },
        });
        flashNotice(
          `Loaded ${nodeLabel} into 3D FDTD Solver (aperture ${coreWidthUm.toFixed(2)} µm, pitch ${pitchUm.toFixed(2)} µm, n=${nCore.toFixed(3)})`,
        );
        return;
      }

      setActiveTab('circuit');
      flashNotice(`Loaded ${nodeLabel} in Circuit S-Matrix Workbench`);
      return;
    }

    if (selectedTarget.kind === 'conn') {
      const conn = activeCircuit.connections.find((c) => c.id === selectedTarget.connectionId);
      if (!conn) return;
      const trans = selectedTarget.end === 'start' ? conn.transitionStart : conn.transitionEnd;
      const gapZUm = trans?.analytic?.gapZUm ?? trans?.numerical?.gapZUm ?? 1.2;
      const offsetYUm = trans?.analytic?.dyUm ?? trans?.numerical?.dyUm ?? 0;
      setActiveTab('fdtd');
      setFdtdRoiEnabled(false);
      setFdtdConfig({
        ...createDefaultFdtdLabConfig('edge-coupler'),
        wavelengthNm: params.wavelengthNm,
        gapZUm: Math.min(3.6, Math.max(0.1, gapZUm)),
        offsetYUm: Math.min(1.8, Math.max(-1.8, offsetYUm)),
        roi: undefined,
      });
      flashNotice(
        `Loaded Link ${selectedTargetOption.shortLabel} into FDTD Edge-Coupler Solver (gap ${gapZUm.toFixed(1)} µm, Δy ${offsetYUm.toFixed(1)} µm)`,
      );
    }
  };

  // ── ROI Square Physical Mappers & Pointer Drag/Resize Helpers ────────────
  const fdeRoiPhysical = useMemo<CrossSectionRoiUm>(() => {
    const b = fdeSolution.domainBoundsUm;
    const spanX = Math.max(0.6, b.xMaxUm - b.xMinUm);
    const spanY = Math.max(0.6, b.yMaxUm - b.yMinUm);
    return {
      centerXUm: b.xMinUm + fdeRoiDraft.cx * spanX,
      centerYUm: b.yMaxUm - fdeRoiDraft.cy * spanY,
      widthUm: Math.max(0.6, fdeRoiDraft.w * spanX),
      heightUm: Math.max(0.6, fdeRoiDraft.h * spanY),
    };
  }, [fdeSolution.domainBoundsUm, fdeRoiDraft]);

  const fdtdRoiPhysical = useMemo<CrossSectionRoiUm>(() => {
    const physW = Math.max(1.2, fdtdGrid.nx * fdtdGrid.dxUm);
    const physH = Math.max(1.2, fdtdGrid.ny * fdtdGrid.dyUm);
    const baseCx = fdtdConfig.roi?.centerXUm ?? 0;
    const baseCy = fdtdConfig.roi?.centerYUm ?? 0;
    return {
      centerXUm: baseCx + (fdtdRoiDraft.cx - 0.5) * physW,
      centerYUm: baseCy + (0.5 - fdtdRoiDraft.cy) * physH,
      widthUm: Math.max(0.8, fdtdRoiDraft.w * physW),
      heightUm: Math.max(0.8, fdtdRoiDraft.h * physH),
    };
  }, [fdtdGrid.nx, fdtdGrid.ny, fdtdGrid.dxUm, fdtdGrid.dyUm, fdtdConfig.roi, fdtdRoiDraft]);

  const applyRoiPointerMove = (
    e: React.PointerEvent<HTMLDivElement>,
    wrapEl: HTMLDivElement | null,
    dragState: { mode: 'move' | 'resize'; startX: number; startY: number; orig: RoiDraftNorm } | null,
    setter: React.Dispatch<React.SetStateAction<RoiDraftNorm>>,
  ) => {
    if (!dragState || !wrapEl) return;
    const rect = wrapEl.getBoundingClientRect();
    if (rect.width <= 1 || rect.height <= 1) return;
    const dx = (e.clientX - dragState.startX) / rect.width;
    const dy = (e.clientY - dragState.startY) / rect.height;

    if (dragState.mode === 'move') {
      const hw = dragState.orig.w * 0.5;
      const hh = dragState.orig.h * 0.5;
      setter({
        ...dragState.orig,
        cx: Math.max(hw, Math.min(1 - hw, dragState.orig.cx + dx)),
        cy: Math.max(hh, Math.min(1 - hh, dragState.orig.cy + dy)),
      });
    } else {
      const left = dragState.orig.cx - dragState.orig.w * 0.5;
      const top = dragState.orig.cy - dragState.orig.h * 0.5;
      const nextW = Math.max(0.12, Math.min(1 - left, dragState.orig.w + dx));
      const nextH = Math.max(0.12, Math.min(1 - top, dragState.orig.h + dy));
      setter({
        cx: left + nextW * 0.5,
        cy: top + nextH * 0.5,
        w: nextW,
        h: nextH,
      });
    }
  };

  // Editable microstructure nodes in current circuit for Tab 4
  const tunableCircuitNodes = useMemo(() => {
    return activeCircuit.nodes
      .map((node) => {
        const item = getCatalogItem(node.partNumber);
        if (!item) return null;
        const resolved = resolveNodePhysics(node, item);
        const spec = PRIMITIVE_SPECS[resolved.primitiveType];
        if (!spec || spec.parameters.length === 0) return null;
        return { node, item, resolved, spec };
      })
      .filter((x): x is NonNullable<typeof x> => x !== null);
  }, [activeCircuit]);

  const mode0 = fdeSolution.modes[0];

  // ── 5. Modular EM CAD Objects Tree & Sweep Callbacks ──────────────────────
  const selectedTargetNode = useMemo<CircuitNode | null>(() => {
    if (selectedTarget.kind !== 'node') return null;
    return activeCircuit.nodes.find((n) => n.id === selectedTarget.nodeId) ?? null;
  }, [selectedTarget, activeCircuit.nodes]);

  const [emObjects, setEmObjects] = useState<EmSceneObject[]>(() =>
    buildEmSceneFromContext({
      materialStack: activeMaterialStack,
      wavelengthNm: params.wavelengthNm,
      targetNode: focusNode ?? null,
      fdtdBox3D: params.fdtdBox3D,
    }),
  );
  const [selectedEmObjId, setSelectedEmObjId] = useState<string | null>(
    () => emObjects.find((o) => o.kind === 'solver-region')?.id ?? emObjects[0]?.id ?? null,
  );

  const handleSyncEmSceneFromSetup = useCallback(() => {
    const next = buildEmSceneFromContext({
      materialStack: activeMaterialStack,
      wavelengthNm: params.wavelengthNm,
      targetNode: selectedTargetNode,
      fdtdBox3D: params.fdtdBox3D,
    });
    setEmObjects(next);
    setSelectedEmObjId(next.find((o) => o.kind === 'solver-region')?.id ?? next[0]?.id ?? null);
    flashNotice('Synchronized EM Objects Tree from active 3D Chip Stack & Setup');
  }, [activeMaterialStack, params.wavelengthNm, selectedTargetNode, params.fdtdBox3D, flashNotice]);

  const handleRunCadInFdtd = useCallback(() => {
    const region = emObjects.find(
      (o): o is EmSolverRegionObject => o.kind === 'solver-region' && o.enabled,
    );
    setActiveCustomEmScene(emObjects);
    if (region) {
      onUpdateParams({
        fdtdBox3D: {
          enabled: true,
          centerXUm: region.xUm,
          centerYUm: region.yUm,
          centerZUm: region.zUm,
          sizeXUm: region.spanXUm,
          sizeYUm: region.spanYUm,
          sizeZUm: region.spanZUm,
          fitPreset: 'core-cladding',
        },
      });
      setFdtdConfig((c) => ({
        ...c,
        roi: {
          centerXUm: region.xUm,
          centerYUm: region.yUm,
          widthUm: region.spanXUm,
          heightUm: region.spanYUm,
        },
      }));
    }
    setActiveTab('fdtd');
    flashNotice(`Loaded Custom EM CAD Tree (${emObjects.length} objects) into 3D FDTD`);
  }, [emObjects, onUpdateParams, flashNotice]);

  const handleRunCadInFde = useCallback(() => {
    const region = emObjects.find(
      (o): o is EmSolverRegionObject => o.kind === 'solver-region' && o.enabled,
    );
    if (region) {
      setFdeConfig((c) => ({
        ...c,
        roi: {
          centerXUm: region.zUm,
          centerYUm: region.yUm,
          widthUm: Math.max(1.2, region.spanZUm),
          heightUm: Math.max(1.2, region.spanYUm),
        },
      }));
    }
    setActiveTab('fde');
    flashNotice('Transferred EM CAD Cross-Section Region to 2D FDE');
  }, [emObjects, flashNotice]);

  const handleExportEmScenePreSim = useCallback(() => {
    const bundle = generatePreSimFromEmScene(emObjects, activeMaterialStack, params);
    triggerTextDownload(bundle.manifestFilename, bundle.manifestJson, 'application/json');
    triggerTextDownload(bundle.lsfFilename, bundle.lsfScript, 'text/plain');
    flashNotice(`Exported Custom EM Tree Pre-Sim (${bundle.manifestFilename} + ${bundle.lsfFilename})`);
  }, [emObjects, activeMaterialStack, params, flashNotice]);

  const handleApplySweepOptimum = useCallback(
    (paramKey: EmSweepParamKey, optimalValue: number) => {
      if (paramKey === 'coreWidthUm') {
        setFdeConfig((c) => ({ ...c, coreWidthUm: optimalValue }));
        if (selectedTargetNode) {
          onUpdateCircuitNode(selectedTargetNode.id, {
            params: {
              ...(selectedTargetNode.params ?? {}),
              coreWidthUm: optimalValue,
              widthUm: optimalValue,
            },
          });
        }
      } else if (paramKey === 'coreThicknessUm') {
        setFdeConfig((c) => ({ ...c, coreHeightUm: optimalValue }));
      } else if (paramKey === 'gapZUm') {
        setFdeConfig((c) => ({ ...c, fiberGapZUm: optimalValue }));
        setFdtdConfig((c) => ({ ...c, gapZUm: optimalValue }));
      } else if (paramKey === 'mmiLengthUm') {
        setBpmConfig((c) => ({ ...c, mmiLengthUm: optimalValue }));
      } else if (paramKey === 'mmiWidthUm') {
        setBpmConfig((c) => ({ ...c, mmiWidthUm: optimalValue }));
      } else if (paramKey === 'wavelengthNm') {
        onUpdateParams({ wavelengthNm: optimalValue });
        setFdeConfig((c) => ({ ...c, wavelengthNm: optimalValue }));
        setBpmConfig((c) => ({ ...c, wavelengthNm: optimalValue }));
      } else if (paramKey === 'electrodeGapUm') {
        setFdeConfig((c) => ({ ...c, electrodeGapUm: optimalValue }));
      }
      flashNotice(`Applied optimal ${paramKey} = ${optimalValue.toFixed(3)} to active setup`);
    },
    [selectedTargetNode, onUpdateCircuitNode, onUpdateParams, flashNotice],
  );

  // Render scrubbed frame when user drags the FDTD Time-Slice Playback Scrubber
  useEffect(() => {
    if (activeTab !== 'fdtd' || sliceScrubIdx === null) return;
    const frame = sliceHistory[sliceScrubIdx];
    if (frame && fdtdNtffRef.current) {
      draw3dSliceFrame(frame, fdtdNtffRef.current);
    }
  }, [activeTab, sliceScrubIdx, sliceHistory, draw3dSliceFrame]);

  const handleExportWaveGif = useCallback(async () => {
    if (sliceHistory.length === 0 || exportingGif) return;
    setExportingGif(true);
    try {
      const targetW = 320;
      const targetH = 120;
      const rgb: [number, number, number] = [0, 0, 0];
      const frames: ImageData[] = sliceHistory.map((frame) => {
        const img = new ImageData(targetW, targetH);
        const data = img.data;
        let peak = 1e-4;
        for (let i = 0; i < frame.fieldData.length; i += 1) {
          const a = Math.abs(frame.fieldData[i]);
          if (a > peak) peak = a;
        }
        const fw = frame.width;
        const fh = frame.height;
        for (let py = 0; py < targetH; py += 1) {
          const fy = Math.min(fh - 1, Math.floor(((targetH - 1 - py) / targetH) * fh));
          for (let px = 0; px < targetW; px += 1) {
            const fx = Math.min(fw - 1, Math.floor((px / targetW) * fw));
            const idx = fy * fw + fx;
            const p = (py * targetW + px) * 4;
            if (fdtdDisplay === 'ez') {
              const [r, g, b] = bipolarColor((frame.fieldData[idx] / peak) * 1.45);
              data[p] = r;
              data[p + 1] = g;
              data[p + 2] = b;
            } else {
              const v = Math.min(1, Math.pow(Math.max(0, frame.fieldData[idx]) / peak, 0.45));
              sampleColormapRgb(v, 'ir-phosphor', 0, rgb);
              data[p] = Math.round(rgb[0] * 255);
              data[p + 1] = Math.round(rgb[1] * 255);
              data[p + 2] = Math.round(rgb[2] * 255);
            }
            data[p + 3] = 255;
          }
        }
        return img;
      });
      const blob = await encodeFramesToGif(frames, {
        width: targetW,
        height: targetH,
        fps: 8,
        loopCount: 0,
      });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = `simuview-fdtd-wave-${fdtdConfig.structure}.gif`;
      a.click();
      URL.revokeObjectURL(url);
      flashNotice(`Exported ${frames.length}-frame FDTD Wave GIF`);
    } finally {
      setExportingGif(false);
    }
  }, [sliceHistory, exportingGif, fdtdConfig.structure, fdtdDisplay, flashNotice]);

  const fdtdConvergenceSeries = useMemo(
    () => [
      {
        id: 'energy-db',
        label: 'Field Energy (dB)',
        color: '#38bdf8',
        xs: fdtdConvergence.map((s) => s.timeFs),
        ys: fdtdConvergence.map((s) => s.energyDb),
        unit: 'dB',
      },
    ],
    [fdtdConvergence],
  );

  const fdtdBroadbandSeries = useMemo(() => {
    const bb = fdtdNtff?.broadbandSpectrum;
    if (!bb || bb.points.length === 0) return [];
    return [
      {
        id: 'trans',
        label: 'Transmission T(λ)',
        color: '#38bdf8',
        xs: bb.points.map((p) => p.wavelengthNm),
        ys: bb.points.map((p) => p.transmissionFrac),
      },
      {
        id: 'refl',
        label: 'Reflection R(λ)',
        color: '#fbbf24',
        xs: bb.points.map((p) => p.wavelengthNm),
        ys: bb.points.map((p) => p.reflectionFrac),
        dashed: true,
      },
      {
        id: 'abs',
        label: 'Loss / Abs A(λ)',
        color: '#f472b6',
        xs: bb.points.map((p) => p.wavelengthNm),
        ys: bb.points.map((p) => Math.max(0, 1 - p.transmissionFrac - p.reflectionFrac)),
        dashed: true,
      },
    ];
  }, [fdtdNtff?.broadbandSpectrum]);

  return (
    <div className="plab-shell">
      <div className="plab-topbar">
        <div className="plab-brand">
          <Cpu size={14} className="plab-accent-icon" />
          <span className="plab-title">Maxwell &amp; Photonic Solver Suite</span>
          <span className="plab-subtitle">
            2D FDE · Electrostatic Laplace · 2.5D BPM · 3D WebGPU FDTD + NTFF
          </span>
          <span
            className="plab-sim-badge is-sim"
            title="Active 3D Chip Material Stack & Polarization driving FDE / BPM / 3D FDTD solvers"
            data-testid="plab-material-stack-pill"
          >
            {activeStackSummary}
          </span>
        </div>

        <div className="plab-tabs" role="tablist">
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'fde'}
            className={`plab-tab${activeTab === 'fde' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('fde')}
          >
            <Layers size={13} />
            <span>2D FDE &amp; TFLN EO</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'bpm'}
            className={`plab-tab${activeTab === 'bpm' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('bpm')}
          >
            <Waves size={13} />
            <span>2.5D BPM (MMI / Y)</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'fdtd'}
            className={`plab-tab${activeTab === 'fdtd' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('fdtd')}
          >
            <Zap size={13} />
            <span>3D FDTD &amp; NTFF</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'circuit'}
            className={`plab-tab${activeTab === 'circuit' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('circuit')}
          >
            <Activity size={13} />
            <span>Circuit S-Matrix</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'cad'}
            className={`plab-tab${activeTab === 'cad' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('cad')}
            data-testid="plab-tab-cad"
          >
            <Box size={13} />
            <span>EM CAD Tree</span>
          </button>
          <button
            type="button"
            role="tab"
            aria-selected={activeTab === 'sweep'}
            className={`plab-tab${activeTab === 'sweep' ? ' is-active' : ''}`}
            onClick={() => setActiveTab('sweep')}
            data-testid="plab-tab-sweep"
          >
            <TrendingUp size={13} />
            <span>Sweeps &amp; Opt</span>
          </button>
        </div>
      </div>

      {statusNotice && (
        <div className="plab-toast" role="status">
          <Check size={14} />
          <span>{statusNotice}</span>
        </div>
      )}

      {/* Persistent Target Component / Interface Bar */}
      <div className="plab-target-bar" data-testid="plab-target-bar">
        <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
          <Target size={13} className="plab-accent-icon" />
          <span className="plab-card-label" style={{ margin: 0 }}>
            Target Component / Interface
          </span>
        </div>
        <select
          className="plab-target-select"
          aria-label="Target component or interface for simulation linking"
          data-testid="plab-target-select"
          value={selectedTargetId}
          onChange={(e) => {
            userPinnedTargetRef.current = true;
            setSelectedTargetId(e.target.value);
          }}
        >
          {linkTargetOptions.some((o) => o.group === 'connections') && (
            <optgroup label="Fiber → Chip & Optical Links">
              {linkTargetOptions
                .filter((o) => o.group === 'connections')
                .map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
            </optgroup>
          )}
          {linkTargetOptions.some((o) => o.group === 'nodes') && (
            <optgroup label="Circuit Components (Nodes)">
              {linkTargetOptions
                .filter((o) => o.group === 'nodes')
                .map((opt) => (
                  <option key={opt.id} value={opt.id}>
                    {opt.label}
                  </option>
                ))}
            </optgroup>
          )}
          <optgroup label="Global Chip Calibration">
            {linkTargetOptions
              .filter((o) => o.group === 'global')
              .map((opt) => (
                <option key={opt.id} value={opt.id}>
                  {opt.label}
                </option>
              ))}
          </optgroup>
        </select>

        {selectedTarget.kind !== 'tfln-global' && (
          <button
            type="button"
            className="plab-load-comp-btn"
            onClick={handleLoadTargetIntoSolver}
            data-testid="plab-load-component-btn"
            title="Load this component's physical geometry & refractive indices into the active solver"
          >
            <Download size={12} />
            <span>Load Component Geometry &amp; Simulate</span>
          </button>
        )}

        {selectedTargetBoundModel ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 6, flexShrink: 0 }}>
            <span
              className={`plab-sim-badge ${
                selectedTargetBoundModel.source.startsWith('simuview-') ? 'is-sim' : 'is-ext'
              }`}
              title={selectedTargetBoundModel.originDetail}
              data-testid="plab-target-bound-badge"
            >
              <Link2 size={11} />
              <span>Linked: {selectedTargetBoundModel.name}</span>
            </span>
            <button
              type="button"
              className="plab-mini-btn"
              onClick={handleUnlinkSelectedTarget}
              title="Unlink simulation model from this target"
            >
              <Unlink size={11} />
            </button>
          </div>
        ) : (
          <span className="plab-sim-badge is-analytic" data-testid="plab-target-bound-badge">
            Analytic (Unlinked)
          </span>
        )}
      </div>

      {/* ═══════════════════ TAB 1: 2D FDE MODE & TFLN EO ═══════════════════ */}
      {activeTab === 'fde' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Cross-Section Structure</div>
              <div className="plab-btn-grid">
                {(
                  [
                    ['tfln-hybrid-eo', 'TFLN Hybrid EO'],
                    ['sin-upper-strip', 'Upper 1.0µm Si₃N₄'],
                    ['sin-buried-strip', 'Buried 0.5µm Si₃N₄'],
                    ['bilevel-crosstalk', 'Bi-Level Crosstalk'],
                    ['custom-fiber', 'Custom Fiber'],
                    ['custom-waveguide', 'Custom Waveguide'],
                  ] as Array<[CrossSectionKind, string]>
                ).map(([kind, label]) => (
                  <button
                    key={kind}
                    type="button"
                    className={`plab-chip-btn${fdeConfig.kind === kind ? ' is-active' : ''}`}
                    onClick={() =>
                      setFdeConfig({
                        ...createDefaultFdeConfig(kind),
                        wavelengthNm: fdeConfig.wavelengthNm,
                      })
                    }
                  >
                    {label}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card">
              <div className="plab-card-label">Waveguide & Electrode Geometry</div>
              <label className="plab-slider-row">
                <span>Wavelength λ</span>
                <span className="hud-mono">{fdeConfig.wavelengthNm.toFixed(1)} nm</span>
                <input
                  type="range"
                  min={1520}
                  max={1580}
                  step={1}
                  value={fdeConfig.wavelengthNm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, wavelengthNm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Core Width w</span>
                <span className="hud-mono">{fdeConfig.coreWidthUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={0.35}
                  max={2.0}
                  step={0.05}
                  value={fdeConfig.coreWidthUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, coreWidthUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Core Thickness h</span>
                <span className="hud-mono">{(fdeConfig.coreHeightUm * 1000).toFixed(0)} nm</span>
                <input
                  type="range"
                  min={0.18}
                  max={0.5}
                  step={0.02}
                  value={fdeConfig.coreHeightUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, coreHeightUm: parseFloat(e.target.value) }))
                  }
                />
              </label>

              {fdeConfig.kind === 'tfln-hybrid-eo' && (
                <>
                  <label className="plab-slider-row">
                    <span>TFLN Slab Thickness</span>
                    <span className="hud-mono">
                      {(fdeConfig.tflnThicknessUm * 1000).toFixed(0)} nm
                    </span>
                    <input
                      type="range"
                      min={0.15}
                      max={0.6}
                      step={0.02}
                      value={fdeConfig.tflnThicknessUm}
                      onChange={(e) =>
                        setFdeConfig((c) => ({
                          ...c,
                          tflnThicknessUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>GSG Electrode Gap g</span>
                    <span className="hud-mono">{fdeConfig.electrodeGapUm.toFixed(1)} µm</span>
                    <input
                      type="range"
                      min={3.5}
                      max={11.0}
                      step={0.1}
                      value={fdeConfig.electrodeGapUm}
                      onChange={(e) =>
                        setFdeConfig((c) => ({
                          ...c,
                          electrodeGapUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>EO Shifter Length L</span>
                    <span className="hud-mono">{fdeConfig.eoLengthMm.toFixed(2)} mm</span>
                    <input
                      type="range"
                      min={1.0}
                      max={7.0}
                      step={0.1}
                      value={fdeConfig.eoLengthMm}
                      onChange={(e) =>
                        setFdeConfig((c) => ({ ...c, eoLengthMm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                </>
              )}

              {fdeConfig.kind === 'bilevel-crosstalk' && (
                <label className="plab-slider-row">
                  <span>Inter-Layer Offset</span>
                  <span className="hud-mono">{fdeConfig.crosstalkSepUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={0.5}
                    max={2.0}
                    step={0.05}
                    value={fdeConfig.crosstalkSepUm}
                    onChange={(e) =>
                      setFdeConfig((c) => ({
                        ...c,
                        crosstalkSepUm: parseFloat(e.target.value),
                      }))
                    }
                  />
                </label>
              )}

              {fdeConfig.kind === 'custom-fiber' && (
                <>
                  <label className="plab-slider-row">
                    <span>Fiber Core Diameter</span>
                    <span className="hud-mono">
                      {(fdeConfig.customFiber?.coreDiameterUm ?? 8.2).toFixed(1)} µm
                    </span>
                    <input
                      type="range"
                      min={2.0}
                      max={62.5}
                      step={0.2}
                      value={fdeConfig.customFiber?.coreDiameterUm ?? 8.2}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customFiber: {
                            coreDiameterUm: v,
                            claddingDiameterUm: c.customFiber?.claddingDiameterUm ?? 125,
                            nCore: c.customFiber?.nCore ?? 1.45,
                            nClad: c.customFiber?.nClad ?? 1.444,
                          },
                        }));
                      }}
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Fiber Cladding Diameter</span>
                    <span className="hud-mono">
                      {(fdeConfig.customFiber?.claddingDiameterUm ?? 125).toFixed(0)} µm
                    </span>
                    <input
                      type="range"
                      min={40}
                      max={250}
                      step={5}
                      value={fdeConfig.customFiber?.claddingDiameterUm ?? 125}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customFiber: {
                            coreDiameterUm: c.customFiber?.coreDiameterUm ?? 8.2,
                            claddingDiameterUm: v,
                            nCore: c.customFiber?.nCore ?? 1.45,
                            nClad: c.customFiber?.nClad ?? 1.444,
                          },
                        }));
                      }}
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Core Index n_core</span>
                    <span className="hud-mono">
                      {(fdeConfig.customFiber?.nCore ?? 1.45).toFixed(4)}
                    </span>
                    <input
                      type="range"
                      min={1.4}
                      max={2.2}
                      step={0.002}
                      value={fdeConfig.customFiber?.nCore ?? 1.45}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customFiber: {
                            coreDiameterUm: c.customFiber?.coreDiameterUm ?? 8.2,
                            claddingDiameterUm: c.customFiber?.claddingDiameterUm ?? 125,
                            nCore: v,
                            nClad: c.customFiber?.nClad ?? 1.444,
                          },
                        }));
                      }}
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Cladding Index n_clad</span>
                    <span className="hud-mono">
                      {(fdeConfig.customFiber?.nClad ?? 1.444).toFixed(4)}
                    </span>
                    <input
                      type="range"
                      min={1.35}
                      max={2.1}
                      step={0.002}
                      value={fdeConfig.customFiber?.nClad ?? 1.444}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customFiber: {
                            coreDiameterUm: c.customFiber?.coreDiameterUm ?? 8.2,
                            claddingDiameterUm: c.customFiber?.claddingDiameterUm ?? 125,
                            nCore: c.customFiber?.nCore ?? 1.45,
                            nClad: v,
                          },
                        }));
                      }}
                    />
                  </label>
                </>
              )}

              {fdeConfig.kind === 'custom-waveguide' && (
                <>
                  <label className="plab-slider-row">
                    <span>Cladding Thickness</span>
                    <span className="hud-mono">
                      {(fdeConfig.customWaveguide?.claddingThicknessUm ?? 2.0).toFixed(2)} µm
                    </span>
                    <input
                      type="range"
                      min={0.5}
                      max={6.0}
                      step={0.1}
                      value={fdeConfig.customWaveguide?.claddingThicknessUm ?? 2.0}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customWaveguide: {
                            coreWidthUm: c.customWaveguide?.coreWidthUm ?? c.coreWidthUm,
                            coreThicknessUm: c.customWaveguide?.coreThicknessUm ?? c.coreHeightUm,
                            claddingThicknessUm: v,
                            nCore: c.customWaveguide?.nCore ?? 1.996,
                            nClad: c.customWaveguide?.nClad ?? 1.444,
                            birefringenceDeltaN: c.customWaveguide?.birefringenceDeltaN ?? 0,
                          },
                        }));
                      }}
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Core Index n_core</span>
                    <span className="hud-mono">
                      {(fdeConfig.customWaveguide?.nCore ?? 1.996).toFixed(3)}
                    </span>
                    <input
                      type="range"
                      min={1.5}
                      max={3.6}
                      step={0.01}
                      value={fdeConfig.customWaveguide?.nCore ?? 1.996}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customWaveguide: {
                            coreWidthUm: c.customWaveguide?.coreWidthUm ?? c.coreWidthUm,
                            coreThicknessUm: c.customWaveguide?.coreThicknessUm ?? c.coreHeightUm,
                            claddingThicknessUm: c.customWaveguide?.claddingThicknessUm ?? 2.0,
                            nCore: v,
                            nClad: c.customWaveguide?.nClad ?? 1.444,
                            birefringenceDeltaN: c.customWaveguide?.birefringenceDeltaN ?? 0,
                          },
                        }));
                      }}
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Cladding Index n_clad</span>
                    <span className="hud-mono">
                      {(fdeConfig.customWaveguide?.nClad ?? 1.444).toFixed(3)}
                    </span>
                    <input
                      type="range"
                      min={1.0}
                      max={2.2}
                      step={0.01}
                      value={fdeConfig.customWaveguide?.nClad ?? 1.444}
                      onChange={(e) => {
                        const v = parseFloat(e.target.value);
                        setFdeConfig((c) => ({
                          ...c,
                          customWaveguide: {
                            coreWidthUm: c.customWaveguide?.coreWidthUm ?? c.coreWidthUm,
                            coreThicknessUm: c.customWaveguide?.coreThicknessUm ?? c.coreHeightUm,
                            claddingThicknessUm: c.customWaveguide?.claddingThicknessUm ?? 2.0,
                            nCore: c.customWaveguide?.nCore ?? 1.996,
                            nClad: v,
                            birefringenceDeltaN: c.customWaveguide?.birefringenceDeltaN ?? 0,
                          },
                        }));
                      }}
                    />
                  </label>
                </>
              )}
            </div>

            <div className="plab-card">
              <div className="plab-card-label">2D Fiber-to-Chip Overlap Integral</div>
              <div className="plab-seg-row">
                {(['uhna3', 'smf28', 'lensed'] as FiberCouplingPreset[]).map((fp) => (
                  <button
                    key={fp}
                    type="button"
                    className={`plab-chip-btn${fdeConfig.fiberPreset === fp ? ' is-active' : ''}`}
                    onClick={() => setFdeConfig((c) => ({ ...c, fiberPreset: fp }))}
                  >
                    {fp.toUpperCase()}
                  </button>
                ))}
              </div>
              <label className="plab-slider-row">
                <span>Lateral Offset Δx</span>
                <span className="hud-mono">{fdeConfig.fiberDxUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={-2.5}
                  max={2.5}
                  step={0.1}
                  value={fdeConfig.fiberDxUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, fiberDxUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Axial Gap z</span>
                <span className="hud-mono">{fdeConfig.fiberGapZUm.toFixed(1)} µm</span>
                <input
                  type="range"
                  min={0}
                  max={15}
                  step={0.5}
                  value={fdeConfig.fiberGapZUm}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, fiberGapZUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-check-row">
                <input
                  type="checkbox"
                  checked={fdeConfig.indexMatchGel}
                  onChange={(e) =>
                    setFdeConfig((c) => ({ ...c, indexMatchGel: e.target.checked }))
                  }
                />
                <span>Index-Matching Gel (n = 1.45, suppresses Fabry-Pérot)</span>
              </label>
            </div>

            {mode0 && (
              <div className="plab-target-diff hud-mono" data-testid="fde-target-diff">
                {selectedTarget.kind === 'conn'
                  ? `Will link IL: ${fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB (η ${(fdeSolution.fiberOverlap.overlapEfficiency * 100).toFixed(1)}%) → ${selectedTargetOption.shortLabel}`
                  : `Will link n_eff=${mode0.nEff.toFixed(4)}${fdeSolution.electrostatic ? `, V_π=${fdeSolution.electrostatic.vPiVolts.toFixed(2)} V` : ''}, IL=${fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB → ${selectedTargetOption.shortLabel}`}
              </div>
            )}

            <button
              type="button"
              className="plab-btn-primary"
              onClick={handleLinkFdeToTarget}
              disabled={!mode0}
              data-testid="fde-link-target-btn"
            >
              {selectedTarget.kind === 'tfln-global' ? <Sparkles size={13} /> : <Link2 size={13} />}
              <span>
                {selectedTarget.kind === 'tfln-global'
                  ? 'Push FDE & V_π Calibration to TFLN 4×4 Chip'
                  : `Link FDE Result to ${selectedTargetOption.shortLabel}`}
              </span>
            </button>
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi">
                <span className="plab-kpi-label">
                  Fundamental n_eff ({activeMaterialStack.polarization === 'TM' ? 'TM' : 'TE'})
                </span>
                <span className="plab-kpi-val hud-mono">{mode0 ? mode0.nEff.toFixed(4) : '—'}</span>
                <span className="plab-kpi-sub">
                  n_g = {fdeSolution.nGroup.toFixed(3)} · D = {fdeSolution.dispersionPsNmKm.toFixed(0)} ps/nm·km
                  {fdeSolution.birefringenceDeltaNEff !== undefined &&
                    Math.abs(fdeSolution.birefringenceDeltaNEff) > 1e-5 && (
                      <>
                        {' · '}
                        <strong>
                          Δn_eff (TE−TM) = {fdeSolution.birefringenceDeltaNEff >= 0 ? '+' : ''}
                          {fdeSolution.birefringenceDeltaNEff.toFixed(4)}
                        </strong>
                      </>
                    )}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Modal Confinement</span>
                <span className="plab-kpi-val hud-mono">
                  {mode0 ? `${mode0.confinementCorePct.toFixed(1)}%` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  {fdeConfig.kind === 'tfln-hybrid-eo' && mode0
                    ? `TFLN slab: ${mode0.confinementTflnPct.toFixed(1)}% · A_eff ${mode0.effectiveAreaUm2.toFixed(2)} µm²`
                    : `MFD ${mode0?.mfdXUm.toFixed(2)} × ${mode0?.mfdYUm.toFixed(2)} µm`}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">2D Fiber Overlap Loss</span>
                <span className="plab-kpi-val hud-mono">
                  {fdeSolution.fiberOverlap.totalCouplingLossDb.toFixed(2)} dB
                </span>
                <span className="plab-kpi-sub">
                  η={(fdeSolution.fiberOverlap.overlapEfficiency * 100).toFixed(1)}% · FP [
                  {fdeSolution.fiberOverlap.fpMinLossDb.toFixed(2)}..
                  {fdeSolution.fiberOverlap.fpMaxLossDb.toFixed(2)} dB]
                </span>
              </div>
              {fdeSolution.electrostatic ? (
                <div className="plab-kpi is-highlight">
                  <span className="plab-kpi-label">Electrostatic TFLN V_π</span>
                  <span className="plab-kpi-val hud-mono">
                    {fdeSolution.electrostatic.vPiVolts.toFixed(2)} V
                  </span>
                  <span className="plab-kpi-sub">
                    V_π·L = {fdeSolution.electrostatic.vPiLCm.toFixed(2)} V·cm · Γ_EO ={' '}
                    {fdeSolution.electrostatic.eoOverlapGamma.toFixed(2)}
                  </span>
                </div>
              ) : fdeSolution.crosstalk ? (
                <div className="plab-kpi is-highlight">
                  <span className="plab-kpi-label">Bi-Level Crosstalk</span>
                  <span className="plab-kpi-val hud-mono">
                    {fdeSolution.crosstalk.crosstalkDbAtLength.toFixed(1)} dB
                  </span>
                  <span className="plab-kpi-sub">
                    L_c = {fdeSolution.crosstalk.couplingLengthUm > 9999 ? '>10 mm' : `${fdeSolution.crosstalk.couplingLengthUm.toFixed(0)} µm`} · Δn ={' '}
                    {fdeSolution.crosstalk.deltaN.toExponential(2)}
                  </span>
                </div>
              ) : (
                <div className="plab-kpi">
                  <span className="plab-kpi-label">Solve Time (2D FDE)</span>
                  <span className="plab-kpi-val hud-mono">{fdeSolution.solveTimeMs.toFixed(1)} ms</span>
                  <span className="plab-kpi-sub">
                    Grid {fdeSolution.nx}×{fdeSolution.ny} · Inverse Iter + SOR
                  </span>
                </div>
              )}
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  2D Transverse Field Map — {fdeConfig.kind}
                </div>
                <div className="plab-seg-inline">
                  {(
                    [
                      ['te0', 'TE₀ |E|²'],
                      ['te1', fdeConfig.kind === 'bilevel-crosstalk' ? 'Odd Supermode' : 'TE₁ |E|²'],
                      ...(fdeSolution.electrostatic ? [['rf-ex', 'RF Field E_x']] : []),
                      ['fiber', 'Fiber Overlap'],
                      ['index', 'Index n(x,y)'],
                    ] as Array<[FdeViewMode, string]>
                  ).map(([vm, lbl]) => (
                    <button
                      key={vm}
                      type="button"
                      className={`plab-mini-btn${fdeView === vm ? ' is-active' : ''}`}
                      onClick={() => setFdeView(vm)}
                    >
                      {lbl}
                    </button>
                  ))}
                </div>
              </div>
              <div className="plab-roi-toolbar">
                <button
                  type="button"
                  className={`plab-mini-btn${fdeRoiEnabled ? ' is-active' : ''}`}
                  onClick={() => setFdeRoiEnabled((v) => !v)}
                  data-testid="fde-roi-toggle-btn"
                >
                  <Crop size={11} />
                  <span>{fdeRoiEnabled ? 'Hide ROI Square' : 'Select ROI Square'}</span>
                </button>
                <select
                  className="plab-fit-select"
                  aria-label="Fit FDE ROI to chip geometry"
                  data-testid="fde-fit-geometry-select"
                  value={fdeFitPreset}
                  onChange={(e) => {
                    const val = e.target.value;
                    setFdeFitPreset(val);
                    if (val === 'whole') {
                      setFdeConfig((c) => ({ ...c, roi: undefined }));
                      setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.48, h: 0.48 });
                      flashNotice('Fit FDE to Whole Cross-Section');
                      return;
                    }
                    const roiMap: Record<string, CrossSectionRoiUm> = {
                      core: { centerXUm: 0, centerYUm: 0.15, widthUm: 1.8, heightUm: 1.4 },
                      'core-cladding': { centerXUm: 0, centerYUm: 0.15, widthUm: 3.4, heightUm: 2.8 },
                      'eo-electrodes': { centerXUm: 0, centerYUm: 0.1, widthUm: 6.0, heightUm: 3.2 },
                    };
                    const nextRoi = roiMap[val] ?? roiMap.core;
                    setFdeRoiEnabled(true);
                    setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.62, h: 0.62 });
                    setFdeConfig((c) => ({ ...c, roi: nextRoi }));
                    flashNotice(
                      `Fit FDE ROI to ${val} (${nextRoi.widthUm.toFixed(1)} × ${nextRoi.heightUm.toFixed(1)} µm)`,
                    );
                  }}
                >
                  <option value="whole">Fit: Whole Cross-Section</option>
                  <option value="core">Fit: Auto-Fit to Core</option>
                  <option value="core-cladding">Fit: Core + Cladding</option>
                  <option value="eo-electrodes">Fit: EO Electrodes &amp; Core</option>
                </select>
                {fdeRoiEnabled && (
                  <>
                    <span className="plab-roi-readout hud-mono" data-testid="fde-roi-readout">
                      ROI: ({fdeRoiPhysical.centerXUm.toFixed(2)}, {fdeRoiPhysical.centerYUm.toFixed(2)}) µm ·{' '}
                      {fdeRoiPhysical.widthUm.toFixed(2)} × {fdeRoiPhysical.heightUm.toFixed(2)} µm
                    </span>
                    <button
                      type="button"
                      className="plab-mini-btn is-active"
                      onClick={() => {
                        setFdeConfig((c) => ({ ...c, roi: fdeRoiPhysical }));
                        setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.6, h: 0.6 });
                        flashNotice(
                          `Solved 2D FDE inside ROI (${fdeRoiPhysical.widthUm.toFixed(2)} × ${fdeRoiPhysical.heightUm.toFixed(2)} µm)`,
                        );
                      }}
                      data-testid="fde-roi-apply-btn"
                    >
                      Simulate Selected Square
                    </button>
                  </>
                )}
                {(fdeConfig.roi || fdeRoiEnabled) && (
                  <button
                    type="button"
                    className="plab-mini-btn"
                    onClick={() => {
                      setFdeFitPreset('whole');
                      setFdeConfig((c) => ({ ...c, roi: undefined }));
                      setFdeRoiDraft({ cx: 0.5, cy: 0.5, w: 0.48, h: 0.48 });
                      flashNotice('Reset 2D FDE to full cross-section domain');
                    }}
                    data-testid="fde-roi-reset-btn"
                  >
                    Reset Full Cross-Section
                  </button>
                )}
              </div>
              <div
                ref={fdeRoiWrapRef}
                className="plab-canvas-roi-wrap"
                onPointerMove={(e) =>
                  applyRoiPointerMove(e, fdeRoiWrapRef.current, fdeRoiDragRef.current, setFdeRoiDraft)
                }
                onPointerUp={() => {
                  fdeRoiDragRef.current = null;
                }}
                onPointerCancel={() => {
                  fdeRoiDragRef.current = null;
                }}
              >
                <canvas
                  ref={fdeCanvasRef}
                  width={680}
                  height={430}
                  className="plab-canvas"
                />
                {fdeRoiEnabled && (
                  <div
                    className="plab-roi-box"
                    data-testid="fde-roi-box"
                    style={{
                      left: `${(fdeRoiDraft.cx - fdeRoiDraft.w * 0.5) * 100}%`,
                      top: `${(fdeRoiDraft.cy - fdeRoiDraft.h * 0.5) * 100}%`,
                      width: `${fdeRoiDraft.w * 100}%`,
                      height: `${fdeRoiDraft.h * 100}%`,
                    }}
                    onPointerDown={(e) => {
                      e.preventDefault();
                      fdeRoiWrapRef.current?.setPointerCapture(e.pointerId);
                      fdeRoiDragRef.current = {
                        mode: 'move',
                        startX: e.clientX,
                        startY: e.clientY,
                        orig: { ...fdeRoiDraft },
                      };
                    }}
                  >
                    <span className="plab-roi-tag hud-mono">
                      {fdeRoiPhysical.widthUm.toFixed(1)}×{fdeRoiPhysical.heightUm.toFixed(1)} µm
                    </span>
                    <div
                      className="plab-roi-handle"
                      data-testid="fde-roi-handle"
                      title="Drag to resize ROI square"
                      onPointerDown={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        fdeRoiWrapRef.current?.setPointerCapture(e.pointerId);
                        fdeRoiDragRef.current = {
                          mode: 'resize',
                          startX: e.clientX,
                          startY: e.clientY,
                          orig: { ...fdeRoiDraft },
                        };
                      }}
                    />
                  </div>
                )}
              </div>
            </div>
          </section>
        </div>
      )}

      {/* ═══════════════════ TAB 2: 2.5D BPM (MMI / Y-BRANCH) ═══════════════════ */}
      {activeTab === 'bpm' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Photonic Microstructure</div>
              <div className="plab-btn-grid">
                {(
                  [
                    ['mmi-1x2', '1×2 MMI Splitter'],
                    ['y-junction', 'Adiabatic Y-Branch'],
                    ['directional-coupler', 'Directional Coupler'],
                    ['mode-taper', '1.0→0.5µm Taper'],
                  ] as Array<[BpmDeviceKind, string]>
                ).map(([dev, lbl]) => (
                  <button
                    key={dev}
                    type="button"
                    className={`plab-chip-btn${bpmConfig.device === dev ? ' is-active' : ''}`}
                    onClick={() =>
                      setBpmConfig({
                        ...createDefaultBpmConfig(dev),
                        wavelengthNm: bpmConfig.wavelengthNm,
                      })
                    }
                  >
                    {lbl}
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card">
              <div className="plab-card-label">BPM Geometry Parameters</div>
              <label className="plab-slider-row">
                <span>Wavelength λ</span>
                <span className="hud-mono">{bpmConfig.wavelengthNm.toFixed(1)} nm</span>
                <input
                  type="range"
                  min={1520}
                  max={1580}
                  step={1}
                  value={bpmConfig.wavelengthNm}
                  onChange={(e) =>
                    setBpmConfig((c) => ({ ...c, wavelengthNm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Slab Effective Index n_r</span>
                <span className="hud-mono">{bpmConfig.nCore.toFixed(3)}</span>
                <input
                  type="range"
                  min={1.4}
                  max={3.6}
                  step={0.005}
                  value={bpmConfig.nCore}
                  onChange={(e) =>
                    setBpmConfig((c) => ({ ...c, nCore: parseFloat(e.target.value) }))
                  }
                />
              </label>
              <button
                type="button"
                className="plab-btn-ghost"
                style={{ width: '100%' }}
                onClick={() => {
                  const nCoreStack = evaluateLayerScalarForPolarization(
                    activeMaterialStack.core,
                    bpmConfig.wavelengthNm,
                    activeMaterialStack.polarization,
                  );
                  const nCladStack = evaluateLayerScalarForPolarization(
                    activeMaterialStack.box,
                    bpmConfig.wavelengthNm,
                    activeMaterialStack.polarization,
                  );
                  setBpmConfig((c) => ({
                    ...c,
                    nCore: Number(Math.min(3.6, Math.max(1.4, nCoreStack)).toFixed(3)),
                    nClad: Number(Math.min(2.2, Math.max(1.0, nCladStack)).toFixed(3)),
                  }));
                  flashNotice(
                    `Synced BPM indices from 3D Chip Stack (n_core=${nCoreStack.toFixed(3)}, n_clad=${nCladStack.toFixed(3)})`,
                  );
                }}
                data-testid="bpm-sync-stack-btn"
              >
                <Layers size={12} />
                <span>Sync n_r / n_clad from 3D Chip Stack</span>
              </button>
              <label className="plab-slider-row">
                <span>Access WG Width</span>
                <span className="hud-mono">{bpmConfig.accessWidthUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={0.5}
                  max={1.8}
                  step={0.05}
                  value={bpmConfig.accessWidthUm}
                  onChange={(e) =>
                    setBpmConfig((c) => ({ ...c, accessWidthUm: parseFloat(e.target.value) }))
                  }
                />
              </label>

              {bpmConfig.device === 'mmi-1x2' && (
                <>
                  <label className="plab-slider-row">
                    <span>MMI Width W_MMI</span>
                    <span className="hud-mono">{bpmConfig.mmiWidthUm.toFixed(2)} µm</span>
                    <input
                      type="range"
                      min={3.5}
                      max={10.0}
                      step={0.1}
                      value={bpmConfig.mmiWidthUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({
                          ...c,
                          mmiWidthUm: parseFloat(e.target.value),
                          portOffsetUm: Number((parseFloat(e.target.value) * 0.25).toFixed(2)),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>MMI Length L_MMI</span>
                    <span className="hud-mono">{bpmConfig.mmiLengthUm.toFixed(1)} µm</span>
                    <input
                      type="range"
                      min={8.0}
                      max={55.0}
                      step={0.2}
                      value={bpmConfig.mmiLengthUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({ ...c, mmiLengthUm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                  <button
                    type="button"
                    className="plab-btn-ghost"
                    style={{ width: '100%' }}
                    onClick={() =>
                      setBpmConfig((c) => ({
                        ...c,
                        mmiLengthUm: Number(bpmSolution.optimalMmiLengthUm.toFixed(1)),
                        portOffsetUm: Number((c.mmiWidthUm * 0.25).toFixed(2)),
                      }))
                    }
                  >
                    <Sparkles size={12} />
                    <span>Auto-Tune L = 3L_π/8 ({bpmSolution.optimalMmiLengthUm.toFixed(1)} µm)</span>
                  </button>
                </>
              )}

              {(bpmConfig.device === 'y-junction' || bpmConfig.device === 'directional-coupler') && (
                <>
                  <label className="plab-slider-row">
                    <span>Active Length</span>
                    <span className="hud-mono">{bpmConfig.branchLengthUm.toFixed(1)} µm</span>
                    <input
                      type="range"
                      min={10}
                      max={55}
                      step={0.5}
                      value={bpmConfig.branchLengthUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({
                          ...c,
                          branchLengthUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>
                      {bpmConfig.device === 'y-junction' ? 'Crotch Bluntness' : 'Coupling Gap'}
                    </span>
                    <span className="hud-mono">{(bpmConfig.gapOrBluntUm * 1000).toFixed(0)} nm</span>
                    <input
                      type="range"
                      min={0.04}
                      max={0.6}
                      step={0.02}
                      value={bpmConfig.gapOrBluntUm}
                      onChange={(e) =>
                        setBpmConfig((c) => ({
                          ...c,
                          gapOrBluntUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>
                </>
              )}

              {bpmConfig.device === 'mode-taper' && (
                <label className="plab-slider-row">
                  <span>Output Taper Width</span>
                  <span className="hud-mono">{bpmConfig.taperOutWidthUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={0.35}
                    max={2.0}
                    step={0.05}
                    value={bpmConfig.taperOutWidthUm}
                    onChange={(e) =>
                      setBpmConfig((c) => ({
                        ...c,
                        taperOutWidthUm: parseFloat(e.target.value),
                      }))
                    }
                  />
                </label>
              )}
            </div>

            <div className="plab-target-diff hud-mono" data-testid="bpm-target-diff">
              Will link IL: {bpmSolution.excessLossDb.toFixed(2)} dB (imb{' '}
              {bpmSolution.imbalanceDb.toFixed(2)} dB) → {selectedTargetOption.shortLabel}
            </div>

            <button
              type="button"
              className="plab-btn-primary"
              onClick={handleLinkBpmToTarget}
              data-testid="bpm-link-target-btn"
            >
              {selectedTarget.kind === 'tfln-global' ? <Sparkles size={13} /> : <Link2 size={13} />}
              <span>
                {selectedTarget.kind === 'tfln-global'
                  ? 'Push 1×2 Loss & Imbalance to 1×16 TFLN Tree'
                  : `Link BPM Result to ${selectedTargetOption.shortLabel}`}
              </span>
            </button>
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi">
                <span className="plab-kpi-label">Port Split (Top / Bot)</span>
                <span className="plab-kpi-val hud-mono">
                  {(bpmSolution.topPortPower * 100).toFixed(1)}% /{' '}
                  {(bpmSolution.botPortPower * 100).toFixed(1)}%
                </span>
                <span className="plab-kpi-sub">
                  Total T = {(bpmSolution.totalTransmission * 100).toFixed(1)}% · Δφ ={' '}
                  {bpmSolution.phaseDiffDeg.toFixed(1)}°
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Single-Stage Excess Loss</span>
                <span className="plab-kpi-val hud-mono">
                  {bpmSolution.excessLossDb.toFixed(2)} dB
                </span>
                <span className="plab-kpi-sub">
                  Imbalance: {bpmSolution.imbalanceDb.toFixed(3)} dB
                </span>
              </div>
              <div className="plab-kpi is-highlight">
                <span className="plab-kpi-label">4-Stage 1×16 Tree Cascade</span>
                <span className="plab-kpi-val hud-mono">
                  {bpmSolution.tree1x16ExcessLossDb.toFixed(2)} dB
                </span>
                <span className="plab-kpi-sub">
                  Worst-case 16-ch imbalance: ±{bpmSolution.tree1x16MaxImbalanceDb.toFixed(2)} dB
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Beat Length L_π</span>
                <span className="plab-kpi-val hud-mono">{bpmSolution.lPiEstimateUm.toFixed(1)} µm</span>
                <span className="plab-kpi-sub">
                  3L_π/8 = {bpmSolution.optimalMmiLengthUm.toFixed(1)} µm · {bpmSolution.solveTimeMs.toFixed(1)} ms
                </span>
              </div>
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  2.5D Crank-Nicolson BPM Propagation |E(x, z)|² (Dielectric Outlines Overlaid)
                </div>
              </div>
              <canvas
                ref={bpmFieldCanvasRef}
                width={680}
                height={265}
                className="plab-canvas"
              />
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  C-Band Wavelength Passband (1520 – 1580 nm)
                </div>
              </div>
              <canvas
                ref={bpmSweepCanvasRef}
                width={680}
                height={155}
                className="plab-canvas"
              />
            </div>
          </section>
        </div>
      )}

      {/* ═══════════════════ TAB 3: 3D WEBGPU MAXWELL FDTD & NTFF ═══════════════════ */}
      {activeTab === 'fdtd' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            {/* Solver Engine & Structure Dropdown + 1-Click Fresnel Benchmark */}
            <div className="plab-card">
              <div className="plab-card-label">3D WebGPU FDTD Engine &amp; Structure</div>
              <div className="plab-seg-row">
                <button
                  type="button"
                  className={`plab-chip-btn${fdtdEngine === 'webgpu-3d' ? ' is-active' : ''}`}
                  disabled={!webgpuCtx?.available}
                  title={
                    webgpuCtx?.available
                      ? `Hardware-accelerated 3D WebGPU WGSL (${webgpuCtx.adapterName})`
                      : webgpuCtx?.unavailableReason ?? 'WebGPU unavailable in this browser'
                  }
                  onClick={() => setFdtdEngine('webgpu-3d')}
                >
                  <Zap size={12} />
                  <span>3D WebGPU</span>
                </button>
                <button
                  type="button"
                  className={`plab-chip-btn${fdtdEngine === 'cpu-2d' ? ' is-active' : ''}`}
                  onClick={() => {
                    webgpuSolverRef.current?.dispose();
                    webgpuSolverRef.current = null;
                    setFdtdEngine('cpu-2d');
                  }}
                >
                  <Cpu size={12} />
                  <span>2D CPU Fallback</span>
                </button>
              </div>

              <label className="plab-select-wrap">
                <span>Photonic Structure / Benchmark</span>
                <select
                  className="plab-select"
                  value={fdtdConfig.structure}
                  data-testid="fdtd-structure-select"
                  onChange={(e) => {
                    const st = e.target.value as FdtdLabStructure;
                    const next = createDefaultFdtdLabConfig(st);
                    setFdtdConfig((prev) => ({
                      ...next,
                      wavelengthNm: prev.wavelengthNm,
                      sourceMode: prev.sourceMode ?? 'cw',
                      broadbandFreqCount: prev.broadbandFreqCount ?? 13,
                    }));
                  }}
                >
                  {FDTD_STRUCTURE_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <div className="plab-sellmeier-strip hud-mono">
                <span>Si₃N₄ {sellmeierAtLambda.nSi3N4.toFixed(4)}</span>
                <span>SiO₂ {sellmeierAtLambda.nSiO2.toFixed(4)}</span>
                <span>Si {sellmeierAtLambda.nSi.toFixed(3)}</span>
                <span>LiNbO₃ {sellmeierAtLambda.nTflnE.toFixed(4)}</span>
              </div>
            </div>

            {/* Broadband C-Band Pulse DFT & Dispersive ADE Metal Controls */}
            <div className="plab-card" data-testid="fdtd-broadband-ade-card">
              <div className="plab-card-label">Excitation &amp; Dispersive ADE Metals</div>
              <div className="plab-seg-row">
                {(
                  [
                    ['cw', 'Single-λ CW', 'fdtd-mode-cw'],
                    ['broadband-pulse', 'Broadband C-Band', 'fdtd-mode-broadband'],
                  ] as Array<[FdtdSourceMode, string, string]>
                ).map(([mode, lbl, tid]) => (
                  <button
                    key={mode}
                    type="button"
                    data-testid={tid}
                    className={`plab-chip-btn${(fdtdConfig.sourceMode ?? 'cw') === mode ? ' is-active' : ''}`}
                    onClick={() => {
                      setFdtdConfig((c) => ({
                        ...c,
                        sourceMode: mode,
                        broadbandMinNm: 1520,
                        broadbandMaxNm: 1580,
                        broadbandFreqCount: c.broadbandFreqCount ?? 13,
                      }));
                      if (mode === 'broadband-pulse') {
                        setFdtdNtffView('spectrum');
                      } else if (fdtdNtffView === 'spectrum') {
                        setFdtdNtffView('1d');
                      }
                    }}
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              {isBroadbandPulse && (
                <>
                  <div className="plab-pulse-meta hud-mono">
                    <span>1520–1580 nm C-Band</span>
                    <span>τ ≈ 8.5 fs · 1-run</span>
                  </div>
                  <div className="plab-seg-row">
                    {[9, 13, 21, 31].map((bins) => (
                      <button
                        key={bins}
                        type="button"
                        data-testid={`fdtd-bins-${bins}`}
                        className={`plab-chip-btn${(fdtdConfig.broadbandFreqCount ?? 13) === bins ? ' is-active' : ''}`}
                        onClick={() =>
                          setFdtdConfig((c) => ({ ...c, broadbandFreqCount: bins }))
                        }
                      >
                        {bins} λ
                      </button>
                    ))}
                  </div>
                </>
              )}

              <div className="plab-btn-grid">
                {(
                  [
                    ['none', 'No Metal', 'fdtd-metal-none'],
                    ['tin-heater', 'TiN Heater', 'fdtd-metal-tin'],
                    ['au-electrodes', 'Au GSG', 'fdtd-metal-au'],
                    ['tin-and-au', 'TiN + Au', 'fdtd-metal-both'],
                  ] as Array<[DispersiveMetalKind, string, string]>
                ).map(([mk, lbl, tid]) => (
                  <button
                    key={mk}
                    type="button"
                    data-testid={tid}
                    className={`plab-chip-btn${effectiveMetalMode === mk ? ' is-active' : ''}`}
                    onClick={() =>
                      setFdtdConfig((c) => ({
                        ...c,
                        metalMode: mk,
                        metalCladGapUm: c.metalCladGapUm ?? 0.45,
                      }))
                    }
                  >
                    {lbl}
                  </button>
                ))}
              </div>

              {effectiveMetalMode !== 'none' && (
                <>
                  <label className="plab-slider-row">
                    <span>SiO₂ Buffer Gap to Metal</span>
                    <span className="hud-mono">
                      {(fdtdConfig.metalCladGapUm ?? 0.45).toFixed(2)} µm
                    </span>
                    <input
                      type="range"
                      min={0.15}
                      max={1.4}
                      step={0.05}
                      data-testid="fdtd-metal-gap-slider"
                      value={fdtdConfig.metalCladGapUm ?? 0.45}
                      onChange={(e) =>
                        setFdtdConfig((c) => ({
                          ...c,
                          metalCladGapUm: parseFloat(e.target.value),
                        }))
                      }
                    />
                  </label>

                  <div className="plab-metal-strip hud-mono" data-testid="fdtd-metal-optics">
                    {(effectiveMetalMode === 'tin-heater' || effectiveMetalMode === 'tin-and-au') && (
                      <div className="plab-metal-row">
                        <span className="plab-metal-tag">
                          <span className="plab-metal-swatch is-tin" />
                          TiN ({inspectedWavelengthNm.toFixed(0)}nm)
                        </span>
                        <span>
                          n={tinOpticsAtLambda.n.toFixed(2)}+i{tinOpticsAtLambda.k.toFixed(2)} · δ={tinOpticsAtLambda.skinDepthNm.toFixed(0)}nm
                        </span>
                      </div>
                    )}
                    {(effectiveMetalMode === 'au-electrodes' || effectiveMetalMode === 'tin-and-au') && (
                      <div className="plab-metal-row">
                        <span className="plab-metal-tag">
                          <span className="plab-metal-swatch is-au" />
                          Au ({inspectedWavelengthNm.toFixed(0)}nm)
                        </span>
                        <span>
                          n={auOpticsAtLambda.n.toFixed(2)}+i{auOpticsAtLambda.k.toFixed(2)} · δ={auOpticsAtLambda.skinDepthNm.toFixed(0)}nm
                        </span>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>

            {/* Live Pre-Flight Memory & Storage Footprint Bar */}
            <FdtdMemoryBar
              estimate={fdtdMemoryEstimate}
              webgpuAvailable={Boolean(webgpuCtx?.available)}
              adapterName={webgpuCtx?.adapterName ?? 'Probing WebGPU adapter…'}
              onAutoFit={handleAutoFitGrid}
            />

            {/* 3D Yee Grid & Spatial Step Controls */}
            <div className="plab-card">
              <div className="plab-card-label">
                3D Yee Lattice ({fdtdGrid.nx}×{fdtdGrid.ny}×{fdtdGrid.nz} · 12-cell CPML)
              </div>
              <div className="plab-btn-grid">
                <button
                  type="button"
                  className="plab-chip-btn"
                  data-testid="fdtd-grid-safe-btn"
                  onClick={() => setFdtdGrid((g) => ({ ...g, nx: 96, ny: 72, nz: 64 }))}
                >
                  Safe 96×72×64
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  onClick={() => setFdtdGrid((g) => ({ ...g, nx: 160, ny: 120, nz: 80 }))}
                >
                  Fine 160×120×80
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  data-testid="fdtd-grid-confirm-btn"
                  onClick={() => setFdtdGrid((g) => ({ ...g, nx: 320, ny: 240, nz: 160 }))}
                >
                  High &gt;512 MB
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  data-testid="fdtd-grid-block-btn"
                  onClick={() => setFdtdGrid((g) => ({ ...g, nx: 384, ny: 320, nz: 288 }))}
                >
                  Max &gt;128 MB Buf
                </button>
              </div>

              <label className="plab-slider-row">
                <span>Grid Nx</span>
                <span className="hud-mono">{fdtdGrid.nx} cells</span>
                <input
                  type="range"
                  min={48}
                  max={480}
                  step={8}
                  value={fdtdGrid.nx}
                  onChange={(e) =>
                    setFdtdGrid((g) => ({ ...g, nx: parseInt(e.target.value, 10) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Grid Ny</span>
                <span className="hud-mono">{fdtdGrid.ny} cells</span>
                <input
                  type="range"
                  min={48}
                  max={384}
                  step={8}
                  value={fdtdGrid.ny}
                  onChange={(e) =>
                    setFdtdGrid((g) => ({ ...g, ny: parseInt(e.target.value, 10) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Grid Nz</span>
                <span className="hud-mono">{fdtdGrid.nz} cells</span>
                <input
                  type="range"
                  min={32}
                  max={320}
                  step={4}
                  value={fdtdGrid.nz}
                  onChange={(e) =>
                    setFdtdGrid((g) => ({ ...g, nz: parseInt(e.target.value, 10) }))
                  }
                />
              </label>
              <label className="plab-slider-row">
                <span>Spatial Step Δx = Δy = Δz</span>
                <span className="hud-mono">
                  {(fdtdGrid.dxUm * 1000).toFixed(0)} nm · Δt {courant3d.dtFs.toFixed(3)} fs
                </span>
                <input
                  type="range"
                  min={0.03}
                  max={0.1}
                  step={0.005}
                  value={fdtdGrid.dxUm}
                  onChange={(e) => {
                    const d = parseFloat(e.target.value);
                    setFdtdGrid((g) => ({ ...g, dxUm: d, dyUm: d, dzUm: d }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>VRAM Confirm Threshold</span>
                <span className="hud-mono">{vramThresholdMb} MB</span>
                <input
                  type="range"
                  min={256}
                  max={2048}
                  step={128}
                  value={vramThresholdMb}
                  onChange={(e) => setVramThresholdMb(parseInt(e.target.value, 10))}
                />
              </label>
            </div>

            {/* Run / Step / Reset Controls */}
            <div className="plab-card">
              <div className="plab-card-label">Time-Domain Simulation Controls</div>
              {activeCustomEmScene && (
                <div
                  className="plab-target-diff hud-mono"
                  style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 6 }}
                  data-testid="fdtd-custom-tree-badge"
                >
                  <span>Active: Custom EM CAD Tree ({activeCustomEmScene.length} objs)</span>
                  <button
                    type="button"
                    className="plab-mini-btn"
                    onClick={() => {
                      setActiveCustomEmScene(null);
                      flashNotice('Reverted FDTD geometry to standard preset templates');
                    }}
                  >
                    Revert
                  </button>
                </div>
              )}
              <button
                type="button"
                className="plab-btn-primary"
                disabled={fdtdMemoryEstimate.status === 'blocked'}
                onClick={handleRunFdtdSimulation}
                data-testid="fdtd-run-btn"
              >
                <Play size={13} />
                <span>
                  {fdtdMemoryEstimate.status === 'blocked'
                    ? 'Run Disabled (Exceeds GPU Limit)'
                    : 'Run Simulation'}
                </span>
              </button>

              <div className="plab-seg-row">
                <button
                  type="button"
                  className={`plab-chip-btn${fdtdPlaying ? ' is-active' : ''}`}
                  onClick={() => {
                    if (fdtdPlaying) {
                      setFdtdPlaying(false);
                    } else {
                      handleResumeFdtdFromTaskManager();
                    }
                  }}
                >
                  {fdtdPlaying ? <Pause size={12} /> : <Play size={12} />}
                  <span>{fdtdPlaying ? 'Pause' : 'Resume'}</span>
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  onClick={() => {
                    if (fdtdEngine === 'webgpu-3d' && webgpuSolverRef.current) {
                      const gs = webgpuSolverRef.current;
                      void (async () => {
                        await gs.stepBatch(200, fdtdSliceAxis, activeSliceIndex, fdtdDisplay);
                        const [sf, ntff] = await Promise.all([
                          gs.extractLiveSlice(fdtdSliceAxis, activeSliceIndex, fdtdDisplay),
                          gs.readDftAndExtractNtff(clampedFreqBin),
                        ]);
                        setFdtdNtff(ntff);
                        if (sf) draw3dSliceFrame(sf, ntff);
                      })();
                      return;
                    }
                    const s = fdtdSolverRef.current;
                    if (!s) return;
                    s.step(320);
                    const ntff = s.extractNtffAndMetrics(isBroadbandPulse ? clampedFreqBin : 0);
                    setFdtdNtff(ntff);
                    drawFdtdAndNtff(s, ntff);
                  }}
                >
                  <FastForward size={12} />
                  <span>+320</span>
                </button>
                <button
                  type="button"
                  className="plab-chip-btn"
                  onClick={() => {
                    if (fdtdEngine === 'webgpu-3d') {
                      handleRunFdtdSimulation();
                      return;
                    }
                    const s = fdtdSolverRef.current;
                    if (!s) return;
                    fdtdCancelledRef.current = false;
                    s.resetFields();
                    s.step(isBroadbandPulse ? 480 : 180);
                    const ntff = s.extractNtffAndMetrics(isBroadbandPulse ? clampedFreqBin : 0);
                    setFdtdNtff(ntff);
                    drawFdtdAndNtff(s, ntff);
                    setFdtdPlaying(true);
                    syncFdtdTask('running', s.stepCount, fdtdTargetStepsRef.current, true);
                  }}
                >
                  <RotateCcw size={12} />
                  <span>Reset</span>
                </button>
              </div>
              <div className="plab-eta-strip hud-mono" data-testid="fdtd-inline-eta">
                <div className="plab-eta-head">
                  <span>
                    Step {fdtdRunHud.step.toLocaleString()} / {fdtdRunHud.target.toLocaleString()}
                  </span>
                  <span>{fdtdRunHud.etaText}</span>
                </div>
                <div className="plab-eta-track" aria-hidden="true">
                  <div
                    className={`plab-eta-fill is-${fdtdRunHud.status}`}
                    style={{
                      width: `${Math.min(100, Math.round((fdtdRunHud.step / Math.max(1, fdtdRunHud.target)) * 100))}%`,
                    }}
                  />
                </div>
              </div>
            </div>

            {/* Aperture & Dispersion Geometry Controls */}
            <div className="plab-card">
              <div className="plab-card-label">Aperture &amp; Wavelength Parameters</div>
              <label className="plab-slider-row">
                <span>Wavelength λ</span>
                <span className="hud-mono">{fdtdConfig.wavelengthNm.toFixed(1)} nm</span>
                <input
                  type="range"
                  min={1520}
                  max={1580}
                  step={2}
                  value={fdtdConfig.wavelengthNm}
                  onChange={(e) => {
                    const lam = parseFloat(e.target.value);
                    const sell = sellmeierMaterials(lam);
                    setFdtdConfig((c) => ({
                      ...c,
                      wavelengthNm: lam,
                      nCore: Number(sell.nSi3N4.toFixed(4)),
                      nClad: Number(sell.nSiO2.toFixed(4)),
                    }));
                  }}
                />
              </label>
              <label className="plab-slider-row">
                <span>Emitter Aperture Width</span>
                <span className="hud-mono">{fdtdConfig.emitterWidthUm.toFixed(2)} µm</span>
                <input
                  type="range"
                  min={0.45}
                  max={2.4}
                  step={0.05}
                  value={fdtdConfig.emitterWidthUm}
                  onChange={(e) =>
                    setFdtdConfig((c) => ({ ...c, emitterWidthUm: parseFloat(e.target.value) }))
                  }
                />
              </label>
              {fdtdConfig.structure === 'emitter-unit-cell-3x' && (
                <label className="plab-slider-row">
                  <span>Lattice Pitch d</span>
                  <span className="hud-mono">{fdtdConfig.pitchUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={1.4}
                    max={3.2}
                    step={0.05}
                    value={fdtdConfig.pitchUm}
                    onChange={(e) =>
                      setFdtdConfig((c) => ({ ...c, pitchUm: parseFloat(e.target.value) }))
                    }
                  />
                </label>
              )}
              {fdtdConfig.structure === 'surface-grating-emitter' && (
                <label className="plab-slider-row">
                  <span>Grating Period Λ</span>
                  <span className="hud-mono">{fdtdConfig.gratingPeriodUm.toFixed(2)} µm</span>
                  <input
                    type="range"
                    min={0.65}
                    max={1.3}
                    step={0.02}
                    value={fdtdConfig.gratingPeriodUm}
                    onChange={(e) =>
                      setFdtdConfig((c) => ({
                        ...c,
                        gratingPeriodUm: parseFloat(e.target.value),
                      }))
                    }
                  />
                </label>
              )}
              {fdtdConfig.structure === 'edge-coupler' && (
                <>
                  <label className="plab-slider-row">
                    <span>Air Gap z</span>
                    <span className="hud-mono">{fdtdConfig.gapZUm.toFixed(2)} µm</span>
                    <input
                      type="range"
                      min={0.1}
                      max={3.6}
                      step={0.1}
                      value={fdtdConfig.gapZUm}
                      onChange={(e) =>
                        setFdtdConfig((c) => ({ ...c, gapZUm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                  <label className="plab-slider-row">
                    <span>Lateral Offset Δy</span>
                    <span className="hud-mono">{fdtdConfig.offsetYUm.toFixed(2)} µm</span>
                    <input
                      type="range"
                      min={-1.8}
                      max={1.8}
                      step={0.1}
                      value={fdtdConfig.offsetYUm}
                      onChange={(e) =>
                        setFdtdConfig((c) => ({ ...c, offsetYUm: parseFloat(e.target.value) }))
                      }
                    />
                  </label>
                </>
              )}
            </div>

            {fdtdNtff && (
              <div className="plab-target-diff hud-mono" data-testid="fdtd-target-diff">
                Will link IL:{' '}
                {(-10 * Math.log10(Math.max(1e-6, fdtdNtff.transmissionFrac))).toFixed(2)} dB · RL:{' '}
                {fdtdNtff.returnLossDb.toFixed(1)} dB → {selectedTargetOption.shortLabel}
              </div>
            )}

            <button
              type="button"
              className="plab-btn-primary"
              onClick={handleLinkFdtdToTarget}
              disabled={!fdtdNtff}
              data-testid="fdtd-push-calibration-btn"
            >
              {selectedTarget.kind === 'tfln-global' ? <Radio size={13} /> : <Link2 size={13} />}
              <span>
                {selectedTarget.kind === 'tfln-global'
                  ? 'Push Calibration to TFLN 4×4 OPA & Far-Field'
                  : `Link FDTD Result to ${selectedTargetOption.shortLabel}`}
              </span>
            </button>
            <button
              type="button"
              className="plab-btn-amber"
              onClick={() => setStoreModalOpen(true)}
              disabled={!fdtdNtff}
              data-testid="fdtd-open-store-btn"
            >
              <Save size={13} />
              <span>Store / Save Results</span>
            </button>
            {params.tflnConfig.fdtdElementLabel && (
              <button type="button" className="plab-btn-ghost" onClick={handleClearFdtdPattern}>
                <RotateCcw size={12} />
                <span>Active: {params.tflnConfig.fdtdElementLabel} (Revert)</span>
              </button>
            )}
          </aside>

          <section className="plab-main">
            {gpuRecoveryBanner && (
              <div className="plab-recovery-banner" role="alert">
                <AlertTriangle size={14} />
                <span>{gpuRecoveryBanner}</span>
                <button
                  type="button"
                  className="plab-mini-btn"
                  onClick={() => setGpuRecoveryBanner(null)}
                >
                  Dismiss
                </button>
              </div>
            )}

            <div className="plab-kpi-grid">
              <div className="plab-kpi is-highlight">
                <span className="plab-kpi-label">NTFF 3-dB Acceptance</span>
                <span className="plab-kpi-val hud-mono">
                  {fdtdNtff ? `${fdtdNtff.beamwidth3dBDeg.toFixed(0)}°` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  {fdtdNtff?.ntff2D
                    ? `AZ ${fdtdNtff.ntff2D.beamwidthAz3dBDeg.toFixed(0)}° × EL ${fdtdNtff.ntff2D.beamwidthEl3dBDeg.toFixed(0)}°`
                    : `Peak: ${fdtdNtff ? `${fdtdNtff.peakAngleDeg >= 0 ? '+' : ''}${fdtdNtff.peakAngleDeg}°` : '—'}`}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Forward / Radiated T</span>
                <span className="plab-kpi-val hud-mono">
                  {fdtdNtff ? `${(fdtdNtff.transmissionFrac * 100).toFixed(1)}%` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  IL:{' '}
                  {fdtdNtff
                    ? `${(-10 * Math.log10(Math.max(1e-3, fdtdNtff.transmissionFrac))).toFixed(2)} dB`
                    : '—'}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">
                  {effectiveMetalMode !== 'none'
                    ? 'ADE Metal / Radiation Loss'
                    : 'Facet Return Loss |S₁₁|'}
                </span>
                <span className="plab-kpi-val hud-mono">
                  {effectiveMetalMode !== 'none' && fdtdNtff?.metalAbsorptionFrac !== undefined
                    ? `${(fdtdNtff.metalAbsorptionFrac * 100).toFixed(1)}%`
                    : fdtdNtff
                      ? `${fdtdNtff.returnLossDb.toFixed(1)} dB`
                      : '—'}
                </span>
                <span className="plab-kpi-sub">
                  {effectiveMetalMode !== 'none' && fdtdNtff
                    ? `|S₁₁| ${fdtdNtff.returnLossDb.toFixed(1)} dB · R=${(fdtdNtff.reflectionFrac * 100).toFixed(1)}%`
                    : `R = ${fdtdNtff ? `${(fdtdNtff.reflectionFrac * 100).toFixed(2)}%` : '—'}`}
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">
                  {isBroadbandPulse ? 'C-Band Sweep Summary' : 'Active Backend & Envelope'}
                </span>
                <span className="plab-kpi-val hud-mono" style={{ fontSize: 13 }}>
                  {isBroadbandPulse && fdtdNtff?.broadbandSpectrum
                    ? `${fdtdNtff.broadbandSpectrum.wavelengthsNm.length}-λ · Peak ${fdtdNtff.broadbandSpectrum.peakWavelengthNm.toFixed(0)}nm`
                    : `${fdtdEngine === 'webgpu-3d' ? '3D WebGPU' : '2D CPU'} · ${
                        params.tflnConfig.fdtdElementLabel ? 'Calibrated' : 'Analytic'
                      }`}
                </span>
                <span className="plab-kpi-sub">
                  {isBroadbandPulse && fdtdNtff?.broadbandSpectrum
                    ? `Mean IL ${fdtdNtff.broadbandSpectrum.meanInsertionLossDb.toFixed(2)} dB · ${
                        fdtdNtff.broadbandSpectrum.bandwidth3dBNm
                          ? `3-dB BW ${fdtdNtff.broadbandSpectrum.bandwidth3dBNm.toFixed(0)} nm`
                          : 'Broadband >60 nm'
                      }`
                    : params.tflnConfig.fdtdElementLabel ?? 'Click Push to couple into 4×4 OPA'}
                </span>
              </div>
            </div>

            {/* Fresnel Slab Benchmark Analytical Validation Panel */}
            {fdtdConfig.structure === 'fresnel-slab-benchmark' && fdtdNtff?.fresnelBenchmark && (
              <div className="plab-fresnel-card" data-testid="fdtd-fresnel-readout">
                <div className="plab-fresnel-head">
                  <span className="plab-card-label">
                    <FlaskConical size={11} style={{ marginRight: 5, verticalAlign: -1 }} />
                    Fresnel Planar Interface Benchmark · R = ((n₁ − n₂)/(n₁ + n₂))²
                  </span>
                  <span className="hud-mono plab-fresnel-err">
                    Rel. Error {fdtdNtff.fresnelBenchmark.relativeErrorPct.toFixed(2)}%
                  </span>
                </div>
                <div className="plab-fresnel-grid hud-mono">
                  <div>
                    <span className="plab-mem-k">Interface n₁ → n₂(λ)</span>
                    <span className="plab-fresnel-val">
                      {fdtdNtff.fresnelBenchmark.n1.toFixed(4)} →{' '}
                      {fdtdNtff.fresnelBenchmark.n2.toFixed(4)}
                    </span>
                  </div>
                  <div>
                    <span className="plab-mem-k">Analytical Fresnel R</span>
                    <span className="plab-fresnel-val">
                      {(fdtdNtff.fresnelBenchmark.analyticalR * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div>
                    <span className="plab-mem-k">Simulated FDTD R</span>
                    <span className="plab-fresnel-val is-cyan">
                      {(fdtdNtff.fresnelBenchmark.simulatedR * 100).toFixed(2)}%
                    </span>
                  </div>
                  <div>
                    <span className="plab-mem-k">Transmitted T (Sim / Ideal)</span>
                    <span className="plab-fresnel-val">
                      {(fdtdNtff.fresnelBenchmark.simulatedT * 100).toFixed(1)}% /{' '}
                      {(fdtdNtff.fresnelBenchmark.analyticalT * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            )}

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  {fdtdEngine === 'webgpu-3d'
                    ? '3D WebGPU Yee-Lattice Wavefield (12-Cell Cubic CPML · On-GPU 2D Slice)'
                    : 'Maxwell FDTD Wavefield (Automatic CPU 2D Fallback + 3D Sellmeier Cross-Sections)'}
                </div>
                <div className="plab-seg-inline">
                  {(['xy', 'xz', 'yz'] as FdtdSliceAxis[]).map((axis) => (
                    <button
                      key={axis}
                      type="button"
                      className={`plab-mini-btn${fdtdSliceAxis === axis ? ' is-active' : ''}`}
                      onClick={() => setFdtdSliceAxis(axis)}
                      data-testid={`fdtd-slice-${axis}`}
                    >
                      {axis.toUpperCase()}
                    </button>
                  ))}
                  <label className="plab-slice-slider hud-mono">
                    <span>#{activeSliceIndex}</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.02}
                      value={fdtdSliceFrac}
                      aria-label="Slice plane depth index"
                      onChange={(e) => setFdtdSliceFrac(parseFloat(e.target.value))}
                    />
                  </label>
                  <button
                    type="button"
                    className={`plab-mini-btn${fdtdDisplay === 'ez' ? ' is-active' : ''}`}
                    onClick={() => setFdtdDisplay('ez')}
                  >
                    Ez
                  </button>
                  <button
                    type="button"
                    className={`plab-mini-btn${fdtdDisplay === 'intensity' ? ' is-active' : ''}`}
                    onClick={() => setFdtdDisplay('intensity')}
                  >
                    |E|²
                  </button>
                </div>
              </div>
              <div className="plab-roi-toolbar">
                <button
                  type="button"
                  className={`plab-mini-btn${fdtdRoiEnabled ? ' is-active' : ''}`}
                  onClick={() => setFdtdRoiEnabled((v) => !v)}
                  data-testid="fdtd-roi-toggle-btn"
                >
                  <Crop size={11} />
                  <span>{fdtdRoiEnabled ? 'Hide ROI Square' : 'Select ROI Square'}</span>
                </button>
                <div className="plab-axis-pills" data-testid="plab-fdtd-axis-pills">
                  {(['xy', 'xz', 'yz'] as FdtdSliceAxis[]).map((axis) => (
                    <button
                      key={axis}
                      type="button"
                      className={`plab-mini-btn${fdtdSliceAxis === axis ? ' is-active' : ''}`}
                      onClick={() => setFdtdSliceAxis(axis)}
                    >
                      {axis.toUpperCase()}
                    </button>
                  ))}
                </div>
                <select
                  className="plab-fit-select"
                  aria-label="Fit FDTD ROI to chip geometry"
                  data-testid="fdtd-fit-geometry-select"
                  value={fdtdFitPreset}
                  onChange={(e) => {
                    const preset = e.target.value as FdtdFitPreset;
                    setFdtdFitPreset(preset);
                    const box = computeFdtdBoxFitPreset(preset, params);
                    onUpdateParams({ fdtdBox3D: box });
                    if (preset === 'full-chip') {
                      setFdtdConfig((c) => ({ ...c, roi: undefined }));
                      setFdtdRoiDraft({ cx: 0.5, cy: 0.5, w: 0.48, h: 0.48 });
                      flashNotice('Fit FDTD Box to Whole Chip Cross-Section');
                    } else {
                      setFdtdRoiEnabled(true);
                      setFdtdRoiDraft({ cx: 0.5, cy: 0.5, w: 0.58, h: 0.58 });
                      setFdtdConfig((c) => ({
                        ...c,
                        roi: {
                          centerXUm: box.centerXUm,
                          centerYUm: box.centerYUm,
                          widthUm: box.sizeXUm,
                          heightUm: box.sizeYUm,
                        },
                      }));
                      flashNotice(
                        `Fit FDTD 3D Box to ${preset} (${box.sizeXUm.toFixed(1)}×${box.sizeYUm.toFixed(1)}×${box.sizeZUm.toFixed(1)} µm)`,
                      );
                    }
                  }}
                >
                  <option value="full-chip">Fit: Whole Cross-Section</option>
                  <option value="core">Fit: Auto-Fit to Core</option>
                  <option value="core-cladding">Fit: Core + Cladding</option>
                  <option value="mmi-cavity">Fit: MMI Splitter Cavity</option>
                  <option value="input-facet">Fit: Input Fiber→Chip Facet</option>
                  <option value="emitter-facet">Fit: Emitting Facet</option>
                  <option value="eo-electrodes">Fit: EO Electrodes</option>
                </select>
                {onPlaceFdtdBoxIn3D && (
                  <button
                    type="button"
                    className="plab-mini-btn is-active"
                    onClick={onPlaceFdtdBoxIn3D}
                    data-testid="plab-place-3d-box-btn"
                    title="Enable the 3D FDTD solid region box on the 3D optical bench and snap to chip view"
                  >
                    Place 3D Box on 3D Chip
                  </button>
                )}
                {fdtdRoiEnabled && (
                  <>
                    <span className="plab-roi-readout hud-mono" data-testid="fdtd-roi-readout">
                      ROI: ({fdtdRoiPhysical.centerXUm.toFixed(2)}, {fdtdRoiPhysical.centerYUm.toFixed(2)}) µm ·{' '}
                      {fdtdRoiPhysical.widthUm.toFixed(2)} × {fdtdRoiPhysical.heightUm.toFixed(2)} µm
                    </span>
                    <button
                      type="button"
                      className="plab-mini-btn is-active"
                      onClick={() => {
                        setFdtdConfig((c) => ({ ...c, roi: fdtdRoiPhysical }));
                        setFdtdRoiDraft({ cx: 0.5, cy: 0.5, w: 0.6, h: 0.6 });
                        flashNotice(
                          `Recentered FDTD on ROI (${fdtdRoiPhysical.centerXUm.toFixed(2)}, ${fdtdRoiPhysical.centerYUm.toFixed(2)}) µm`,
                        );
                      }}
                      data-testid="fdtd-roi-apply-btn"
                    >
                      Simulate Selected Square
                    </button>
                  </>
                )}
                {(fdtdConfig.roi || fdtdRoiEnabled) && (
                  <button
                    type="button"
                    className="plab-mini-btn"
                    onClick={() => {
                      setFdtdFitPreset('full-chip');
                      setFdtdConfig((c) => ({ ...c, roi: undefined }));
                      setFdtdRoiDraft({ cx: 0.5, cy: 0.5, w: 0.48, h: 0.48 });
                      flashNotice('Reset FDTD to full cross-section domain');
                    }}
                    data-testid="fdtd-roi-reset-btn"
                  >
                    Reset Full Cross-Section
                  </button>
                )}
              </div>
              <div
                ref={fdtdRoiWrapRef}
                className="plab-canvas-roi-wrap"
                onPointerMove={(e) =>
                  applyRoiPointerMove(e, fdtdRoiWrapRef.current, fdtdRoiDragRef.current, setFdtdRoiDraft)
                }
                onPointerUp={() => {
                  fdtdRoiDragRef.current = null;
                }}
                onPointerCancel={() => {
                  fdtdRoiDragRef.current = null;
                }}
              >
                <canvas
                  ref={fdtdCanvasRef}
                  width={840}
                  height={240}
                  className="plab-canvas"
                />
                {fdtdRoiEnabled && (
                  <div
                    className="plab-roi-box"
                    data-testid="fdtd-roi-box"
                    style={{
                      left: `${(fdtdRoiDraft.cx - fdtdRoiDraft.w * 0.5) * 100}%`,
                      top: `${(fdtdRoiDraft.cy - fdtdRoiDraft.h * 0.5) * 100}%`,
                      width: `${fdtdRoiDraft.w * 100}%`,
                      height: `${fdtdRoiDraft.h * 100}%`,
                    }}
                    onPointerDown={(e) => {
                      e.preventDefault();
                      fdtdRoiWrapRef.current?.setPointerCapture(e.pointerId);
                      fdtdRoiDragRef.current = {
                        mode: 'move',
                        startX: e.clientX,
                        startY: e.clientY,
                        orig: { ...fdtdRoiDraft },
                      };
                    }}
                  >
                    <span className="plab-roi-tag hud-mono">
                      {fdtdRoiPhysical.widthUm.toFixed(1)}×{fdtdRoiPhysical.heightUm.toFixed(1)} µm
                    </span>
                    <div
                      className="plab-roi-handle"
                      data-testid="fdtd-roi-handle"
                      title="Drag to resize ROI square"
                      onPointerDown={(e) => {
                        e.preventDefault();
                        e.stopPropagation();
                        fdtdRoiWrapRef.current?.setPointerCapture(e.pointerId);
                        fdtdRoiDragRef.current = {
                          mode: 'resize',
                          startX: e.clientX,
                          startY: e.clientY,
                          orig: { ...fdtdRoiDraft },
                        };
                      }}
                    />
                  </div>
                )}
              </div>
              {sliceHistory.length > 0 && (
                <div className="plab-time-scrubber hud-mono" data-testid="fdtd-time-scrubber">
                  <span>
                    Wave History:{' '}
                    <strong>
                      {sliceScrubIdx !== null
                        ? `Frame ${sliceScrubIdx + 1}/${sliceHistory.length} (Step ${sliceHistory[sliceScrubIdx]?.stepCount ?? 0})`
                        : `Live (${sliceHistory.length} frames)`}
                    </strong>
                  </span>
                  <input
                    type="range"
                    min={0}
                    max={Math.max(0, sliceHistory.length - 1)}
                    step={1}
                    aria-label="Scrub captured FDTD wave propagation frames"
                    value={sliceScrubIdx ?? sliceHistory.length - 1}
                    onChange={(e) => {
                      const idx = parseInt(e.target.value, 10);
                      setFdtdPlaying(false);
                      setSliceScrubIdx(idx);
                    }}
                  />
                  {sliceScrubIdx !== null && (
                    <button
                      type="button"
                      className="plab-mini-btn"
                      onClick={() => setSliceScrubIdx(null)}
                    >
                      Live
                    </button>
                  )}
                  <button
                    type="button"
                    className="plab-mini-btn is-active"
                    disabled={exportingGif}
                    onClick={() => void handleExportWaveGif()}
                    data-testid="fdtd-export-gif-btn"
                  >
                    <Film size={11} />
                    <span>{exportingGif ? 'Encoding…' : 'Export Wave GIF'}</span>
                  </button>
                </div>
              )}
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  {fdtdNtffView === 'spectrum'
                    ? 'Broadband C-Band DFT Spectrum (1520 – 1580 nm · Single-Run Pulse)'
                    : 'Huygens Near-to-Far-Field (NTFF) Element Radiation Pattern'}
                </div>
                <div className="plab-seg-inline">
                  <button
                    type="button"
                    className={`plab-mini-btn${fdtdNtffView === '1d' ? ' is-active' : ''}`}
                    onClick={() => setFdtdNtffView('1d')}
                  >
                    1D Cut
                  </button>
                  <button
                    type="button"
                    className={`plab-mini-btn${fdtdNtffView === '2d' ? ' is-active' : ''}`}
                    onClick={() => setFdtdNtffView('2d')}
                    data-testid="fdtd-ntff-2d-btn"
                  >
                    2D Pattern
                  </button>
                  <button
                    type="button"
                    className={`plab-mini-btn${fdtdNtffView === 'spectrum' ? ' is-active' : ''}`}
                    data-testid="fdtd-spectrum-tab-btn"
                    onClick={() => {
                      if (!isBroadbandPulse) {
                        setFdtdConfig((c) => ({
                          ...c,
                          sourceMode: 'broadband-pulse',
                          broadbandMinNm: 1520,
                          broadbandMaxNm: 1580,
                          broadbandFreqCount: c.broadbandFreqCount ?? 13,
                        }));
                      }
                      setFdtdNtffView('spectrum');
                    }}
                  >
                    C-Band Spectrum
                  </button>
                  {fdtdNtffView === 'spectrum' && (
                    <button
                      type="button"
                      className="plab-mini-btn"
                      data-testid="fdtd-spectrum-units-btn"
                      onClick={() => setSpectrumUnits((u) => (u === 'pct' ? 'db' : 'pct'))}
                    >
                      {spectrumUnits === 'pct' ? '% Lin' : 'dB Log'}
                    </button>
                  )}
                </div>
              </div>
              <canvas
                ref={ntffCanvasRef}
                width={840}
                height={155}
                className="plab-canvas"
                data-testid="fdtd-analysis-canvas"
              />
              {isBroadbandPulse && fdtdNtff?.broadbandSpectrum && (
                <>
                  <div className="plab-spectrum-inspect hud-mono">
                    <span>
                      Inspect DFT Bin #{clampedFreqBin + 1}/{fdtdNtff.broadbandSpectrum.wavelengthsNm.length}:{' '}
                      <strong>{inspectedWavelengthNm.toFixed(1)} nm</strong>
                    </span>
                    <input
                      type="range"
                      min={0}
                      max={Math.max(0, fdtdNtff.broadbandSpectrum.wavelengthsNm.length - 1)}
                      step={1}
                      aria-label="Inspect C-band wavelength bin"
                      data-testid="fdtd-spectrum-bin-slider"
                      value={clampedFreqBin}
                      onChange={(e) => setSelectedFreqBin(parseInt(e.target.value, 10))}
                    />
                  </div>
                  <div className="plab-spectrum-bar hud-mono" data-testid="fdtd-spectrum-summary">
                    <div>
                      <span className="plab-mem-k">Peak T @ λ</span>
                      <span className="plab-mem-v">
                        {(fdtdNtff.broadbandSpectrum.peakTransmissionFrac * 100).toFixed(1)}% @{' '}
                        {fdtdNtff.broadbandSpectrum.peakWavelengthNm.toFixed(0)}nm
                      </span>
                    </div>
                    <div>
                      <span className="plab-mem-k">Mean C-Band IL</span>
                      <span className="plab-mem-v">
                        {fdtdNtff.broadbandSpectrum.meanInsertionLossDb.toFixed(2)} dB
                      </span>
                    </div>
                    <div>
                      <span className="plab-mem-k">3-dB Passband</span>
                      <span className="plab-mem-v">
                        {fdtdNtff.broadbandSpectrum.bandwidth3dBNm
                          ? `${fdtdNtff.broadbandSpectrum.bandwidth3dBNm.toFixed(0)} nm`
                          : '>60 nm'}
                      </span>
                    </div>
                    <div>
                      <span className="plab-mem-k">
                        {fdtdNtff.broadbandSpectrum.metalOptics
                          ? 'ADE Metal Loss'
                          : 'Mean Loss A(λ)'}
                      </span>
                      <span className="plab-mem-v">
                        {fdtdNtff.broadbandSpectrum.metalOptics
                          ? `${fdtdNtff.broadbandSpectrum.metalOptics.metalLossDbPerMm.toFixed(1)} dB/mm`
                          : `${(fdtdNtff.broadbandSpectrum.meanAbsorptionFrac * 100).toFixed(1)}%`}
                      </span>
                    </div>
                  </div>
                </>
              )}
            </div>

            {/* Interactive Scientific Post-Processing Charts */}
            {fdtdConvergence.length > 1 && (
              <InteractiveChartCanvas
                title="Time-Domain Energy Convergence"
                xLabel="Time (fs)"
                yLabel="Energy (dB)"
                series={fdtdConvergenceSeries}
                height={175}
                allowDbToggle={false}
                allowPinCompare
                dataTestId="fdtd-convergence-chart"
                csvFilename={`simuview-fdtd-convergence-${fdtdConfig.structure}.csv`}
              />
            )}

            {isBroadbandPulse && fdtdBroadbandSeries.length > 0 && (
              <InteractiveChartCanvas
                title="Interactive Broadband S-Parameter / Flux Spectrum"
                xLabel="Wavelength λ (nm)"
                yLabel="Normalized Power"
                series={fdtdBroadbandSeries}
                height={185}
                allowDbToggle
                allowPinCompare
                dataTestId="fdtd-broadband-ichart"
                csvFilename={`simuview-fdtd-spectrum-${fdtdConfig.structure}.csv`}
              />
            )}
          </section>

          <FdtdConfirmModal
            open={confirmModalOpen}
            estimate={fdtdMemoryEstimate}
            safePresetDims={safePresetDims}
            onProceed={handleConfirmProceed}
            onAutoDownscale={handleConfirmAutoDownscale}
            onCancel={() => setConfirmModalOpen(false)}
          />
          <FdtdStoreResultsModal
            open={storeModalOpen}
            ntff={fdtdNtff}
            config={fdtdConfig}
            engine={fdtdEngine}
            grid={fdtdGrid}
            stepCount={
              fdtdEngine === 'webgpu-3d'
                ? webgpuSolverRef.current?.stepCount ?? fdtdNtff?.steps ?? 0
                : fdtdSolverRef.current?.stepCount ?? fdtdNtff?.steps ?? 0
            }
            targetLabel={selectedTargetOption?.shortLabel}
            onLinkToTarget={handleLinkFdtdToTarget}
            onPushCalibration={handlePushFdtdToFarField}
            onClose={() => setStoreModalOpen(false)}
          />
        </div>
      )}

      {/* ═══════════════════ TAB 4: CATALOG CIRCUIT S-MATRIX ═══════════════════ */}
      {activeTab === 'circuit' && (
        <div className="plab-body">
          <aside className="plab-sidebar">
            <div className="plab-card">
              <div className="plab-card-label">Connectable PIC Circuit Presets</div>
              <div className="plab-preset-stack">
                {(
                  [
                    ['pic-microstructure-mzi', 'Modular PIC: MMI → TFLN EO + Buried WG → MMI'],
                    ['tfln-4x4-bench', 'Fiber → TFLN 4×4 OPA → Free-Space'],
                    ['pic-opa-bench', 'PIC-OPA Optical Phased Array'],
                    ['photodetector-bench', 'Waveguide → Tabletop Photodetector'],
                    ['mzi-interferometer', 'Free-Space Coherent MZI'],
                  ] as Array<[string, string]>
                ).map(([pid, lbl]) => (
                  <button
                    key={pid}
                    type="button"
                    className={`plab-chip-btn${activeCircuit.id === pid ? ' is-active' : ''}`}
                    style={{ textAlign: 'left', justifyContent: 'space-between' }}
                    onClick={() => {
                      onLoadPreset(pid);
                      flashNotice(`Loaded circuit preset: ${lbl}`);
                    }}
                  >
                    <span>{lbl}</span>
                    <ArrowRight size={12} />
                  </button>
                ))}
              </div>
            </div>

            <div className="plab-card plab-scroll-card">
              <div className="plab-card-label">
                <Sliders size={11} style={{ marginRight: 5, verticalAlign: -1 }} />
                Live Per-Component Parameters ({activeCircuit.name})
              </div>
              {tunableCircuitNodes.map(({ node, resolved, spec }) => (
                <div key={node.id} className="plab-node-block">
                  <div className="plab-node-head">
                    <span>{node.label ?? node.partNumber}</span>
                    <span className="hud-mono plab-node-pwr">
                      {(solverResult.nodePowerMw[node.id] ?? 0).toFixed(2)} mW
                    </span>
                  </div>
                  {spec.parameters.slice(0, 3).map((p) => {
                    const val =
                      typeof resolved.physics[p.key] === 'number'
                        ? (resolved.physics[p.key] as number)
                        : p.defaultValue;
                    return (
                      <label key={p.key} className="plab-slider-row">
                        <span>{p.label}</span>
                        <span className="hud-mono">
                          {val} {p.unit}
                        </span>
                        <input
                          type="range"
                          min={p.min}
                          max={p.max}
                          step={p.step}
                          value={Math.min(p.max, Math.max(p.min, val))}
                          onChange={(e) => {
                            const num = parseFloat(e.target.value);
                            if (Number.isFinite(num)) {
                              onUpdateCircuitNode(node.id, {
                                params: { ...(node.params ?? {}), [p.key]: num },
                                physics: { ...(node.physics ?? {}), [p.key]: num },
                              });
                            }
                          }}
                        />
                      </label>
                    );
                  })}
                </div>
              ))}
            </div>

            <button type="button" className="plab-btn-primary" onClick={onOpenDesigner}>
              <PenTool size={13} />
              <span>Drag & Wire More Components in 2D Catalog Designer</span>
            </button>
          </aside>

          <section className="plab-main">
            <div className="plab-kpi-grid">
              <div className="plab-kpi is-highlight">
                <span className="plab-kpi-label">Primary Output Power</span>
                <span className="plab-kpi-val hud-mono">
                  {solverResult.primaryDetectorPowerDbm.toFixed(2)} dBm
                </span>
                <span className="plab-kpi-sub">
                  {solverResult.primaryDetectorPowerMw.toFixed(3)} mW at {params.wavelengthNm.toFixed(1)} nm
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">C-Band Extinction</span>
                <span className="plab-kpi-val hud-mono">
                  {circuitSweep ? `${circuitSweep.extinctionDb.toFixed(1)} dB` : '—'}
                </span>
                <span className="plab-kpi-sub">
                  Peak {circuitSweep?.peakDbm.toFixed(1)} / Min {circuitSweep?.minDbm.toFixed(1)} dBm
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">Estimated FSR</span>
                <span className="plab-kpi-val hud-mono">
                  {circuitSweep?.estimatedFsrNm ? `${circuitSweep.estimatedFsrNm.toFixed(2)} nm` : 'Broadband'}
                </span>
                <span className="plab-kpi-sub">
                  {activeCircuit.nodes.length} nodes · {activeCircuit.connections.length} links
                </span>
              </div>
              <div className="plab-kpi">
                <span className="plab-kpi-label">OPA Far-Field Directivity</span>
                <span className="plab-kpi-val hud-mono">
                  {telemetry.opa.directivityDbi.toFixed(1)} dBi
                </span>
                <span className="plab-kpi-sub">
                  FWHM {telemetry.opa.fwhmAzimuthDeg.toFixed(1)}°
                </span>
              </div>
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">
                  Full Multi-Port Complex S-Matrix C-Band Transfer Spectrum (1520 – 1580 nm)
                </div>
              </div>
              <canvas
                ref={circuitSweepCanvasRef}
                width={680}
                height={200}
                className="plab-canvas"
              />
            </div>

            <div className="plab-canvas-card">
              <div className="plab-canvas-head">
                <div className="plab-card-label">Node-by-Node Optical Budget & S-Matrix Summary</div>
              </div>
              <div className="plab-table-wrap">
                <table className="plab-table">
                  <thead>
                    <tr>
                      <th>Component</th>
                      <th>Part</th>
                      <th>Power (mW)</th>
                      <th>Level (dBm)</th>
                      <th>Key Physics Characteristics</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeCircuit.nodes.map((n) => {
                      const pMw = solverResult.nodePowerMw[n.id] ?? 0;
                      const pDbm = 10 * Math.log10(Math.max(1e-9, pMw));
                      const snap = solverResult.nodeSnapshots[n.id];
                      const summary = snap
                        ? Object.entries(snap.summaryValues)
                            .map(([k, v]) => `${k}: ${v}`)
                            .join(' · ')
                        : '—';
                      return (
                        <tr key={n.id}>
                          <td>{n.label ?? n.id}</td>
                          <td className="hud-mono">{n.partNumber}</td>
                          <td className="hud-mono">{pMw.toFixed(3)}</td>
                          <td className="hud-mono">{pDbm.toFixed(2)}</td>
                          <td className="plab-td-sub hud-mono">{summary}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
        </div>
      )}

      {/* ═══════════════════ TAB 5: EM CAD & OBJECTS TREE ═══════════════════ */}
      {activeTab === 'cad' && (
        <EmCadWorkbenchPanel
          objects={emObjects}
          selectedObjectId={selectedEmObjId}
          onChangeObjects={setEmObjects}
          onSelectObject={setSelectedEmObjId}
          onSyncFromSetup={handleSyncEmSceneFromSetup}
          onRunInFdtd={handleRunCadInFdtd}
          onRunInFde={handleRunCadInFde}
          onExportEmScenePreSim={handleExportEmScenePreSim}
          onOpenPreSimStudio={onOpenPreSimStudio}
          liveSliceFrame={liveSliceFrame}
          sliceAxis={fdtdSliceAxis}
          sliceNormalizedPos={fdtdSliceFrac}
          onSliceNormalizedPosChange={setFdtdSliceFrac}
          wavelengthNm={params.wavelengthNm}
        />
      )}

      {/* ═══════════════════ TAB 6: SWEEPS & OPTIMIZATION ═══════════════════ */}
      {activeTab === 'sweep' && (
        <EmSweepPanel
          materialStack={activeMaterialStack}
          wavelengthNm={params.wavelengthNm}
          baseFdeConfig={fdeConfig}
          baseBpmConfig={bpmConfig}
          onApplyOptimum={handleApplySweepOptimum}
        />
      )}
    </div>
  );
}

export default PhysicsLabWorkspace;
