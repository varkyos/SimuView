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
  Box,
  Check,
  Cpu,
  Download,
  Layers,
  Link2,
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
import type { CircuitSolverResult } from '../physics/solver/circuitSolver';
import {
  createDefaultFdeConfig,
  solveFdeCrossSection,
  type CrossSectionKind,
  type FdeCrossSectionConfig,
} from '../physics/solvers/fdeModeSolver';
import {
  createDefaultBpmConfig,
  solveBpmDevice,
  type BpmConfig,
  type BpmDeviceKind,
} from '../physics/solvers/bpmMmiSolver';
import {
  MAT_ID_AU,
  MAT_ID_TIN,
} from '../physics/solvers/dispersiveMaterials';
import {
  CalibratedFdtdSolver,
  createDefaultFdtdLabConfig,
  resolveEffectiveMetalMode,
  type FdtdLabConfig,
  type FdtdLabStructure,
  type FdtdNtffResult,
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
import type { OpticalParams, OpticalTelemetry } from '../types/optics';
import { sampleColormapRgb } from '../utils/farFieldRenderer';
import { encodeFramesToGif } from '../utils/gifEncoder';
import { formatEta, taskManager } from '../utils/taskManager';
import { BpmTabPanel } from './BpmTabPanel';
import { CircuitTabPanel } from './CircuitTabPanel';
import { EmCadWorkbenchPanel } from './EmCadWorkbenchPanel';
import { EmSweepPanel } from './EmSweepPanel';
import { FdeTabPanel } from './FdeTabPanel';
import { FdtdTabPanel } from './FdtdTabPanel';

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

type FdtdDisplayMode = 'ez' | 'intensity';
type FdtdEngineMode = 'webgpu-3d' | 'cpu-2d';
type FdtdNtffViewMode = '1d' | '2d' | 'spectrum';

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
  const [fdeRoiEnabled, setFdeRoiEnabled] = useState(false);
  const [fdtdRoiEnabled, setFdtdRoiEnabled] = useState(false);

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
        <FdeTabPanel
          fdeConfig={fdeConfig}
          setFdeConfig={setFdeConfig}
          fdeSolution={fdeSolution}
          activeMaterialStack={activeMaterialStack}
          fdeRoiEnabled={fdeRoiEnabled}
          setFdeRoiEnabled={setFdeRoiEnabled}
          selectedTargetKind={selectedTarget.kind}
          targetShortLabel={selectedTargetOption.shortLabel}
          onLinkFdeToTarget={handleLinkFdeToTarget}
          flashNotice={flashNotice}
        />
      )}

      {/* ═══════════════════ TAB 2: 2.5D BPM (MMI / Y-BRANCH) ═══════════════════ */}
      {activeTab === 'bpm' && (
        <BpmTabPanel
          bpmConfig={bpmConfig}
          setBpmConfig={setBpmConfig}
          bpmSolution={bpmSolution}
          activeMaterialStack={activeMaterialStack}
          isGlobalTflnTarget={selectedTarget.kind === 'tfln-global'}
          targetShortLabel={selectedTargetOption.shortLabel}
          onLinkBpmToTarget={handleLinkBpmToTarget}
          flashNotice={flashNotice}
        />
      )}

      {/* ═══════════════════ TAB 3: 3D WEBGPU MAXWELL FDTD & NTFF ═══════════════════ */}
      {activeTab === 'fdtd' && (
        <FdtdTabPanel
          params={params}
          onUpdateParams={onUpdateParams}
          fdtdConfig={fdtdConfig}
          setFdtdConfig={setFdtdConfig}
          fdtdGrid={fdtdGrid}
          setFdtdGrid={setFdtdGrid}
          vramThresholdMb={vramThresholdMb}
          setVramThresholdMb={setVramThresholdMb}
          webgpuCtx={webgpuCtx}
          fdtdEngine={fdtdEngine}
          onSelectEngine={(engine) => {
            if (engine === 'cpu-2d') {
              webgpuSolverRef.current?.dispose();
              webgpuSolverRef.current = null;
            }
            setFdtdEngine(engine);
          }}
          fdtdDisplay={fdtdDisplay}
          setFdtdDisplay={setFdtdDisplay}
          fdtdSliceAxis={fdtdSliceAxis}
          setFdtdSliceAxis={setFdtdSliceAxis}
          fdtdSliceFrac={fdtdSliceFrac}
          setFdtdSliceFrac={setFdtdSliceFrac}
          activeSliceIndex={activeSliceIndex}
          fdtdNtffView={fdtdNtffView}
          setFdtdNtffView={setFdtdNtffView}
          clampedFreqBin={clampedFreqBin}
          setSelectedFreqBin={setSelectedFreqBin}
          spectrumUnits={spectrumUnits}
          setSpectrumUnits={setSpectrumUnits}
          fdtdPlaying={fdtdPlaying}
          setFdtdPlaying={setFdtdPlaying}
          fdtdRunHud={fdtdRunHud}
          fdtdNtff={fdtdNtff}
          effectiveMetalMode={effectiveMetalMode}
          isBroadbandPulse={isBroadbandPulse}
          inspectedWavelengthNm={inspectedWavelengthNm}
          fdtdMemoryEstimate={fdtdMemoryEstimate}
          safePresetDims={safePresetDims}
          courantDtFs={courant3d.dtFs}
          activeCustomEmScene={activeCustomEmScene}
          onClearCustomEmScene={() => {
            setActiveCustomEmScene(null);
            flashNotice('Reverted FDTD geometry to standard preset templates');
          }}
          gpuRecoveryBanner={gpuRecoveryBanner}
          onDismissGpuBanner={() => setGpuRecoveryBanner(null)}
          fdtdRoiEnabled={fdtdRoiEnabled}
          setFdtdRoiEnabled={setFdtdRoiEnabled}
          fdtdCanvasRef={fdtdCanvasRef}
          ntffCanvasRef={ntffCanvasRef}
          sliceHistory={sliceHistory}
          sliceScrubIdx={sliceScrubIdx}
          setSliceScrubIdx={setSliceScrubIdx}
          exportingGif={exportingGif}
          onExportWaveGif={() => void handleExportWaveGif()}
          fdtdConvergence={fdtdConvergence}
          confirmModalOpen={confirmModalOpen}
          setConfirmModalOpen={setConfirmModalOpen}
          storeModalOpen={storeModalOpen}
          setStoreModalOpen={setStoreModalOpen}
          currentStepCount={
            fdtdEngine === 'webgpu-3d'
              ? webgpuSolverRef.current?.stepCount ?? fdtdNtff?.steps ?? 0
              : fdtdSolverRef.current?.stepCount ?? fdtdNtff?.steps ?? 0
          }
          isGlobalTflnTarget={selectedTarget.kind === 'tfln-global'}
          targetShortLabel={selectedTargetOption.shortLabel}
          onRunSimulation={handleRunFdtdSimulation}
          onResumeFromTaskManager={handleResumeFdtdFromTaskManager}
          onStepForward={() => {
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
          onResetSimulation={() => {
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
          onAutoFitGrid={handleAutoFitGrid}
          onConfirmProceed={handleConfirmProceed}
          onConfirmAutoDownscale={handleConfirmAutoDownscale}
          onLinkFdtdToTarget={handleLinkFdtdToTarget}
          onPushFdtdToFarField={handlePushFdtdToFarField}
          onClearFdtdPattern={handleClearFdtdPattern}
          onPlaceFdtdBoxIn3D={onPlaceFdtdBoxIn3D}
          flashNotice={flashNotice}
        />
      )}

      {/* ═══════════════════ TAB 4: CATALOG CIRCUIT S-MATRIX ═══════════════════ */}
      {activeTab === 'circuit' && (
        <CircuitTabPanel
          activeCircuit={activeCircuit}
          params={params}
          telemetry={telemetry}
          solverResult={solverResult}
          onUpdateCircuitNode={onUpdateCircuitNode}
          onLoadPreset={onLoadPreset}
          onOpenDesigner={onOpenDesigner}
          flashNotice={flashNotice}
        />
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
