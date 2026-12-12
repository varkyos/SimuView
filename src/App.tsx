import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { FarFieldMonitor } from './components/FarFieldMonitor';
import { HudOverlay } from './components/HudOverlay';
import { LumericalDataModal, type StudioTab } from './components/LumericalDataModal';
import { ManualModal } from './components/ManualModal';
import { MathInspectorModal } from './components/MathInspectorModal';
import { NodeQuickInspector3D } from './components/NodeQuickInspector3D';
import { PhysicsLabWorkspace, type PhysicsLabTab } from './components/PhysicsLabWorkspace';
import {
  ProjectHubModal,
  shouldShowProjectHubOnStartup,
} from './components/ProjectHubModal';
import { TaskManagerPanel } from './components/TaskManagerPanel';
import { TflnChipModal } from './components/TflnChipModal';
import { WorkspaceSwitcher, type WorkspaceMode } from './components/WorkspaceSwitcher';
import { taskManager } from './utils/taskManager';
import {
  CIRCUIT_PRESETS,
  compileCircuitToScene,
  DEFAULT_CIRCUIT_ID,
  getCircuitPreset,
  loadCircuitFromStorage,
  saveCircuitToStorage,
  type CircuitNode,
  type SimuViewCircuit,
} from './circuit';
import { CircuitDesigner } from './designer';
import {
  computeOpticalTelemetry,
  DEFAULT_OPTICAL_PARAMS,
} from './physics/opticalEngine';
import { createDefaultChipMaterialStack } from './physics/materials/materialLibrary';
import { createDefaultTflnOpaConfig } from './physics/tflnOpa4x4';
import { solveOpticalCircuit } from './physics/solver/circuitSolver';
import {
  getCompactRegistryVersion,
  subscribeCompactModelRegistry,
} from './physics/cosim/compactModelRegistry';
import {
  buildTflnConfigPatchFromModels,
  computeCircuitCoSimStatus,
  runFullCoSimulation,
  type CoSimProgress,
  type CoSimRunReport,
} from './physics/cosim/coSimulationEngine';
import { SceneController } from './scene/SceneController';
import { computeFdtdBoxFitPreset } from './scene/hardware/fibersAndChip';
import type {
  CameraPresetId,
  GpuPerfStats,
  GpuQualityMode,
  GpuSelectionId,
  MaxFrameRate,
  OpticalParams,
  SimuViewState,
} from './types/optics';

const INITIAL_STATE: SimuViewState = {
  isPlaying: true,
  flowSpeed: 1.0,
  showLabels: true,
  activePreset: 'overview',
  params: {
    ...DEFAULT_OPTICAL_PARAMS,
    chipMaterialStack: createDefaultChipMaterialStack('sin-tfln-hybrid'),
    showChipWaves: true,
    showChipFields: true,
    showOpticAxis: true,
  },
};

const HUD_SCAN_SYNC_MS = 100; // ~10 Hz React HUD sync while 3D steers at full rate

function roundTo(value: number, decimals: number): number {
  const factor = 10 ** decimals;
  return Math.round(value * factor) / factor;
}

function resolveInitialCircuit(): SimuViewCircuit {
  const stored = loadCircuitFromStorage();
  if (stored) return stored;
  const preset = getCircuitPreset(DEFAULT_CIRCUIT_ID);
  if (!preset) throw new Error(`Missing default circuit preset "${DEFAULT_CIRCUIT_ID}"`);
  return preset;
}

export function App() {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const controllerRef = useRef<SceneController | null>(null);
  const [state, setState] = useState<SimuViewState>(INITIAL_STATE);
  const [qualityMode, setQualityMode] = useState<GpuQualityMode>('high');
  const [maxFps, setMaxFps] = useState<MaxFrameRate>(60);
  const [gpuStats, setGpuStats] = useState<GpuPerfStats | null>(null);
  const [gpuSelection, setGpuSelection] = useState<GpuSelectionId>('auto');
  const [isSwitchingGpu, setIsSwitchingGpu] = useState(false);
  const [workspaceMode, setWorkspaceMode] = useState<WorkspaceMode>('3d');
  const [activeCircuit, setActiveCircuit] = useState<SimuViewCircuit>(resolveInitialCircuit);
  const [draftCircuit, setDraftCircuit] = useState<SimuViewCircuit>(activeCircuit);
  const [mathOpen, setMathOpen] = useState(false);
  const [lumericalOpen, setLumericalOpen] = useState(false);
  const [lumericalInitialTab, setLumericalInitialTab] = useState<StudioTab>('import');
  const [projectHubOpen, setProjectHubOpen] = useState<boolean>(() =>
    shouldShowProjectHubOnStartup(),
  );
  const [manualOpen, setManualOpen] = useState(false);
  const [presentationMode, setPresentationMode] = useState(false);
  const [selectedNodeId3D, setSelectedNodeId3D] = useState<string | null>(null);
  const [floatingFarFieldOpen, setFloatingFarFieldOpen] = useState(false);
  const [tflnConsoleOpen, setTflnConsoleOpen] = useState(false);
  const [labFocusNode, setLabFocusNode] = useState<CircuitNode | null>(null);
  const [labFocusConnectionId, setLabFocusConnectionId] = useState<string | null>(null);
  const [labInitialTab, setLabInitialTab] = useState<PhysicsLabTab>('fde');
  const [compactRegVersion, setCompactRegVersion] = useState<number>(() =>
    getCompactRegistryVersion(),
  );
  const [coSimProgress, setCoSimProgress] = useState<CoSimProgress | null>(null);
  const [lastCoSimReport, setLastCoSimReport] = useState<CoSimRunReport | null>(null);
  const [taskManagerOpen, setTaskManagerOpen] = useState(false);
  const [render3dUserPaused, setRender3dUserPaused] = useState(false);
  const [renderFarFieldPaused, setRenderFarFieldPaused] = useState(false);

  const coSimCtrlRef = useRef<{
    paused: boolean;
    cancelled: boolean;
    resumeWaiter: ((keepGoing: boolean) => void) | null;
    abortActiveWorker: (() => void) | null;
  } | null>(null);

  useEffect(() => {
    return subscribeCompactModelRegistry(() => {
      setCompactRegVersion(getCompactRegistryVersion());
    });
  }, []);

  const latestParamsRef = useRef<OpticalParams>(state.params);
  latestParamsRef.current = state.params;

  const latestQualityModeRef = useRef<GpuQualityMode>(qualityMode);
  latestQualityModeRef.current = qualityMode;

  const latestMaxFpsRef = useRef<MaxFrameRate>(maxFps);
  latestMaxFpsRef.current = maxFps;

  const flowSpeedRef = useRef<number>(state.flowSpeed);
  flowSpeedRef.current = state.flowSpeed;

  const highRateFarFieldRef = useRef<boolean>(false);
  highRateFarFieldRef.current = workspaceMode === 'farfield' || floatingFarFieldOpen;

  const solverResult = useMemo(
    () => solveOpticalCircuit(activeCircuit, state.params),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeCircuit, state.params, compactRegVersion],
  );

  const coSimStatus = useMemo(
    () => computeCircuitCoSimStatus(activeCircuit, state.params),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [activeCircuit, state.params, compactRegVersion],
  );

  const telemetry = useMemo(
    () => computeOpticalTelemetry(state.params, solverResult),
    [state.params, solverResult],
  );

  // Compiled scene for the active circuit. Geometry only depends on the circuit, so
  // it is recompiled only when the circuit changes; live params flow through telemetry.
  const compiled = useMemo(
    () => compileCircuitToScene(activeCircuit, latestParamsRef.current),
    [activeCircuit],
  );
  const compiledRef = useRef(compiled);
  compiledRef.current = compiled;

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    const controller = new SceneController(container, INITIAL_STATE);
    controllerRef.current = controller;
    controller.setQualitySyncCallback(setQualityMode);
    controller.setNodeClickCallback(setSelectedNodeId3D);
    controller.setQualityMode(latestQualityModeRef.current, false);
    controller.setMaxFps(latestMaxFpsRef.current);
    controller.setPerfStatsCallback(setGpuStats);
    controller.loadCircuit(compiledRef.current);
    controller.setOpticalState(
      latestParamsRef.current,
      computeOpticalTelemetry(latestParamsRef.current),
    );

    return () => {
      controller.setPerfStatsCallback(null);
      controller.setNodeClickCallback(null);
      controller.dispose();
      controllerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key.toLowerCase() === 'h' && workspaceMode === '3d') {
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag !== 'INPUT' && tag !== 'TEXTAREA' && tag !== 'SELECT') {
          setPresentationMode((p) => !p);
        }
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [workspaceMode]);

  // Dynamically (re)load the 3D bench whenever the active circuit changes.
  const isFirstLoadRef = useRef(true);
  useEffect(() => {
    if (isFirstLoadRef.current) {
      isFirstLoadRef.current = false;
      return;
    }
    const controller = controllerRef.current;
    if (!controller) return;
    controller.loadCircuit(compiled);
    controller.setOpticalState(
      latestParamsRef.current,
      computeOpticalTelemetry(latestParamsRef.current),
    );
  }, [compiled]);

  useEffect(() => {
    controllerRef.current?.setPaused(workspaceMode !== '3d' || render3dUserPaused);
  }, [workspaceMode, render3dUserPaused]);

  // Register & synchronize 3D Optical Bench Renderer in Task Manager (Pause-Only; NEVER cancellable)
  useEffect(() => {
    const isBenchVisible = workspaceMode === '3d';
    const status = render3dUserPaused ? 'paused' : isBenchVisible ? 'running' : 'standby';
    const detail = render3dUserPaused
      ? 'Paused by user · WebGL loop suspended'
      : !isBenchVisible
        ? `Background suspended · ${
            workspaceMode === 'physics-lab'
              ? 'Physics Lab'
              : workspaceMode === 'farfield'
                ? 'Far-Field'
                : '2D Schematic'
          } active`
        : gpuStats
          ? `${Math.round(gpuStats.fps)} fps · ${gpuStats.cpuFrameMs.toFixed(1)} ms · ${qualityMode} quality`
          : `Active · ${qualityMode} quality · max ${maxFps} fps`;

    taskManager.upsertTask({
      id: 'render-3d',
      name: '3D Optical Bench Renderer',
      category: 'rendering',
      status,
      detail,
      engine: gpuStats?.rendererBackend ? gpuStats.rendererBackend.slice(0, 26) : 'WebGL Three.js',
      canPause: true,
      canCancel: false,
      progress: null,
      handlers: {
        onPause: () => setRender3dUserPaused(true),
        onResume: () => setRender3dUserPaused(false),
      },
    });
  }, [workspaceMode, render3dUserPaused, gpuStats, qualityMode, maxFps]);

  // Register & synchronize Far-Field Live Monitor renderer when open (Pause-Only; NEVER cancellable)
  useEffect(() => {
    const ffActive = workspaceMode === 'farfield' || floatingFarFieldOpen;
    if (!ffActive) {
      taskManager.removeTask('render-farfield');
      return;
    }
    taskManager.upsertTask({
      id: 'render-farfield',
      name: 'Far-Field Monitor Renderer',
      category: 'rendering',
      status: renderFarFieldPaused ? 'paused' : 'running',
      detail: renderFarFieldPaused
        ? 'Paused by user · Heatmap updates held'
        : `${workspaceMode === 'farfield' ? 'Standalone' : 'Floating'} 2D angular projection · ${state.params.opaArchitecture === 'tfln-4x4' ? 'TFLN 4×4' : `${state.params.emitterCountZ} ch`}`,
      engine: '2D Canvas',
      canPause: true,
      canCancel: false,
      progress: null,
      handlers: {
        onPause: () => setRenderFarFieldPaused(true),
        onResume: () => setRenderFarFieldPaused(false),
      },
    });
  }, [
    workspaceMode,
    floatingFarFieldOpen,
    renderFarFieldPaused,
    state.params.opaArchitecture,
    state.params.emitterCountZ,
  ]);

  // Register PIC-OPA Auto-Scan task when active (Pause/Resume + Cancel -> resets to Manual)
  useEffect(() => {
    const { outputMode, scanMode } = state.params;
    const scanActive = outputMode === 'opa' && scanMode !== 'manual';
    if (!scanActive) {
      const existing = taskManager.getTask('opa-autoscan');
      if (existing && (existing.status === 'running' || existing.status === 'paused')) {
        taskManager.removeTask('opa-autoscan');
      }
      return;
    }
    const labelMap: Record<string, string> = {
      'sweep-1d': '1D Azimuth Sweep',
      'raster-2d': '2D Raster Scan',
      lissajous: 'Lissajous Trajectory',
    };
    const isScanningNow = state.isPlaying && workspaceMode !== 'designer';
    taskManager.upsertTask({
      id: 'opa-autoscan',
      name: 'PIC-OPA Auto-Scan',
      category: 'sweep',
      status: isScanningNow ? 'running' : 'paused',
      detail: `${labelMap[scanMode] ?? scanMode} · Speed ${state.flowSpeed.toFixed(1)}×`,
      engine: 'Steering Loop',
      canPause: true,
      canCancel: true,
      progress: null,
      handlers: {
        onPause: () => setState((prev) => ({ ...prev, isPlaying: false })),
        onResume: () => setState((prev) => ({ ...prev, isPlaying: true })),
        onCancel: () =>
          setState((prev) => ({
            ...prev,
            params: { ...prev.params, scanMode: 'manual' },
          })),
      },
    });
  }, [
    state.params.outputMode,
    state.params.scanMode,
    state.isPlaying,
    state.flowSpeed,
    workspaceMode,
  ]);

  useEffect(() => {
    controllerRef.current?.setPlaying(state.isPlaying);
  }, [state.isPlaying]);

  useEffect(() => {
    controllerRef.current?.setFlowSpeed(state.flowSpeed);
  }, [state.flowSpeed]);

  useEffect(() => {
    controllerRef.current?.setLabelsVisible(state.showLabels);
  }, [state.showLabels]);

  useEffect(() => {
    controllerRef.current?.setOpticalState(state.params, telemetry);
  }, [state.params, telemetry]);

  useEffect(() => {
    controllerRef.current?.setQualityMode(qualityMode);
  }, [qualityMode]);

  useEffect(() => {
    controllerRef.current?.setMaxFps(maxFps);
  }, [maxFps]);

  // Smooth ~30 Hz auto-scan loop for PIC-OPA steering patterns
  useEffect(() => {
    const { outputMode, scanMode } = state.params;
    if (
      outputMode !== 'opa' ||
      scanMode === 'manual' ||
      !state.isPlaying ||
      workspaceMode === 'designer'
    ) {
      return;
    }

    let rafId = 0;
    let phase = 0;
    let lastNow = performance.now();
    let lastHudEmit = lastNow;
    controllerRef.current?.setAutoScanning(true);

    const tick = (now: number) => {
      const dt = Math.min(0.1, (now - lastNow) / 1000);
      lastNow = now;
      phase += dt * Math.max(0.2, flowSpeedRef.current);

      let nextAz = 0;
      let nextEl = 0;

      if (scanMode === 'sweep-1d') {
        nextAz = 34.0 * Math.sin(phase * 1.15);
        nextEl = 0;
      } else if (scanMode === 'raster-2d') {
        const fastCycle = (phase * 0.55) % 2;
        const triAz = fastCycle < 1 ? fastCycle * 2 - 1 : 3 - fastCycle * 2;
        const slowCycle = (phase * 0.11) % 2;
        const triEl = slowCycle < 1 ? slowCycle * 2 - 1 : 3 - slowCycle * 2;
        nextAz = 32.0 * triAz;
        nextEl = 22.0 * triEl;
      } else if (scanMode === 'lissajous') {
        nextAz = 34.0 * Math.sin(phase * 1.35);
        nextEl = 24.0 * Math.sin(phase * 0.9 + Math.PI / 4);
      }

      const cur = latestParamsRef.current;
      const resolvedAz = roundTo(nextAz, 1);
      const resolvedEl =
        scanMode === 'sweep-1d'
          ? cur.opaTopology === '2d'
            ? cur.steerElevationDeg
            : 0
          : roundTo(nextEl, 1);

      const liveParams: OpticalParams = {
        ...cur,
        steerAzimuthDeg: resolvedAz,
        steerElevationDeg: resolvedEl,
      };
      controllerRef.current?.setOpticalState(liveParams, computeOpticalTelemetry(liveParams));

      const syncIntervalMs = highRateFarFieldRef.current ? 33 : HUD_SCAN_SYNC_MS;
      if (now - lastHudEmit >= syncIntervalMs) {
        lastHudEmit = now;

        setState((prev) => {
          if (prev.params.outputMode !== 'opa' || prev.params.scanMode !== scanMode) {
            return prev;
          }
          return {
            ...prev,
            params: {
              ...prev.params,
              steerAzimuthDeg: resolvedAz,
              steerElevationDeg: resolvedEl,
            },
          };
        });
      }

      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
      controllerRef.current?.setAutoScanning(false);
    };
  }, [state.params.outputMode, state.params.scanMode, state.isPlaying, workspaceMode]);

  const handleTogglePlay = useCallback(() => {
    setState((prev) => ({ ...prev, isPlaying: !prev.isPlaying }));
  }, []);

  const handleFlowSpeedChange = useCallback((speed: number) => {
    setState((prev) => ({ ...prev, flowSpeed: speed }));
  }, []);

  const handleToggleLabels = useCallback(() => {
    setState((prev) => ({ ...prev, showLabels: !prev.showLabels }));
  }, []);

  const handleSelectPreset = useCallback((preset: CameraPresetId) => {
    setState((prev) => ({ ...prev, activePreset: preset }));
    controllerRef.current?.setCameraPreset(preset);
  }, []);

  const swapToPreset = useCallback((presetId: string) => {
    const preset = getCircuitPreset(presetId);
    if (!preset) return;
    setActiveCircuit(preset);
    setDraftCircuit(preset);
    saveCircuitToStorage(preset);
  }, []);

  const handleUpdateParams = useCallback(
    (patch: Partial<OpticalParams>) => {
      // Quick OPA <-> Photodetector toggle swaps in the matching bench preset
      // when the current circuit doesn't already provide that output stage.
      if (patch.outputMode !== undefined) {
        const hasOpa = compiledRef.current.hasOpaChip;
        if (patch.outputMode === 'photodetector' && hasOpa) {
          swapToPreset('photodetector-bench');
        } else if (patch.outputMode === 'opa' && !hasOpa) {
          swapToPreset('pic-opa-bench');
        }
      }

      setState((prev) => {
        const next: OpticalParams = { ...prev.params, ...patch };

        if (patch.opaArchitecture === 'tfln-4x4') {
          next.outputMode = 'opa';
          next.opaTopology = '2d';
          next.emitterCountZ = 4;
          next.emitterCountY = 4;
          if (patch.emitterPitchUm === undefined && prev.params.opaArchitecture !== 'tfln-4x4') {
            next.emitterPitchUm = 2.0;
          }
        }

        if (next.opaArchitecture === 'tfln-4x4') {
          next.opaTopology = '2d';
          next.emitterCountZ = 4;
          next.emitterCountY = 4;
        } else {
          if (
            (patch.scanMode === 'raster-2d' || patch.scanMode === 'lissajous') &&
            next.opaTopology !== '2d'
          ) {
            next.opaTopology = '2d';
          }

          if (next.opaTopology === '2d') {
            next.emitterCountZ = Math.max(2, Math.min(16, Math.round(next.emitterCountZ)));
            next.emitterCountY = Math.max(2, Math.min(16, Math.round(next.emitterCountY || 8)));
          } else {
            next.emitterCountZ = Math.max(2, Math.min(64, Math.round(next.emitterCountZ)));
            if (patch.opaTopology === 'linear') {
              next.steerElevationDeg = 0;
              if (next.scanMode === 'raster-2d' || next.scanMode === 'lissajous') {
                next.scanMode = 'manual';
              }
            }
          }
        }

        // Manual steering slider drag cancels active auto-scan
        if (
          patch.scanMode === undefined &&
          (patch.steerAzimuthDeg !== undefined || patch.steerElevationDeg !== undefined)
        ) {
          next.scanMode = 'manual';
        }

        return { ...prev, params: next };
      });
    },
    [swapToPreset],
  );

  const handleResetParams = useCallback(() => {
    setState((prev) => ({
      ...prev,
      params: {
        ...DEFAULT_OPTICAL_PARAMS,
        chipMaterialStack: createDefaultChipMaterialStack('sin-tfln-hybrid'),
        showChipWaves: true,
        showChipFields: true,
        showOpticAxis: true,
        tflnConfig: createDefaultTflnOpaConfig(),
        outputMode: prev.params.outputMode,
      },
    }));
  }, []);

  const handleSelectGpu = useCallback(async (id: GpuSelectionId) => {
    setGpuSelection(id);
    setIsSwitchingGpu(true);
    try {
      await controllerRef.current?.setGpuSelection(id);
    } finally {
      setIsSwitchingGpu(false);
    }
  }, []);

  const handleWorkspaceModeChange = useCallback((mode: WorkspaceMode) => {
    setWorkspaceMode(mode);
  }, []);

  const handleImportTo3D = useCallback((circuit: SimuViewCircuit) => {
    const nextCompiled = compileCircuitToScene(circuit, latestParamsRef.current);
    setDraftCircuit(circuit);
    setActiveCircuit(circuit);
    saveCircuitToStorage(circuit);
    setState((prev) => ({
      ...prev,
      params: {
        ...prev.params,
        outputMode: nextCompiled.hasOpaChip ? 'opa' : 'photodetector',
      },
    }));
    setWorkspaceMode('3d');
  }, []);

  const handleUpdateActiveCircuitNode = useCallback(
    (nodeId: string, patch: Partial<CircuitNode>) => {
      setActiveCircuit((prev) => {
        const next: SimuViewCircuit = {
          ...prev,
          nodes: prev.nodes.map((n) => (n.id === nodeId ? { ...n, ...patch } : n)),
        };
        setDraftCircuit(next);
        saveCircuitToStorage(next);
        return next;
      });
    },
    [],
  );

  const handlePlaceFdtdBoxIn3D = useCallback(() => {
    setState((prev) => {
      const existing = prev.params.fdtdBox3D;
      const nextBox = existing
        ? { ...existing, enabled: true }
        : computeFdtdBoxFitPreset('emitter-facet', prev.params);
      return {
        ...prev,
        activePreset: 'chip-xz',
        params: {
          ...prev.params,
          fdtdBox3D: nextBox,
        },
      };
    });
    setWorkspaceMode('3d');
    controllerRef.current?.setCameraPreset('chip-xz');
  }, []);

  const handleSimulateFdtdBox = useCallback(() => {
    setLabInitialTab('fdtd');
    setWorkspaceMode('physics-lab');
  }, []);

  const handleOpenPhysicsLabForNode = useCallback((node: CircuitNode) => {
    setLabFocusConnectionId(null);
    setLabFocusNode({ ...node });
    setLabInitialTab('fde');
    setWorkspaceMode('physics-lab');
  }, []);

  const handleRunFullCoSim = useCallback(
    async (forceRecompute = false) => {
      const ctrl = {
        paused: false,
        cancelled: false,
        resumeWaiter: null as ((keepGoing: boolean) => void) | null,
        abortActiveWorker: null as (() => void) | null,
      };
      coSimCtrlRef.current = ctrl;

      const handlePauseCoSim = () => {
        ctrl.paused = true;
        setCoSimProgress((prev) => (prev ? { ...prev, paused: true } : prev));
      };
      const handleResumeCoSim = () => {
        ctrl.paused = false;
        setCoSimProgress((prev) => (prev ? { ...prev, paused: false } : prev));
        if (ctrl.resumeWaiter) {
          const w = ctrl.resumeWaiter;
          ctrl.resumeWaiter = null;
          w(true);
        }
      };
      const handleCancelCoSim = () => {
        ctrl.cancelled = true;
        ctrl.paused = false;
        if (ctrl.resumeWaiter) {
          const w = ctrl.resumeWaiter;
          ctrl.resumeWaiter = null;
          w(false);
        }
        ctrl.abortActiveWorker?.();
      };

      taskManager.upsertTask({
        id: 'cosim-full',
        name: 'Two-Tier Co-Simulation (Sim All)',
        category: 'simulation',
        status: 'running',
        detail: 'Preparing Tier-1 Maxwell FDE / BPM / FDTD jobs…',
        engine: 'Web Worker',
        canPause: true,
        canCancel: true,
        unitsDone: 0,
        unitsTotal: 1,
        unitLabel: 'stages',
        initialEstimateMs: 1800,
        resetClock: true,
        handlers: {
          onPause: handlePauseCoSim,
          onResume: handleResumeCoSim,
          onCancel: handleCancelCoSim,
        },
      });

      try {
        const report = await runFullCoSimulation(activeCircuit, latestParamsRef.current, {
          forceRecompute,
          control: {
            isPaused: () => ctrl.paused,
            isCancelled: () => ctrl.cancelled,
            waitWhilePaused: () =>
              new Promise<boolean>((resolve) => {
                if (ctrl.cancelled) {
                  resolve(false);
                  return;
                }
                if (!ctrl.paused) {
                  resolve(true);
                  return;
                }
                ctrl.resumeWaiter = resolve;
              }),
            onRegisterAbort: (abortFn) => {
              ctrl.abortActiveWorker = abortFn;
            },
          },
          onProgress: (prog) => {
            setCoSimProgress(prog);
            if (prog.running) {
              taskManager.upsertTask({
                id: 'cosim-full',
                name: 'Two-Tier Co-Simulation (Sim All)',
                category: 'simulation',
                status: prog.paused ? 'paused' : 'running',
                detail: `${prog.currentLabel} (${prog.completed}/${Math.max(1, prog.total)})`,
                engine: 'Web Worker',
                canPause: true,
                canCancel: true,
                unitsDone: prog.completed,
                unitsTotal: Math.max(1, prog.total),
                unitLabel: 'stages',
                explicitEtaMs: prog.estimatedRemainingMs ?? undefined,
                handlers: {
                  onPause: handlePauseCoSim,
                  onResume: handleResumeCoSim,
                  onCancel: handleCancelCoSim,
                },
              });
            }
          },
        });
        setLastCoSimReport(report);
        if (report.cancelled) {
          taskManager.upsertTask({
            id: 'cosim-full',
            name: 'Two-Tier Co-Simulation (Sim All)',
            category: 'simulation',
            status: 'cancelled',
            detail: `Cancelled after ${report.solvedCount} solved stage${report.solvedCount === 1 ? '' : 's'}`,
            engine: 'Web Worker',
            unitsDone: report.solvedCount,
            unitsTotal: Math.max(1, report.solvedCount + 1),
          });
        } else {
          taskManager.upsertTask({
            id: 'cosim-full',
            name: 'Two-Tier Co-Simulation (Sim All)',
            category: 'simulation',
            status: 'completed',
            detail: `${report.solvedCount} solved · ${report.cacheHitCount} cached · ${Math.round(report.totalElapsedMs)} ms`,
            engine: 'Web Worker',
            unitsDone: Math.max(1, report.stages.length),
            unitsTotal: Math.max(1, report.stages.length),
          });
        }
        if (report.tflnConfigPatch) {
          setState((prev) => ({
            ...prev,
            params: {
              ...prev.params,
              tflnConfig: {
                ...(prev.params.tflnConfig ?? createDefaultTflnOpaConfig()),
                ...report.tflnConfigPatch,
              },
            },
          }));
        }
      } catch (err) {
        console.error('Co-Simulation failed:', err);
        setCoSimProgress(null);
        taskManager.upsertTask({
          id: 'cosim-full',
          name: 'Two-Tier Co-Simulation (Sim All)',
          category: 'simulation',
          status: 'error',
          detail: err instanceof Error ? err.message : 'Worker error',
          engine: 'Web Worker',
        });
      } finally {
        coSimCtrlRef.current = null;
      }
    },
    [activeCircuit],
  );

  const handleApplyExternalTflnBindings = useCallback(() => {
    const patch = buildTflnConfigPatchFromModels(latestParamsRef.current);
    if (Object.keys(patch).length > 0) {
      setState((prev) => ({
        ...prev,
        params: {
          ...prev.params,
          tflnConfig: {
            ...(prev.params.tflnConfig ?? createDefaultTflnOpaConfig()),
            ...patch,
          },
        },
      }));
    }
  }, []);

  const handleCapturePng = useCallback(() => {
    const url = controllerRef.current?.capturePublicationPng({
      title: activeCircuit.name,
      subtitle: `${state.params.wavelengthNm.toFixed(1)} nm · ${state.params.physicsMode}`,
      readout: `${telemetry.detectedPowerDbm.toFixed(2)} dBm`,
    });
    if (url) {
      const a = document.createElement('a');
      a.href = url;
      a.download = `${activeCircuit.id}-figure.png`;
      a.click();
    }
  }, [activeCircuit.id, activeCircuit.name, state.params.physicsMode, state.params.wavelengthNm, telemetry.detectedPowerDbm]);

  const handleOpenTflnConsole = useCallback(() => {
    handleUpdateParams({
      outputMode: 'opa',
      opaArchitecture: 'tfln-4x4',
    });
    setTflnConsoleOpen(true);
  }, [handleUpdateParams]);

  const openExternalStudio = useCallback((tab: StudioTab) => {
    setLumericalInitialTab(tab);
    setLumericalOpen(true);
  }, []);

  const projectHubPresets = useMemo(
    () =>
      CIRCUIT_PRESETS.map((p) => ({
        id: p.id,
        name: p.name,
        description: p.description,
      })),
    [],
  );

  const topbarCircuitName = workspaceMode === 'designer' ? draftCircuit.name : activeCircuit.name;
  const topbarPartCount =
    workspaceMode === 'designer' ? draftCircuit.nodes.length : activeCircuit.nodes.length;
  const showTopBar = !(presentationMode && workspaceMode === '3d');

  return (
    <main className="simuview-root">
      {showTopBar && (
        <WorkspaceSwitcher
          workspaceMode={workspaceMode}
          onWorkspaceModeChange={handleWorkspaceModeChange}
          circuitName={topbarCircuitName}
          circuitPartCount={topbarPartCount}
          wavelengthNm={state.params.wavelengthNm}
          coSimStatus={coSimStatus}
          coSimProgress={coSimProgress}
          lastCoSimReport={lastCoSimReport}
          onRunFullCoSim={handleRunFullCoSim}
          onOpenExternalData={() => openExternalStudio('import')}
          onOpenMath={() => setMathOpen(true)}
          onOpenManual={() => setManualOpen(true)}
          onOpenProjectHub={() => setProjectHubOpen(true)}
          floatingFarFieldOpen={floatingFarFieldOpen}
          onToggleFloatingFarField={() => setFloatingFarFieldOpen((open) => !open)}
          onCapturePng={handleCapturePng}
          onTogglePresentation={() => setPresentationMode((p) => !p)}
          gpuStats={gpuStats}
          gpuSelection={gpuSelection}
          isSwitchingGpu={isSwitchingGpu}
          qualityMode={qualityMode}
          maxFps={maxFps}
          onSelectGpu={handleSelectGpu}
          onQualityModeChange={setQualityMode}
          onMaxFpsChange={setMaxFps}
          taskManagerOpen={taskManagerOpen}
          onToggleTaskManager={() => setTaskManagerOpen((open) => !open)}
        />
      )}
      <div
        ref={containerRef}
        className="simuview-canvas-container"
        aria-label="Interactive 3D 1550 nm Optical Characterization Benchtop & PIC-OPA"
        style={{ visibility: workspaceMode === '3d' ? 'visible' : 'hidden' }}
      />
      {workspaceMode === '3d' && render3dUserPaused && (
        <div
          className="sv-render-paused-banner"
          role="status"
          data-testid="render-3d-paused-banner"
        >
          <span>3D Bench Rendering Paused</span>
          <button
            type="button"
            className="sv-render-resume-btn"
            onClick={() => setRender3dUserPaused(false)}
          >
            Resume
          </button>
        </div>
      )}
      {workspaceMode === '3d' ? (
        <>
          <HudOverlay
            state={state}
            telemetry={telemetry}
            activeCircuit={activeCircuit}
            onWorkspaceModeChange={handleWorkspaceModeChange}
            hasOpaChip={compiled.hasOpaChip}
            onTogglePlay={handleTogglePlay}
            onFlowSpeedChange={handleFlowSpeedChange}
            onToggleLabels={handleToggleLabels}
            onSelectPreset={handleSelectPreset}
            onUpdateParams={handleUpdateParams}
            onResetParams={handleResetParams}
            presentationMode={presentationMode}
            onTogglePresentation={() => setPresentationMode((p) => !p)}
            onToggleFloatingFarField={() => setFloatingFarFieldOpen((open) => !open)}
            onOpenStandaloneFarField={() => {
              setFloatingFarFieldOpen(false);
              setWorkspaceMode('farfield');
            }}
            onOpenTflnConsole={handleOpenTflnConsole}
            onCapturePng={handleCapturePng}
            onSimulateFdtdBox={handleSimulateFdtdBox}
          />
          {floatingFarFieldOpen && !presentationMode && (
            <FarFieldMonitor
              mode="floating"
              params={state.params}
              telemetry={telemetry}
              isPlaying={state.isPlaying}
              renderPaused={renderFarFieldPaused}
              onTogglePlay={handleTogglePlay}
              onUpdateParams={handleUpdateParams}
              onResetParams={handleResetParams}
              onOpenTflnConsole={() => setTflnConsoleOpen(true)}
              onSwitchMode={(nextMode) => {
                if (nextMode === 'standalone') {
                  setFloatingFarFieldOpen(false);
                  setWorkspaceMode('farfield');
                }
              }}
              onClose={() => setFloatingFarFieldOpen(false)}
            />
          )}
        </>
      ) : workspaceMode === 'farfield' ? (
        <FarFieldMonitor
          mode="standalone"
          params={state.params}
          telemetry={telemetry}
          isPlaying={state.isPlaying}
          renderPaused={renderFarFieldPaused}
          onTogglePlay={handleTogglePlay}
          onUpdateParams={handleUpdateParams}
          onResetParams={handleResetParams}
          onOpenTflnConsole={() => setTflnConsoleOpen(true)}
          onSwitchMode={(nextMode) => {
            if (nextMode === 'floating') {
              setWorkspaceMode('3d');
              setFloatingFarFieldOpen(true);
            }
          }}
          onClose={() => setWorkspaceMode('3d')}
        />
      ) : workspaceMode === 'physics-lab' ? (
        <PhysicsLabWorkspace
          initialTab={labInitialTab}
          focusNode={labFocusNode}
          focusConnectionId={labFocusConnectionId}
          params={state.params}
          telemetry={telemetry}
          activeCircuit={activeCircuit}
          solverResult={solverResult}
          onUpdateParams={handleUpdateParams}
          onUpdateCircuitNode={handleUpdateActiveCircuitNode}
          onLoadPreset={(presetId) => {
            swapToPreset(presetId);
            if (presetId === 'tfln-4x4-bench') {
              handleUpdateParams({
                outputMode: 'opa',
                opaArchitecture: 'tfln-4x4',
              });
            }
          }}
          onOpenDesigner={() => setWorkspaceMode('designer')}
          onOpenFarField={() => setWorkspaceMode('farfield')}
          onPlaceFdtdBoxIn3D={handlePlaceFdtdBoxIn3D}
          onOpenPreSimStudio={() => openExternalStudio('presim')}
        />
      ) : (
        <div
          style={{
            position: 'fixed',
            top: 44,
            left: 0,
            right: 0,
            bottom: 0,
            zIndex: 10,
            background: '#090c12',
          }}
        >
          <CircuitDesigner
            circuit={draftCircuit}
            globalParams={state.params}
            onCircuitChange={(next) => {
              setDraftCircuit(next);
              setActiveCircuit(next);
            }}
            onImportTo3D={handleImportTo3D}
            onOpenPhysicsLab={handleOpenPhysicsLabForNode}
          />
        </div>
      )}
      {workspaceMode === '3d' && !presentationMode && (
        <NodeQuickInspector3D
          nodeId={selectedNodeId3D}
          circuit={activeCircuit}
          solverResult={solverResult}
          onClose={() => setSelectedNodeId3D(null)}
          onOpenLumerical={() => openExternalStudio('import')}
          onOpenMath={() => setMathOpen(true)}
          onOpenDesigner={() => setWorkspaceMode('designer')}
          onOpenPhysicsLab={handleOpenPhysicsLabForNode}
          onOpenTflnConsole={handleOpenTflnConsole}
        />
      )}
      <MathInspectorModal
        isOpen={mathOpen}
        solverResult={solverResult}
        onClose={() => setMathOpen(false)}
      />
      <LumericalDataModal
        isOpen={lumericalOpen}
        initialTab={lumericalInitialTab}
        circuit={activeCircuit}
        params={state.params}
        solverResult={solverResult}
        lastCoSimReport={lastCoSimReport}
        onRunFullCoSim={handleRunFullCoSim}
        onApplyExternalBindings={handleApplyExternalTflnBindings}
        onUpdateParams={handleUpdateParams}
        onClose={() => setLumericalOpen(false)}
      />
      <ProjectHubModal
        open={projectHubOpen}
        activeWorkspace={workspaceMode}
        activeCircuitName={topbarCircuitName}
        presets={projectHubPresets}
        activePresetId={activeCircuit.id}
        onSelectWorkspace={(m) => {
          setWorkspaceMode(m);
          setProjectHubOpen(false);
        }}
        onSelectPreset={(presetId) => {
          swapToPreset(presetId);
          if (presetId === 'tfln-4x4-bench') {
            handleUpdateParams({
              outputMode: 'opa',
              opaArchitecture: 'tfln-4x4',
            });
          }
        }}
        onOpenPreSimStudio={() => {
          setProjectHubOpen(false);
          openExternalStudio('presim');
        }}
        onOpenImportStudio={() => {
          setProjectHubOpen(false);
          openExternalStudio('import');
        }}
        onClose={() => setProjectHubOpen(false)}
      />
      <ManualModal
        isOpen={manualOpen}
        params={state.params}
        telemetry={telemetry}
        onStartLab={(presetId) => {
          swapToPreset(presetId);
          const preset = getCircuitPreset(presetId);
          if (preset) {
            const c = compileCircuitToScene(preset, latestParamsRef.current);
            setState((prev) => ({
              ...prev,
              params: {
                ...prev.params,
                outputMode: c.hasOpaChip ? 'opa' : 'photodetector',
              },
            }));
          }
        }}
        onClose={() => setManualOpen(false)}
      />
      <TflnChipModal
        isOpen={tflnConsoleOpen}
        params={state.params}
        telemetry={telemetry}
        onUpdateParams={handleUpdateParams}
        onClose={() => setTflnConsoleOpen(false)}
      />
      <TaskManagerPanel
        isOpen={taskManagerOpen}
        onClose={() => setTaskManagerOpen(false)}
      />
    </main>
  );
}

export default App;
