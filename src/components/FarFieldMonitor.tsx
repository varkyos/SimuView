import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Camera,
  Check,
  Circle,
  Copy,
  Cpu,
  Download,
  Eye,
  EyeOff,
  Film,
  Maximize2,
  Minimize2,
  Pause,
  Play,
  Radio,
  RotateCcw,
  SlidersHorizontal,
  Square,
  X,
} from 'lucide-react';
import { computeOpticalTelemetry } from '../physics/opticalEngine';
import { createDefaultTflnOpaConfig } from '../physics/tflnOpa4x4';
import type {
  OpaScanMode,
  OpaTopology,
  OpticalParams,
  OpticalTelemetry,
} from '../types/optics';
import {
  DEFAULT_FAR_FIELD_OPTIONS,
  renderFarFieldFrame,
  sampleFarFieldPoint,
  type FarFieldColormap,
  type FarFieldLayoutRect,
  type FarFieldProbeSample,
  type FarFieldRenderOptions,
  type FarFieldScale,
} from '../utils/farFieldRenderer';
import { encodeFramesToGif } from '../utils/gifEncoder';
import { taskManager } from '../utils/taskManager';

export type FarFieldMonitorMode = 'floating' | 'standalone';

export interface FarFieldMonitorProps {
  mode: FarFieldMonitorMode;
  params: OpticalParams;
  telemetry: OpticalTelemetry;
  isPlaying: boolean;
  renderPaused?: boolean;
  onTogglePlay: () => void;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onResetParams: () => void;
  onSwitchMode: (mode: FarFieldMonitorMode) => void;
  onOpenTflnConsole?: () => void;
  onClose: () => void;
}

type StudioTab = 'controls' | 'display' | 'gif';
type GifSubMode = 'sweep' | 'live';

type SweepTargetId =
  | 'steerAzimuthDeg'
  | 'steerElevationDeg'
  | 'emitterPitchUm'
  | 'emitterCountZ'
  | 'wavelengthNm'
  | 'polarizerAngleDeg'
  | 'tfln-phaseNoise'
  | 'tfln-mmiImbalance'
  | 'tfln-buriedLoss'
  | 'tfln-emitterWidth'
  | 'scan-sweep-1d'
  | 'scan-raster-2d'
  | 'scan-lissajous';

interface SweepTargetSpec {
  id: SweepTargetId;
  label: string;
  unit: string;
  min: number;
  max: number;
  step: number;
  defaultStart: number;
  defaultEnd: number;
  isTrajectory?: boolean;
  requires2D?: boolean;
}

const SWEEP_TARGETS: SweepTargetSpec[] = [
  {
    id: 'steerAzimuthDeg',
    label: 'Azimuth Steering (θ_z)',
    unit: '°',
    min: -45,
    max: 45,
    step: 1,
    defaultStart: -36,
    defaultEnd: 36,
  },
  {
    id: 'steerElevationDeg',
    label: 'Elevation Steering (θ_y)',
    unit: '°',
    min: -35,
    max: 35,
    step: 1,
    defaultStart: -26,
    defaultEnd: 26,
    requires2D: true,
  },
  {
    id: 'emitterPitchUm',
    label: 'Emitter Pitch (d)',
    unit: 'µm',
    min: 0.5,
    max: 5.0,
    step: 0.05,
    defaultStart: 0.75,
    defaultEnd: 3.1,
  },
  {
    id: 'emitterCountZ',
    label: 'Emitter Count (N_z)',
    unit: 'ch',
    min: 2,
    max: 64,
    step: 1,
    defaultStart: 4,
    defaultEnd: 32,
  },
  {
    id: 'wavelengthNm',
    label: 'Wavelength (λ)',
    unit: 'nm',
    min: 1520,
    max: 1580,
    step: 1,
    defaultStart: 1520,
    defaultEnd: 1580,
  },
  {
    id: 'polarizerAngleDeg',
    label: 'Polarizer Angle (θ)',
    unit: '°',
    min: 0,
    max: 90,
    step: 1,
    defaultStart: 0,
    defaultEnd: 85,
  },
  {
    id: 'tfln-phaseNoise',
    label: 'TFLN 4×4: Phase Noise (σ_φ)',
    unit: 'rad',
    min: 0,
    max: 0.8,
    step: 0.02,
    defaultStart: 0.0,
    defaultEnd: 0.65,
    requires2D: true,
  },
  {
    id: 'tfln-mmiImbalance',
    label: 'TFLN 4×4: MMI Split Imbalance',
    unit: 'dB',
    min: 0,
    max: 1.5,
    step: 0.05,
    defaultStart: 0.0,
    defaultEnd: 1.2,
    requires2D: true,
  },
  {
    id: 'tfln-buriedLoss',
    label: 'TFLN 4×4: Buried 0.5µm Loss',
    unit: 'dB',
    min: 0,
    max: 3.0,
    step: 0.05,
    defaultStart: 0.0,
    defaultEnd: 2.5,
    requires2D: true,
  },
  {
    id: 'tfln-emitterWidth',
    label: 'TFLN 4×4: Emitter Width (w_e)',
    unit: 'µm',
    min: 0.6,
    max: 1.8,
    step: 0.05,
    defaultStart: 0.6,
    defaultEnd: 1.8,
    requires2D: true,
  },
  {
    id: 'scan-sweep-1d',
    label: 'Trajectory: 1D Sweep',
    unit: '',
    min: 0,
    max: 1,
    step: 1,
    defaultStart: 0,
    defaultEnd: 1,
    isTrajectory: true,
  },
  {
    id: 'scan-raster-2d',
    label: 'Trajectory: 2D Raster',
    unit: '',
    min: 0,
    max: 1,
    step: 1,
    defaultStart: 0,
    defaultEnd: 1,
    isTrajectory: true,
    requires2D: true,
  },
  {
    id: 'scan-lissajous',
    label: 'Trajectory: 2D Lissajous',
    unit: '',
    min: 0,
    max: 1,
    step: 1,
    defaultStart: 0,
    defaultEnd: 1,
    isTrajectory: true,
    requires2D: true,
  },
];

const COLORMAPS: { id: FarFieldColormap; label: string }[] = [
  { id: 'ir-phosphor', label: 'IR Phosphor' },
  { id: 'inferno', label: 'Inferno' },
  { id: 'viridis', label: 'Viridis' },
  { id: 'cyan-laser', label: 'Cyan Laser' },
  { id: 'grayscale', label: 'Grayscale' },
];

const SCALES: { id: FarFieldScale; label: string }[] = [
  { id: 'perceptual', label: 'Perceptual' },
  { id: 'linear', label: 'Linear' },
  { id: 'log-db', label: 'Log (dB)' },
];

const PNG_RESOLUTIONS = [
  { label: '800 × 600', width: 800, height: 600 },
  { label: '1024 × 768', width: 1024, height: 768 },
  { label: '1200 × 900', width: 1200, height: 900 },
  { label: '1600 × 1200', width: 1600, height: 1200 },
];

const GIF_RESOLUTIONS = [
  { label: '384 × 288 (Fast)', width: 384, height: 288 },
  { label: '480 × 360 (Balanced)', width: 480, height: 360 },
  { label: '640 × 480 (Crisp)', width: 640, height: 480 },
];

const SCAN_MODES: { id: OpaScanMode; label: string }[] = [
  { id: 'manual', label: 'Manual' },
  { id: 'sweep-1d', label: '1D Sweep' },
  { id: 'raster-2d', label: '2D Raster' },
  { id: 'lissajous', label: 'Lissajous' },
];

function buildSweepFrameParams(
  base: OpticalParams,
  target: SweepTargetSpec,
  tNorm: number, // [0, 1]
  startVal: number,
  endVal: number,
): { frameParams: OpticalParams; highlightText: string } {
  const next: OpticalParams = { ...base, outputMode: 'opa', scanMode: 'manual' };

  if (target.id === 'scan-sweep-1d') {
    const az = 34 * Math.sin(tNorm * Math.PI * 2);
    next.steerAzimuthDeg = Math.round(az * 10) / 10;
    return {
      frameParams: next,
      highlightText: `1D SWEEP · θ_z=${next.steerAzimuthDeg >= 0 ? '+' : ''}${next.steerAzimuthDeg.toFixed(1)}°`,
    };
  }

  if (target.id === 'scan-raster-2d') {
    next.opaTopology = '2d';
    next.emitterCountZ = Math.min(16, Math.max(2, next.emitterCountZ));
    next.emitterCountY = Math.min(16, Math.max(2, next.emitterCountY || 8));
    const fast = (tNorm * 6) % 2;
    const triAz = fast < 1 ? fast * 2 - 1 : 3 - fast * 2;
    const slow = (tNorm * 2) % 2;
    const triEl = slow < 1 ? slow * 2 - 1 : 3 - slow * 2;
    next.steerAzimuthDeg = Math.round(32 * triAz * 10) / 10;
    next.steerElevationDeg = Math.round(22 * triEl * 10) / 10;
    return {
      frameParams: next,
      highlightText: `RASTER · (${next.steerAzimuthDeg.toFixed(0)}°, ${next.steerElevationDeg.toFixed(0)}°)`,
    };
  }

  if (target.id === 'scan-lissajous') {
    next.opaTopology = '2d';
    next.emitterCountZ = Math.min(16, Math.max(2, next.emitterCountZ));
    next.emitterCountY = Math.min(16, Math.max(2, next.emitterCountY || 8));
    const phi = tNorm * Math.PI * 2;
    next.steerAzimuthDeg = Math.round(34 * Math.sin(3 * phi) * 10) / 10;
    next.steerElevationDeg = Math.round(24 * Math.sin(2 * phi + Math.PI / 4) * 10) / 10;
    return {
      frameParams: next,
      highlightText: `LISSAJOUS · (${next.steerAzimuthDeg.toFixed(0)}°, ${next.steerElevationDeg.toFixed(0)}°)`,
    };
  }

  const val = startVal + (endVal - startVal) * tNorm;

  if (target.id === 'steerAzimuthDeg') {
    next.steerAzimuthDeg = Math.round(val * 10) / 10;
    return {
      frameParams: next,
      highlightText: `SWEEP θ_z = ${next.steerAzimuthDeg >= 0 ? '+' : ''}${next.steerAzimuthDeg.toFixed(1)}°`,
    };
  }

  if (target.id === 'steerElevationDeg') {
    next.opaTopology = '2d';
    next.emitterCountZ = Math.min(16, Math.max(2, next.emitterCountZ));
    next.emitterCountY = Math.min(16, Math.max(2, next.emitterCountY || 8));
    next.steerElevationDeg = Math.round(val * 10) / 10;
    return {
      frameParams: next,
      highlightText: `SWEEP θ_y = ${next.steerElevationDeg >= 0 ? '+' : ''}${next.steerElevationDeg.toFixed(1)}°`,
    };
  }

  if (target.id === 'emitterPitchUm') {
    next.emitterPitchUm = Math.round(val * 100) / 100;
    const tel = computeOpticalTelemetry(next);
    return {
      frameParams: next,
      highlightText: `PITCH d=${next.emitterPitchUm.toFixed(2)} µm · ${tel.opa.gratingLobes.length} Lobes`,
    };
  }

  if (target.id === 'emitterCountZ') {
    const cap = next.opaTopology === '2d' ? 16 : 64;
    next.emitterCountZ = Math.max(2, Math.min(cap, Math.round(val)));
    const tel = computeOpticalTelemetry(next);
    return {
      frameParams: next,
      highlightText: `N_z=${next.emitterCountZ} · FWHM ${tel.opa.fwhmAzimuthDeg.toFixed(2)}°`,
    };
  }

  if (target.id === 'wavelengthNm') {
    next.wavelengthNm = Math.round(val * 10) / 10;
    return {
      frameParams: next,
      highlightText: `λ = ${next.wavelengthNm.toFixed(1)} nm`,
    };
  }

  if (
    target.id === 'tfln-phaseNoise' ||
    target.id === 'tfln-mmiImbalance' ||
    target.id === 'tfln-buriedLoss' ||
    target.id === 'tfln-emitterWidth'
  ) {
    next.opaArchitecture = 'tfln-4x4';
    next.opaTopology = '2d';
    next.emitterCountZ = 4;
    next.emitterCountY = 4;
    const baseCfg = next.tflnConfig ?? createDefaultTflnOpaConfig();
    if (target.id === 'tfln-phaseNoise') {
      next.tflnConfig = { ...baseCfg, phaseNoiseStdRad: Math.round(val * 100) / 100 };
      const tel = computeOpticalTelemetry(next);
      return {
        frameParams: next,
        highlightText: `TFLN σ_φ=${next.tflnConfig.phaseNoiseStdRad.toFixed(2)} rad · S=${(tel.opa.tfln?.strehlRatio ?? 1).toFixed(2)}`,
      };
    }
    if (target.id === 'tfln-mmiImbalance') {
      next.tflnConfig = { ...baseCfg, mmiSplitImbalanceDb: Math.round(val * 100) / 100 };
      return {
        frameParams: next,
        highlightText: `TFLN MMI IMBAL ${next.tflnConfig.mmiSplitImbalanceDb.toFixed(2)} dB/stg`,
      };
    }
    if (target.id === 'tfln-buriedLoss') {
      next.tflnConfig = { ...baseCfg, buriedExtraLossDb: Math.round(val * 100) / 100 };
      return {
        frameParams: next,
        highlightText: `BURIED 0.5µm LOSS +${next.tflnConfig.buriedExtraLossDb.toFixed(2)} dB`,
      };
    }
    next.tflnConfig = { ...baseCfg, emitterWidthUm: Math.round(val * 100) / 100 };
    const ff = (next.tflnConfig.emitterWidthUm / next.emitterPitchUm) ** 2;
    return {
      frameParams: next,
      highlightText: `EMITTER w_e=${next.tflnConfig.emitterWidthUm.toFixed(2)} µm · FF=${ff.toFixed(2)}`,
    };
  }

  // polarizerAngleDeg
  next.polarizerAngleDeg = Math.round(val * 10) / 10;
  const malusPct = Math.cos((next.polarizerAngleDeg * Math.PI) / 180) ** 2 * 100;
  return {
    frameParams: next,
    highlightText: `POL ${next.polarizerAngleDeg.toFixed(0)}° · ${malusPct.toFixed(0)}%`,
  };
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function formatSignedDeg(deg: number): string {
  const sign = deg > 0.05 ? '+' : '';
  return `${sign}${deg.toFixed(1)}°`;
}

export function FarFieldMonitor({
  mode,
  params,
  telemetry,
  isPlaying,
  renderPaused = false,
  onTogglePlay,
  onUpdateParams,
  onResetParams,
  onSwitchMode,
  onOpenTflnConsole,
  onClose,
}: FarFieldMonitorProps) {
  const isFloating = mode === 'floating';
  const isTfln = params.opaArchitecture === 'tfln-4x4';
  const is2D = isTfln || params.opaTopology === '2d';
  const { opa } = telemetry;

  // Display options shared seamlessly between Floating & Standalone
  const [renderOptions, setRenderOptions] = useState<FarFieldRenderOptions>({
    ...DEFAULT_FAR_FIELD_OPTIONS,
  });

  // Standalone Studio drawer state
  const [studioOpen, setStudioOpen] = useState(true);
  const [studioTab, setStudioTab] = useState<StudioTab>('controls');
  const [cleanView, setCleanView] = useState(false);

  // Floating window geometry & inline drawer state
  const [winPos, setWinPos] = useState<{ x: number; y: number }>(() => ({
    x: typeof window !== 'undefined' ? Math.max(24, Math.round(window.innerWidth * 0.22)) : 280,
    y: 86,
  }));
  const [winSize, setWinSize] = useState<{ w: number; h: number }>({ w: 540, h: 430 });
  const [floatingDrawerOpen, setFloatingDrawerOpen] = useState(false);

  // Drag & resize tracking
  const dragRef = useRef<{
    type: 'move' | 'resize';
    startX: number;
    startY: number;
    origX: number;
    origY: number;
    origW: number;
    origH: number;
  } | null>(null);

  // Canvas & hover probe state
  const stageRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const layoutRectRef = useRef<FarFieldLayoutRect | null>(null);
  const [canvasDims, setCanvasDims] = useState<{ w: number; h: number }>({ w: 720, h: 540 });
  const [probeSample, setProbeSample] = useState<FarFieldProbeSample | null>(null);
  const isSteeringDragRef = useRef(false);

  // PNG export state
  const [pngResIdx, setPngResIdx] = useState(1); // 1024x768
  const [copyFeedback, setCopyFeedback] = useState<'idle' | 'copied' | 'downloaded'>('idle');

  // GIF Studio state
  const [gifSubMode, setGifSubMode] = useState<GifSubMode>('sweep');
  const [sweepTargetId, setSweepTargetId] = useState<SweepTargetId>('steerAzimuthDeg');
  const [sweepStart, setSweepStart] = useState<number>(-36);
  const [sweepEnd, setSweepEnd] = useState<number>(36);
  const [sweepPingPong, setSweepPingPong] = useState<boolean>(true);
  const [sweepFrames, setSweepFrames] = useState<number>(36);
  const [gifFps, setGifFps] = useState<number>(15);
  const [gifResIdx, setGifResIdx] = useState<number>(1); // 480x360
  const [isPreviewingSweep, setIsPreviewingSweep] = useState<boolean>(false);
  const [previewOverride, setPreviewOverride] = useState<{
    params: OpticalParams;
    highlightText: string;
  } | null>(null);

  // Live manual capture state
  const [isRecordingLive, setIsRecordingLive] = useState<boolean>(false);
  const [recordedCount, setRecordedCount] = useState<number>(0);
  const liveFramesRef = useRef<ImageData[]>([]);
  const liveCanvasRef = useRef<HTMLCanvasElement | null>(null);

  // GIF encoding & result state
  const [isEncodingGif, setIsEncodingGif] = useState<boolean>(false);
  const [encodeProgress, setEncodeProgress] = useState<number>(0);
  const [generatedGif, setGeneratedGif] = useState<{
    url: string;
    sizeBytes: number;
    frameCount: number;
    fps: number;
    width: number;
    height: number;
    filename: string;
  } | null>(null);

  const activeSweepSpec = useMemo(
    () => SWEEP_TARGETS.find((t) => t.id === sweepTargetId) ?? SWEEP_TARGETS[0],
    [sweepTargetId],
  );

  const latestParamsRef = useRef(params);
  latestParamsRef.current = params;
  const latestTelemetryRef = useRef(telemetry);
  latestTelemetryRef.current = telemetry;
  const latestOptionsRef = useRef(renderOptions);
  latestOptionsRef.current = renderOptions;

  // Clean up generated GIF blob URL on unmount or replacement
  useEffect(() => {
    return () => {
      if (generatedGif?.url) {
        URL.revokeObjectURL(generatedGif.url);
      }
    };
  }, [generatedGif]);

  // Keyboard shortcuts in standalone mode (F = clean screenshot view, Esc = exit clean view)
  useEffect(() => {
    if (isFloating) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === 'INPUT' && (e.target as HTMLInputElement).type !== 'range') return;
      if (tag === 'TEXTAREA' || tag === 'SELECT') return;
      if (e.key.toLowerCase() === 'f') {
        setCleanView((v) => !v);
      } else if (e.key === 'Escape' && cleanView) {
        setCleanView(false);
      }
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isFloating, cleanView]);

  // Measure canvas stage container dynamically via ResizeObserver
  useEffect(() => {
    const el = stageRef.current;
    if (!el) return;

    const updateSize = () => {
      const rect = el.getBoundingClientRect();
      if (rect.width < 40 || rect.height < 40) return;
      const w = Math.min(1100, Math.max(280, Math.floor(rect.width)));
      const h = Math.min(860, Math.max(220, Math.floor(rect.height)));
      setCanvasDims((prev) => (prev.w === w && prev.h === h ? prev : { w, h }));
    };

    updateSize();
    const ro = new ResizeObserver(updateSize);
    ro.observe(el);
    return () => ro.disconnect();
  }, [mode, studioOpen, cleanView, floatingDrawerOpen, winSize]);

  // Active sweep preview animation loop
  useEffect(() => {
    if (!isPreviewingSweep) {
      setPreviewOverride(null);
      return;
    }

    let rafId = 0;
    const startedAt = performance.now();
    const totalDurationMs = Math.max(800, (sweepFrames / Math.max(4, gifFps)) * 1000);

    const tick = (now: number) => {
      const elapsed = (now - startedAt) % totalDurationMs;
      const rawT = elapsed / totalDurationMs;
      const tNorm =
        !activeSweepSpec.isTrajectory && sweepPingPong
          ? rawT < 0.5
            ? rawT * 2
            : (1 - rawT) * 2
          : rawT;

      const { frameParams, highlightText } = buildSweepFrameParams(
        latestParamsRef.current,
        activeSweepSpec,
        tNorm,
        sweepStart,
        sweepEnd,
      );
      setPreviewOverride({ params: frameParams, highlightText });
      rafId = requestAnimationFrame(tick);
    };

    rafId = requestAnimationFrame(tick);
    return () => {
      cancelAnimationFrame(rafId);
      setPreviewOverride(null);
    };
  }, [isPreviewingSweep, activeSweepSpec, sweepStart, sweepEnd, sweepPingPong, sweepFrames, gifFps]);

  // Effective params/telemetry displayed on canvas
  const displayParams = previewOverride ? previewOverride.params : params;
  const displayTelemetry = useMemo(
    () => (previewOverride ? computeOpticalTelemetry(previewOverride.params) : telemetry),
    [previewOverride, telemetry],
  );

  // Track Far-Field Sweep Preview in centralized Task Manager
  useEffect(() => {
    if (!isPreviewingSweep) {
      const existing = taskManager.getTask('farfield-sweep');
      if (existing && (existing.status === 'running' || existing.status === 'paused')) {
        taskManager.removeTask('farfield-sweep');
      }
      return;
    }
    taskManager.upsertTask({
      id: 'farfield-sweep',
      name: 'Far-Field Sweep Preview',
      category: 'sweep',
      status: renderPaused ? 'paused' : 'running',
      detail: `${activeSweepSpec.label} · ${sweepFrames} frames @ ${gifFps} fps`,
      engine: '2D Canvas',
      canPause: true,
      canCancel: true,
      progress: null,
      handlers: {
        onPause: () => setIsPreviewingSweep(false),
        onCancel: () => setIsPreviewingSweep(false),
      },
    });
    return () => {
      const cur = taskManager.getTask('farfield-sweep');
      if (cur && cur.status !== 'cancelled') {
        taskManager.removeTask('farfield-sweep');
      }
    };
  }, [isPreviewingSweep, renderPaused, activeSweepSpec.label, sweepFrames, gifFps]);

  // Render live Far-Field frame whenever inputs, options, dimensions, or hover probe change
  useEffect(() => {
    if (renderPaused) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    if (canvas.width !== canvasDims.w) canvas.width = canvasDims.w;
    if (canvas.height !== canvasDims.h) canvas.height = canvasDims.h;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const effectiveOpts: FarFieldRenderOptions = {
      ...renderOptions,
      // In compact floating windows, automatically streamline slices only if very tiny
      showSlices:
        isFloating && canvasDims.w < 430 ? false : renderOptions.showSlices,
      highlightParamText: previewOverride?.highlightText,
      probePoint: probeSample
        ? { thetaZDeg: probeSample.thetaZDeg, thetaYDeg: probeSample.thetaYDeg }
        : null,
    };

    layoutRectRef.current = renderFarFieldFrame(
      ctx,
      canvasDims.w,
      canvasDims.h,
      displayParams,
      displayTelemetry,
      effectiveOpts,
    );
  }, [
    renderPaused,
    canvasDims,
    displayParams,
    displayTelemetry,
    renderOptions,
    probeSample,
    isFloating,
    previewOverride,
  ]);

  // Live manual GIF capture timer
  useEffect(() => {
    if (!isRecordingLive) return;

    const res = GIF_RESOLUTIONS[gifResIdx] ?? GIF_RESOLUTIONS[1];
    if (!liveCanvasRef.current) {
      liveCanvasRef.current = document.createElement('canvas');
    }
    const offCanvas = liveCanvasRef.current;
    offCanvas.width = res.width;
    offCanvas.height = res.height;
    const offCtx = offCanvas.getContext('2d', { willReadFrequently: true });
    if (!offCtx) return;

    liveFramesRef.current = [];
    setRecordedCount(0);

    const captureFrame = () => {
      if (liveFramesRef.current.length >= 120) {
        return;
      }
      renderFarFieldFrame(
        offCtx,
        res.width,
        res.height,
        latestParamsRef.current,
        latestTelemetryRef.current,
        {
          ...latestOptionsRef.current,
          probePoint: null,
        },
      );
      const imgData = offCtx.getImageData(0, 0, res.width, res.height);
      liveFramesRef.current.push(imgData);
      setRecordedCount(liveFramesRef.current.length);
    };

    captureFrame();
    const intervalMs = Math.max(40, Math.round(1000 / Math.max(5, gifFps)));
    const timer = window.setInterval(captureFrame, intervalMs);
    return () => window.clearInterval(timer);
  }, [isRecordingLive, gifFps, gifResIdx]);

  // Floating window drag & resize handlers
  const handleWindowPointerDown = (
    e: React.PointerEvent,
    type: 'move' | 'resize',
  ) => {
    if ((e.target as HTMLElement).closest('button')) return;
    e.preventDefault();
    try {
      (e.currentTarget as HTMLElement).setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic/non-active pointer capture errors
    }
    dragRef.current = {
      type,
      startX: e.clientX,
      startY: e.clientY,
      origX: winPos.x,
      origY: winPos.y,
      origW: winSize.w,
      origH: winSize.h,
    };
  };

  const handleWindowPointerMove = (e: React.PointerEvent) => {
    const d = dragRef.current;
    if (!d) return;
    const dx = e.clientX - d.startX;
    const dy = e.clientY - d.startY;
    if (d.type === 'move') {
      const maxX = Math.max(12, window.innerWidth - winSize.w - 12);
      const maxY = Math.max(12, window.innerHeight - 60);
      setWinPos({
        x: Math.min(maxX, Math.max(12, d.origX + dx)),
        y: Math.min(maxY, Math.max(12, d.origY + dy)),
      });
    } else {
      const maxW = Math.min(980, window.innerWidth - winPos.x - 16);
      const maxH = Math.min(820, window.innerHeight - winPos.y - 16);
      setWinSize({
        w: Math.min(maxW, Math.max(360, d.origW + dx)),
        h: Math.min(maxH, Math.max(300, d.origH + dy)),
      });
    }
  };

  const handleWindowPointerUp = () => {
    dragRef.current = null;
  };

  // Interactive hover probe & click-to-steer on the 2D Far-Field heatmap
  const mapClientToAngles = useCallback(
    (clientX: number, clientY: number): { thetaZDeg: number; thetaYDeg: number } | null => {
      const canvas = canvasRef.current;
      const layout = layoutRectRef.current;
      if (!canvas || !layout) return null;
      const rect = canvas.getBoundingClientRect();
      if (rect.width <= 0 || rect.height <= 0) return null;
      const cx = ((clientX - rect.left) / rect.width) * canvas.width;
      const cy = ((clientY - rect.top) / rect.height) * canvas.height;
      if (
        cx < layout.plotX ||
        cx > layout.plotX + layout.plotW ||
        cy < layout.plotY ||
        cy > layout.plotY + layout.plotH
      ) {
        return null;
      }
      const u = (cx - layout.plotX) / layout.plotW;
      const v = (cy - layout.plotY) / layout.plotH;
      const thetaZDeg = (u - 0.5) * renderOptions.azSpanDeg;
      const thetaYDeg = (0.5 - v) * renderOptions.elSpanDeg;
      return { thetaZDeg, thetaYDeg };
    },
    [renderOptions.azSpanDeg, renderOptions.elSpanDeg],
  );

  const steerToAngles = useCallback(
    (angles: { thetaZDeg: number; thetaYDeg: number }) => {
      const clampedAz = Math.max(-45, Math.min(45, Math.round(angles.thetaZDeg * 2) / 2));
      if (params.opaTopology === '2d') {
        const clampedEl = Math.max(-35, Math.min(35, Math.round(angles.thetaYDeg * 2) / 2));
        onUpdateParams({
          outputMode: 'opa',
          steerAzimuthDeg: clampedAz,
          steerElevationDeg: clampedEl,
          scanMode: 'manual',
        });
      } else {
        onUpdateParams({
          outputMode: 'opa',
          steerAzimuthDeg: clampedAz,
          scanMode: 'manual',
        });
      }
    },
    [params.opaTopology, onUpdateParams],
  );

  const handleCanvasPointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const angles = mapClientToAngles(e.clientX, e.clientY);
    if (!angles) {
      setProbeSample(null);
      return;
    }
    setProbeSample(
      sampleFarFieldPoint(displayParams, displayTelemetry, angles.thetaZDeg, angles.thetaYDeg),
    );
    if (isSteeringDragRef.current && !isPreviewingSweep) {
      steerToAngles(angles);
    }
  };

  const handleCanvasPointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0 || isPreviewingSweep) return;
    const angles = mapClientToAngles(e.clientX, e.clientY);
    if (!angles) return;
    isSteeringDragRef.current = true;
    try {
      e.currentTarget.setPointerCapture(e.pointerId);
    } catch {
      // Ignore synthetic/non-active pointer capture errors
    }
    steerToAngles(angles);
  };

  const handleCanvasPointerUp = () => {
    isSteeringDragRef.current = false;
  };

  // Publication PNG rendering & export (Download or Clipboard Copy)
  const renderHighResPngCanvas = useCallback(
    (width: number, height: number): HTMLCanvasElement => {
      const off = document.createElement('canvas');
      off.width = width;
      off.height = height;
      const ctx = off.getContext('2d');
      if (ctx) {
        renderFarFieldFrame(ctx, width, height, displayParams, displayTelemetry, {
          ...renderOptions,
          probePoint: null,
        });
      }
      return off;
    },
    [displayParams, displayTelemetry, renderOptions],
  );

  const handleDownloadPng = useCallback(() => {
    const res = PNG_RESOLUTIONS[pngResIdx] ?? PNG_RESOLUTIONS[1];
    const off = renderHighResPngCanvas(res.width, res.height);
    const url = off.toDataURL('image/png');
    const a = document.createElement('a');
    a.href = url;
    const topoTag = displayParams.opaTopology === '2d'
      ? `${displayTelemetry.opa.effectiveCountZ}x${displayTelemetry.opa.effectiveCountY}`
      : `${displayTelemetry.opa.effectiveCountZ}ch`;
    a.download = `simuview-farfield-${topoTag}-${displayParams.wavelengthNm.toFixed(0)}nm.png`;
    a.click();
    setCopyFeedback('downloaded');
    window.setTimeout(() => setCopyFeedback('idle'), 1800);
  }, [pngResIdx, renderHighResPngCanvas, displayParams, displayTelemetry]);

  const handleCopyPng = useCallback(async () => {
    const res = PNG_RESOLUTIONS[pngResIdx] ?? PNG_RESOLUTIONS[1];
    const off = renderHighResPngCanvas(res.width, res.height);
    try {
      const blob = await new Promise<Blob | null>((resolve) => off.toBlob(resolve, 'image/png'));
      if (blob && navigator.clipboard && 'ClipboardItem' in window) {
        await navigator.clipboard.write([new ClipboardItem({ 'image/png': blob })]);
        setCopyFeedback('copied');
        window.setTimeout(() => setCopyFeedback('idle'), 1800);
        return;
      }
    } catch {
      // Fallback to direct download if clipboard permission denied in iframe
    }
    handleDownloadPng();
  }, [pngResIdx, renderHighResPngCanvas, handleDownloadPng]);

  // Select sweep target and load sensible start/end bounds
  const handleSelectSweepTarget = (id: SweepTargetId) => {
    setSweepTargetId(id);
    const spec = SWEEP_TARGETS.find((t) => t.id === id);
    if (spec) {
      setSweepStart(spec.defaultStart);
      setSweepEnd(spec.defaultEnd);
    }
  };

  // Fabricate deterministic Parameter Sweep GIF
  const handleFabricateSweepGif = useCallback(async () => {
    if (isEncodingGif) return;
    setIsPreviewingSweep(false);
    setIsEncodingGif(true);
    setEncodeProgress(0.02);

    try {
      const res = GIF_RESOLUTIONS[gifResIdx] ?? GIF_RESOLUTIONS[1];
      const off = document.createElement('canvas');
      off.width = res.width;
      off.height = res.height;
      const ctx = off.getContext('2d', { willReadFrequently: true });
      if (!ctx) throw new Error('Canvas 2D context unavailable');

      const frames: ImageData[] = [];
      const count = Math.max(8, Math.min(90, sweepFrames));
      const baseParams = latestParamsRef.current;

      for (let i = 0; i < count; i += 1) {
        const rawT = count > 1 ? i / count : 0;
        const tNorm =
          !activeSweepSpec.isTrajectory && sweepPingPong
            ? rawT < 0.5
              ? rawT * 2
              : (1 - rawT) * 2
            : count > 1
              ? i / (count - 1)
              : 0;

        const { frameParams, highlightText } = buildSweepFrameParams(
          baseParams,
          activeSweepSpec,
          tNorm,
          sweepStart,
          sweepEnd,
        );
        const frameTel = computeOpticalTelemetry(frameParams);
        renderFarFieldFrame(ctx, res.width, res.height, frameParams, frameTel, {
          ...renderOptions,
          probePoint: null,
          highlightParamText: highlightText,
        });
        frames.push(ctx.getImageData(0, 0, res.width, res.height));
        setEncodeProgress(0.02 + 0.38 * ((i + 1) / count));
        if (i % 4 === 3) {
          await new Promise((r) => setTimeout(r, 0));
        }
      }

      const blob = await encodeFramesToGif(frames, {
        width: res.width,
        height: res.height,
        fps: gifFps,
        loopCount: 0,
        onProgress: (p) => setEncodeProgress(0.4 + p * 0.6),
      });

      const url = URL.createObjectURL(blob);
      const filename = `simuview-farfield-${activeSweepSpec.id}.gif`;
      setGeneratedGif((prev) => {
        if (prev?.url) URL.revokeObjectURL(prev.url);
        return {
          url,
          sizeBytes: blob.size,
          frameCount: frames.length,
          fps: gifFps,
          width: res.width,
          height: res.height,
          filename,
        };
      });
    } finally {
      setIsEncodingGif(false);
      setEncodeProgress(0);
    }
  }, [
    isEncodingGif,
    gifResIdx,
    sweepFrames,
    activeSweepSpec,
    sweepPingPong,
    sweepStart,
    sweepEnd,
    renderOptions,
    gifFps,
  ]);

  // Stop live recording and compile recorded frames into GIF
  const handleStopAndCompileLiveGif = useCallback(async () => {
    setIsRecordingLive(false);
    const frames = liveFramesRef.current.slice();
    if (frames.length === 0) return;

    setIsEncodingGif(true);
    setEncodeProgress(0.05);
    if (isFloating) {
      setFloatingDrawerOpen(true);
      setStudioTab('gif');
      setGifSubMode('live');
    } else {
      setStudioOpen(true);
      setStudioTab('gif');
      setGifSubMode('live');
    }

    try {
      const width = frames[0].width;
      const height = frames[0].height;
      const blob = await encodeFramesToGif(frames, {
        width,
        height,
        fps: gifFps,
        loopCount: 0,
        onProgress: (p) => setEncodeProgress(p),
      });
      const url = URL.createObjectURL(blob);
      setGeneratedGif((prev) => {
        if (prev?.url) URL.revokeObjectURL(prev.url);
        return {
          url,
          sizeBytes: blob.size,
          frameCount: frames.length,
          fps: gifFps,
          width,
          height,
          filename: `simuview-farfield-live-${frames.length}f.gif`,
        };
      });
    } finally {
      setIsEncodingGif(false);
      setEncodeProgress(0);
    }
  }, [gifFps, isFloating]);

  const handleToggleLiveRecord = useCallback(() => {
    if (isRecordingLive) {
      void handleStopAndCompileLiveGif();
    } else {
      setIsPreviewingSweep(false);
      setIsRecordingLive(true);
    }
  }, [isRecordingLive, handleStopAndCompileLiveGif]);

  const handleTopology = (opaTopology: OpaTopology) => {
    if (opaTopology === '2d') {
      onUpdateParams({
        outputMode: 'opa',
        opaTopology: '2d',
        emitterCountZ: Math.min(16, Math.max(2, params.emitterCountZ)),
        emitterCountY: Math.min(16, Math.max(2, params.emitterCountY < 2 ? 8 : params.emitterCountY)),
      });
    } else {
      onUpdateParams({
        outputMode: 'opa',
        opaTopology: 'linear',
        scanMode:
          params.scanMode === 'raster-2d' || params.scanMode === 'lissajous'
            ? 'manual'
            : params.scanMode,
      });
    }
  };

  // Shared Studio Panel Body (used inside Standalone right drawer AND Floating popover drawer)
  const renderStudioPanelContent = () => (
    <div className="ffm-studio-inner">
      <div className="ffm-tab-bar" role="tablist" aria-label="Far-Field Studio tabs">
        <button
          type="button"
          role="tab"
          aria-selected={studioTab === 'controls'}
          className={`hud-seg-btn${studioTab === 'controls' ? ' is-active' : ''}`}
          onClick={() => setStudioTab('controls')}
        >
          Parameters
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={studioTab === 'display'}
          className={`hud-seg-btn${studioTab === 'display' ? ' is-active is-cyan' : ''}`}
          onClick={() => setStudioTab('display')}
        >
          Display &amp; PNG
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={studioTab === 'gif'}
          className={`hud-seg-btn${studioTab === 'gif' ? ' is-active' : ''}`}
          onClick={() => setStudioTab('gif')}
        >
          GIF Studio
        </button>
      </div>

      <div className="ffm-studio-scroll">
        {/* TAB 1: Live OPA Parameters */}
        {studioTab === 'controls' && (
          <div className="ffm-panel-section-stack">
            <div className="ffm-group">
              <div className="ffm-group-head">
                <span className="ffm-group-title">OPA Architecture</span>
                <span className="ffm-mono-dim hud-mono">
                  {isTfln
                    ? `TFLN 4×4 (FF ${(opa.tfln?.fillFactor ?? 0.36).toFixed(2)})`
                    : is2D
                      ? `${opa.effectiveCountZ}×${opa.effectiveCountY}`
                      : `1×${opa.effectiveCountZ}`}
                </span>
              </div>
              <div className="hud-medium-toggle">
                <button
                  type="button"
                  className={`hud-seg-btn${!isTfln ? ' is-active' : ''}`}
                  onClick={() => onUpdateParams({ outputMode: 'opa', opaArchitecture: 'generic-ula' })}
                >
                  Generic ULA
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${isTfln ? ' is-active is-cyan' : ''}`}
                  onClick={() =>
                    onUpdateParams({
                      outputMode: 'opa',
                      opaArchitecture: 'tfln-4x4',
                      opaTopology: '2d',
                      emitterCountZ: 4,
                      emitterCountY: 4,
                      emitterPitchUm: 2.0,
                    })
                  }
                >
                  TFLN 4×4 PIC
                </button>
              </div>
              <div className="hud-medium-toggle" role="group" aria-label="OPA emission orientation">
                <button
                  type="button"
                  className={`hud-seg-btn${params.opaEmissionMode !== 'surface-grating' ? ' is-active' : ''}`}
                  onClick={() => onUpdateParams({ outputMode: 'opa', opaEmissionMode: 'end-fire' })}
                >
                  End-Fire (+X)
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${params.opaEmissionMode === 'surface-grating' ? ' is-active is-cyan' : ''}`}
                  onClick={() => onUpdateParams({ outputMode: 'opa', opaEmissionMode: 'surface-grating' })}
                >
                  Upward (+Y)
                </button>
              </div>
            </div>

            {isTfln ? (
              <div className="ffm-group">
                {onOpenTflnConsole && (
                  <button
                    type="button"
                    className="tfln-console-btn"
                    onClick={onOpenTflnConsole}
                  >
                    <Cpu size={13} />
                    <span>Open TFLN 4×4 Chip Console</span>
                  </button>
                )}

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-tfln-we">Emitter Width w_e</label>
                  <span className="hud-mono hud-accent-emerald">
                    {params.tflnConfig.emitterWidthUm.toFixed(2)} µm (FF{' '}
                    {(opa.tfln?.fillFactor ?? 0.36).toFixed(2)})
                  </span>
                </div>
                <input
                  id="ffm-tfln-we"
                  type="range"
                  className="hud-slider hud-slider-cyan"
                  min={0.6}
                  max={1.8}
                  step={0.05}
                  value={params.tflnConfig.emitterWidthUm}
                  onChange={(e) =>
                    onUpdateParams({
                      outputMode: 'opa',
                      opaArchitecture: 'tfln-4x4',
                      tflnConfig: { ...params.tflnConfig, emitterWidthUm: Number(e.target.value) },
                    })
                  }
                />

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-tfln-noise">Phase Noise σ_φ</label>
                  <span className="hud-mono hud-accent-amber">
                    {params.tflnConfig.phaseNoiseStdRad.toFixed(2)} rad
                  </span>
                </div>
                <input
                  id="ffm-tfln-noise"
                  type="range"
                  className="hud-slider hud-slider-amber"
                  min={0}
                  max={0.8}
                  step={0.02}
                  value={params.tflnConfig.phaseNoiseStdRad}
                  onChange={(e) =>
                    onUpdateParams({
                      outputMode: 'opa',
                      opaArchitecture: 'tfln-4x4',
                      tflnConfig: { ...params.tflnConfig, phaseNoiseStdRad: Number(e.target.value) },
                    })
                  }
                />

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-tfln-imb">MMI Split Imbalance</label>
                  <span className="hud-mono hud-accent-amber">
                    {params.tflnConfig.mmiSplitImbalanceDb.toFixed(2)} dB
                  </span>
                </div>
                <input
                  id="ffm-tfln-imb"
                  type="range"
                  className="hud-slider hud-slider-amber"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={params.tflnConfig.mmiSplitImbalanceDb}
                  onChange={(e) =>
                    onUpdateParams({
                      outputMode: 'opa',
                      opaArchitecture: 'tfln-4x4',
                      tflnConfig: { ...params.tflnConfig, mmiSplitImbalanceDb: Number(e.target.value) },
                    })
                  }
                />

                <div className="hud-medium-toggle">
                  <button
                    type="button"
                    className={`hud-seg-btn${params.tflnConfig.buriedPhaseCalibrated ? ' is-active is-cyan' : ''}`}
                    onClick={() =>
                      onUpdateParams({
                        outputMode: 'opa',
                        opaArchitecture: 'tfln-4x4',
                        tflnConfig: { ...params.tflnConfig, buriedPhaseCalibrated: true },
                      })
                    }
                  >
                    Buried Calibrated
                  </button>
                  <button
                    type="button"
                    className={`hud-seg-btn${!params.tflnConfig.buriedPhaseCalibrated ? ' is-active' : ''}`}
                    onClick={() =>
                      onUpdateParams({
                        outputMode: 'opa',
                        opaArchitecture: 'tfln-4x4',
                        tflnConfig: { ...params.tflnConfig, buriedPhaseCalibrated: false },
                      })
                    }
                  >
                    Buried Raw Δn
                  </button>
                </div>

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-pitch">Lattice Pitch (d)</label>
                  <span className={`hud-mono ${opa.isAliasingFree ? 'hud-accent-cyan' : 'hud-accent-amber'}`}>
                    {params.emitterPitchUm.toFixed(2)} µm (d/λ={opa.pitchLambdaRatio.toFixed(2)})
                  </span>
                </div>
                <input
                  id="ffm-pitch"
                  type="range"
                  className={`hud-slider ${opa.isAliasingFree ? 'hud-slider-cyan' : 'hud-slider-amber'}`}
                  min={1.0}
                  max={4.0}
                  step={0.05}
                  value={params.emitterPitchUm}
                  onChange={(e) =>
                    onUpdateParams({ outputMode: 'opa', emitterPitchUm: Number(e.target.value) })
                  }
                />
              </div>
            ) : (
              <>
                <div className="ffm-group">
                  <div className="ffm-group-head">
                    <span className="ffm-group-title">Array Topology</span>
                    <span className="ffm-mono-dim hud-mono">
                      {is2D ? `${opa.effectiveCountZ}×${opa.effectiveCountY}` : `1×${opa.effectiveCountZ}`}
                    </span>
                  </div>
                  <div className="hud-medium-toggle">
                    <button
                      type="button"
                      className={`hud-seg-btn${!is2D ? ' is-active' : ''}`}
                      onClick={() => handleTopology('linear')}
                    >
                      1D Linear
                    </button>
                    <button
                      type="button"
                      className={`hud-seg-btn${is2D ? ' is-active is-cyan' : ''}`}
                      onClick={() => handleTopology('2d')}
                    >
                      2D Planar
                    </button>
                  </div>
                </div>

                <div className="ffm-group">
                  <div className="ffm-slider-row">
                    <label htmlFor="ffm-nz">{is2D ? 'Horizontal N_z' : 'Emitters N'}</label>
                    <span className="hud-mono hud-accent-cyan">{opa.effectiveCountZ}</span>
                  </div>
                  <input
                    id="ffm-nz"
                    type="range"
                    className="hud-slider hud-slider-cyan"
                    min={2}
                    max={is2D ? 16 : 64}
                    step={1}
                    value={opa.effectiveCountZ}
                    onChange={(e) =>
                      onUpdateParams({ outputMode: 'opa', emitterCountZ: Number(e.target.value) })
                    }
                  />

                  {is2D && (
                    <>
                      <div className="ffm-slider-row">
                        <label htmlFor="ffm-ny">Vertical N_y</label>
                        <span className="hud-mono hud-accent-cyan">{opa.effectiveCountY}</span>
                      </div>
                      <input
                        id="ffm-ny"
                        type="range"
                        className="hud-slider hud-slider-cyan"
                        min={2}
                        max={16}
                        step={1}
                        value={opa.effectiveCountY}
                        onChange={(e) =>
                          onUpdateParams({ outputMode: 'opa', emitterCountY: Number(e.target.value) })
                        }
                      />
                    </>
                  )}

                  <div className="ffm-slider-row">
                    <label htmlFor="ffm-pitch">Emitter Pitch (d)</label>
                    <span className={`hud-mono ${opa.isAliasingFree ? 'hud-accent-cyan' : 'hud-accent-amber'}`}>
                      {params.emitterPitchUm.toFixed(2)} µm (d/λ={opa.pitchLambdaRatio.toFixed(2)})
                    </span>
                  </div>
                  <input
                    id="ffm-pitch"
                    type="range"
                    className={`hud-slider ${opa.isAliasingFree ? 'hud-slider-cyan' : 'hud-slider-amber'}`}
                    min={0.5}
                    max={5.0}
                    step={0.05}
                    value={params.emitterPitchUm}
                    onChange={(e) =>
                      onUpdateParams({ outputMode: 'opa', emitterPitchUm: Number(e.target.value) })
                    }
                  />
                </div>
              </>
            )}

            <div className="hud-divider" />

            <div className="ffm-group">
              <div className="ffm-slider-row">
                <label htmlFor="ffm-az">Azimuth θ_z</label>
                <span className="hud-mono hud-accent-ir">{formatSignedDeg(params.steerAzimuthDeg)}</span>
              </div>
              <input
                id="ffm-az"
                type="range"
                className="hud-slider hud-slider-ir"
                min={-45}
                max={45}
                step={0.5}
                value={params.steerAzimuthDeg}
                onChange={(e) =>
                  onUpdateParams({
                    outputMode: 'opa',
                    steerAzimuthDeg: Number(e.target.value),
                    scanMode: 'manual',
                  })
                }
              />

              {is2D && (
                <>
                  <div className="ffm-slider-row">
                    <label htmlFor="ffm-el">Elevation θ_y</label>
                    <span className="hud-mono hud-accent-cyan">
                      {formatSignedDeg(params.steerElevationDeg)}
                    </span>
                  </div>
                  <input
                    id="ffm-el"
                    type="range"
                    className="hud-slider hud-slider-cyan"
                    min={-35}
                    max={35}
                    step={0.5}
                    value={params.steerElevationDeg}
                    onChange={(e) =>
                      onUpdateParams({
                        outputMode: 'opa',
                        steerElevationDeg: Number(e.target.value),
                        scanMode: 'manual',
                      })
                    }
                  />
                </>
              )}

              <div className="ffm-group-head" style={{ marginTop: 4 }}>
                <span className="ffm-group-title">Auto-Scan Pattern</span>
                <button
                  type="button"
                  className="hud-icon-btn"
                  onClick={onTogglePlay}
                  title={isPlaying ? 'Pause Auto-Scan' : 'Resume Auto-Scan'}
                >
                  {isPlaying ? <Pause size={12} /> : <Play size={12} />}
                  <span>{isPlaying ? 'Pause' : 'Play'}</span>
                </button>
              </div>
              <div className="hud-scan-grid">
                {SCAN_MODES.map((m) => (
                  <button
                    key={m.id}
                    type="button"
                    className={`hud-scan-btn${params.scanMode === m.id ? ' is-active' : ''}`}
                    onClick={() => onUpdateParams({ outputMode: 'opa', scanMode: m.id })}
                  >
                    {m.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="hud-divider" />

            <div className="ffm-group">
              <div className="ffm-slider-row">
                <label htmlFor="ffm-lambda">Wavelength λ</label>
                <span className="hud-mono hud-accent-ir">{params.wavelengthNm.toFixed(1)} nm</span>
              </div>
              <input
                id="ffm-lambda"
                type="range"
                className="hud-slider hud-slider-ir"
                min={1520}
                max={1580}
                step={0.5}
                value={params.wavelengthNm}
                onChange={(e) => onUpdateParams({ wavelengthNm: Number(e.target.value) })}
              />

              <div className="ffm-slider-row">
                <label htmlFor="ffm-power">Laser Power</label>
                <span className="hud-mono">{params.laserPowerMw.toFixed(1)} mW</span>
              </div>
              <input
                id="ffm-power"
                type="range"
                className="hud-slider hud-slider-ir"
                min={0.1}
                max={20.0}
                step={0.1}
                value={params.laserPowerMw}
                onChange={(e) => onUpdateParams({ laserPowerMw: Number(e.target.value) })}
              />

              <div className="ffm-slider-row">
                <label htmlFor="ffm-pol">Polarizer Angle</label>
                <span className="hud-mono hud-accent-cyan">{Math.round(params.polarizerAngleDeg)}°</span>
              </div>
              <input
                id="ffm-pol"
                type="range"
                className="hud-slider hud-slider-cyan"
                min={0}
                max={180}
                step={1}
                value={params.polarizerAngleDeg}
                onChange={(e) => onUpdateParams({ polarizerAngleDeg: Number(e.target.value) })}
              />

              <button
                type="button"
                className="ffm-secondary-btn"
                onClick={onResetParams}
                style={{ marginTop: 4 }}
              >
                <RotateCcw size={12} />
                <span>Reset Optical Parameters</span>
              </button>
            </div>
          </div>
        )}

        {/* TAB 2: Display Options & Publication PNG Export */}
        {studioTab === 'display' && (
          <div className="ffm-panel-section-stack">
            <div className="ffm-group">
              <span className="ffm-group-title">Colormap</span>
              <div className="ffm-chip-grid">
                {COLORMAPS.map((cm) => (
                  <button
                    key={cm.id}
                    type="button"
                    className={`hud-scan-btn${renderOptions.colormap === cm.id ? ' is-active' : ''}`}
                    onClick={() => setRenderOptions((o) => ({ ...o, colormap: cm.id }))}
                  >
                    {cm.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="ffm-group">
              <span className="ffm-group-title">Intensity Scale</span>
              <div className="hud-medium-toggle">
                {SCALES.map((sc) => (
                  <button
                    key={sc.id}
                    type="button"
                    className={`hud-seg-btn${renderOptions.scale === sc.id ? ' is-active is-cyan' : ''}`}
                    onClick={() => setRenderOptions((o) => ({ ...o, scale: sc.id }))}
                  >
                    {sc.label}
                  </button>
                ))}
              </div>
            </div>

            <div className="ffm-group">
              <span className="ffm-group-title">Angular Field of View</span>
              <div className="hud-medium-toggle">
                <button
                  type="button"
                  className={`hud-seg-btn${renderOptions.azSpanDeg === 100 ? ' is-active' : ''}`}
                  onClick={() => setRenderOptions((o) => ({ ...o, azSpanDeg: 100, elSpanDeg: 80 }))}
                >
                  ±50° / ±40°
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${renderOptions.azSpanDeg === 120 ? ' is-active' : ''}`}
                  onClick={() => setRenderOptions((o) => ({ ...o, azSpanDeg: 120, elSpanDeg: 90 }))}
                >
                  ±60° / ±45°
                </button>
              </div>
            </div>

            <div className="hud-divider" />

            <div className="ffm-group">
              <span className="ffm-group-title">Measurement Overlays</span>
              <div className="ffm-toggle-list">
                {(
                  [
                    ['showReticle', 'Polar Angular Reticle (15° / 30° / 45°)'],
                    ['showLobeMarkers', 'Main & Grating Lobe Markers'],
                    ['showSlices', '1D Azimuth & Elevation Cut Plots'],
                    ['showColorbar', 'Calibrated Colorbar Legend'],
                    ['showAxisLabels', 'Degree Axis Ticks & Labels'],
                    ['showParamStamp', 'Publication Parameter Banner'],
                  ] as const
                ).map(([key, label]) => (
                  <label key={key} className="ffm-check-row">
                    <input
                      type="checkbox"
                      checked={renderOptions[key]}
                      onChange={(e) =>
                        setRenderOptions((o) => ({ ...o, [key]: e.target.checked }))
                      }
                    />
                    <span>{label}</span>
                  </label>
                ))}
              </div>
            </div>

            <div className="hud-divider" />

            <div className="ffm-group">
              <span className="ffm-group-title">Publication Screenshot Export</span>
              <select
                className="ffm-select hud-mono"
                value={pngResIdx}
                onChange={(e) => setPngResIdx(Number(e.target.value))}
                aria-label="PNG export resolution"
              >
                {PNG_RESOLUTIONS.map((r, i) => (
                  <option key={r.label} value={i}>
                    PNG Resolution: {r.label} px
                  </option>
                ))}
              </select>
              <div className="ffm-btn-pair">
                <button type="button" className="ffm-primary-btn" onClick={handleDownloadPng}>
                  <Download size={13} />
                  <span>{copyFeedback === 'downloaded' ? 'Saved PNG' : 'Save PNG'}</span>
                </button>
                <button type="button" className="ffm-secondary-btn" onClick={() => void handleCopyPng()}>
                  {copyFeedback === 'copied' ? <Check size={13} /> : <Copy size={13} />}
                  <span>{copyFeedback === 'copied' ? 'Copied' : 'Copy PNG'}</span>
                </button>
              </div>
            </div>
          </div>
        )}

        {/* TAB 3: GIF Fabrication Studio */}
        {studioTab === 'gif' && (
          <div className="ffm-panel-section-stack">
            <div className="hud-medium-toggle" role="tablist" aria-label="GIF capture method">
              <button
                type="button"
                role="tab"
                aria-selected={gifSubMode === 'sweep'}
                className={`hud-seg-btn${gifSubMode === 'sweep' ? ' is-active is-cyan' : ''}`}
                onClick={() => setGifSubMode('sweep')}
              >
                Parameter Sweep
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={gifSubMode === 'live'}
                className={`hud-seg-btn${gifSubMode === 'live' ? ' is-active' : ''}`}
                onClick={() => setGifSubMode('live')}
              >
                Live Capture
              </button>
            </div>

            {gifSubMode === 'sweep' ? (
              <div className="ffm-group">
                <label className="ffm-group-title" htmlFor="ffm-sweep-target">
                  Swept Parameter / Trajectory
                </label>
                <select
                  id="ffm-sweep-target"
                  className="ffm-select"
                  value={sweepTargetId}
                  onChange={(e) => handleSelectSweepTarget(e.target.value as SweepTargetId)}
                >
                  {SWEEP_TARGETS.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.label}
                    </option>
                  ))}
                </select>

                {!activeSweepSpec.isTrajectory && (
                  <>
                    <div className="ffm-bounds-grid">
                      <div>
                        <label className="ffm-mini-label" htmlFor="ffm-sw-start">
                          Start ({activeSweepSpec.unit})
                        </label>
                        <input
                          id="ffm-sw-start"
                          type="number"
                          className="ffm-num-input hud-mono"
                          min={activeSweepSpec.min}
                          max={activeSweepSpec.max}
                          step={activeSweepSpec.step}
                          value={sweepStart}
                          onChange={(e) => setSweepStart(Number(e.target.value))}
                        />
                      </div>
                      <div>
                        <label className="ffm-mini-label" htmlFor="ffm-sw-end">
                          End ({activeSweepSpec.unit})
                        </label>
                        <input
                          id="ffm-sw-end"
                          type="number"
                          className="ffm-num-input hud-mono"
                          min={activeSweepSpec.min}
                          max={activeSweepSpec.max}
                          step={activeSweepSpec.step}
                          value={sweepEnd}
                          onChange={(e) => setSweepEnd(Number(e.target.value))}
                        />
                      </div>
                    </div>

                    <label className="ffm-check-row">
                      <input
                        type="checkbox"
                        checked={sweepPingPong}
                        onChange={(e) => setSweepPingPong(e.target.checked)}
                      />
                      <span>Ping-Pong Seamless Loop (Start → End → Start)</span>
                    </label>
                  </>
                )}

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-frames">Frames</label>
                  <span className="hud-mono hud-accent-cyan">
                    {sweepFrames} f · {(sweepFrames / Math.max(1, gifFps)).toFixed(1)} s
                  </span>
                </div>
                <input
                  id="ffm-frames"
                  type="range"
                  className="hud-slider hud-slider-cyan"
                  min={12}
                  max={80}
                  step={2}
                  value={sweepFrames}
                  onChange={(e) => setSweepFrames(Number(e.target.value))}
                />

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-fps">Frame Rate</label>
                  <span className="hud-mono">{gifFps} FPS</span>
                </div>
                <input
                  id="ffm-fps"
                  type="range"
                  className="hud-slider hud-slider-ir"
                  min={8}
                  max={25}
                  step={1}
                  value={gifFps}
                  onChange={(e) => setGifFps(Number(e.target.value))}
                />

                <select
                  className="ffm-select hud-mono"
                  value={gifResIdx}
                  onChange={(e) => setGifResIdx(Number(e.target.value))}
                  aria-label="GIF export resolution"
                >
                  {GIF_RESOLUTIONS.map((r, i) => (
                    <option key={r.label} value={i}>
                      GIF Size: {r.label}
                    </option>
                  ))}
                </select>

                <div className="ffm-btn-pair" style={{ marginTop: 4 }}>
                  <button
                    type="button"
                    className={`ffm-secondary-btn${isPreviewingSweep ? ' is-active-cyan' : ''}`}
                    onClick={() => setIsPreviewingSweep((v) => !v)}
                    disabled={isEncodingGif}
                  >
                    {isPreviewingSweep ? <Square size={12} /> : <Play size={12} />}
                    <span>{isPreviewingSweep ? 'Stop Preview' : 'Preview'}</span>
                  </button>
                  <button
                    type="button"
                    className="ffm-primary-btn"
                    onClick={() => void handleFabricateSweepGif()}
                    disabled={isEncodingGif}
                  >
                    <Film size={13} />
                    <span>{isEncodingGif ? 'Encoding...' : 'Fabricate GIF'}</span>
                  </button>
                </div>
              </div>
            ) : (
              <div className="ffm-group">
                <p className="ffm-helper-copy">
                  Capture live frames while you drag parameters, click-to-steer on the pattern, or run
                  Auto-Scan. Stop recording to compile an animated GIF.
                </p>

                <div className="ffm-slider-row">
                  <label htmlFor="ffm-live-fps">Capture Rate</label>
                  <span className="hud-mono">{gifFps} FPS (max 120 frames)</span>
                </div>
                <input
                  id="ffm-live-fps"
                  type="range"
                  className="hud-slider hud-slider-ir"
                  min={6}
                  max={20}
                  step={1}
                  value={gifFps}
                  disabled={isRecordingLive}
                  onChange={(e) => setGifFps(Number(e.target.value))}
                />

                <select
                  className="ffm-select hud-mono"
                  value={gifResIdx}
                  disabled={isRecordingLive}
                  onChange={(e) => setGifResIdx(Number(e.target.value))}
                  aria-label="Live GIF capture resolution"
                >
                  {GIF_RESOLUTIONS.map((r, i) => (
                    <option key={r.label} value={i}>
                      GIF Size: {r.label}
                    </option>
                  ))}
                </select>

                <button
                  type="button"
                  className={isRecordingLive ? 'ffm-rec-stop-btn' : 'ffm-primary-btn'}
                  onClick={handleToggleLiveRecord}
                  disabled={isEncodingGif}
                >
                  {isRecordingLive ? (
                    <>
                      <Square size={12} fill="currentColor" />
                      <span>
                        Stop &amp; Compile ({recordedCount} frames · {(recordedCount / Math.max(1, gifFps)).toFixed(1)}s)
                      </span>
                    </>
                  ) : (
                    <>
                      <Circle size={12} fill="currentColor" />
                      <span>Start Live Recording</span>
                    </>
                  )}
                </button>
              </div>
            )}

            {/* Encoding Progress Bar */}
            {isEncodingGif && (
              <div className="ffm-progress-box">
                <div className="ffm-progress-head hud-mono">
                  <span>Encoding GIF89a...</span>
                  <span>{Math.round(encodeProgress * 100)}%</span>
                </div>
                <div className="ffm-progress-track">
                  <div
                    className="ffm-progress-fill"
                    style={{ width: `${Math.round(encodeProgress * 100)}%` }}
                  />
                </div>
              </div>
            )}

            {/* Generated GIF Inline Preview + Download */}
            {generatedGif && !isEncodingGif && (
              <div className="ffm-gif-preview-card">
                <div className="ffm-group-head">
                  <span className="ffm-group-title">Generated GIF Preview</span>
                  <span className="ffm-mono-dim hud-mono">
                    {formatBytes(generatedGif.sizeBytes)} · {generatedGif.frameCount}f
                  </span>
                </div>
                <img
                  src={generatedGif.url}
                  alt="Generated Far-Field animated GIF preview"
                  className="ffm-gif-preview-img"
                />
                <a
                  href={generatedGif.url}
                  download={generatedGif.filename}
                  className="ffm-primary-btn"
                  style={{ textDecoration: 'none' }}
                >
                  <Download size={13} />
                  <span>Download .GIF ({generatedGif.width}×{generatedGif.height})</span>
                </a>
              </div>
            )}
          </div>
        )}
      </div>
    </div>
  );

  // ── MODE 1: OPTIONAL FLOATING WINDOW ─────────────────────────────────────
  if (isFloating) {
    return (
      <section
        className="hud-glass ffm-floating-window"
        aria-label="Floating Far-Field Monitor Window"
        style={{
          left: winPos.x,
          top: winPos.y,
          width: winSize.w,
          height: winSize.h,
        }}
        onPointerMove={handleWindowPointerMove}
        onPointerUp={handleWindowPointerUp}
      >
        {/* Draggable Window Title Bar */}
        <header
          className="ffm-float-header"
          onPointerDown={(e) => handleWindowPointerDown(e, 'move')}
        >
          <div className="ffm-float-title-group">
            <Radio size={13} className="hud-accent-ir" aria-hidden="true" />
            <span className="ffm-float-title">Far-Field Monitor</span>
            <span className="ffm-float-meta hud-mono">
              {is2D ? `${opa.effectiveCountZ}×${opa.effectiveCountY}` : `${opa.effectiveCountZ}ch`} · θ_z{' '}
              {formatSignedDeg(displayParams.steerAzimuthDeg)}
            </span>
          </div>

          <div className="ffm-float-actions">
            <button
              type="button"
              className={`hud-icon-btn${isRecordingLive ? ' ffm-is-rec' : ''}`}
              onClick={handleToggleLiveRecord}
              title={isRecordingLive ? 'Stop recording and compile GIF' : 'Record live GIF while adjusting parameters'}
              aria-label="Toggle live GIF recording"
            >
              {isRecordingLive ? (
                <>
                  <Square size={11} fill="currentColor" />
                  <span className="hud-mono">{recordedCount}f</span>
                </>
              ) : (
                <>
                  <Circle size={11} />
                  <span>GIF</span>
                </>
              )}
            </button>

            <button
              type="button"
              className="hud-icon-btn hud-icon-only"
              onClick={handleDownloadPng}
              title="Save high-res PNG screenshot"
              aria-label="Save Far-Field PNG screenshot"
            >
              <Camera size={13} />
            </button>

            <button
              type="button"
              className={`hud-icon-btn hud-icon-only${floatingDrawerOpen ? ' ffm-btn-active' : ''}`}
              onClick={() => setFloatingDrawerOpen((v) => !v)}
              title="Toggle display & GIF studio drawer"
              aria-label="Toggle Far-Field display and GIF options"
            >
              <SlidersHorizontal size={13} />
            </button>

            <button
              type="button"
              className="hud-icon-btn hud-icon-only"
              onClick={() => onSwitchMode('standalone')}
              title="Expand to Standalone Far-Field Screen"
              aria-label="Expand to Standalone Screen"
            >
              <Maximize2 size={13} />
            </button>

            <button
              type="button"
              className="hud-icon-btn hud-icon-only"
              onClick={onClose}
              title="Close Floating Monitor"
              aria-label="Close Floating Far-Field Monitor"
            >
              <X size={14} />
            </button>
          </div>
        </header>

        {/* Body: Live Canvas Stage + Optional Side Studio Drawer */}
        <div className="ffm-float-body">
          <div className="ffm-canvas-stage" ref={stageRef}>
            <canvas
              ref={canvasRef}
              className="ffm-canvas"
              onPointerMove={handleCanvasPointerMove}
              onPointerDown={handleCanvasPointerDown}
              onPointerUp={handleCanvasPointerUp}
              onPointerLeave={() => {
                isSteeringDragRef.current = false;
                setProbeSample(null);
              }}
              aria-label="Interactive Far-Field Intensity Pattern"
            />
            {probeSample && (
              <div className="ffm-probe-hud hud-mono">
                θ_z {formatSignedDeg(probeSample.thetaZDeg)} · θ_y {formatSignedDeg(probeSample.thetaYDeg)} · |AF|²{' '}
                {probeSample.intensityLinear.toFixed(3)} ({probeSample.intensityDb.toFixed(1)} dB)
              </div>
            )}
          </div>

          {floatingDrawerOpen && (
            <aside className="ffm-float-drawer" aria-label="Floating Far-Field Studio">
              {renderStudioPanelContent()}
            </aside>
          )}
        </div>

        {/* Bottom-Right Resize Grip */}
        <div
          className="ffm-resize-handle"
          onPointerDown={(e) => handleWindowPointerDown(e, 'resize')}
          title="Drag to resize window"
          aria-hidden="true"
        />
      </section>
    );
  }

  // ── MODE 2: STANDALONE FULL-VIEWPORT SCREEN ──────────────────────────────
  return (
    <section
      className={`ffm-standalone-root${cleanView ? ' is-clean-view' : ''}`}
      aria-label="Standalone Far-Field Monitor Screen"
    >
      {!cleanView && (
        <header className="ffm-standalone-topbar">
          <div className="ffm-topbar-left">
            <Radio size={15} className="hud-accent-ir" aria-hidden="true" />
            <h2 className="ffm-standalone-title">Far-Field Radiation Monitor</h2>
            <span className="ffm-topbar-sep" aria-hidden="true">·</span>
            <span className="ffm-topbar-metrics hud-mono">
              {is2D ? `2D ${opa.effectiveCountZ}×${opa.effectiveCountY}` : `1D ${opa.effectiveCountZ}ch`}
              {' · '}θ_z {formatSignedDeg(displayParams.steerAzimuthDeg)}
              {is2D ? ` / θ_y ${formatSignedDeg(displayParams.steerElevationDeg)}` : ''}
              {' · '}FWHM {displayTelemetry.opa.fwhmAzimuthDeg.toFixed(2)}°
              {' · '}FOV {displayTelemetry.opa.gratingLobeFreeFovDeg.toFixed(1)}°
              {' · '}{displayTelemetry.opa.gratingLobes.length}{' '}
              {displayTelemetry.opa.gratingLobes.length === 1 ? 'Lobe' : 'Lobes'}
              {' · '}{displayTelemetry.opa.directivityDbi.toFixed(1)} dBi
            </span>
          </div>

          <div className="ffm-topbar-actions">
            <button
              type="button"
              className={`hud-icon-btn${isRecordingLive ? ' ffm-is-rec' : ''}`}
              onClick={handleToggleLiveRecord}
              title="Record live GIF frames while altering parameters"
            >
              {isRecordingLive ? <Square size={12} fill="currentColor" /> : <Circle size={12} />}
              <span>
                {isRecordingLive ? `Stop GIF (${recordedCount}f)` : 'Record GIF'}
              </span>
            </button>

            <button
              type="button"
              className="hud-icon-btn"
              onClick={handleDownloadPng}
              title="Export high-resolution PNG figure"
            >
              <Camera size={13} />
              <span>{copyFeedback === 'downloaded' ? 'Saved PNG' : 'Save PNG'}</span>
            </button>

            <button
              type="button"
              className="hud-icon-btn"
              onClick={() => void handleCopyPng()}
              title="Copy PNG screenshot to clipboard"
            >
              {copyFeedback === 'copied' ? <Check size={13} /> : <Copy size={13} />}
              <span>{copyFeedback === 'copied' ? 'Copied' : 'Copy'}</span>
            </button>

            <button
              type="button"
              className="hud-icon-btn"
              onClick={() => setCleanView(true)}
              title="Hide all UI chrome for clean screenshotting (F)"
            >
              <Eye size={13} />
              <span>Clean View (F)</span>
            </button>

            <button
              type="button"
              className="hud-icon-btn"
              onClick={() => onSwitchMode('floating')}
              title="Switch to floating window over 3D optical bench"
            >
              <Minimize2 size={13} />
              <span>Float over 3D</span>
            </button>

            <button
              type="button"
              className={`hud-icon-btn${studioOpen ? ' ffm-btn-active' : ''}`}
              onClick={() => setStudioOpen((v) => !v)}
              title="Toggle Studio Drawer"
            >
              <SlidersHorizontal size={13} />
              <span>Studio</span>
            </button>

            <button
              type="button"
              className="hud-icon-btn"
              onClick={onClose}
              title="Return to 3D Benchtop"
            >
              <X size={14} />
              <span>3D Bench</span>
            </button>
          </div>
        </header>
      )}

      {cleanView && (
        <div className="ffm-clean-exit-bar">
          <button
            type="button"
            className="hud-glass hud-icon-btn"
            onClick={handleDownloadPng}
          >
            <Camera size={13} />
            <span>Save PNG</span>
          </button>
          <button
            type="button"
            className="hud-glass hud-icon-btn"
            onClick={() => setCleanView(false)}
          >
            <EyeOff size={13} />
            <span>Exit Clean View (F)</span>
          </button>
        </div>
      )}

      <div className="ffm-standalone-workspace">
        <div className="ffm-standalone-stage-wrap">
          <div className="ffm-canvas-stage ffm-stage-standalone" ref={stageRef}>
            <canvas
              ref={canvasRef}
              className="ffm-canvas"
              onPointerMove={handleCanvasPointerMove}
              onPointerDown={handleCanvasPointerDown}
              onPointerUp={handleCanvasPointerUp}
              onPointerLeave={() => {
                isSteeringDragRef.current = false;
                setProbeSample(null);
              }}
              aria-label="High-Resolution Far-Field Monitor"
            />
            {probeSample && !cleanView && (
              <div className="ffm-probe-hud hud-mono">
                Probe · θ_z {formatSignedDeg(probeSample.thetaZDeg)} · θ_y{' '}
                {formatSignedDeg(probeSample.thetaYDeg)} · |AF|²{' '}
                {probeSample.intensityLinear.toFixed(4)} ({probeSample.intensityDb.toFixed(2)} dB)
                {' · '}Click/drag to steer
              </div>
            )}
          </div>
        </div>

        {!cleanView && studioOpen && (
          <aside className="ffm-standalone-sidebar" aria-label="Far-Field Controls and GIF Studio">
            {renderStudioPanelContent()}
          </aside>
        )}
      </div>
    </section>
  );
}

export default FarFieldMonitor;
