import type React from 'react';
import { useMemo, useRef, useState } from 'react';
import {
  AlertTriangle,
  Cpu,
  Crop,
  FastForward,
  Film,
  FlaskConical,
  Link2,
  Pause,
  Play,
  Radio,
  RotateCcw,
  Save,
  Zap,
} from 'lucide-react';
import {
  DISPERSIVE_METALS,
  evaluateDrudeLorentz,
  type DispersiveMetalKind,
} from '../physics/solvers/dispersiveMaterials';
import type { EmSceneObject } from '../physics/solvers/emSceneModel';
import {
  sellmeierMaterials,
  type CrossSectionRoiUm,
} from '../physics/solvers/fdeModeSolver';
import {
  createDefaultFdtdLabConfig,
  type FdtdLabConfig,
  type FdtdLabStructure,
  type FdtdNtffResult,
  type FdtdSourceMode,
} from '../physics/solvers/fdtdEmitterSolver';
import type { Fdtd3dGridSpec, FdtdSliceAxis } from '../physics/solvers/fdtd3dGeometry';
import type {
  Fdtd3dMemoryEstimate,
  WebGpuFdtdContextInfo,
} from '../physics/solvers/webgpuFdtdContext';
import type {
  Fdtd3dSliceFrame,
  FdtdConvergenceSample,
} from '../physics/solvers/webgpuFdtdSolver';
import { computeFdtdBoxFitPreset } from '../scene/hardware/fibersAndChip';
import type { FdtdFitPreset, OpticalParams } from '../types/optics';
import { FdtdConfirmModal } from './FdtdConfirmModal';
import { FdtdMemoryBar } from './FdtdMemoryBar';
import { FdtdStoreResultsModal } from './FdtdStoreResultsModal';
import { applyRoiPointerMove, type RoiDraftNorm } from './FdeTabPanel';
import { InteractiveChartCanvas } from './InteractiveChartCanvas';

const FDTD_STRUCTURE_OPTIONS: Array<{ value: FdtdLabStructure; label: string; group: string }> = [
  { value: 'bilevel-endfire-facet', label: 'End-Fire (+X) Bi-Level Cleaved Facet', group: '3D Photonic Structures' },
  { value: 'surface-grating-emitter', label: 'Upward Surface-Grating (+Y) Emitter', group: '3D Photonic Structures' },
  { value: 'vertical-interlayer-coupler', label: '3D Vertical Interlayer Coupler / Taper', group: '3D Photonic Structures' },
  { value: 'fresnel-slab-benchmark', label: 'Fresnel Slab Benchmark (Analytical Validation)', group: 'Benchmarks' },
  { value: 'nano-antenna-emitter', label: '1.2 µm Nano-Antenna Emitter', group: 'Standard Emitters & PICs' },
  { value: 'emitter-unit-cell-3x', label: '3× Unit Cell Mutual Coupling (2.0 µm)', group: 'Standard Emitters & PICs' },
  { value: 'edge-coupler', label: 'Fiber-to-Chip Edge Coupler', group: 'Standard Emitters & PICs' },
];

export interface FdtdTabPanelProps {
  params: OpticalParams;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  fdtdConfig: FdtdLabConfig;
  setFdtdConfig: React.Dispatch<React.SetStateAction<FdtdLabConfig>>;
  fdtdGrid: Fdtd3dGridSpec;
  setFdtdGrid: React.Dispatch<React.SetStateAction<Fdtd3dGridSpec>>;
  vramThresholdMb: number;
  setVramThresholdMb: React.Dispatch<React.SetStateAction<number>>;
  webgpuCtx: WebGpuFdtdContextInfo | null;
  fdtdEngine: 'webgpu-3d' | 'cpu-2d';
  onSelectEngine: (engine: 'webgpu-3d' | 'cpu-2d') => void;
  fdtdDisplay: 'ez' | 'intensity';
  setFdtdDisplay: React.Dispatch<React.SetStateAction<'ez' | 'intensity'>>;
  fdtdSliceAxis: FdtdSliceAxis;
  setFdtdSliceAxis: React.Dispatch<React.SetStateAction<FdtdSliceAxis>>;
  fdtdSliceFrac: number;
  setFdtdSliceFrac: React.Dispatch<React.SetStateAction<number>>;
  activeSliceIndex: number;
  fdtdNtffView: '1d' | '2d' | 'spectrum';
  setFdtdNtffView: React.Dispatch<React.SetStateAction<'1d' | '2d' | 'spectrum'>>;
  clampedFreqBin: number;
  setSelectedFreqBin: React.Dispatch<React.SetStateAction<number>>;
  spectrumUnits: 'pct' | 'db';
  setSpectrumUnits: React.Dispatch<React.SetStateAction<'pct' | 'db'>>;
  fdtdPlaying: boolean;
  setFdtdPlaying: React.Dispatch<React.SetStateAction<boolean>>;
  fdtdRunHud: {
    step: number;
    target: number;
    etaText: string;
    status: 'running' | 'paused' | 'completed' | 'cancelled';
  };
  fdtdNtff: FdtdNtffResult | null;
  effectiveMetalMode: DispersiveMetalKind;
  isBroadbandPulse: boolean;
  inspectedWavelengthNm: number;
  fdtdMemoryEstimate: Fdtd3dMemoryEstimate;
  safePresetDims: { nx: number; ny: number; nz: number };
  courantDtFs: number;
  activeCustomEmScene: EmSceneObject[] | null;
  onClearCustomEmScene: () => void;
  gpuRecoveryBanner: string | null;
  onDismissGpuBanner: () => void;
  fdtdRoiEnabled: boolean;
  setFdtdRoiEnabled: React.Dispatch<React.SetStateAction<boolean>>;
  fdtdCanvasRef: React.RefObject<HTMLCanvasElement>;
  ntffCanvasRef: React.RefObject<HTMLCanvasElement>;
  sliceHistory: Fdtd3dSliceFrame[];
  sliceScrubIdx: number | null;
  setSliceScrubIdx: React.Dispatch<React.SetStateAction<number | null>>;
  exportingGif: boolean;
  onExportWaveGif: () => void;
  fdtdConvergence: FdtdConvergenceSample[];
  confirmModalOpen: boolean;
  setConfirmModalOpen: React.Dispatch<React.SetStateAction<boolean>>;
  storeModalOpen: boolean;
  setStoreModalOpen: React.Dispatch<React.SetStateAction<boolean>>;
  currentStepCount: number;
  isGlobalTflnTarget: boolean;
  targetShortLabel: string;
  onRunSimulation: () => void;
  onResumeFromTaskManager: () => void;
  onStepForward: () => void;
  onResetSimulation: () => void;
  onAutoFitGrid: () => void;
  onConfirmProceed: () => void;
  onConfirmAutoDownscale: () => void;
  onLinkFdtdToTarget: () => void;
  onPushFdtdToFarField: () => void;
  onClearFdtdPattern: () => void;
  onPlaceFdtdBoxIn3D?: () => void;
  flashNotice: (msg: string) => void;
}

export function FdtdTabPanel({
  params,
  onUpdateParams,
  fdtdConfig,
  setFdtdConfig,
  fdtdGrid,
  setFdtdGrid,
  vramThresholdMb,
  setVramThresholdMb,
  webgpuCtx,
  fdtdEngine,
  onSelectEngine,
  fdtdDisplay,
  setFdtdDisplay,
  fdtdSliceAxis,
  setFdtdSliceAxis,
  fdtdSliceFrac,
  setFdtdSliceFrac,
  activeSliceIndex,
  fdtdNtffView,
  setFdtdNtffView,
  clampedFreqBin,
  setSelectedFreqBin,
  spectrumUnits,
  setSpectrumUnits,
  fdtdPlaying,
  setFdtdPlaying,
  fdtdRunHud,
  fdtdNtff,
  effectiveMetalMode,
  isBroadbandPulse,
  inspectedWavelengthNm,
  fdtdMemoryEstimate,
  safePresetDims,
  courantDtFs,
  activeCustomEmScene,
  onClearCustomEmScene,
  gpuRecoveryBanner,
  onDismissGpuBanner,
  fdtdRoiEnabled,
  setFdtdRoiEnabled,
  fdtdCanvasRef,
  ntffCanvasRef,
  sliceHistory,
  sliceScrubIdx,
  setSliceScrubIdx,
  exportingGif,
  onExportWaveGif,
  fdtdConvergence,
  confirmModalOpen,
  setConfirmModalOpen,
  storeModalOpen,
  setStoreModalOpen,
  currentStepCount,
  isGlobalTflnTarget,
  targetShortLabel,
  onRunSimulation,
  onResumeFromTaskManager,
  onStepForward,
  onResetSimulation,
  onAutoFitGrid,
  onConfirmProceed,
  onConfirmAutoDownscale,
  onLinkFdtdToTarget,
  onPushFdtdToFarField,
  onClearFdtdPattern,
  onPlaceFdtdBoxIn3D,
  flashNotice,
}: FdtdTabPanelProps) {
  const [fdtdFitPreset, setFdtdFitPreset] = useState<FdtdFitPreset>(
    () => params.fdtdBox3D?.fitPreset ?? 'full-chip',
  );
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
    <div className="plab-body">
      <aside className="plab-sidebar">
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
              onClick={() => onSelectEngine('webgpu-3d')}
            >
              <Zap size={12} />
              <span>3D WebGPU</span>
            </button>
            <button
              type="button"
              className={`plab-chip-btn${fdtdEngine === 'cpu-2d' ? ' is-active' : ''}`}
              onClick={() => onSelectEngine('cpu-2d')}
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

        <FdtdMemoryBar
          estimate={fdtdMemoryEstimate}
          webgpuAvailable={Boolean(webgpuCtx?.available)}
          adapterName={webgpuCtx?.adapterName ?? 'Probing WebGPU adapter…'}
          onAutoFit={onAutoFitGrid}
        />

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
              {(fdtdGrid.dxUm * 1000).toFixed(0)} nm · Δt {courantDtFs.toFixed(3)} fs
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
                onClick={onClearCustomEmScene}
              >
                Revert
              </button>
            </div>
          )}
          <button
            type="button"
            className="plab-btn-primary"
            disabled={fdtdMemoryEstimate.status === 'blocked'}
            onClick={onRunSimulation}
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
                  onResumeFromTaskManager();
                }
              }}
            >
              {fdtdPlaying ? <Pause size={12} /> : <Play size={12} />}
              <span>{fdtdPlaying ? 'Pause' : 'Resume'}</span>
            </button>
            <button
              type="button"
              className="plab-chip-btn"
              onClick={onStepForward}
            >
              <FastForward size={12} />
              <span>+320</span>
            </button>
            <button
              type="button"
              className="plab-chip-btn"
              onClick={onResetSimulation}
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
            {fdtdNtff.returnLossDb.toFixed(1)} dB → {targetShortLabel}
          </div>
        )}

        <button
          type="button"
          className="plab-btn-primary"
          onClick={onLinkFdtdToTarget}
          disabled={!fdtdNtff}
          data-testid="fdtd-push-calibration-btn"
        >
          {isGlobalTflnTarget ? <Radio size={13} /> : <Link2 size={13} />}
          <span>
            {isGlobalTflnTarget
              ? 'Push Calibration to TFLN 4×4 OPA & Far-Field'
              : `Link FDTD Result to ${targetShortLabel}`}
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
          <button type="button" className="plab-btn-ghost" onClick={onClearFdtdPattern}>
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
              onClick={onDismissGpuBanner}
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
                onClick={onExportWaveGif}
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
        onProceed={onConfirmProceed}
        onAutoDownscale={onConfirmAutoDownscale}
        onCancel={() => setConfirmModalOpen(false)}
      />
      <FdtdStoreResultsModal
        open={storeModalOpen}
        ntff={fdtdNtff}
        config={fdtdConfig}
        engine={fdtdEngine}
        grid={fdtdGrid}
        stepCount={currentStepCount}
        targetLabel={targetShortLabel}
        onLinkToTarget={onLinkFdtdToTarget}
        onPushCalibration={onPushFdtdToFarField}
        onClose={() => setStoreModalOpen(false)}
      />
    </div>
  );
}

export default FdtdTabPanel;
