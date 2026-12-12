import { useMemo, useRef, useState, useSyncExternalStore } from 'react';
import {
  Box,
  ChevronDown,
  ChevronRight,
  Compass,
  Cpu,
  Grid,
  Layers,
  PenTool,
  RotateCcw,
  SlidersHorizontal,
  Sparkles,
  Upload,
  Zap,
} from 'lucide-react';
import {
  CHIP_STACK_PRESETS,
  createDefaultChipMaterialStack,
  evaluateLayerIndex,
  getMaterialById,
  getMaterialLibraryVersion,
  listAllMaterials,
  registerImportedMaterialSpecs,
  subscribeMaterialLibrary,
  type ChipMaterialStack,
  type ChipStackPresetId,
  type CrystalCut,
  type LayerMaterialAssignment,
  type OpticalPolarization,
} from '../physics/materials/materialLibrary';
import {
  mdfMaterialsToMaterialSpecs,
  parseLumericalMdf,
} from '../physics/materials/lumericalMdfParser';
import { computeFdtdBoxFitPreset } from '../scene/hardware/fibersAndChip';
import type {
  CameraPresetId,
  FdtdBox3DUm,
  FdtdFitPreset,
  OpaArchitectureMode,
  OpaEmissionMode,
  OpaScanMode,
  OpaTopology,
  OpticalParams,
  OpticalTelemetry,
  OutputMode,
  SimuViewState,
} from '../types/optics';
import { PlaybackControls } from './PlaybackControls';

export interface ParameterRackProps {
  state: SimuViewState;
  telemetry: OpticalTelemetry;
  hasOpaChip: boolean;
  onOpenDesigner: () => void;
  onOpenTflnConsole?: () => void;
  onTogglePlay: () => void;
  onFlowSpeedChange: (speed: number) => void;
  onToggleLabels: () => void;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onResetParams: () => void;
  onSelectCameraPreset?: (preset: CameraPresetId) => void;
  onSimulateFdtdBox?: () => void;
}

interface SliderControlProps {
  id: string;
  label: string;
  readout: string;
  min: number;
  max: number;
  step: number;
  value: number;
  accent?: 'ir' | 'cyan' | 'amber';
  bipolar?: boolean;
  onChange: (value: number) => void;
}

const SCAN_MODES: { id: OpaScanMode; label: string }[] = [
  { id: 'manual', label: 'Manual' },
  { id: 'sweep-1d', label: '1D Sweep' },
  { id: 'raster-2d', label: '2D Raster' },
  { id: 'lissajous', label: 'Lissajous' },
];

function SliderControl({
  id,
  label,
  readout,
  min,
  max,
  step,
  value,
  accent = 'ir',
  bipolar = false,
  onChange,
}: SliderControlProps) {
  const clamped = Math.min(max, Math.max(min, value));
  const pct = ((clamped - min) / (max - min)) * 100;

  const colorStart =
    accent === 'cyan' ? '#2f81f7' : accent === 'amber' ? '#d29922' : '#58a6ff';
  const colorEnd =
    accent === 'cyan' ? '#58a6ff' : accent === 'amber' ? '#e3b341' : '#2f81f7';

  let trackBg: string;
  if (bipolar) {
    const low = Math.min(50, pct);
    const high = Math.max(50, pct);
    trackBg = `linear-gradient(90deg, rgba(148,163,184,0.18) 0%, rgba(148,163,184,0.18) ${low}%, ${colorStart} ${low}%, ${colorEnd} ${high}%, rgba(148,163,184,0.18) ${high}%, rgba(148,163,184,0.18) 100%)`;
  } else {
    trackBg = `linear-gradient(90deg, ${colorStart} 0%, ${colorEnd} ${pct}%, rgba(148,163,184,0.18) ${pct}%)`;
  }

  return (
    <div className="hud-slider-group">
      <div className="hud-slider-header">
        <label htmlFor={id}>{label}</label>
        <span className={`hud-slider-value hud-mono hud-accent-${accent}`}>{readout}</span>
      </div>
      <input
        id={id}
        type="range"
        className={`hud-slider hud-slider-${accent}`}
        min={min}
        max={max}
        step={step}
        value={clamped}
        onChange={(e) => {
          const parsed = Number.parseFloat(e.target.value);
          if (!Number.isNaN(parsed)) {
            onChange(parsed);
          }
        }}
        style={{ background: trackBg }}
      />
    </div>
  );
}

function mwToDbm(mw: number): string {
  if (mw <= 0) return '-∞';
  const dbm = 10 * Math.log10(mw);
  return `${dbm >= 0 ? '+' : ''}${dbm.toFixed(1)}`;
}

function formatPhasePi(rad: number): string {
  const piUnits = rad / Math.PI;
  const sign = piUnits > 0.005 ? '+' : '';
  return `${sign}${piUnits.toFixed(2)}π`;
}

function formatSignedDeg(deg: number): string {
  const sign = deg > 0.05 ? '+' : '';
  return `${sign}${deg.toFixed(1)}°`;
}

export function ParameterRack({
  state,
  telemetry,
  hasOpaChip,
  onOpenDesigner,
  onOpenTflnConsole,
  onTogglePlay,
  onFlowSpeedChange,
  onToggleLabels,
  onUpdateParams,
  onResetParams,
  onSelectCameraPreset,
  onSimulateFdtdBox,
}: ParameterRackProps) {
  const [isOpen, setIsOpen] = useState(true);
  const [matStackOpen, setMatStackOpen] = useState(false);
  const [mdfStatus, setMdfStatus] = useState<{ ok: boolean; msg: string } | null>(null);
  const [mdfLoading, setMdfLoading] = useState(false);
  const mdfInputRef = useRef<HTMLInputElement | null>(null);

  const matLibVer = useSyncExternalStore(
    subscribeMaterialLibrary,
    getMaterialLibraryVersion,
    getMaterialLibraryVersion,
  );
  const allMaterials = useMemo(() => {
    void matLibVer;
    return listAllMaterials();
  }, [matLibVer]);
  const builtinMaterials = useMemo(
    () => allMaterials.filter((m) => m.source !== 'lumerical-mdf'),
    [allMaterials],
  );
  const mdfMaterials = useMemo(
    () => allMaterials.filter((m) => m.source === 'lumerical-mdf'),
    [allMaterials],
  );

  const { params } = state;
  const { opa } = telemetry;
  const isOpa = hasOpaChip && params.outputMode === 'opa';
  const isTfln = params.opaArchitecture === 'tfln-4x4';
  const isUpward = params.opaEmissionMode === 'surface-grating';
  const is2D = isTfln || params.opaTopology === '2d';
  const malusPct = (telemetry.polarizerTransmission * 100).toFixed(1);

  const activeStack: ChipMaterialStack =
    params.chipMaterialStack ?? createDefaultChipMaterialStack('sin-tfln-hybrid');

  const updateStack = (patch: Partial<ChipMaterialStack>) => {
    onUpdateParams({
      chipMaterialStack: {
        ...activeStack,
        ...patch,
      },
    });
  };

  type StackLayerKey = 'core' | 'eoFilm' | 'box' | 'topCladding' | 'substrate';

  const updateLayer = (key: StackLayerKey, patch: Partial<LayerMaterialAssignment>) => {
    const prev = activeStack[key];
    onUpdateParams({
      chipMaterialStack: {
        ...activeStack,
        presetId: 'custom',
        [key]: { ...prev, ...patch },
      },
    });
  };

  const handleSelectStackPreset = (presetId: ChipStackPresetId) => {
    if (presetId === 'custom') {
      updateStack({ presetId: 'custom' });
      return;
    }
    const preset = CHIP_STACK_PRESETS[presetId];
    if (preset) {
      onUpdateParams({
        chipMaterialStack: {
          ...preset.stack,
          polarization: activeStack.polarization,
        },
      });
    }
  };

  const importMdfBuffer = (buf: ArrayBuffer, fileName: string) => {
    try {
      const parsed = parseLumericalMdf(buf);
      const specs = mdfMaterialsToMaterialSpecs(parsed.materials);
      registerImportedMaterialSpecs(specs);
      setMdfStatus({
        ok: true,
        msg: `Imported ${specs.length} materials from ${fileName}`,
      });
    } catch (err) {
      setMdfStatus({
        ok: false,
        msg: err instanceof Error ? err.message : `Failed to parse ${fileName}`,
      });
    }
  };

  const handleMdfFileChange = async (file: File) => {
    setMdfLoading(true);
    try {
      const buf = await file.arrayBuffer();
      importMdfBuffer(buf, file.name);
    } finally {
      setMdfLoading(false);
    }
  };

  const handleLoadOctMdf = async () => {
    setMdfLoading(true);
    try {
      const resp = await fetch('/materials/Material_List_October.mdf');
      if (!resp.ok) {
        throw new Error(`HTTP ${resp.status} loading Material_List_October.mdf`);
      }
      const buf = await resp.arrayBuffer();
      importMdfBuffer(buf, 'Material_List_October.mdf');
    } catch (err) {
      setMdfStatus({
        ok: false,
        msg: err instanceof Error ? err.message : 'Failed to load Material_List_October.mdf',
      });
    } finally {
      setMdfLoading(false);
    }
  };

  const STACK_LAYERS: Array<{ key: StackLayerKey; label: string }> = [
    { key: 'core', label: 'Core / WG' },
    { key: 'eoFilm', label: 'EO Film' },
    { key: 'box', label: 'BOX / Clad' },
    { key: 'topCladding', label: 'Top Clad' },
    { key: 'substrate', label: 'Substrate' },
  ];

  const showChipWaves = params.showChipWaves ?? true;
  const showChipFields = params.showChipFields ?? true;
  const showOpticAxis = params.showOpticAxis ?? true;

  const activeFdtdBox: FdtdBox3DUm =
    params.fdtdBox3D ?? {
      ...computeFdtdBoxFitPreset('emitter-facet', params),
      enabled: false,
    };

  const updateFdtdBox = (patch: Partial<FdtdBox3DUm>) => {
    onUpdateParams({
      fdtdBox3D: {
        ...activeFdtdBox,
        ...patch,
      },
    });
  };

  const handleToggleFdtdBox = () => {
    if (activeFdtdBox.enabled) {
      updateFdtdBox({ enabled: false });
    } else {
      const next = params.fdtdBox3D
        ? { ...params.fdtdBox3D, enabled: true }
        : { ...computeFdtdBoxFitPreset('emitter-facet', params), enabled: true };
      onUpdateParams({ fdtdBox3D: next });
    }
  };

  const FDTD_FIT_OPTIONS: Array<{ value: FdtdFitPreset; label: string }> = [
    { value: 'core', label: 'Auto-Fit to Core' },
    { value: 'core-cladding', label: 'Core + Cladding' },
    { value: 'full-chip', label: 'Whole Cross-Section / Full Chip' },
    { value: 'mmi-cavity', label: 'MMI Splitter Cavity' },
    { value: 'input-facet', label: 'Input Fiber→Chip Facet' },
    { value: 'emitter-facet', label: 'Emitting Aperture / Facet' },
    { value: 'eo-electrodes', label: 'EO Phase-Shifter & Electrodes' },
  ];

  const FDTD_AXIS_VIEWS: Array<{ id: CameraPresetId; label: string }> = [
    { id: 'chip-closeup', label: '3D Iso' },
    { id: 'chip-xy', label: 'XY' },
    { id: 'chip-xz', label: 'XZ' },
    { id: 'chip-yz', label: 'YZ' },
  ];

  const handleOutputMode = (outputMode: OutputMode) => {
    onUpdateParams({ outputMode });
  };

  const handleEmissionMode = (opaEmissionMode: OpaEmissionMode) => {
    onUpdateParams({ outputMode: 'opa', opaEmissionMode });
  };

  const handleArchitecture = (opaArchitecture: OpaArchitectureMode) => {
    if (opaArchitecture === 'tfln-4x4') {
      onUpdateParams({
        outputMode: 'opa',
        opaArchitecture: 'tfln-4x4',
        opaTopology: '2d',
        emitterCountZ: 4,
        emitterCountY: 4,
        emitterPitchUm: 2.0,
      });
    } else {
      onUpdateParams({ opaArchitecture: 'generic-ula' });
    }
  };

  const handleTopology = (opaTopology: OpaTopology) => {
    if (opaTopology === '2d') {
      onUpdateParams({
        opaTopology: '2d',
        emitterCountZ: Math.min(16, Math.max(2, params.emitterCountZ)),
        emitterCountY: Math.min(16, Math.max(2, params.emitterCountY < 2 ? 8 : params.emitterCountY)),
      });
    } else {
      onUpdateParams({
        opaTopology: 'linear',
        scanMode:
          params.scanMode === 'raster-2d' || params.scanMode === 'lissajous'
            ? 'manual'
            : params.scanMode,
      });
    }
  };

  const handleScanMode = (scanMode: OpaScanMode) => {
    if ((scanMode === 'raster-2d' || scanMode === 'lissajous') && params.opaTopology !== '2d') {
      onUpdateParams({
        scanMode,
        opaTopology: '2d',
        emitterCountZ: Math.min(16, Math.max(2, params.emitterCountZ)),
        emitterCountY: Math.min(16, Math.max(2, params.emitterCountY < 2 ? 8 : params.emitterCountY)),
      });
    } else {
      onUpdateParams({ scanMode });
    }
  };

  if (!isOpen) {
    return (
      <button
        type="button"
        className="hud-glass hud-rack-collapsed-btn"
        onClick={() => setIsOpen(true)}
        aria-expanded={false}
        aria-label="Expand optical parameter controls"
      >
        <SlidersHorizontal size={14} strokeWidth={2} className="hud-accent-ir" aria-hidden="true" />
        <span>Benchtop Controls</span>
      </button>
    );
  }

  return (
    <aside
      className="hud-glass hud-rack"
      aria-label="Optical benchtop parameter controls"
    >
      {/* Header */}
      <div className="hud-rack-header">
        <div className="hud-rack-title-wrap">
          <SlidersHorizontal size={14} strokeWidth={2} className="hud-accent-ir" aria-hidden="true" />
          <span className="hud-rack-title">Optical Rack</span>
        </div>
        <div className="hud-rack-header-actions">
          <button
            type="button"
            className="hud-icon-btn"
            onClick={onResetParams}
            title="Reset all parameters to defaults"
            aria-label="Reset parameters"
          >
            <RotateCcw size={13} strokeWidth={2} aria-hidden="true" />
            <span>Reset</span>
          </button>
          <button
            type="button"
            className="hud-icon-btn hud-icon-only"
            onClick={() => setIsOpen(false)}
            title="Collapse control rack"
            aria-label="Collapse control rack"
            aria-expanded={true}
          >
            <ChevronRight size={15} strokeWidth={2.2} aria-hidden="true" />
          </button>
        </div>
      </div>

      {/* Prominent Output Architecture Switcher */}
      <div className="hud-mode-strip" role="group" aria-label="Output architecture mode">
        <button
          type="button"
          className={`hud-seg-btn${isOpa ? ' is-active' : ''}`}
          onClick={() => handleOutputMode('opa')}
          aria-pressed={isOpa}
        >
          PIC-OPA Array
        </button>
        <button
          type="button"
          className={`hud-seg-btn${!isOpa ? ' is-active is-cyan' : ''}`}
          onClick={() => handleOutputMode('photodetector')}
          aria-pressed={!isOpa}
        >
          Tabletop Photodetector
        </button>
      </div>

      {/* Scrollable Sections */}
      <div className="hud-rack-scroll">
        {!hasOpaChip && (
          <button
            type="button"
            className="hud-open-designer-btn"
            onClick={onOpenDesigner}
          >
            <PenTool size={13} strokeWidth={2.1} aria-hidden="true" />
            <span>Open in 2D Designer to swap parts</span>
          </button>
        )}

        {isOpa && (
          <>
            {/* Section 1: OPA Array Architecture */}
            <section className="hud-section">
              <div className="hud-section-head">
                <span className="hud-section-title">
                  <Grid size={12} strokeWidth={2.2} aria-hidden="true" />
                  OPA Array Architecture
                </span>
                <span className="hud-topo-badge hud-mono">
                  {is2D
                    ? `${opa.effectiveCountZ}×${opa.effectiveCountY} = ${opa.totalEmitters}`
                    : `1 × ${opa.effectiveCountZ}`}
                </span>
              </div>
              <div className="hud-section-sub">
                {isTfln
                  ? isUpward
                    ? 'Si₃N₄ / TFLN 4×4 · Upward Surface Grating (+Y)'
                    : 'Si₃N₄ / TFLN 4×4 · Longitudinal End-Fire (+X)'
                  : isUpward
                    ? 'Upward Surface-Emitting Grating Array (+Y)'
                    : 'Longitudinal End-Fire Emitting Facet (+X)'}
              </div>

              <div className="hud-medium-toggle" role="group" aria-label="OPA photonic architecture">
                <button
                  type="button"
                  className={`hud-seg-btn${!isTfln ? ' is-active' : ''}`}
                  onClick={() => handleArchitecture('generic-ula')}
                  aria-pressed={!isTfln}
                >
                  Generic ULA
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${isTfln ? ' is-active is-cyan' : ''}`}
                  onClick={() => handleArchitecture('tfln-4x4')}
                  aria-pressed={isTfln}
                >
                  TFLN 4×4 PIC
                </button>
              </div>

              <div className="hud-medium-toggle" role="group" aria-label="OPA emission orientation">
                <button
                  type="button"
                  className={`hud-seg-btn${!isUpward ? ' is-active' : ''}`}
                  onClick={() => handleEmissionMode('end-fire')}
                  aria-pressed={!isUpward}
                  title="Longitudinal end-fire emission out of the +X cleaved chip facet"
                >
                  End-Fire (+X)
                </button>
                <button
                  type="button"
                  className={`hud-seg-btn${isUpward ? ' is-active is-cyan' : ''}`}
                  onClick={() => handleEmissionMode('surface-grating')}
                  aria-pressed={isUpward}
                  title="Upward surface-normal emission from planar grating emitters (+Y)"
                >
                  Upward (+Y)
                </button>
              </div>

              {isTfln && opa.tfln ? (
                <div className="tfln-rack-card">
                  <div className="tfln-rack-specs hud-mono">
                    4-stage 1×16 MMI · 16× {params.tflnConfig.eoShifterLengthMm.toFixed(1)} mm TFLN EO
                    (Vπ={params.tflnConfig.eoVpiVolts.toFixed(0)} V, 30 µm pitch) · Bi-level 0.5 µm buried ·{' '}
                    {opa.tfln.apertureSizeUm.toFixed(0)}×{opa.tfln.apertureSizeUm.toFixed(0)} µm (FF{' '}
                    {opa.tfln.fillFactor.toFixed(2)})
                  </div>
                  <div className="tfln-rack-metrics hud-mono">
                    <span>
                      Strehl <strong>{opa.tfln.strehlRatio.toFixed(3)}</strong>
                    </span>
                    <span>
                      SLSR <strong>{opa.tfln.sidelobeSuppressionDb.toFixed(1)} dB</strong>
                    </span>
                    <span>
                      Avg/Max <strong>{opa.tfln.avgVoltageV.toFixed(1)}/{opa.tfln.maxVoltageV.toFixed(1)} V</strong>
                    </span>
                    <span>
                      Chip IL <strong>-{opa.tfln.totalChipInsertionLossDb.toFixed(1)} dB</strong>
                    </span>
                  </div>
                </div>
              ) : (
                <>
                  <div className="hud-medium-toggle" role="group" aria-label="OPA array topology">
                    <button
                      type="button"
                      className={`hud-seg-btn${!is2D ? ' is-active' : ''}`}
                      onClick={() => handleTopology('linear')}
                      aria-pressed={!is2D}
                    >
                      1D Linear
                    </button>
                    <button
                      type="button"
                      className={`hud-seg-btn${is2D ? ' is-active is-cyan' : ''}`}
                      onClick={() => handleTopology('2d')}
                      aria-pressed={is2D}
                    >
                      2D Planar
                    </button>
                  </div>

                  {!is2D ? (
                    <SliderControl
                      id="simuview-opa-nz"
                      label="Emitters (N)"
                      readout={`${opa.effectiveCountZ} ch`}
                      min={2}
                      max={64}
                      step={1}
                      value={params.emitterCountZ}
                      accent="cyan"
                      onChange={(emitterCountZ) =>
                        onUpdateParams({ emitterCountZ: Math.round(emitterCountZ) })
                      }
                    />
                  ) : (
                    <>
                      <SliderControl
                        id="simuview-opa-nz-2d"
                        label="Horizontal (N_z)"
                        readout={`${opa.effectiveCountZ}`}
                        min={2}
                        max={16}
                        step={1}
                        value={Math.min(16, params.emitterCountZ)}
                        accent="cyan"
                        onChange={(emitterCountZ) =>
                          onUpdateParams({ emitterCountZ: Math.round(emitterCountZ) })
                        }
                      />
                      <SliderControl
                        id="simuview-opa-ny-2d"
                        label="Vertical (N_y)"
                        readout={`${opa.effectiveCountY}`}
                        min={2}
                        max={16}
                        step={1}
                        value={Math.min(16, Math.max(2, params.emitterCountY))}
                        accent="cyan"
                        onChange={(emitterCountY) =>
                          onUpdateParams({ emitterCountY: Math.round(emitterCountY) })
                        }
                      />
                    </>
                  )}
                </>
              )}

              <SliderControl
                id="simuview-opa-pitch"
                label="Emitter Pitch (d)"
                readout={`${params.emitterPitchUm.toFixed(2)} µm`}
                min={0.5}
                max={5.0}
                step={0.05}
                value={params.emitterPitchUm}
                accent={opa.isAliasingFree ? 'cyan' : 'amber'}
                onChange={(emitterPitchUm) => onUpdateParams({ emitterPitchUm })}
              />

              <div className="hud-pitch-row">
                <span className="hud-pitch-ratio hud-mono">
                  d / λ = {opa.pitchLambdaRatio.toFixed(2)}
                </span>
                <span
                  className={`hud-pitch-pill hud-mono${
                    opa.isAliasingFree ? ' is-clean' : ' is-aliasing'
                  }`}
                >
                  {opa.isAliasingFree ? 'Aliasing-Free' : 'Grating Lobes'}
                </span>
              </div>

              {onOpenTflnConsole && (
                <button
                  type="button"
                  className="tfln-console-btn"
                  style={{ marginTop: 6 }}
                  onClick={onOpenTflnConsole}
                  data-testid="rack-open-tfln-console-btn"
                >
                  <Cpu size={13} strokeWidth={2.1} aria-hidden="true" />
                  <span>Open TFLN 4×4 DAC &amp; Chip Console</span>
                </button>
              )}
            </section>

            <div className="hud-divider" />

            {/* Section 1B: Collapsible Chip Material Stack & Birefringence */}
            <section className="hud-section">
              <button
                type="button"
                className="rack-mat-section-toggle"
                onClick={() => setMatStackOpen((o) => !o)}
                aria-expanded={matStackOpen}
              >
                <span className="hud-section-title">
                  <Layers size={12} strokeWidth={2.2} aria-hidden="true" />
                  Chip Material Stack &amp; Birefringence
                </span>
                <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
                  <span className="hud-topo-badge hud-mono">
                    {activeStack.polarization === 'dual' ? 'TE+TM' : activeStack.polarization}
                  </span>
                  {matStackOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                </span>
              </button>

              {matStackOpen && (
                <div style={{ display: 'flex', flexDirection: 'column', gap: 7, marginTop: 6 }}>
                  {/* Stack Preset */}
                  <div className="rack-mat-row">
                    <div className="rack-mat-row-head">
                      <span>Foundry Preset</span>
                      {mdfMaterials.length > 0 && (
                        <span className="rack-mat-biref-pill hud-mono">
                          +{mdfMaterials.length} .mdf
                        </span>
                      )}
                    </div>
                    <select
                      className="rack-mat-select"
                      aria-label="Chip material stack preset"
                      value={activeStack.presetId}
                      onChange={(e) =>
                        handleSelectStackPreset(e.target.value as ChipStackPresetId)
                      }
                    >
                      {(
                        Object.entries(CHIP_STACK_PRESETS) as Array<
                          [Exclude<ChipStackPresetId, 'custom'>, { label: string }]
                        >
                      ).map(([id, p]) => (
                        <option key={id} value={id}>
                          {p.label}
                        </option>
                      ))}
                      <option value="custom">Custom Stack</option>
                    </select>
                  </div>

                  {/* Lumerical .mdf Import Bar */}
                  <div className="rack-mdf-bar">
                    <button
                      type="button"
                      className="rack-mdf-btn"
                      disabled={mdfLoading}
                      onClick={() => mdfInputRef.current?.click()}
                      title="Import a Lumerical binary .mdf material database"
                    >
                      <Upload size={11} />
                      <span>Import .mdf</span>
                    </button>
                    <button
                      type="button"
                      className="rack-mdf-btn is-accent"
                      disabled={mdfLoading}
                      onClick={() => void handleLoadOctMdf()}
                      title="Load bundled Lumerical Material_List_October.mdf (83 materials)"
                    >
                      <Sparkles size={11} />
                      <span>{mdfLoading ? 'Loading…' : 'Load Oct .mdf (83)'}</span>
                    </button>
                    <input
                      ref={mdfInputRef}
                      type="file"
                      accept=".mdf"
                      style={{ display: 'none' }}
                      onChange={(e) => {
                        const f = e.target.files?.[0];
                        if (f) void handleMdfFileChange(f);
                        e.target.value = '';
                      }}
                    />
                  </div>
                  {mdfStatus && (
                    <div className={`rack-mdf-status hud-mono${mdfStatus.ok ? ' is-ok' : ' is-err'}`}>
                      {mdfStatus.msg}
                    </div>
                  )}

                  {/* Input Polarization Toggle */}
                  <div className="hud-medium-toggle" role="group" aria-label="Input polarization">
                    {(
                      [
                        ['TE', 'TE'],
                        ['TM', 'TM'],
                        ['dual', 'TE+TM Dual'],
                      ] as Array<[OpticalPolarization, string]>
                    ).map(([pol, lbl]) => (
                      <button
                        key={pol}
                        type="button"
                        className={`hud-seg-btn${
                          activeStack.polarization === pol
                            ? pol === 'TM'
                              ? ' is-active is-cyan'
                              : ' is-active'
                            : ''
                        }`}
                        onClick={() => updateStack({ polarization: pol })}
                        aria-pressed={activeStack.polarization === pol}
                      >
                        {lbl}
                      </button>
                    ))}
                  </div>

                  {/* Per-Layer Material Selectors */}
                  {STACK_LAYERS.map(({ key, label }) => {
                    const layer = activeStack[key];
                    const matSpec = getMaterialById(layer.materialId);
                    const evalIdx = evaluateLayerIndex(layer, params.wavelengthNm);
                    const isCustom = layer.materialId === 'custom';
                    const isAniso =
                      !isCustom &&
                      (evalIdx.isBirefringent ||
                        matSpec?.anisotropy === 'uniaxial' ||
                        matSpec?.anisotropy === 'biaxial');
                    const activeCut: CrystalCut = layer.crystalCut ?? 'x-cut';
                    const customN = layer.customN ?? { nx: 2.0, ny: 2.0, nz: 2.0 };

                    return (
                      <div key={key} className="rack-mat-row">
                        <div className="rack-mat-row-head">
                          <span>{label}</span>
                          <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                            {evalIdx.isBirefringent && (
                              <span className="rack-mat-biref-pill">Biref</span>
                            )}
                            <span className="hud-mono" style={{ color: '#cbd5e1', fontSize: 10 }}>
                              {evalIdx.isBirefringent &&
                              evalIdx.no !== undefined &&
                              evalIdx.ne !== undefined
                                ? `nₒ ${evalIdx.no.toFixed(3)} / nₑ ${evalIdx.ne.toFixed(3)}`
                                : evalIdx.isBirefringent
                                  ? `${evalIdx.nx.toFixed(2)}/${evalIdx.ny.toFixed(2)}/${evalIdx.nz.toFixed(2)}`
                                  : `n = ${evalIdx.nz.toFixed(3)}`}
                            </span>
                          </span>
                        </div>
                        <select
                          className="rack-mat-select"
                          aria-label={`${label} material`}
                          value={layer.materialId}
                          onChange={(e) => {
                            const nextId = e.target.value;
                            const nextSpec = getMaterialById(nextId);
                            updateLayer(key, {
                              materialId: nextId,
                              ...(nextId === 'custom' && !layer.customN
                                ? { customN: { nx: evalIdx.nx, ny: evalIdx.ny, nz: evalIdx.nz } }
                                : {}),
                              ...(nextSpec &&
                              (nextSpec.anisotropy === 'uniaxial' ||
                                nextSpec.anisotropy === 'biaxial') &&
                              !layer.crystalCut
                                ? { crystalCut: 'x-cut' }
                                : {}),
                            });
                          }}
                        >
                          <optgroup label="Built-in Foundry">
                            {builtinMaterials.map((m) => (
                              <option key={m.id} value={m.id}>
                                {m.name}
                              </option>
                            ))}
                          </optgroup>
                          {mdfMaterials.length > 0 && (
                            <optgroup label={`Imported Lumerical .mdf (${mdfMaterials.length})`}>
                              {mdfMaterials.map((m) => (
                                <option key={m.id} value={m.id}>
                                  {m.name}
                                </option>
                              ))}
                            </optgroup>
                          )}
                        </select>

                        {isAniso && (
                          <div className="rack-cut-pills" role="group" aria-label={`${label} crystal cut`}>
                            {(['x-cut', 'y-cut', 'z-cut'] as CrystalCut[]).map((cut) => (
                              <button
                                key={cut}
                                type="button"
                                className={`rack-cut-btn${activeCut === cut ? ' is-active' : ''}`}
                                onClick={() => updateLayer(key, { crystalCut: cut })}
                                aria-pressed={activeCut === cut}
                              >
                                {cut.toUpperCase()}
                              </button>
                            ))}
                          </div>
                        )}

                        {isCustom && (
                          <div className="rack-custom-n-grid">
                            {(['nx', 'ny', 'nz'] as const).map((axis) => (
                              <label key={axis} className="rack-custom-n-cell">
                                <span className="hud-mono">{axis}</span>
                                <input
                                  type="number"
                                  min={1.0}
                                  max={5.0}
                                  step={0.01}
                                  value={Number(customN[axis].toFixed(3))}
                                  onChange={(e) => {
                                    const v = parseFloat(e.target.value);
                                    if (Number.isFinite(v) && v >= 1.0 && v <= 6.0) {
                                      updateLayer(key, {
                                        customN: { ...customN, [axis]: v },
                                      });
                                    }
                                  }}
                                />
                              </label>
                            ))}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
            </section>

            <div className="hud-divider" />

            {/* Section 2: Phase Steering & Scan */}
            <section className="hud-section">
              <div className="hud-section-head">
                <span className="hud-section-title">
                  <Compass size={12} strokeWidth={2.2} aria-hidden="true" />
                  Phase Steering &amp; Scan
                </span>
              </div>

              <SliderControl
                id="simuview-steer-az"
                label="Azimuth θ_z"
                readout={`${formatSignedDeg(params.steerAzimuthDeg)} · ${formatPhasePi(opa.phaseStepZRad)}`}
                min={-45}
                max={45}
                step={0.5}
                value={params.steerAzimuthDeg}
                accent="ir"
                bipolar
                onChange={(steerAzimuthDeg) =>
                  onUpdateParams({ steerAzimuthDeg, scanMode: 'manual' })
                }
              />

              {is2D && (
                <SliderControl
                  id="simuview-steer-el"
                  label="Elevation θ_y"
                  readout={`${formatSignedDeg(params.steerElevationDeg)} · ${formatPhasePi(opa.phaseStepYRad)}`}
                  min={-35}
                  max={35}
                  step={0.5}
                  value={params.steerElevationDeg}
                  accent="cyan"
                  bipolar
                  onChange={(steerElevationDeg) =>
                    onUpdateParams({ steerElevationDeg, scanMode: 'manual' })
                  }
                />
              )}

              <div className="hud-scan-wrap">
                <span className="hud-scan-label">Auto-Scan Pattern</span>
                <div className="hud-scan-grid" role="group" aria-label="OPA auto-scan pattern">
                  {SCAN_MODES.map((m) => {
                    const active = params.scanMode === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        className={`hud-scan-btn${active ? ' is-active' : ''}`}
                        onClick={() => handleScanMode(m.id)}
                        aria-pressed={active}
                      >
                        {m.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            </section>

            <div className="hud-divider" />
          </>
        )}

        {/* Section 3: Ideal Coherent Source */}
        <section className="hud-section">
          <div className="hud-section-head">
            <span className="hud-section-title">
              <Zap size={12} strokeWidth={2.2} aria-hidden="true" />
              Ideal Coherent Source
            </span>
            <span className="hud-cband-tag hud-mono">C-BAND</span>
          </div>

          <SliderControl
            id="simuview-wavelength"
            label="Wavelength λ"
            readout={`${params.wavelengthNm.toFixed(1)} nm`}
            min={1520.0}
            max={1580.0}
            step={0.5}
            value={params.wavelengthNm}
            onChange={(wavelengthNm) => onUpdateParams({ wavelengthNm })}
          />

          <SliderControl
            id="simuview-laser-power"
            label="Laser Power"
            readout={`${params.laserPowerMw.toFixed(1)} mW · ${mwToDbm(params.laserPowerMw)} dBm`}
            min={0.1}
            max={20.0}
            step={0.1}
            value={params.laserPowerMw}
            onChange={(laserPowerMw) => onUpdateParams({ laserPowerMw })}
          />

          <SliderControl
            id="simuview-polarizer"
            label="Polarizer Angle θ"
            readout={`${Math.round(params.polarizerAngleDeg)}° · ${malusPct}%`}
            min={0}
            max={180}
            step={1}
            value={params.polarizerAngleDeg}
            accent="cyan"
            onChange={(polarizerAngleDeg) => onUpdateParams({ polarizerAngleDeg })}
          />

          <div className="hud-medium-toggle" role="group" aria-label="Physics solver mode" style={{ marginTop: 6 }}>
            <button
              type="button"
              className={`hud-seg-btn${params.physicsMode === 'realistic' ? ' is-active is-cyan' : ''}`}
              onClick={() => onUpdateParams({ physicsMode: 'realistic' })}
            >
              Realistic
            </button>
            <button
              type="button"
              className={`hud-seg-btn${params.physicsMode === 'ideal-lossless' ? ' is-active' : ''}`}
              onClick={() => onUpdateParams({ physicsMode: 'ideal-lossless' })}
            >
              Ideal 0 dB
            </button>
          </div>

          <SliderControl
            id="simuview-align-dx"
            label="Stage Offset Δx"
            readout={`${params.alignmentDxUm.toFixed(1)} µm`}
            min={-2.5}
            max={2.5}
            step={0.1}
            value={params.alignmentDxUm}
            accent="amber"
            bipolar
            onChange={(alignmentDxUm) => onUpdateParams({ alignmentDxUm })}
          />

          <SliderControl
            id="simuview-align-gap"
            label="Fiber–Chip Gap z"
            readout={`${params.alignmentGapZUm.toFixed(1)} µm`}
            min={0}
            max={25}
            step={0.5}
            value={params.alignmentGapZUm}
            accent="amber"
            onChange={(alignmentGapZUm) => onUpdateParams({ alignmentGapZUm })}
          />

          <SliderControl
            id="simuview-phase-shift"
            label="Arm Phase Δφ"
            readout={`${(params.phaseShiftRad / Math.PI).toFixed(2)}π`}
            min={-3.14}
            max={3.14}
            step={0.05}
            value={params.phaseShiftRad}
            accent="cyan"
            bipolar
            onChange={(phaseShiftRad) => onUpdateParams({ phaseShiftRad })}
          />
        </section>

        <div className="hud-divider" />

        {/* Section 4: Playback & Visual Overlays */}
        <section className="hud-section">
          <div className="hud-section-head">
            <span className="hud-section-title">Playback &amp; Visual Overlays</span>
          </div>
          <PlaybackControls
            embedded
            isPlaying={state.isPlaying}
            flowSpeed={state.flowSpeed}
            showLabels={state.showLabels}
            showLobeShell={isOpa ? params.showLobeShell : undefined}
            showPhaseFronts={isOpa ? params.showPhaseFronts : undefined}
            onTogglePlay={onTogglePlay}
            onFlowSpeedChange={onFlowSpeedChange}
            onToggleLabels={onToggleLabels}
            onToggleLobeShell={
              isOpa
                ? () => onUpdateParams({ showLobeShell: !params.showLobeShell })
                : undefined
            }
            onTogglePhaseFronts={
              isOpa
                ? () => onUpdateParams({ showPhaseFronts: !params.showPhaseFronts })
                : undefined
            }
          />
          <div className="rack-overlay-toggles" role="group" aria-label="On-chip wave and field overlays">
            <button
              type="button"
              className={`rack-overlay-chip${showChipWaves ? ' is-active' : ''}`}
              onClick={() => onUpdateParams({ showChipWaves: !showChipWaves })}
              aria-pressed={showChipWaves}
              title="Toggle animated guided traveling waves along 3D chip waveguides"
            >
              Chip Waves
            </button>
            <button
              type="button"
              className={`rack-overlay-chip${showChipFields ? ' is-active' : ''}`}
              onClick={() => onUpdateParams({ showChipFields: !showChipFields })}
              aria-pressed={showChipFields}
              title="Toggle live BPM MMI & FDTD/FDE field DataTexture overlays on 3D chip"
            >
              BPM / FDTD Fields
            </button>
            <button
              type="button"
              className={`rack-overlay-chip${showOpticAxis ? ' is-active' : ''}`}
              onClick={() => onUpdateParams({ showOpticAxis: !showOpticAxis })}
              aria-pressed={showOpticAxis}
              title="Toggle birefringent crystal optic-axis (c-axis) indicator on 3D die"
            >
              Optic Axis
            </button>
          </div>

          {/* 3D FDTD Solid Geometric Region Box Controls */}
          <div style={{ marginTop: 7 }}>
            <button
              type="button"
              className={`rack-overlay-chip${activeFdtdBox.enabled ? ' is-active' : ''}`}
              style={{ width: '100%', display: 'inline-flex', alignItems: 'center', justifyContent: 'center', gap: 6, padding: '5px 8px' }}
              onClick={handleToggleFdtdBox}
              aria-pressed={activeFdtdBox.enabled}
              data-testid="fdtd3d-box-toggle"
            >
              <Box size={12} />
              <span>{activeFdtdBox.enabled ? '3D FDTD Solid Box: ON' : 'Show 3D FDTD Solid Box'}</span>
            </button>

            {activeFdtdBox.enabled && (
              <div className="rack-fdtd-box-panel">
                <div className="rack-mat-row-head">
                  <span>Orthogonal Axis View</span>
                  <span className="hud-mono" style={{ fontSize: 9.5, color: '#38bdf8' }}>
                    {activeFdtdBox.sizeXUm.toFixed(1)}×{activeFdtdBox.sizeYUm.toFixed(1)}×{activeFdtdBox.sizeZUm.toFixed(1)} µm
                  </span>
                </div>
                <div
                  className="rack-axis-pills"
                  role="group"
                  aria-label="Chip viewport axis"
                  data-testid="fdtd3d-axis-switcher"
                >
                  {FDTD_AXIS_VIEWS.map((v) => {
                    const isAct = state.activePreset === v.id;
                    return (
                      <button
                        key={v.id}
                        type="button"
                        className={`rack-axis-btn hud-mono${isAct ? ' is-active' : ''}`}
                        onClick={() => onSelectCameraPreset?.(v.id)}
                        aria-pressed={isAct}
                      >
                        {v.label}
                      </button>
                    );
                  })}
                </div>

                <label className="rack-mat-row-head" htmlFor="fdtd3d-fit-select" style={{ marginTop: 2 }}>
                  <span>Fit to Geometry</span>
                </label>
                <select
                  id="fdtd3d-fit-select"
                  className="rack-fit-select"
                  data-testid="fdtd3d-fit-select"
                  value={activeFdtdBox.fitPreset}
                  onChange={(e) => {
                    const preset = e.target.value as FdtdFitPreset;
                    const fitted = computeFdtdBoxFitPreset(preset, params);
                    onUpdateParams({ fdtdBox3D: { ...fitted, enabled: true } });
                  }}
                >
                  {FDTD_FIT_OPTIONS.map((opt) => (
                    <option key={opt.value} value={opt.value}>
                      {opt.label}
                    </option>
                  ))}
                </select>

                <div className="rack-box-slider-grid">
                  {(
                    [
                      ['centerXUm', 'Center X', -18, 18, 0.5],
                      ['sizeXUm', 'Size X', 1, 36, 0.5],
                      ['centerYUm', 'Center Y', -3, 4, 0.2],
                      ['sizeYUm', 'Size Y', 0.6, 8, 0.2],
                      ['centerZUm', 'Center Z', -16, 16, 0.5],
                      ['sizeZUm', 'Size Z', 1, 32, 0.5],
                    ] as const
                  ).map(([field, lbl, min, max, step]) => (
                    <label key={field} className="rack-box-slider-cell">
                      <div className="rack-box-slider-head">
                        <span>{lbl}</span>
                        <span className="hud-mono">{activeFdtdBox[field].toFixed(1)} µm</span>
                      </div>
                      <input
                        type="range"
                        min={min}
                        max={max}
                        step={step}
                        value={Math.min(max, Math.max(min, activeFdtdBox[field]))}
                        onChange={(e) => {
                          const v = parseFloat(e.target.value);
                          if (Number.isFinite(v)) {
                            updateFdtdBox({ [field]: v });
                          }
                        }}
                      />
                    </label>
                  ))}
                </div>

                {onSimulateFdtdBox && (
                  <button
                    type="button"
                    className="rack-sim-box-btn"
                    onClick={onSimulateFdtdBox}
                    data-testid="fdtd3d-simulate-box-btn"
                  >
                    <Cpu size={12} />
                    <span>Simulate This 3D Box in Physics Lab</span>
                  </button>
                )}
              </div>
            )}
          </div>
        </section>
      </div>
    </aside>
  );
}

export default ParameterRack;
