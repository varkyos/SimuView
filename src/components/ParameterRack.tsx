import { useState } from 'react';
import {
  ChevronRight,
  Compass,
  Cpu,
  Grid,
  PenTool,
  RotateCcw,
  SlidersHorizontal,
  Zap,
} from 'lucide-react';
import type {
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
}: ParameterRackProps) {
  const [isOpen, setIsOpen] = useState(true);
  const { params } = state;
  const { opa } = telemetry;
  const isOpa = hasOpaChip && params.outputMode === 'opa';
  const isTfln = params.opaArchitecture === 'tfln-4x4';
  const isUpward = params.opaEmissionMode === 'surface-grating';
  const is2D = isTfln || params.opaTopology === '2d';
  const malusPct = (telemetry.polarizerTransmission * 100).toFixed(1);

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
                  {onOpenTflnConsole && (
                    <button
                      type="button"
                      className="tfln-console-btn"
                      onClick={onOpenTflnConsole}
                    >
                      <Cpu size={13} strokeWidth={2.1} aria-hidden="true" />
                      <span>Open TFLN 4×4 Chip Console</span>
                    </button>
                  )}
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
        </section>
      </div>
    </aside>
  );
}

export default ParameterRack;
