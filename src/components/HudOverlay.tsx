import { BookOpen, Camera, Cpu, Database, Eye, EyeOff, Radio, Sigma } from 'lucide-react';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import type {
  CameraPresetId,
  GpuPerfStats,
  GpuQualityMode,
  GpuSelectionId,
  MaxFrameRate,
  OpticalParams,
  OpticalTelemetry,
  SimuViewState,
} from '../types/optics';
import { CameraPresets } from './CameraPresets';
import { DetectorReadout } from './DetectorReadout';
import { ParameterRack } from './ParameterRack';
import { SettingsMenu } from './SettingsMenu';
import { WorkspaceSwitcher } from './WorkspaceSwitcher';
import type { WorkspaceMode } from './WorkspaceSwitcher';
import './hud.css';

export interface HudOverlayProps {
  state: SimuViewState;
  telemetry: OpticalTelemetry;
  activeCircuit?: SimuViewCircuit;
  gpuStats: GpuPerfStats | null;
  gpuSelection: GpuSelectionId;
  isSwitchingGpu: boolean;
  qualityMode: GpuQualityMode;
  maxFps: MaxFrameRate;
  workspaceMode: WorkspaceMode;
  onWorkspaceModeChange: (mode: WorkspaceMode) => void;
  circuitName: string;
  circuitPartCount: number;
  hasOpaChip: boolean;
  onTogglePlay: () => void;
  onFlowSpeedChange: (speed: number) => void;
  onToggleLabels: () => void;
  onSelectPreset: (preset: CameraPresetId) => void;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onResetParams: () => void;
  onSelectGpu: (id: GpuSelectionId) => void;
  onQualityModeChange: (mode: GpuQualityMode) => void;
  onMaxFpsChange: (fps: MaxFrameRate) => void;
  onOpenMath?: () => void;
  onOpenLumerical?: () => void;
  onOpenManual?: () => void;
  presentationMode?: boolean;
  onTogglePresentation?: () => void;
  onCapturePng?: () => void;
  floatingFarFieldOpen?: boolean;
  onToggleFloatingFarField?: () => void;
  onOpenStandaloneFarField?: () => void;
  onOpenTflnConsole?: () => void;
}

export function HudOverlay({
  state,
  telemetry,
  activeCircuit,
  gpuStats,
  gpuSelection,
  isSwitchingGpu,
  qualityMode,
  maxFps,
  workspaceMode,
  onWorkspaceModeChange,
  circuitName,
  circuitPartCount,
  hasOpaChip,
  onTogglePlay,
  onFlowSpeedChange,
  onToggleLabels,
  onSelectPreset,
  onUpdateParams,
  onResetParams,
  onSelectGpu,
  onQualityModeChange,
  onMaxFpsChange,
  onOpenMath,
  onOpenLumerical,
  onOpenManual,
  presentationMode = false,
  onTogglePresentation,
  onCapturePng,
  floatingFarFieldOpen = false,
  onToggleFloatingFarField,
  onOpenStandaloneFarField,
  onOpenTflnConsole,
}: HudOverlayProps) {
  const { params } = state;
  const { opa } = telemetry;
  const isOpa = hasOpaChip && params.outputMode === 'opa';
  const isTfln = isOpa && params.opaArchitecture === 'tfln-4x4';
  const is2D = isTfln || params.opaTopology === '2d';

  if (presentationMode) {
    return (
      <div className="hud-overlay">
        <div
          className="hud-glass"
          style={{
            position: 'fixed',
            right: 16,
            bottom: 16,
            display: 'flex',
            gap: 8,
            padding: '6px 10px',
            borderRadius: 999,
            zIndex: 50,
            pointerEvents: 'auto',
          }}
        >
          {onCapturePng && (
            <button type="button" className="hud-icon-btn" onClick={onCapturePng} aria-label="Capture PNG">
              <Camera size={14} />
              <span>Capture PNG</span>
            </button>
          )}
          {onTogglePresentation && (
            <button type="button" className="hud-icon-btn" onClick={onTogglePresentation} aria-label="Exit Presentation Mode">
              <EyeOff size={14} />
              <span>Exit Present (H)</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  const modeLabel = params.physicsMode === 'ideal-lossless' ? 'Ideal 0 dB' : 'Realistic Physics';
  const statusText = isTfln
    ? `${modeLabel} · Si₃N₄/TFLN 4×4 PIC (FF ${opa.tfln?.fillFactor.toFixed(2) ?? '0.36'})`
    : isOpa
      ? `${modeLabel} · PIC-OPA (${opa.effectiveCountZ}${is2D ? `×${opa.effectiveCountY}` : ''}ch)`
      : `${modeLabel} · Optical Benchtop`;

  return (
    <div className="hud-overlay">
      {/* Top-Left Stack (Title Badge + Gear Settings, Quick Actions Row below) */}
      <div className="hud-top-left-stack">
        <div className="hud-top-left-row">
          <header className="hud-glass hud-title-badge">
            <div className="hud-title-row">
              <span className="hud-ir-dot" aria-hidden="true" />
              <h1 className="hud-title">SimuView</h1>
              <span className="hud-wavelength-tag hud-mono">
                {params.wavelengthNm.toFixed(1)} nm
              </span>
            </div>
            <p className="hud-subtitle">
              {isOpa
                ? 'Photonic Integrated Circuit — Optical Phased Array'
                : 'Optical Characterization Benchtop'}
            </p>
            <div className="hud-status-pill">
              <span
                className={`hud-status-dot${isOpa ? ' is-physics' : ''}`}
                aria-hidden="true"
              />
              <span>{statusText}</span>
            </div>
          </header>

          <SettingsMenu
            gpuStats={gpuStats}
            gpuSelection={gpuSelection}
            isSwitchingGpu={isSwitchingGpu}
            qualityMode={qualityMode}
            maxFps={maxFps}
            onSelectGpu={onSelectGpu}
            onQualityModeChange={onQualityModeChange}
            onMaxFpsChange={onMaxFpsChange}
          />
        </div>

        <div className="hud-quick-actions-row">
          {onOpenMath && (
            <button
              type="button"
              className="hud-glass hud-icon-btn"
              onClick={onOpenMath}
              title="Live Equation & Matrix Inspector (Σ)"
              aria-label="Open Equation Inspector"
            >
              <Sigma size={13} />
              <span>Σ</span>
            </button>
          )}
          {onOpenLumerical && (
            <button
              type="button"
              className="hud-glass hud-icon-btn"
              onClick={onOpenLumerical}
              title="Lumerical Numerical Data & Lab Exports"
              aria-label="Open Lumerical Data"
            >
              <Database size={13} />
              <span className="hud-action-label">Lumerical</span>
            </button>
          )}
          {onTogglePresentation && (
            <button
              type="button"
              className="hud-glass hud-icon-btn"
              onClick={onTogglePresentation}
              title="Clean Presentation Mode (H)"
              aria-label="Toggle Presentation Mode"
            >
              <Eye size={13} />
              <span className="hud-action-label">Present</span>
            </button>
          )}
          {onCapturePng && (
            <button
              type="button"
              className="hud-glass hud-icon-btn"
              onClick={onCapturePng}
              title="Capture Publication Figure PNG"
              aria-label="Capture PNG"
            >
              <Camera size={13} />
            </button>
          )}
          {onToggleFloatingFarField && (
            <button
              type="button"
              className={`hud-glass hud-icon-btn${floatingFarFieldOpen ? ' ffm-btn-active' : ''}`}
              onClick={onToggleFloatingFarField}
              title="Toggle Floating Far-Field Monitor Window (PNG & GIF)"
              aria-label="Toggle Floating Far-Field Monitor"
              aria-pressed={floatingFarFieldOpen}
            >
              <Radio size={13} />
              <span className="hud-action-label">Float FF</span>
            </button>
          )}
          {onOpenTflnConsole && (
            <button
              type="button"
              className={`hud-glass hud-icon-btn${isTfln ? ' ffm-btn-active' : ''}`}
              onClick={onOpenTflnConsole}
              title="Open Heterogeneous Si3N4 / TFLN 4x4 OPA Chip Console"
              aria-label="Open TFLN 4x4 Chip Console"
            >
              <Cpu size={13} />
              <span className="hud-action-label">TFLN 4×4</span>
            </button>
          )}
          {onOpenManual && (
            <button
              type="button"
              className="hud-glass hud-icon-btn"
              onClick={onOpenManual}
              title="Living Manual & Guided Labs (?)"
              aria-label="Open Manual and Guided Labs"
            >
              <BookOpen size={13} />
              <span>?</span>
            </button>
          )}
        </div>
      </div>

      {/* Top-Center Workspace Switcher (2D Circuit Designer <-> 3D SimuView) */}
      <WorkspaceSwitcher
        workspaceMode={workspaceMode}
        onWorkspaceModeChange={onWorkspaceModeChange}
        circuitName={circuitName}
        circuitPartCount={circuitPartCount}
      />

      {/* Right Collapsible Scientific Control Rack */}
      <ParameterRack
        state={state}
        telemetry={telemetry}
        hasOpaChip={hasOpaChip}
        onOpenDesigner={() => onWorkspaceModeChange('designer')}
        onOpenTflnConsole={onOpenTflnConsole}
        onTogglePlay={onTogglePlay}
        onFlowSpeedChange={onFlowSpeedChange}
        onToggleLabels={onToggleLabels}
        onUpdateParams={onUpdateParams}
        onResetParams={onResetParams}
      />

      {/* Bottom-Left Dual-Mode Telemetry Card (PIC-OPA Far-Field Analyzer / PM400 Ideal PD) */}
      <DetectorReadout
        params={params}
        telemetry={telemetry}
        activeCircuit={activeCircuit}
        onOpenFloatingFarField={onToggleFloatingFarField}
        onOpenStandaloneFarField={onOpenStandaloneFarField}
      />

      {/* Bottom-Center Camera Presets Bar + Subtle Orbit Hint */}
      <div className="hud-bottom-center">
        <CameraPresets
          activePreset={state.activePreset}
          outputMode={params.outputMode}
          onSelectPreset={onSelectPreset}
        />
        <div className="hud-hint" aria-hidden="true">
          Drag to orbit · Scroll to zoom · Right-drag to pan
        </div>
      </div>
    </div>
  );
}

export default HudOverlay;
