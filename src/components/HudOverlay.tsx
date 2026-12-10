import { Camera, EyeOff } from 'lucide-react';
import type { SimuViewCircuit } from '../circuit/circuitSchema';
import type {
  CameraPresetId,
  OpticalParams,
  OpticalTelemetry,
  SimuViewState,
} from '../types/optics';
import { CameraPresets } from './CameraPresets';
import { DetectorReadout } from './DetectorReadout';
import { ParameterRack } from './ParameterRack';
import type { WorkspaceMode } from './WorkspaceSwitcher';
import './hud.css';

export interface HudOverlayProps {
  state: SimuViewState;
  telemetry: OpticalTelemetry;
  activeCircuit?: SimuViewCircuit;
  onWorkspaceModeChange: (mode: WorkspaceMode) => void;
  hasOpaChip: boolean;
  onTogglePlay: () => void;
  onFlowSpeedChange: (speed: number) => void;
  onToggleLabels: () => void;
  onSelectPreset: (preset: CameraPresetId) => void;
  onUpdateParams: (patch: Partial<OpticalParams>) => void;
  onResetParams: () => void;
  presentationMode?: boolean;
  onTogglePresentation?: () => void;
  onCapturePng?: () => void;
  onToggleFloatingFarField?: () => void;
  onOpenStandaloneFarField?: () => void;
  onOpenTflnConsole?: () => void;
  onSimulateFdtdBox?: () => void;
}

export function HudOverlay({
  state,
  telemetry,
  activeCircuit,
  onWorkspaceModeChange,
  hasOpaChip,
  onTogglePlay,
  onFlowSpeedChange,
  onToggleLabels,
  onSelectPreset,
  onUpdateParams,
  onResetParams,
  presentationMode = false,
  onTogglePresentation,
  onCapturePng,
  onToggleFloatingFarField,
  onOpenStandaloneFarField,
  onOpenTflnConsole,
  onSimulateFdtdBox,
}: HudOverlayProps) {
  const { params } = state;

  if (presentationMode) {
    return (
      <div className="hud-overlay">
        <div className="hud-present-bar">
          {onCapturePng && (
            <button type="button" className="hud-icon-btn" onClick={onCapturePng} aria-label="Capture PNG">
              <Camera size={13} />
              <span>Capture PNG</span>
            </button>
          )}
          {onTogglePresentation && (
            <button type="button" className="hud-icon-btn" onClick={onTogglePresentation} aria-label="Exit Presentation Mode">
              <EyeOff size={13} />
              <span>Exit Present (H)</span>
            </button>
          )}
        </div>
      </div>
    );
  }

  return (
    <div className="hud-overlay">
      {/* Right Docked Scientific Control Rack */}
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
        onSelectCameraPreset={onSelectPreset}
        onSimulateFdtdBox={onSimulateFdtdBox}
      />

      {/* Bottom-Left Compact Instrument Readout */}
      <DetectorReadout
        params={params}
        telemetry={telemetry}
        activeCircuit={activeCircuit}
        onOpenFloatingFarField={onToggleFloatingFarField}
        onOpenStandaloneFarField={onOpenStandaloneFarField}
      />

      {/* Bottom-Center Camera Presets Bar */}
      <div className="hud-bottom-center">
        <CameraPresets
          activePreset={state.activePreset}
          outputMode={params.outputMode}
          onSelectPreset={onSelectPreset}
        />
      </div>
    </div>
  );
}

export default HudOverlay;
