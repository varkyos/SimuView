import type { ReactNode } from 'react';
import { Activity, Crosshair, Layers, Maximize2, Radio } from 'lucide-react';
import type { CameraPresetId, OutputMode } from '../types/optics';

export interface CameraPresetsProps {
  activePreset: CameraPresetId;
  outputMode: OutputMode;
  onSelectPreset: (preset: CameraPresetId) => void;
}

interface PresetOption {
  id: CameraPresetId;
  label: string;
  title: string;
  icon: ReactNode;
}

export function CameraPresets({
  activePreset,
  outputMode,
  onSelectPreset,
}: CameraPresetsProps) {
  const isOpa = outputMode === 'opa';

  const presetOptions: PresetOption[] = [
    {
      id: 'overview',
      label: 'Full Table',
      title: 'Full Optical Table Overview',
      icon: <Maximize2 size={14} strokeWidth={2} className="hud-preset-icon" aria-hidden="true" />,
    },
    {
      id: 'chip-closeup',
      label: isOpa ? 'PIC-OPA Chip' : 'Waveguide Chip',
      title: isOpa
        ? 'PIC-OPA Chip & Parallel Emitting Facet Close-Up'
        : 'Waveguide Chip & Fiber Coupling Close-Up',
      icon: <Crosshair size={14} strokeWidth={2} className="hud-preset-icon" aria-hidden="true" />,
    },
    {
      id: 'target-closeup',
      label: isOpa ? 'Far-Field Screen' : 'Tabletop PD',
      title: isOpa
        ? 'OPA Steered Beams & Far-Field Projection Screen'
        : 'Tabletop Photodetector Console',
      icon: isOpa ? (
        <Radio size={14} strokeWidth={2} className="hud-preset-icon" aria-hidden="true" />
      ) : (
        <Activity size={14} strokeWidth={2} className="hud-preset-icon" aria-hidden="true" />
      ),
    },
    {
      id: 'top-down',
      label: 'Top-Down',
      title: 'Top-Down Schematic View',
      icon: <Layers size={14} strokeWidth={2} className="hud-preset-icon" aria-hidden="true" />,
    },
  ];

  return (
    <nav
      className="hud-glass hud-camera-bar"
      aria-label="Camera view presets"
    >
      {presetOptions.map((preset) => {
        const isActive = activePreset === preset.id;
        return (
          <button
            key={preset.id}
            type="button"
            className={`hud-preset-btn${isActive ? ' is-active' : ''}`}
            onClick={() => onSelectPreset(preset.id)}
            title={preset.title}
            aria-pressed={isActive}
          >
            {preset.icon}
            <span>{preset.label}</span>
          </button>
        );
      })}
    </nav>
  );
}

export default CameraPresets;
