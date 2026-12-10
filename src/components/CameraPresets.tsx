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

  const chipAxisOptions: Array<{ id: CameraPresetId; label: string; title: string }> = [
    {
      id: 'chip-xy',
      label: 'XY',
      title: 'Chip XY Side Cross-Section (Wafer Stack)',
    },
    {
      id: 'chip-xz',
      label: 'XZ',
      title: 'Chip XZ Top-Down Plan View (MMI & Waveguides)',
    },
    {
      id: 'chip-yz',
      label: 'YZ',
      title: 'Chip YZ Cleaved Facet Cross-Section (+X Emitters)',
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
      <span className="hud-preset-sep" aria-hidden="true" />
      {chipAxisOptions.map((axis) => {
        const isActive = activePreset === axis.id;
        return (
          <button
            key={axis.id}
            type="button"
            className={`hud-preset-btn hud-mono${isActive ? ' is-active' : ''}`}
            onClick={() => onSelectPreset(axis.id)}
            title={axis.title}
            aria-pressed={isActive}
            data-testid={`cam-preset-${axis.id}`}
          >
            <span>{axis.label}</span>
          </button>
        );
      })}
    </nav>
  );
}

export default CameraPresets;
