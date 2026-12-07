import React, { useRef } from 'react';
import {
  ArrowRight,
  Download,
  Grid,
  Redo2,
  Undo2,
  Upload,
} from 'lucide-react';
import {
  CIRCUIT_PRESETS,
  downloadCircuitJson,
  parseAndValidateCircuit,
  type SimuViewCircuit,
} from '../circuit';

export type GridSnapMm = 25.4 | 12.7 | 0;

export interface DesignerToolbarProps {
  circuit: SimuViewCircuit;
  gridSnapMm: GridSnapMm;
  canUndo: boolean;
  canRedo: boolean;
  onSelectPreset: (presetId: string) => void;
  onGridSnapChange: (snapMm: GridSnapMm) => void;
  onUndo: () => void;
  onRedo: () => void;
  onImportJsonCircuit: (circuit: SimuViewCircuit) => void;
  onImportTo3D: (circuit: SimuViewCircuit) => void;
  onNotify: (kind: 'success' | 'error' | 'info', message: string) => void;
}

const SNAP_OPTIONS: ReadonlyArray<{ value: GridSnapMm; label: string }> = [
  { value: 25.4, label: '25.4 mm' },
  { value: 12.7, label: '12.7 mm' },
  { value: 0, label: 'Off' },
];

export const DesignerToolbar: React.FC<DesignerToolbarProps> = ({
  circuit,
  gridSnapMm,
  canUndo,
  canRedo,
  onSelectPreset,
  onGridSnapChange,
  onUndo,
  onRedo,
  onImportJsonCircuit,
  onImportTo3D,
  onNotify,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);

  const matchingPresetId = CIRCUIT_PRESETS.some((p) => p.id === circuit.id)
    ? circuit.id
    : '__custom__';

  const handleExport = () => {
    downloadCircuitJson(circuit);
    onNotify('success', `Exported "${circuit.name}" (.simuview.json).`);
  };

  const handleImportClick = () => {
    fileInputRef.current?.click();
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    // Reset input so selecting the same file again still triggers onChange
    e.target.value = '';
    if (!file) return;

    const reader = new FileReader();
    reader.onload = () => {
      const text = typeof reader.result === 'string' ? reader.result : '';
      const result = parseAndValidateCircuit(text);
      if (result.ok) {
        onImportJsonCircuit(result.circuit);
        onNotify(
          'success',
          `Imported "${result.circuit.name}" (${result.circuit.nodes.length} parts, ${result.circuit.connections.length} links).`
        );
      } else {
        onNotify('error', `Invalid circuit JSON: ${result.error}`);
      }
    };
    reader.onerror = () => {
      onNotify('error', 'Failed to read selected JSON file.');
    };
    reader.readAsText(file);
  };

  return (
    <header className="designer-toolbar">
      {/* Left: Brand + Preset Selector */}
      <div className="designer-toolbar-group">
        <div className="designer-brand">
          <span className="designer-brand-dot" aria-hidden />
          <span className="designer-brand-title">SimuView</span>
          <span className="designer-brand-tag">2D Designer</span>
        </div>

        <select
          className="designer-select designer-preset-select"
          value={matchingPresetId}
          onChange={(e) => {
            if (e.target.value !== '__custom__') {
              onSelectPreset(e.target.value);
            }
          }}
          aria-label="Starter circuit preset"
          title="Load a starter optical circuit preset"
        >
          {matchingPresetId === '__custom__' && (
            <option value="__custom__">Custom: {circuit.name}</option>
          )}
          {CIRCUIT_PRESETS.map((preset) => (
            <option key={preset.id} value={preset.id}>
              Preset: {preset.name}
            </option>
          ))}
        </select>
      </div>

      {/* Center: Snap Selector + Undo / Redo */}
      <div className="designer-toolbar-group">
        <div className="designer-snap-group" role="group" aria-label="Grid snap spacing">
          <span className="designer-snap-label">
            <Grid size={11} style={{ verticalAlign: '-1px', marginRight: 3 }} />
            Snap
          </span>
          {SNAP_OPTIONS.map((opt) => (
            <button
              key={opt.value}
              type="button"
              className={`designer-seg-btn designer-mono${gridSnapMm === opt.value ? ' is-active' : ''}`}
              onClick={() => onGridSnapChange(opt.value)}
            >
              {opt.label}
            </button>
          ))}
        </div>

        <div className="designer-divider" />

        <button
          type="button"
          className="designer-btn is-icon-only"
          onClick={onUndo}
          disabled={!canUndo}
          title="Undo (Ctrl+Z)"
          aria-label="Undo"
        >
          <Undo2 size={14} />
        </button>
        <button
          type="button"
          className="designer-btn is-icon-only"
          onClick={onRedo}
          disabled={!canRedo}
          title="Redo (Ctrl+Y)"
          aria-label="Redo"
        >
          <Redo2 size={14} />
        </button>
      </div>

      {/* Right: Export / Import JSON + Import into 3D SimuView CTA */}
      <div className="designer-toolbar-group">
        <button
          type="button"
          className="designer-btn"
          onClick={handleExport}
          title="Download circuit as .simuview.json"
        >
          <Download size={13} />
          Export JSON
        </button>

        <button
          type="button"
          className="designer-btn"
          onClick={handleImportClick}
          title="Import and validate a .simuview.json circuit file"
        >
          <Upload size={13} />
          Import JSON
        </button>
        <input
          ref={fileInputRef}
          type="file"
          accept=".json,application/json"
          style={{ display: 'none' }}
          onChange={handleFileChange}
        />

        <div className="designer-divider" />

        <button
          type="button"
          className="designer-cta-btn"
          onClick={() => onImportTo3D(circuit)}
          title="Compile this optical circuit and launch it in the live 3D SimuView WebGPU bench"
        >
          Import into 3D SimuView
          <ArrowRight size={14} />
        </button>
      </div>
    </header>
  );
};
