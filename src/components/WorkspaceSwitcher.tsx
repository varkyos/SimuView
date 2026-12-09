import { Box, PenTool, Radio } from 'lucide-react';

export type WorkspaceMode = '3d' | 'designer' | 'farfield';

export interface WorkspaceSwitcherProps {
  workspaceMode: WorkspaceMode;
  onWorkspaceModeChange: (mode: WorkspaceMode) => void;
  circuitName: string;
  circuitPartCount: number;
}

export function WorkspaceSwitcher({
  workspaceMode,
  onWorkspaceModeChange,
  circuitName,
  circuitPartCount,
}: WorkspaceSwitcherProps) {
  const isDesigner = workspaceMode === 'designer';
  const is3D = workspaceMode === '3d';
  const isFarField = workspaceMode === 'farfield';
  const partLabel = circuitPartCount === 1 ? 'part' : 'parts';

  return (
    <div className="hud-top-center">
      <div
        className="hud-glass hud-workspace-bar"
        role="tablist"
        aria-label="SimuView workspace mode"
      >
        <button
          type="button"
          role="tab"
          aria-selected={isDesigner}
          className={`hud-ws-btn${isDesigner ? ' is-active is-cyan' : ''}`}
          onClick={() => onWorkspaceModeChange('designer')}
        >
          <PenTool size={13} strokeWidth={2.1} aria-hidden="true" />
          <span>2D Designer</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={is3D}
          className={`hud-ws-btn${is3D ? ' is-active' : ''}`}
          onClick={() => onWorkspaceModeChange('3d')}
        >
          <Box size={13} strokeWidth={2.1} aria-hidden="true" />
          <span>3D SimuView</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={isFarField}
          className={`hud-ws-btn${isFarField ? ' is-active is-cyan' : ''}`}
          onClick={() => onWorkspaceModeChange('farfield')}
          title="Open Standalone Far-Field Monitor & GIF Studio"
        >
          <Radio size={13} strokeWidth={2.1} aria-hidden="true" />
          <span>Far-Field</span>
        </button>
      </div>

      <div className="hud-circuit-pill" title={`Active circuit: ${circuitName}`}>
        <span className="hud-circuit-dot" aria-hidden="true" />
        <span className="hud-circuit-name">{circuitName}</span>
        <span className="hud-circuit-sep" aria-hidden="true">·</span>
        <span className="hud-circuit-count hud-mono">
          {circuitPartCount} {partLabel}
        </span>
      </div>
    </div>
  );
}

export default WorkspaceSwitcher;
