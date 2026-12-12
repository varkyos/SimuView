import { useEffect, useState } from 'react';
import {
  ArrowRight,
  Box,
  Cpu,
  Database,
  FileCode2,
  Layers,
  PenTool,
  Radio,
  X,
} from 'lucide-react';
import type { WorkspaceMode } from './WorkspaceSwitcher';

export const PROJECT_HUB_STARTUP_KEY = 'simuview.showHubOnStartup.v1';

export function shouldShowProjectHubOnStartup(): boolean {
  if (typeof window === 'undefined' || !window.localStorage) return false;
  try {
    return window.localStorage.getItem(PROJECT_HUB_STARTUP_KEY) === 'true';
  } catch {
    return false;
  }
}

export interface ProjectHubPresetItem {
  id: string;
  name: string;
  description: string;
}

export interface ProjectHubModalProps {
  open: boolean;
  activeWorkspace: WorkspaceMode;
  activeCircuitName: string;
  presets: ProjectHubPresetItem[];
  activePresetId?: string;
  onSelectWorkspace: (mode: WorkspaceMode) => void;
  onSelectPreset: (presetId: string) => void;
  onOpenPreSimStudio: () => void;
  onOpenImportStudio: () => void;
  onClose: () => void;
}

const WORKSPACE_CARDS: Array<{
  mode: WorkspaceMode;
  title: string;
  subtitle: string;
  icon: typeof Box;
}> = [
  {
    mode: 'designer',
    title: '2D Optical Table',
    subtitle: 'Schematic layout, generic & Thorlabs catalog, optical wiring & transition loss linking',
    icon: PenTool,
  },
  {
    mode: '3d',
    title: '3D Optical Table',
    subtitle: 'Interactive WebGPU/WebGL2 benchtop, 3D chip material stack, guided waves & FDTD box',
    icon: Box,
  },
  {
    mode: 'physics-lab',
    title: 'EM Simulator (Lumerical-Grade)',
    subtitle: 'Objects Tree, 4-pane CAD, 2D FDE, 2.5D BPM, 3D WebGPU FDTD & parameter sweeps',
    icon: Cpu,
  },
  {
    mode: 'farfield',
    title: 'Far-Field Monitor',
    subtitle: '2D angular radiation heatmap, steering sweeps, sidelobe metrics & GIF/PNG export',
    icon: Radio,
  },
];

export function ProjectHubModal({
  open,
  activeWorkspace,
  activeCircuitName,
  presets,
  activePresetId,
  onSelectWorkspace,
  onSelectPreset,
  onOpenPreSimStudio,
  onOpenImportStudio,
  onClose,
}: ProjectHubModalProps) {
  const [showOnStartup, setShowOnStartup] = useState<boolean>(() =>
    shouldShowProjectHubOnStartup(),
  );

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  if (!open) return null;

  const handleToggleStartup = (checked: boolean) => {
    setShowOnStartup(checked);
    try {
      if (typeof window !== 'undefined' && window.localStorage) {
        window.localStorage.setItem(PROJECT_HUB_STARTUP_KEY, checked ? 'true' : 'false');
      }
    } catch {
      // Ignore storage errors cleanly
    }
  };

  return (
    <div
      className="ext-modal-backdrop"
      role="presentation"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div
        className="hud-glass ext-modal-shell hub-modal-shell"
        role="dialog"
        aria-modal="true"
        aria-label="SimuView Project Hub"
        data-testid="project-hub-modal"
      >
        <div className="ext-modal-header">
          <div className="ext-modal-title-group">
            <Layers size={16} className="hud-accent-cyan" />
            <div>
              <strong style={{ fontSize: 14 }}>SimuView Project Hub</strong>
              <div className="ext-modal-sub">
                Active bench: <span className="hud-mono">{activeCircuitName}</span>
              </div>
            </div>
          </div>
          <button
            type="button"
            className="hud-icon-btn"
            onClick={onClose}
            aria-label="Close Project Hub"
          >
            <X size={15} />
          </button>
        </div>

        <div style={{ padding: '14px 16px', display: 'flex', flexDirection: 'column', gap: 14, overflowY: 'auto' }}>
          {/* 1. Primary Workspaces */}
          <div>
            <div className="ext-panel-title" style={{ marginBottom: 8 }}>
              Workspaces
            </div>
            <div className="hub-ws-grid">
              {WORKSPACE_CARDS.map((card) => {
                const Icon = card.icon;
                const isActive = activeWorkspace === card.mode;
                return (
                  <button
                    key={card.mode}
                    type="button"
                    className={`hub-ws-card${isActive ? ' is-active' : ''}`}
                    onClick={() => {
                      onSelectWorkspace(card.mode);
                      onClose();
                    }}
                    data-testid={`hub-ws-${card.mode}`}
                  >
                    <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 8 }}>
                      <span style={{ display: 'inline-flex', alignItems: 'center', gap: 7, fontWeight: 600, fontSize: 12.5 }}>
                        <Icon size={15} className="hud-accent-cyan" />
                        <span>{card.title}</span>
                      </span>
                      <ArrowRight size={13} style={{ opacity: 0.65 }} />
                    </div>
                    <p style={{ margin: '5px 0 0', fontSize: 11, color: '#94a3b8', lineHeight: 1.4, textAlign: 'left' }}>
                      {card.subtitle}
                    </p>
                  </button>
                );
              })}
            </div>
          </div>

          {/* 2. Optical Bench Presets */}
          {presets.length > 0 && (
            <div>
              <div className="ext-panel-title" style={{ marginBottom: 8 }}>
                Optical Bench Presets
              </div>
              <div className="hub-preset-grid">
                {presets.map((preset) => {
                  const isCurrent = activePresetId === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      className={`hub-preset-card${isCurrent ? ' is-active' : ''}`}
                      onClick={() => {
                        onSelectPreset(preset.id);
                        onClose();
                      }}
                      data-testid={`hub-preset-${preset.id}`}
                    >
                      <div style={{ fontWeight: 600, fontSize: 11.5, color: '#e2e8f0', textAlign: 'left' }}>
                        {preset.name}
                      </div>
                      <div style={{ fontSize: 10.5, color: '#94a3b8', marginTop: 3, lineHeight: 1.35, textAlign: 'left' }}>
                        {preset.description}
                      </div>
                    </button>
                  );
                })}
              </div>
            </div>
          )}

          {/* 3. External Co-Sim Quick Actions */}
          <div>
            <div className="ext-panel-title" style={{ marginBottom: 8 }}>
              External Co-Simulation
            </div>
            <div className="hub-actions-row">
              <button
                type="button"
                className="hud-icon-btn"
                style={{ flex: 1, justifyContent: 'center', padding: '7px 10px' }}
                onClick={() => {
                  onClose();
                  onOpenPreSimStudio();
                }}
                data-testid="hub-open-presim-btn"
              >
                <FileCode2 size={13} />
                <span>Export Pre-Sim Package (Lumerical / Tidy3D / Meep)</span>
              </button>
              <button
                type="button"
                className="hud-icon-btn"
                style={{ flex: 1, justifyContent: 'center', padding: '7px 10px' }}
                onClick={() => {
                  onClose();
                  onOpenImportStudio();
                }}
                data-testid="hub-open-import-btn"
              >
                <Database size={13} />
                <span>Import Simulation Results (.dat / .sNp / .json)</span>
              </button>
            </div>
          </div>

          {/* Footer: Startup Preference */}
          <div
            style={{
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'space-between',
              paddingTop: 8,
              borderTop: '1px solid rgba(148, 163, 184, 0.16)',
              fontSize: 11,
              color: '#94a3b8',
            }}
          >
            <label style={{ display: 'inline-flex', alignItems: 'center', gap: 6, cursor: 'pointer' }}>
              <input
                type="checkbox"
                checked={showOnStartup}
                onChange={(e) => handleToggleStartup(e.target.checked)}
                data-testid="hub-startup-checkbox"
              />
              <span>Show Project Hub on startup</span>
            </label>
            <button type="button" className="hud-icon-btn" onClick={onClose}>
              Continue to Workspace
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

export default ProjectHubModal;
