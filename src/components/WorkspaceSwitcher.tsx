import { useSyncExternalStore } from 'react';
import {
  Activity,
  BookOpen,
  Box,
  Camera,
  CheckCircle2,
  Cpu,
  Database,
  Eye,
  Layers,
  Loader2,
  Pause,
  PenTool,
  Radio,
  Sigma,
  SlidersHorizontal,
  Zap,
} from 'lucide-react';
import { taskManager } from '../utils/taskManager';
import type {
  CircuitCoSimStatus,
  CoSimProgress,
  CoSimRunReport,
} from '../physics/cosim/coSimulationEngine';
import type {
  GpuPerfStats,
  GpuQualityMode,
  GpuSelectionId,
  MaxFrameRate,
} from '../types/optics';
import { SettingsMenu } from './SettingsMenu';

export type WorkspaceMode = '3d' | 'designer' | 'farfield' | 'physics-lab';

export interface WorkspaceSwitcherProps {
  workspaceMode: WorkspaceMode;
  onWorkspaceModeChange: (mode: WorkspaceMode) => void;
  circuitName: string;
  circuitPartCount: number;
  wavelengthNm?: number;
  isTflnActive?: boolean;
  coSimStatus?: CircuitCoSimStatus;
  coSimProgress?: CoSimProgress | null;
  lastCoSimReport?: CoSimRunReport | null;
  onRunFullCoSim?: (forceRecompute?: boolean) => void;
  onOpenExternalData?: () => void;
  onOpenMath?: () => void;
  onOpenManual?: () => void;
  onOpenTflnConsole?: () => void;
  floatingFarFieldOpen?: boolean;
  onToggleFloatingFarField?: () => void;
  onCapturePng?: () => void;
  onTogglePresentation?: () => void;
  gpuStats?: GpuPerfStats | null;
  gpuSelection?: GpuSelectionId;
  isSwitchingGpu?: boolean;
  qualityMode?: GpuQualityMode;
  maxFps?: MaxFrameRate;
  onSelectGpu?: (id: GpuSelectionId) => void;
  onQualityModeChange?: (mode: GpuQualityMode) => void;
  onMaxFpsChange?: (fps: MaxFrameRate) => void;
  taskManagerOpen?: boolean;
  onToggleTaskManager?: () => void;
}

export function WorkspaceSwitcher({
  workspaceMode,
  onWorkspaceModeChange,
  circuitName,
  circuitPartCount,
  wavelengthNm,
  isTflnActive = false,
  coSimStatus,
  coSimProgress,
  lastCoSimReport,
  onRunFullCoSim,
  onOpenExternalData,
  onOpenMath,
  onOpenManual,
  onOpenTflnConsole,
  floatingFarFieldOpen = false,
  onToggleFloatingFarField,
  onCapturePng,
  onTogglePresentation,
  gpuStats = null,
  gpuSelection = 'auto',
  isSwitchingGpu = false,
  qualityMode = 'high',
  maxFps = 60,
  onSelectGpu,
  onQualityModeChange,
  onMaxFpsChange,
  taskManagerOpen = false,
  onToggleTaskManager,
}: WorkspaceSwitcherProps) {
  const managedTasks = useSyncExternalStore(
    taskManager.subscribe,
    taskManager.getSnapshot,
    taskManager.getSnapshot,
  );
  const runningTaskCount = managedTasks.filter((t) => t.status === 'running').length;
  const pausedTaskCount = managedTasks.filter((t) => t.status === 'paused').length;

  const isDesigner = workspaceMode === 'designer';
  const is3D = workspaceMode === '3d';
  const isFarField = workspaceMode === 'farfield';
  const isPhysicsLab = workspaceMode === 'physics-lab';
  const partLabel = circuitPartCount === 1 ? 'part' : 'parts';

  const isRunning = Boolean(coSimProgress?.running);
  const isCoSimPaused = Boolean(coSimProgress?.running && coSimProgress?.paused);
  const simState = coSimStatus?.state ?? 'analytic';
  const pct =
    isRunning && coSimProgress && coSimProgress.total > 0
      ? Math.round((coSimProgress.completed / coSimProgress.total) * 100)
      : 0;

  const simButtonTitle = isRunning
    ? `Running Tier-1 Maxwell Worker: ${coSimProgress?.currentLabel ?? ''}`
    : simState === 'synced'
      ? `All ${coSimStatus?.totalChipNodes ?? 0} chip nodes synced (${coSimStatus?.maxwellCachedCount ?? 0} Maxwell, ${coSimStatus?.externalImportCount ?? 0} Lumerical/Tidy3D). Click to force fresh re-solve.`
      : simState === 'stale'
        ? `Geometry edited (${coSimStatus?.staleCount ?? 0} stale). Click to re-run Tier-1 FDE/BPM/FDTD & update 3D Bench.`
        : 'Run Full Two-Tier Co-Simulation (2D FDE + 2.5D BPM + 2D FDTD -> Optical Bench & 3D Far-Field)';

  const simStateClass = isRunning
    ? ' is-running'
    : simState === 'synced'
      ? ' is-synced'
      : simState === 'stale'
        ? ' is-stale'
        : '';

  return (
    <header className="app-topbar" role="banner">
      {/* Left Zone: Brand Wordmark + Active Circuit Context */}
      <div className="app-topbar-left">
        <div className="app-brand">
          <span className="app-brand-mark" aria-hidden="true">
            <Layers size={11} strokeWidth={2.3} />
          </span>
          <h1 className="app-brand-name">SimuView</h1>
        </div>

        <span className="app-topbar-vsep" aria-hidden="true" />

        <div className="app-doc-meta" title={`Active circuit: ${circuitName}`}>
          <span className="app-doc-name">{circuitName}</span>
          <span className="app-doc-sep" aria-hidden="true">·</span>
          <span className="app-doc-stat hud-mono">
            {circuitPartCount} {partLabel}
          </span>
          {typeof wavelengthNm === 'number' && (
            <>
              <span className="app-doc-sep" aria-hidden="true">·</span>
              <span className="app-doc-lambda hud-mono">
                {wavelengthNm.toFixed(1)} nm
              </span>
            </>
          )}
        </div>
      </div>

      {/* Center Zone: Primary Workspace Navigation Tabs */}
      <nav
        className="app-topbar-tabs"
        role="tablist"
        aria-label="SimuView workspaces"
      >
        <button
          type="button"
          role="tab"
          aria-selected={isDesigner}
          className={`app-ws-tab${isDesigner ? ' is-active' : ''}`}
          onClick={() => onWorkspaceModeChange('designer')}
        >
          <PenTool size={13} strokeWidth={1.9} aria-hidden="true" />
          <span>2D Schematic</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={is3D}
          className={`app-ws-tab${is3D ? ' is-active' : ''}`}
          onClick={() => onWorkspaceModeChange('3d')}
        >
          <Box size={13} strokeWidth={1.9} aria-hidden="true" />
          <span>3D Bench</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={isFarField}
          className={`app-ws-tab${isFarField ? ' is-active' : ''}`}
          onClick={() => onWorkspaceModeChange('farfield')}
          title="Far-Field Radiation Monitor & Sweep Export Studio"
        >
          <Radio size={13} strokeWidth={1.9} aria-hidden="true" />
          <span>Far-Field</span>
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={isPhysicsLab}
          className={`app-ws-tab${isPhysicsLab ? ' is-active' : ''}`}
          onClick={() => onWorkspaceModeChange('physics-lab')}
          title="Maxwell Physics Lab (2D FDE, 2.5D BPM, 2D FDTD & Circuit S-Matrix)"
        >
          <Cpu size={13} strokeWidth={1.9} aria-hidden="true" />
          <span>Physics Lab</span>
        </button>
      </nav>

      {/* Right Zone: Tools, Settings, and Primary Co-Sim CTA */}
      <div className="app-topbar-right">
        {onOpenTflnConsole && (
          <button
            type="button"
            className={`app-tool-btn${isTflnActive ? ' is-active' : ''}`}
            onClick={onOpenTflnConsole}
            title="Heterogeneous Si₃N₄ / TFLN 4×4 OPA Chip Console"
            aria-label="Open TFLN 4x4 Chip Console"
          >
            <SlidersHorizontal size={13} strokeWidth={1.9} aria-hidden="true" />
            <span className="app-tool-label">TFLN 4×4</span>
          </button>
        )}

        {onOpenExternalData && (
          <button
            type="button"
            className="app-tool-btn"
            onClick={onOpenExternalData}
            title="Import & Bind Lumerical / Tidy3D / Touchstone Simulation Results"
            aria-label="Import External Simulation Data"
          >
            <Database size={13} strokeWidth={1.9} aria-hidden="true" />
            <span className="app-tool-label">Import</span>
          </button>
        )}

        {onOpenMath && (
          <button
            type="button"
            className="app-tool-btn is-icon-only"
            onClick={onOpenMath}
            title="Live Equation & Transfer Matrix Inspector (Σ)"
            aria-label="Open Equation Inspector"
          >
            <Sigma size={14} strokeWidth={1.9} aria-hidden="true" />
          </button>
        )}

        {is3D && onToggleFloatingFarField && (
          <button
            type="button"
            className={`app-tool-btn is-icon-only${floatingFarFieldOpen ? ' is-active' : ''}`}
            onClick={onToggleFloatingFarField}
            title="Toggle Floating Far-Field Monitor over 3D Bench"
            aria-label="Toggle Floating Far-Field Monitor"
            aria-pressed={floatingFarFieldOpen}
          >
            <Radio size={13} strokeWidth={1.9} aria-hidden="true" />
          </button>
        )}

        {is3D && onCapturePng && (
          <button
            type="button"
            className="app-tool-btn is-icon-only"
            onClick={onCapturePng}
            title="Capture Publication Figure PNG"
            aria-label="Capture PNG Figure"
          >
            <Camera size={13} strokeWidth={1.9} aria-hidden="true" />
          </button>
        )}

        {is3D && onTogglePresentation && (
          <button
            type="button"
            className="app-tool-btn is-icon-only"
            onClick={onTogglePresentation}
            title="Clean Presentation Mode (H)"
            aria-label="Toggle Presentation Mode"
          >
            <Eye size={13} strokeWidth={1.9} aria-hidden="true" />
          </button>
        )}

        {onOpenManual && (
          <button
            type="button"
            className="app-tool-btn is-icon-only"
            onClick={onOpenManual}
            title="Reference Manual & Guided Labs (?)"
            aria-label="Open Manual"
          >
            <BookOpen size={13} strokeWidth={1.9} aria-hidden="true" />
          </button>
        )}

        {onToggleTaskManager && (
          <button
            type="button"
            className={`app-tool-btn${taskManagerOpen ? ' is-active' : ''}`}
            onClick={onToggleTaskManager}
            title={`Task Manager (${runningTaskCount} running, ${pausedTaskCount} paused)`}
            aria-label="Toggle Task Manager"
            aria-pressed={taskManagerOpen}
            data-testid="task-manager-toggle"
          >
            <Activity size={13} strokeWidth={1.9} aria-hidden="true" />
            <span className="app-tool-label">Tasks</span>
            <span className="app-tool-count hud-mono">{runningTaskCount}</span>
          </button>
        )}

        {onSelectGpu && onQualityModeChange && onMaxFpsChange && (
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
        )}

        {onRunFullCoSim && (
          <>
            <span className="app-topbar-vsep" aria-hidden="true" />
            {!isRunning && lastCoSimReport && !lastCoSimReport.cancelled && (
              <span
                className="app-cosim-status is-synced hud-mono"
                title={`Last co-sim: ${lastCoSimReport.solvedCount} Maxwell solved, ${lastCoSimReport.cacheHitCount} cached, ${lastCoSimReport.externalCount} external`}
              >
                {Math.round(lastCoSimReport.totalElapsedMs)} ms
              </span>
            )}
            <button
              type="button"
              className={`app-cosim-btn${simStateClass}`}
              disabled={isRunning}
              onClick={() => onRunFullCoSim(simState === 'synced')}
              title={simButtonTitle}
            >
              {isCoSimPaused ? (
                <Pause size={13} strokeWidth={2.2} aria-hidden="true" />
              ) : isRunning ? (
                <Loader2 size={13} strokeWidth={2.2} className="hud-spin" aria-hidden="true" />
              ) : simState === 'synced' ? (
                <CheckCircle2 size={13} strokeWidth={2.2} aria-hidden="true" />
              ) : (
                <Zap size={13} strokeWidth={2.2} aria-hidden="true" />
              )}
              <span>
                {isCoSimPaused
                  ? `Paused ${coSimProgress?.completed ?? 0}/${coSimProgress?.total ?? 1}`
                  : isRunning
                    ? `Sim ${coSimProgress?.completed ?? 0}/${coSimProgress?.total ?? 1}`
                    : simState === 'synced'
                      ? 'Synced'
                      : simState === 'stale'
                        ? 'Re-Sim All'
                        : 'Sim All'}
              </span>
              {isRunning && (
                <span
                  className="hud-cosim-progress-fill"
                  style={{ width: `${Math.max(12, pct)}%` }}
                  aria-hidden="true"
                />
              )}
            </button>
          </>
        )}
      </div>
    </header>
  );
}

export default WorkspaceSwitcher;
