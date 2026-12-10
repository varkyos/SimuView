/**
 * TaskManagerPanel — Live Activity & Workload Manager for SimuView.
 *
 * Displays all real background and active workloads (3D WebGL scene rendering,
 * Far-Field live rendering, Two-Tier Co-Simulation, Maxwell 3D/2D FDTD,
 * PIC-OPA Auto-Scan, and recent solver runs) with live progress, smoothed
 * Estimated Time Left (ETA), and real Pause / Resume / Cancel controls.
 *
 * Rendering tasks strictly allow Pause / Resume ONLY (no Cancel button).
 */
import { useEffect, useMemo, useState, useSyncExternalStore } from 'react';
import {
  Activity,
  Ban,
  Box,
  CheckCircle2,
  Clock,
  Cpu,
  Pause,
  Play,
  Radio,
  Trash2,
  X,
} from 'lucide-react';
import {
  formatElapsedMs,
  formatEta,
  isTaskActive,
  taskManager,
  type ManagedTask,
  type TaskCategory,
  type TaskStatus,
} from '../utils/taskManager';

export interface TaskManagerPanelProps {
  isOpen: boolean;
  onClose: () => void;
}

type TaskFilter = 'all' | 'simulation' | 'rendering';

function categoryLabel(category: TaskCategory): string {
  switch (category) {
    case 'rendering':
      return 'Rendering';
    case 'simulation':
      return 'Simulation';
    case 'sweep':
      return 'Sweep';
    case 'export':
      return 'Export';
  }
}

function statusMeta(status: TaskStatus): { label: string; cls: string } {
  switch (status) {
    case 'running':
      return { label: 'Running', cls: 'is-running' };
    case 'paused':
      return { label: 'Paused', cls: 'is-paused' };
    case 'standby':
      return { label: 'Standby', cls: 'is-standby' };
    case 'completed':
      return { label: 'Completed', cls: 'is-completed' };
    case 'cancelled':
      return { label: 'Cancelled', cls: 'is-cancelled' };
    case 'error':
      return { label: 'Error', cls: 'is-error' };
  }
}

function TaskCategoryIcon({ category }: { category: TaskCategory }) {
  if (category === 'rendering') return <Box size={13} strokeWidth={1.9} aria-hidden="true" />;
  if (category === 'sweep') return <Radio size={13} strokeWidth={1.9} aria-hidden="true" />;
  return <Cpu size={13} strokeWidth={1.9} aria-hidden="true" />;
}

export function TaskManagerPanel({ isOpen, onClose }: TaskManagerPanelProps) {
  const tasks = useSyncExternalStore(
    taskManager.subscribe,
    taskManager.getSnapshot,
    taskManager.getSnapshot,
  );
  const [filter, setFilter] = useState<TaskFilter>('all');
  const [dragOffset, setDragOffset] = useState<{ x: number; y: number }>({ x: 0, y: 0 });
  const [isDragging, setIsDragging] = useState(false);

  // Tick elapsed / ETA clock lightly once per second while panel is visible and tasks are running
  const [, setTick] = useState(0);
  const hasRunning = tasks.some((t) => t.status === 'running');
  useEffect(() => {
    if (!isOpen || !hasRunning) return;
    const id = window.setInterval(() => setTick((n) => (n + 1) % 100000), 1000);
    return () => window.clearInterval(id);
  }, [isOpen, hasRunning]);

  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [isOpen, onClose]);

  const handleHeaderPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if ((e.target as HTMLElement).closest('button')) return;
    e.preventDefault();
    const startX = e.clientX;
    const startY = e.clientY;
    const base = dragOffset;
    setIsDragging(true);

    const onMove = (ev: PointerEvent) => {
      const dx = ev.clientX - startX;
      const dy = ev.clientY - startY;
      setDragOffset({
        x: Math.max(-(window.innerWidth - 420), Math.min(0, base.x + dx)),
        y: Math.max(-(window.innerHeight - 160), Math.min(0, base.y + dy)),
      });
    };
    const onUp = () => {
      setIsDragging(false);
      window.removeEventListener('pointermove', onMove);
      window.removeEventListener('pointerup', onUp);
    };
    window.addEventListener('pointermove', onMove);
    window.addEventListener('pointerup', onUp);
  };

  const filteredTasks = useMemo(() => {
    if (filter === 'all') return tasks;
    if (filter === 'rendering') return tasks.filter((t) => t.category === 'rendering');
    return tasks.filter((t) => t.category !== 'rendering');
  }, [tasks, filter]);

  const activeTasks = useMemo(
    () => filteredTasks.filter((t) => isTaskActive(t.status)),
    [filteredTasks],
  );
  const finishedTasks = useMemo(
    () => filteredTasks.filter((t) => !isTaskActive(t.status)),
    [filteredTasks],
  );

  const runningCount = useMemo(
    () => tasks.filter((t) => t.status === 'running').length,
    [tasks],
  );
  const pausedCount = useMemo(
    () => tasks.filter((t) => t.status === 'paused').length,
    [tasks],
  );
  const finishedCount = useMemo(
    () => tasks.filter((t) => !isTaskActive(t.status)).length,
    [tasks],
  );

  if (!isOpen) return null;

  const renderTaskRow = (task: ManagedTask) => {
    const meta = statusMeta(task.status);
    const active = isTaskActive(task.status);
    const pct = task.progress !== null ? Math.round(task.progress * 100) : null;
    const etaText = formatEta(task.etaMs, task.status);
    const isRendering = task.category === 'rendering';

    return (
      <div
        key={task.id}
        className={`tm-row ${meta.cls}`}
        data-testid={`tm-task-${task.id}`}
      >
        <div className="tm-row-top">
          <div className="tm-row-title-wrap">
            <span className="tm-row-icon">
              <TaskCategoryIcon category={task.category} />
            </span>
            <div className="tm-row-heading">
              <div className="tm-row-name">{task.name}</div>
              <div className="tm-row-meta">
                <span>{categoryLabel(task.category)}</span>
                {task.engine && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>{task.engine}</span>
                  </>
                )}
                {isRendering && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span>Pause only</span>
                  </>
                )}
              </div>
            </div>
          </div>

          <span className={`tm-status ${meta.cls} hud-mono`}>
            {task.status === 'completed' ? (
              <CheckCircle2 size={11} aria-hidden="true" />
            ) : task.status === 'cancelled' ? (
              <Ban size={11} aria-hidden="true" />
            ) : task.status === 'paused' ? (
              <Pause size={11} aria-hidden="true" />
            ) : (
              <Activity size={11} aria-hidden="true" />
            )}
            <span>{meta.label}</span>
          </span>
        </div>

        <div className="tm-row-detail hud-mono">{task.detail}</div>

        {pct !== null && active && (
          <div className="tm-progress-wrap">
            <div
              className="tm-progress-track"
              role="progressbar"
              aria-valuenow={pct}
              aria-valuemin={0}
              aria-valuemax={100}
              aria-label={`${task.name} progress`}
            >
              <div
                className={`tm-progress-fill ${meta.cls}`}
                style={{ width: `${Math.max(2, pct)}%` }}
              />
            </div>
            <div className="tm-progress-stats hud-mono">
              <span>{pct}%</span>
              <span className="tm-eta" data-testid={`tm-eta-${task.id}`}>
                <Clock size={10} aria-hidden="true" />
                <span>{etaText}</span>
              </span>
            </div>
          </div>
        )}

        <div className="tm-row-footer">
          <div className="tm-foot-info hud-mono">
            {task.status === 'standby' ? (
              <span>Auto-resumes when workspace active</span>
            ) : pct === null && active ? (
              <span data-testid={`tm-eta-${task.id}`}>{etaText}</span>
            ) : !active ? (
              <span>Duration: {formatElapsedMs(task.activeElapsedMs)}</span>
            ) : (
              <span>Elapsed: {formatElapsedMs(task.activeElapsedMs)}</span>
            )}
          </div>

          {active && (
            <div className="tm-actions">
              {task.canPause && task.status === 'running' && (
                <button
                  type="button"
                  className="tm-action-btn"
                  data-testid={`tm-pause-${task.id}`}
                  aria-label={`Pause ${task.name}`}
                  onClick={() => taskManager.pauseTask(task.id)}
                >
                  <Pause size={11} aria-hidden="true" />
                  <span>Pause</span>
                </button>
              )}
              {task.canPause && task.status === 'paused' && (
                <button
                  type="button"
                  className="tm-action-btn is-primary"
                  data-testid={`tm-resume-${task.id}`}
                  aria-label={`Resume ${task.name}`}
                  onClick={() => taskManager.resumeTask(task.id)}
                >
                  <Play size={11} aria-hidden="true" />
                  <span>Resume</span>
                </button>
              )}
              {/* Strict rule: Rendering tasks are NEVER cancellable */}
              {task.canCancel &&
                !isRendering &&
                (task.status === 'running' || task.status === 'paused') && (
                  <button
                    type="button"
                    className="tm-action-btn is-danger"
                    data-testid={`tm-cancel-${task.id}`}
                    aria-label={`Cancel ${task.name}`}
                    onClick={() => taskManager.cancelTask(task.id)}
                  >
                    <X size={11} aria-hidden="true" />
                    <span>Cancel</span>
                  </button>
                )}
            </div>
          )}
        </div>
      </div>
    );
  };

  return (
    <aside
      className={`tm-drawer${isDragging ? ' is-dragging' : ''}`}
      role="region"
      aria-label="SimuView Task Manager"
      data-testid="task-manager-panel"
      style={
        dragOffset.x !== 0 || dragOffset.y !== 0
          ? { transform: `translate3d(${dragOffset.x}px, ${dragOffset.y}px, 0)` }
          : undefined
      }
    >
      <div
        className="tm-header"
        onPointerDown={handleHeaderPointerDown}
        title="Drag to reposition Task Manager"
      >
        <div className="tm-title-group">
          <Activity size={14} strokeWidth={2.1} aria-hidden="true" />
          <div>
            <h2 className="tm-title">Task Manager</h2>
            <div className="tm-subtitle hud-mono">
              {runningCount} running · {pausedCount} paused
            </div>
          </div>
        </div>
        <div className="tm-header-actions">
          {runningCount > 0 ? (
            <button
              type="button"
              className="tm-hdr-btn"
              data-testid="tm-pause-all"
              onClick={() => taskManager.pauseAllRunning()}
              title="Pause all running simulations and rendering loops"
            >
              <Pause size={11} aria-hidden="true" />
              <span>Pause All</span>
            </button>
          ) : pausedCount > 0 ? (
            <button
              type="button"
              className="tm-hdr-btn is-primary"
              data-testid="tm-resume-all"
              onClick={() => taskManager.resumeAllPaused()}
              title="Resume all paused tasks"
            >
              <Play size={11} aria-hidden="true" />
              <span>Resume All</span>
            </button>
          ) : null}
          <button
            type="button"
            className="tm-close-btn"
            aria-label="Close Task Manager"
            onClick={onClose}
          >
            <X size={14} aria-hidden="true" />
          </button>
        </div>
      </div>

      <div className="tm-filter-bar" role="tablist" aria-label="Filter tasks by type">
        {(
          [
            ['all', 'All'],
            ['simulation', 'Simulations'],
            ['rendering', 'Rendering'],
          ] as [TaskFilter, string][]
        ).map(([key, label]) => (
          <button
            key={key}
            type="button"
            role="tab"
            aria-selected={filter === key}
            className={`tm-filter-tab${filter === key ? ' is-active' : ''}`}
            onClick={() => setFilter(key)}
          >
            {label}
          </button>
        ))}
      </div>

      <div className="tm-body">
        <section className="tm-section">
          <div className="tm-section-head">
            <span>Active &amp; Background</span>
            <span className="hud-mono">{activeTasks.length}</span>
          </div>
          {activeTasks.length === 0 ? (
            <div className="tm-empty">No active tasks in this category.</div>
          ) : (
            <div className="tm-list">{activeTasks.map(renderTaskRow)}</div>
          )}
        </section>

        {finishedTasks.length > 0 && (
          <section className="tm-section tm-section-history">
            <div className="tm-section-head">
              <span>Recent Activity</span>
              <button
                type="button"
                className="tm-clear-btn"
                data-testid="tm-clear-done"
                onClick={() => taskManager.clearFinished()}
                disabled={finishedCount === 0}
              >
                <Trash2 size={10} aria-hidden="true" />
                <span>Clear</span>
              </button>
            </div>
            <div className="tm-list">{finishedTasks.map(renderTaskRow)}</div>
          </section>
        )}
      </div>
    </aside>
  );
}

export default TaskManagerPanel;
