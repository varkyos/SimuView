/**
 * Centralized Runtime Task Manager & ETA Estimator for SimuView.
 *
 * Tracks real active workloads across the application:
 *  - Rendering tasks (3D Optical Bench WebGL, Far-Field Live Monitor):
 *      Strictly pause/resume ONLY (canCancel = false).
 *  - Simulation tasks (Two-Tier Co-Simulation "Sim All", 3D WebGPU / 2D CPU FDTD):
 *      Full pause/resume + cancel + live progress & smoothed ETA remaining.
 *  - Sweep / Animation tasks (PIC-OPA Auto-Scan, Far-Field Sweep Preview):
 *      Pause/resume + cancel.
 *  - Completed burst solves (2D FDE, 2.5D BPM, Circuit S-Matrix):
 *      Logged in recent activity with actual wall-clock duration.
 *
 * Pure TypeScript (zero React/DOM dependencies) so all state transitions,
 * pause/cancel guards, and ETA calculations are unit-testable in Node.
 */

export type TaskCategory = 'rendering' | 'simulation' | 'sweep' | 'export';

export type TaskStatus =
  | 'running'
  | 'paused'
  | 'standby'
  | 'completed'
  | 'cancelled'
  | 'error';

export interface TaskControlHandlers {
  onPause?: () => void;
  onResume?: () => void;
  onCancel?: () => void;
}

export interface ManagedTask {
  id: string;
  name: string;
  category: TaskCategory;
  status: TaskStatus;
  /** Human-readable detail line (e.g., "Step 420 / 1,200 · C-Band 21-λ", "60 fps · 3.8 ms") */
  detail: string;
  /** Optional subtitle / engine tag (e.g., "WebGPU 3D", "CPU 2D Fallback", "WebGL Three.js") */
  engine?: string;
  /** Whether the user can pause & resume this task */
  canPause: boolean;
  /** Whether the user can cancel this task (ALWAYS false for rendering tasks) */
  canCancel: boolean;
  /** Fractional progress in [0, 1], or null for continuous tasks like rendering / loops */
  progress: number | null;
  /** Completed work units (e.g., FDTD steps or Co-Sim stages) */
  unitsDone: number;
  /** Total target work units (0 or undefined for continuous tasks) */
  unitsTotal: number;
  /** Label for work units (e.g., "steps", "stages", "frames") */
  unitLabel?: string;
  /** Prior total-duration estimate in ms before throughput samples arrive */
  initialEstimateMs?: number;
  /** Smoothed throughput in units/second (EMA) */
  emaUnitsPerSec: number | null;
  /** Last computed estimated time remaining in ms (null for continuous/finished tasks) */
  etaMs: number | null;
  /** Active elapsed duration in ms (excludes paused intervals) */
  activeElapsedMs: number;
  /** Internal clock bookkeeping (ms timestamps from performance.now / Date.now) */
  startedAtMs: number;
  lastUpdateMs: number;
  pausedAtMs: number | null;
  accumulatedPausedMs: number;
  finishedAtMs: number | null;
  /** Wall-clock completion timestamp for sorting history */
  updatedAtWallMs: number;
}

export interface UpsertTaskInput {
  id: string;
  name: string;
  category: TaskCategory;
  status: TaskStatus;
  detail: string;
  engine?: string;
  canPause?: boolean;
  canCancel?: boolean;
  progress?: number | null;
  unitsDone?: number;
  unitsTotal?: number;
  unitLabel?: string;
  initialEstimateMs?: number;
  /** Optional explicit ETA override in ms when caller has a tighter domain estimate */
  explicitEtaMs?: number | null;
  /** Reset start clock & EMA (e.g., starting a brand-new simulation run with the same ID) */
  resetClock?: boolean;
  handlers?: TaskControlHandlers;
}

function defaultNowMs(): number {
  return typeof performance !== 'undefined' ? performance.now() : Date.now();
}

/**
 * Pure ETA calculation for finite simulations/exports.
 * Blends an optional initial duration prior with real observed EMA throughput
 * so estimates are useful immediately at 0% and tighten accurately as progress advances.
 */
export function computeTaskEtaMs(params: {
  unitsDone: number;
  unitsTotal: number;
  activeElapsedMs: number;
  emaUnitsPerSec: number | null;
  initialEstimateMs?: number;
}): number | null {
  const { unitsDone, unitsTotal, activeElapsedMs, emaUnitsPerSec, initialEstimateMs } = params;
  if (!Number.isFinite(unitsTotal) || unitsTotal <= 0) return null;
  const remainingUnits = Math.max(0, unitsTotal - Math.max(0, unitsDone));
  if (remainingUnits <= 0) return 0;

  const progress = Math.max(0, Math.min(1, unitsDone / unitsTotal));

  // Throughput-based ETA from smoothed rate or overall average rate
  let measuredEtaMs: number | null = null;
  if (emaUnitsPerSec !== null && Number.isFinite(emaUnitsPerSec) && emaUnitsPerSec > 1e-6) {
    measuredEtaMs = (remainingUnits / emaUnitsPerSec) * 1000;
  } else if (unitsDone > 0 && activeElapsedMs > 15) {
    const avgUnitsPerMs = unitsDone / activeElapsedMs;
    if (avgUnitsPerMs > 1e-9) {
      measuredEtaMs = remainingUnits / avgUnitsPerMs;
    }
  }

  // Prior-based ETA when initialEstimateMs is known
  const priorEtaMs =
    initialEstimateMs !== undefined && Number.isFinite(initialEstimateMs) && initialEstimateMs > 0
      ? Math.max(0, initialEstimateMs * (1 - progress))
      : null;

  if (measuredEtaMs !== null && priorEtaMs !== null) {
    // Smoothly shift weight from prior (early) to measured (once >= 25% done or > 250ms elapsed)
    const measuredWeight = Math.min(1, Math.max(progress * 3.0, activeElapsedMs / 600));
    return Math.max(0, measuredEtaMs * measuredWeight + priorEtaMs * (1 - measuredWeight));
  }
  if (measuredEtaMs !== null) return Math.max(0, measuredEtaMs);
  if (priorEtaMs !== null) return Math.max(0, priorEtaMs);
  return null;
}

/**
 * Human-readable tabular formatting for Estimated Time Left.
 */
export function formatEta(etaMs: number | null, status: TaskStatus): string {
  if (status === 'completed') return 'Done';
  if (status === 'cancelled') return 'Cancelled';
  if (status === 'error') return 'Error';
  if (status === 'standby') return 'Standby';
  if (etaMs === null || !Number.isFinite(etaMs)) {
    return status === 'paused' ? 'Paused' : 'Continuous';
  }
  const prefix = status === 'paused' ? 'Paused · ' : '';
  if (etaMs <= 0) return `${prefix}Finishing…`;
  if (etaMs < 1000) return `${prefix}< 1 s left`;
  const totalSec = etaMs / 1000;
  if (totalSec < 60) {
    return `${prefix}~${totalSec < 10 ? totalSec.toFixed(1) : Math.round(totalSec)} s left`;
  }
  const mins = Math.floor(totalSec / 60);
  const secs = Math.round(totalSec % 60);
  if (mins < 60) {
    return `${prefix}~${mins}m ${String(secs).padStart(2, '0')}s left`;
  }
  const hrs = Math.floor(mins / 60);
  const remMins = mins % 60;
  return `${prefix}~${hrs}h ${String(remMins).padStart(2, '0')}m left`;
}

/**
 * Compact elapsed duration formatter (e.g., "42 ms", "3.4 s", "1m 12s").
 */
export function formatElapsedMs(ms: number): string {
  if (!Number.isFinite(ms) || ms <= 0) return '0 ms';
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec < 10 ? sec.toFixed(1) : Math.round(sec)} s`;
  const mins = Math.floor(sec / 60);
  const remSec = Math.round(sec % 60);
  return `${mins}m ${String(remSec).padStart(2, '0')}s`;
}

export function isTaskActive(status: TaskStatus): boolean {
  return status === 'running' || status === 'paused' || status === 'standby';
}

export class TaskManagerStore {
  private tasks = new Map<string, ManagedTask>();
  private handlers = new Map<string, TaskControlHandlers>();
  private listeners = new Set<() => void>();
  private snapshotCache: ManagedTask[] = [];
  private nowFn: () => number;

  constructor(nowFn: () => number = defaultNowMs) {
    this.nowFn = nowFn;
  }

  public subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  public getSnapshot = (): ManagedTask[] => {
    return this.snapshotCache;
  };

  public getTask(id: string): ManagedTask | undefined {
    return this.tasks.get(id);
  }

  private emit(): void {
    const orderRank = (t: ManagedTask): number => {
      if (t.status === 'running') return 0;
      if (t.status === 'paused') return 1;
      if (t.status === 'standby') return 2;
      return 3;
    };
    const catRank = (c: TaskCategory): number => {
      if (c === 'simulation') return 0;
      if (c === 'sweep' || c === 'export') return 1;
      return 2;
    };
    this.snapshotCache = Array.from(this.tasks.values()).sort((a, b) => {
      const ra = orderRank(a);
      const rb = orderRank(b);
      if (ra !== rb) return ra - rb;
      if (ra < 3) {
        const ca = catRank(a.category);
        const cb = catRank(b.category);
        if (ca !== cb) return ca - cb;
        return a.name.localeCompare(b.name);
      }
      return b.updatedAtWallMs - a.updatedAtWallMs;
    });
    for (const l of this.listeners) {
      l();
    }
  }

  public upsertTask(input: UpsertTaskInput): ManagedTask {
    const now = this.nowFn();
    const prev = input.resetClock ? undefined : this.tasks.get(input.id);

    // Enforce the core rule: rendering tasks can NEVER be cancelled, only paused/resumed.
    const canCancel = input.category === 'rendering' ? false : (input.canCancel ?? true);
    const canPause = input.canPause ?? true;

    let startedAtMs = prev ? prev.startedAtMs : now;
    let pausedAtMs = prev ? prev.pausedAtMs : null;
    let accumulatedPausedMs = prev ? prev.accumulatedPausedMs : 0;
    let finishedAtMs = prev ? prev.finishedAtMs : null;

    if (prev) {
      const wasTerminal = !isTaskActive(prev.status);
      if (wasTerminal && input.status === 'running') {
        startedAtMs = now;
        pausedAtMs = null;
        accumulatedPausedMs = 0;
        finishedAtMs = null;
      } else {
        if (input.status === 'paused' && prev.status !== 'paused') {
          pausedAtMs = now;
        } else if (input.status === 'running' && prev.status === 'paused' && prev.pausedAtMs !== null) {
          accumulatedPausedMs += Math.max(0, now - prev.pausedAtMs);
          pausedAtMs = null;
        } else if (input.status === 'standby' && prev.status !== 'standby') {
          if (pausedAtMs === null) pausedAtMs = now;
        } else if (input.status === 'running' && prev.status === 'standby' && prev.pausedAtMs !== null) {
          accumulatedPausedMs += Math.max(0, now - prev.pausedAtMs);
          pausedAtMs = null;
        }
      }
    } else if (input.status === 'paused' || input.status === 'standby') {
      pausedAtMs = now;
    }

    const isTerminalNow =
      input.status === 'completed' || input.status === 'cancelled' || input.status === 'error';
    if (isTerminalNow && finishedAtMs === null) {
      if (pausedAtMs !== null) {
        accumulatedPausedMs += Math.max(0, now - pausedAtMs);
        pausedAtMs = null;
      }
      finishedAtMs = now;
    } else if (!isTerminalNow) {
      finishedAtMs = null;
    }

    const effectiveEndMs = finishedAtMs ?? pausedAtMs ?? now;
    const activeElapsedMs = Math.max(0, effectiveEndMs - startedAtMs - accumulatedPausedMs);

    const unitsTotal = input.unitsTotal ?? prev?.unitsTotal ?? 0;
    const unitsDone =
      input.unitsDone !== undefined
        ? input.unitsDone
        : prev && !input.resetClock
          ? prev.unitsDone
          : 0;

    let progress: number | null;
    if (input.progress !== undefined) {
      progress = input.progress === null ? null : Math.max(0, Math.min(1, input.progress));
    } else if (unitsTotal > 0) {
      progress = Math.max(0, Math.min(1, unitsDone / unitsTotal));
    } else {
      progress = null;
    }

    // Update smoothed EMA throughput (units/sec) when actively advancing
    let emaUnitsPerSec = prev && !input.resetClock ? prev.emaUnitsPerSec : null;
    if (
      prev &&
      !input.resetClock &&
      input.status === 'running' &&
      prev.status === 'running' &&
      unitsTotal > 0
    ) {
      const dUnits = unitsDone - prev.unitsDone;
      const dMs = now - prev.lastUpdateMs;
      if (dUnits > 0 && dMs >= 16) {
        const instRate = (dUnits / dMs) * 1000;
        emaUnitsPerSec =
          emaUnitsPerSec === null ? instRate : emaUnitsPerSec * 0.65 + instRate * 0.35;
      }
    }

    let etaMs: number | null = null;
    if (isTerminalNow || input.status === 'standby') {
      etaMs = null;
    } else if (input.explicitEtaMs !== undefined) {
      etaMs = input.explicitEtaMs;
    } else if (input.status === 'paused' && prev?.etaMs !== null && prev?.etaMs !== undefined) {
      // Preserve last remaining estimate while paused so ETA doesn't drift
      etaMs = prev.etaMs;
    } else if (unitsTotal > 0) {
      etaMs = computeTaskEtaMs({
        unitsDone,
        unitsTotal,
        activeElapsedMs,
        emaUnitsPerSec,
        initialEstimateMs: input.initialEstimateMs ?? prev?.initialEstimateMs,
      });
    }

    const task: ManagedTask = {
      id: input.id,
      name: input.name,
      category: input.category,
      status: input.status,
      detail: input.detail,
      engine: input.engine ?? prev?.engine,
      canPause,
      canCancel,
      progress,
      unitsDone,
      unitsTotal,
      unitLabel: input.unitLabel ?? prev?.unitLabel,
      initialEstimateMs: input.initialEstimateMs ?? prev?.initialEstimateMs,
      emaUnitsPerSec,
      etaMs,
      activeElapsedMs,
      startedAtMs,
      lastUpdateMs: now,
      pausedAtMs,
      accumulatedPausedMs,
      finishedAtMs,
      updatedAtWallMs: Date.now(),
    };

    this.tasks.set(input.id, task);
    if (input.handlers) {
      this.handlers.set(input.id, {
        ...(this.handlers.get(input.id) ?? {}),
        ...input.handlers,
      });
    }

    // Keep finished history bounded (max 12 recent completed/cancelled items)
    this.pruneFinishedHistory(12);
    this.emit();
    return task;
  }

  /**
   * Logs a quick burst computation (e.g., 2D FDE, 2.5D BPM, Circuit S-Matrix) in Recent Activity.
   */
  public recordCompletedBurst(params: {
    id: string;
    name: string;
    detail: string;
    engine?: string;
    elapsedMs: number;
    category?: TaskCategory;
  }): ManagedTask {
    const now = this.nowFn();
    const task: ManagedTask = {
      id: params.id,
      name: params.name,
      category: params.category ?? 'simulation',
      status: 'completed',
      detail: params.detail,
      engine: params.engine,
      canPause: false,
      canCancel: false,
      progress: 1,
      unitsDone: 1,
      unitsTotal: 1,
      emaUnitsPerSec: null,
      etaMs: null,
      activeElapsedMs: Math.max(0, params.elapsedMs),
      startedAtMs: Math.max(0, now - params.elapsedMs),
      lastUpdateMs: now,
      pausedAtMs: null,
      accumulatedPausedMs: 0,
      finishedAtMs: now,
      updatedAtWallMs: Date.now(),
    };
    this.tasks.set(task.id, task);
    this.pruneFinishedHistory(12);
    this.emit();
    return task;
  }

  public removeTask(id: string): void {
    if (!this.tasks.has(id)) return;
    this.tasks.delete(id);
    this.handlers.delete(id);
    this.emit();
  }

  public pauseTask(id: string): boolean {
    const t = this.tasks.get(id);
    if (!t || !t.canPause || t.status !== 'running') return false;
    const h = this.handlers.get(id);
    this.upsertTask({
      ...t,
      status: 'paused',
    });
    h?.onPause?.();
    return true;
  }

  public resumeTask(id: string): boolean {
    const t = this.tasks.get(id);
    if (!t || !t.canPause || t.status !== 'paused') return false;
    const h = this.handlers.get(id);
    this.upsertTask({
      ...t,
      status: 'running',
    });
    h?.onResume?.();
    return true;
  }

  public cancelTask(id: string): boolean {
    const t = this.tasks.get(id);
    if (!t) return false;
    // Hard safety guard: rendering tasks can NEVER be cancelled
    if (!t.canCancel || t.category === 'rendering') return false;
    if (t.status !== 'running' && t.status !== 'paused') return false;
    const h = this.handlers.get(id);
    this.upsertTask({
      ...t,
      status: 'cancelled',
      detail: `${t.detail} · Cancelled by user`,
    });
    h?.onCancel?.();
    return true;
  }

  public pauseAllRunning(): number {
    let count = 0;
    for (const t of Array.from(this.tasks.values())) {
      if (t.status === 'running' && t.canPause) {
        if (this.pauseTask(t.id)) count += 1;
      }
    }
    return count;
  }

  public resumeAllPaused(): number {
    let count = 0;
    for (const t of Array.from(this.tasks.values())) {
      if (t.status === 'paused' && t.canPause) {
        if (this.resumeTask(t.id)) count += 1;
      }
    }
    return count;
  }

  public clearFinished(): number {
    let removed = 0;
    for (const [id, t] of Array.from(this.tasks.entries())) {
      if (!isTaskActive(t.status)) {
        this.tasks.delete(id);
        this.handlers.delete(id);
        removed += 1;
      }
    }
    if (removed > 0) this.emit();
    return removed;
  }

  private pruneFinishedHistory(maxFinished: number): void {
    const finished = Array.from(this.tasks.values())
      .filter((t) => !isTaskActive(t.status))
      .sort((a, b) => b.updatedAtWallMs - a.updatedAtWallMs);
    for (let i = maxFinished; i < finished.length; i += 1) {
      this.tasks.delete(finished[i].id);
      this.handlers.delete(finished[i].id);
    }
  }
}

export const taskManager = new TaskManagerStore();
