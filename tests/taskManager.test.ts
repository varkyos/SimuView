import test from 'node:test';
import assert from 'node:assert/strict';
import {
  TaskManagerStore,
  computeTaskEtaMs,
  formatElapsedMs,
  formatEta,
} from '../src/utils/taskManager';

test('Rendering tasks enforce pause-only rule and refuse cancellation', () => {
  let clock = 1000;
  const store = new TaskManagerStore(() => clock);
  let pauseCalls = 0;
  let resumeCalls = 0;
  let cancelCalls = 0;

  const task = store.upsertTask({
    id: 'render-3d',
    name: '3D Optical Bench Renderer',
    category: 'rendering',
    status: 'running',
    detail: '60 fps · 3.8 ms',
    engine: 'WebGL',
    canPause: true,
    // Even if caller mistakenly passes canCancel: true, rendering MUST forbid cancel
    canCancel: true,
    handlers: {
      onPause: () => {
        pauseCalls += 1;
      },
      onResume: () => {
        resumeCalls += 1;
      },
      onCancel: () => {
        cancelCalls += 1;
      },
    },
  });

  assert.equal(task.canCancel, false);
  assert.equal(task.canPause, true);
  assert.equal(task.etaMs, null);

  // Attempting to cancel a rendering task must return false and not invoke onCancel
  assert.equal(store.cancelTask('render-3d'), false);
  assert.equal(cancelCalls, 0);
  assert.equal(store.getTask('render-3d')?.status, 'running');

  // Pausing and resuming rendering must succeed and fire callbacks
  clock += 500;
  assert.equal(store.pauseTask('render-3d'), true);
  assert.equal(pauseCalls, 1);
  assert.equal(store.getTask('render-3d')?.status, 'paused');

  clock += 2000;
  assert.equal(store.resumeTask('render-3d'), true);
  assert.equal(resumeCalls, 1);
  assert.equal(store.getTask('render-3d')?.status, 'running');
});

test('Simulation tasks compute smoothed ETA, freeze ETA while paused, and support cancel', () => {
  let clock = 10_000;
  const store = new TaskManagerStore(() => clock);
  let cancelled = false;

  store.upsertTask({
    id: 'fdtd-sim',
    name: 'Maxwell FDTD Solver',
    category: 'simulation',
    status: 'running',
    detail: 'Step 0 / 1000',
    unitsDone: 0,
    unitsTotal: 1000,
    unitLabel: 'steps',
    initialEstimateMs: 10_000,
    resetClock: true,
    handlers: {
      onCancel: () => {
        cancelled = true;
      },
    },
  });

  // At 0 steps with 10s initial prior, ETA should be ~10s
  const t0 = store.getTask('fdtd-sim')!;
  assert.ok(t0.etaMs !== null && Math.abs(t0.etaMs - 10_000) < 50);
  assert.equal(formatEta(t0.etaMs, t0.status), '~10 s left');

  // Advance 250 steps in 2000 ms (125 steps/s -> 750 remaining / 125 = 6000 ms)
  clock += 2000;
  store.upsertTask({
    id: 'fdtd-sim',
    name: 'Maxwell FDTD Solver',
    category: 'simulation',
    status: 'running',
    detail: 'Step 250 / 1000',
    unitsDone: 250,
    unitsTotal: 1000,
  });

  const t1 = store.getTask('fdtd-sim')!;
  assert.ok(t1.etaMs !== null && t1.etaMs >= 5500 && t1.etaMs <= 6500, `Unexpected ETA: ${t1.etaMs}`);

  // Pause for 5 full seconds — activeElapsedMs and ETA must NOT drift
  const etaBeforePause = t1.etaMs!;
  assert.equal(store.pauseTask('fdtd-sim'), true);
  clock += 5000;
  const pausedSnap = store.getTask('fdtd-sim')!;
  assert.equal(pausedSnap.status, 'paused');
  assert.equal(pausedSnap.etaMs, etaBeforePause);
  assert.ok(formatEta(pausedSnap.etaMs, pausedSnap.status).startsWith('Paused · ~'));

  // Resume and advance another 250 steps in 2000 ms
  assert.equal(store.resumeTask('fdtd-sim'), true);
  clock += 2000;
  store.upsertTask({
    id: 'fdtd-sim',
    name: 'Maxwell FDTD Solver',
    category: 'simulation',
    status: 'running',
    detail: 'Step 500 / 1000',
    unitsDone: 500,
    unitsTotal: 1000,
  });
  const t2 = store.getTask('fdtd-sim')!;
  assert.equal(t2.activeElapsedMs, 4000); // 5s paused time excluded!
  assert.ok(t2.etaMs !== null && t2.etaMs >= 3500 && t2.etaMs <= 4500);

  // Cancel simulation cleanly
  assert.equal(store.cancelTask('fdtd-sim'), true);
  assert.equal(cancelled, true);
  assert.equal(store.getTask('fdtd-sim')?.status, 'cancelled');
  assert.equal(store.getTask('fdtd-sim')?.etaMs, null);
});

test('pauseAllRunning, resumeAllPaused, and clearFinished manage mixed task sets cleanly', () => {
  let clock = 500;
  const store = new TaskManagerStore(() => clock);

  store.upsertTask({
    id: 'render-3d',
    name: '3D Optical Bench',
    category: 'rendering',
    status: 'running',
    detail: '60 fps',
  });
  store.upsertTask({
    id: 'cosim',
    name: 'Full Co-Simulation',
    category: 'simulation',
    status: 'running',
    detail: 'Stage 1 / 4',
    unitsDone: 1,
    unitsTotal: 4,
  });
  store.recordCompletedBurst({
    id: 'fde-1',
    name: '2D FDE Mode Solve',
    detail: 'n_eff = 1.6821',
    elapsedMs: 38,
  });

  assert.equal(store.pauseAllRunning(), 2);
  assert.equal(store.getTask('render-3d')?.status, 'paused');
  assert.equal(store.getTask('cosim')?.status, 'paused');
  assert.equal(store.getTask('fde-1')?.status, 'completed');

  assert.equal(store.resumeAllPaused(), 2);
  assert.equal(store.getTask('render-3d')?.status, 'running');
  assert.equal(store.getTask('cosim')?.status, 'running');

  assert.equal(store.clearFinished(), 1);
  assert.equal(store.getTask('fde-1'), undefined);
  assert.equal(store.getSnapshot().length, 2);
});

test('computeTaskEtaMs and format helpers handle edge cases cleanly', () => {
  assert.equal(
    computeTaskEtaMs({ unitsDone: 0, unitsTotal: 0, activeElapsedMs: 100, emaUnitsPerSec: null }),
    null,
  );
  assert.equal(
    computeTaskEtaMs({ unitsDone: 100, unitsTotal: 100, activeElapsedMs: 500, emaUnitsPerSec: 200 }),
    0,
  );
  assert.equal(formatEta(null, 'running'), 'Continuous');
  assert.equal(formatEta(450, 'running'), '< 1 s left');
  assert.equal(formatEta(4200, 'running'), '~4.2 s left');
  assert.equal(formatEta(74_000, 'running'), '~1m 14s left');
  assert.equal(formatElapsedMs(48), '48 ms');
  assert.equal(formatElapsedMs(3450), '3.5 s');
  assert.equal(formatElapsedMs(82_000), '1m 22s');
});
