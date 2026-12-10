/**
 * Unified Compact Model Registry — Single Source of Truth for Tier-1 Cached Models
 * and Imported External (Lumerical / Tidy3D / Touchstone) Models.
 *
 * Resolution hierarchy for any circuit node:
 *   1. Pinned External Model (`nodeBindings[nodeId]`) — e.g. user-imported Lumerical 3D FDTD .dat
 *   2. Fresh Tier-1 Maxwell Co-Sim Cache (`compiledByHash[geometryHash]`) — from SimuView FDE/BPM/FDTD Worker
 *   3. Stale Tier-1 Cache (`lastCompiledByNode[nodeId]`) — flagged as stale until re-simmed
 *   4. Analytic Compact Model — zero-latency fallback inside `circuitSolver.ts`
 *
 * Persists user-imported external models and bindings to `localStorage` so Lumerical/Tidy3D
 * libraries survive page reloads.
 */
import type {
  CanonicalCompactModel,
  NodePhysicsBacking,
  TflnBindingRole,
} from './compactModel';

const STORAGE_KEY_MODELS = 'simuview.externalCompactModels.v1';
const STORAGE_KEY_NODE_BINDINGS = 'simuview.nodeModelBindings.v1';
const STORAGE_KEY_TFLN_BINDINGS = 'simuview.tflnRoleBindings.v1';
const STORAGE_KEY_TRANSITION_BINDINGS = 'simuview.transitionModelBindings.v1';

export type TransitionEnd = 'start' | 'end';

/** User-imported external models (Lumerical, Tidy3D, Touchstone, CSV, Physics Lab). */
const externalModels = new Map<string, CanonicalCompactModel>();
/** Tier-1 Maxwell compiled models keyed by deterministic geometryHash. */
const compiledByHash = new Map<string, CanonicalCompactModel>();
/** Last compiled model associated with each nodeId (for stale detection). */
const lastCompiledByNode = new Map<string, { geometryHash: string; modelId: string }>();
/** Explicit user binding: circuit nodeId -> external/compiled modelId. */
const nodeBindings = new Map<string, string>();
/** Explicit global TFLN 4x4 OPA role binding: role -> modelId. */
const tflnRoleBindings = new Map<Exclude<TflnBindingRole, 'none'>, string>();
/** Explicit user binding: connection endpoint `${connectionId}:${end}` -> modelId. */
const transitionBindings = new Map<string, string>();

const listeners = new Set<() => void>();
let registryVersion = 0;

function notify(): void {
  registryVersion += 1;
  for (const cb of listeners) cb();
}

function persistExternalState(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    const modelsArr = Array.from(externalModels.values());
    window.localStorage.setItem(STORAGE_KEY_MODELS, JSON.stringify(modelsArr));
    window.localStorage.setItem(
      STORAGE_KEY_NODE_BINDINGS,
      JSON.stringify(Object.fromEntries(nodeBindings.entries())),
    );
    window.localStorage.setItem(
      STORAGE_KEY_TFLN_BINDINGS,
      JSON.stringify(Object.fromEntries(tflnRoleBindings.entries())),
    );
    window.localStorage.setItem(
      STORAGE_KEY_TRANSITION_BINDINGS,
      JSON.stringify(Object.fromEntries(transitionBindings.entries())),
    );
  } catch {
    // Ignore storage quota errors cleanly
  }
}

function hydrateExternalState(): void {
  if (typeof window === 'undefined' || !window.localStorage) return;
  try {
    const rawModels = window.localStorage.getItem(STORAGE_KEY_MODELS);
    if (rawModels) {
      const arr = JSON.parse(rawModels) as CanonicalCompactModel[];
      if (Array.isArray(arr)) {
        for (const m of arr) {
          if (m && typeof m.id === 'string' && typeof m.kind === 'string') {
            externalModels.set(m.id, m);
          }
        }
      }
    }
    const rawNodeBind = window.localStorage.getItem(STORAGE_KEY_NODE_BINDINGS);
    if (rawNodeBind) {
      const obj = JSON.parse(rawNodeBind) as Record<string, string>;
      for (const [k, v] of Object.entries(obj)) {
        if (externalModels.has(v)) nodeBindings.set(k, v);
      }
    }
    const rawTflnBind = window.localStorage.getItem(STORAGE_KEY_TFLN_BINDINGS);
    if (rawTflnBind) {
      const obj = JSON.parse(rawTflnBind) as Record<string, string>;
      for (const [k, v] of Object.entries(obj)) {
        if (externalModels.has(v)) {
          tflnRoleBindings.set(k as Exclude<TflnBindingRole, 'none'>, v);
        }
      }
    }
    const rawTransBind = window.localStorage.getItem(STORAGE_KEY_TRANSITION_BINDINGS);
    if (rawTransBind) {
      const obj = JSON.parse(rawTransBind) as Record<string, string>;
      for (const [k, v] of Object.entries(obj)) {
        if (externalModels.has(v)) {
          transitionBindings.set(k, v);
        }
      }
    }
  } catch {
    // Ignore corrupt localStorage entries
  }
}

hydrateExternalState();

export function getCompactRegistryVersion(): number {
  return registryVersion;
}

export function subscribeCompactModelRegistry(cb: () => void): () => void {
  listeners.add(cb);
  return () => {
    listeners.delete(cb);
  };
}

// ── External Models (Lumerical / Tidy3D / Touchstone) ─────────────────────────

export function registerExternalCompactModel(model: CanonicalCompactModel): void {
  externalModels.set(model.id, model);
  persistExternalState();
  notify();
}

export function deleteExternalCompactModel(modelId: string): void {
  externalModels.delete(modelId);
  for (const [nodeId, boundId] of nodeBindings.entries()) {
    if (boundId === modelId) nodeBindings.delete(nodeId);
  }
  for (const [role, boundId] of tflnRoleBindings.entries()) {
    if (boundId === modelId) tflnRoleBindings.delete(role);
  }
  for (const [key, boundId] of transitionBindings.entries()) {
    if (boundId === modelId) transitionBindings.delete(key);
  }
  persistExternalState();
  notify();
}

export function listExternalCompactModels(): CanonicalCompactModel[] {
  return Array.from(externalModels.values()).sort((a, b) => b.createdAt - a.createdAt);
}

/**
 * Unified list of all available compact models: registered external/lab-saved models
 * plus deduplicated Tier-1 Maxwell compiled models, newest first.
 */
export function listAllCompactModels(): CanonicalCompactModel[] {
  const byId = new Map<string, CanonicalCompactModel>();
  for (const m of compiledByHash.values()) {
    byId.set(m.id, m);
  }
  for (const m of externalModels.values()) {
    byId.set(m.id, m);
  }
  return Array.from(byId.values()).sort((a, b) => b.createdAt - a.createdAt);
}

export function getCompactModelById(id: string): CanonicalCompactModel | undefined {
  const ext = externalModels.get(id);
  if (ext) return ext;
  for (const m of compiledByHash.values()) {
    if (m.id === id) return m;
  }
  return undefined;
}

// ── Tier-1 Maxwell Compiled Cache ─────────────────────────────────────────────

export function storeCompiledCompactModel(
  geometryHash: string,
  model: CanonicalCompactModel,
  associatedNodeIds: string[] = [],
): void {
  compiledByHash.set(geometryHash, { ...model, geometryHash });
  for (const nodeId of associatedNodeIds) {
    lastCompiledByNode.set(nodeId, { geometryHash, modelId: model.id });
  }
  notify();
}

export function getCompiledCompactModelByHash(
  geometryHash: string,
): CanonicalCompactModel | undefined {
  return compiledByHash.get(geometryHash);
}

export function listCompiledCompactModels(): CanonicalCompactModel[] {
  return Array.from(compiledByHash.values()).sort((a, b) => b.createdAt - a.createdAt);
}

export function clearCompiledCompactCache(): void {
  compiledByHash.clear();
  lastCompiledByNode.clear();
  notify();
}

// ── Bindings ──────────────────────────────────────────────────────────────────

export function bindCompactModelToNode(nodeId: string, modelId: string | null): void {
  if (!modelId) {
    nodeBindings.delete(nodeId);
  } else {
    nodeBindings.set(nodeId, modelId);
  }
  persistExternalState();
  notify();
}

export function getNodeBoundModelId(nodeId: string): string | undefined {
  return nodeBindings.get(nodeId);
}

export function bindCompactModelToTflnRole(
  role: Exclude<TflnBindingRole, 'none'>,
  modelId: string | null,
): void {
  if (!modelId) {
    tflnRoleBindings.delete(role);
  } else {
    tflnRoleBindings.set(role, modelId);
  }
  persistExternalState();
  notify();
}

export function getTflnRoleBoundModel(
  role: Exclude<TflnBindingRole, 'none'>,
): CanonicalCompactModel | undefined {
  const id = tflnRoleBindings.get(role);
  return id ? getCompactModelById(id) : undefined;
}

export function getAllTflnRoleBindings(): Record<string, string> {
  return Object.fromEntries(tflnRoleBindings.entries());
}

// ── Connection / Interface Transition Bindings (e.g. Fiber -> Chip Coupling) ──

function transitionBindingKey(connectionId: string, end: TransitionEnd): string {
  return `${connectionId}:${end}`;
}

export function bindCompactModelToTransition(
  connectionId: string,
  end: TransitionEnd,
  modelId: string,
): void {
  const key = transitionBindingKey(connectionId, end);
  if (!modelId) {
    transitionBindings.delete(key);
  } else {
    transitionBindings.set(key, modelId);
  }
  persistExternalState();
  notify();
}

export function unbindCompactModelFromTransition(
  connectionId: string,
  end: TransitionEnd,
): void {
  const key = transitionBindingKey(connectionId, end);
  if (transitionBindings.delete(key)) {
    persistExternalState();
    notify();
  }
}

export function getTransitionBoundModelId(
  connectionId: string,
  end: TransitionEnd,
): string | null {
  return transitionBindings.get(transitionBindingKey(connectionId, end)) ?? null;
}

export function resolveTransitionCompactModel(
  connectionId: string,
  end: TransitionEnd,
): CanonicalCompactModel | null {
  const id = getTransitionBoundModelId(connectionId, end);
  if (!id) return null;
  return getCompactModelById(id) ?? null;
}

/**
 * Resolve the active compact model for a specific circuit node following strict priority:
 *   1. Explicit user binding (e.g. Lumerical / Tidy3D import) -> 'external-import'
 *   2. Exact geometry-hash Tier-1 Maxwell cache hit          -> 'maxwell-cached'
 *   3. Previous Tier-1 compile for this node (hash changed)  -> 'stale' (returns null so analytic or user re-sims)
 *   4. None                                                  -> 'analytic'
 */
export function resolveActiveNodeCompactModel(
  nodeId: string,
  geometryHash: string | null,
): {
  backing: NodePhysicsBacking;
  model: CanonicalCompactModel | null;
  label: string;
} {
  // 1. Pinned external model
  const boundId = nodeBindings.get(nodeId);
  if (boundId) {
    const ext = getCompactModelById(boundId);
    if (ext) {
      return {
        backing: 'external-import',
        model: ext,
        label: `${ext.source.toUpperCase()}: ${ext.name}`,
      };
    }
  }

  // 2. Fresh Tier-1 Maxwell cache hit
  if (geometryHash) {
    const cached = compiledByHash.get(geometryHash);
    if (cached) {
      return {
        backing: 'maxwell-cached',
        model: cached,
        label: `Maxwell (${cached.source.replace('simuview-', '').toUpperCase()})`,
      };
    }
  }

  // 3. Previously compiled, now stale because geometry edited
  const prev = lastCompiledByNode.get(nodeId);
  if (prev && geometryHash && prev.geometryHash !== geometryHash) {
    return {
      backing: 'stale',
      model: null,
      label: 'Stale — Re-sim Needed',
    };
  }

  return {
    backing: 'analytic',
    model: null,
    label: 'Analytic',
  };
}
