import { getCatalogItem, STANDARD_OPTICAL_AXIS_MM } from '../catalog';
import { createFiberLinkConfig, type PhysicsMode } from '../physics/primitives';
import { createDefaultTransitionForConnection } from '../physics/transitions';
import {
  CIRCUIT_SCHEMA_VERSION,
  CONNECTION_MEDIUMS,
  type CircuitConnection,
  type CircuitNode,
  type ConnectionMedium,
  type SimuViewCircuit,
} from './circuitSchema';

export const CIRCUIT_STORAGE_KEY = 'simuview.circuit.v2';
const LEGACY_CIRCUIT_STORAGE_KEY = 'simuview.circuit.v1';

export type CircuitValidationResult =
  | { ok: true; circuit: SimuViewCircuit }
  | { ok: false; error: string };

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isConnectionMedium(value: unknown): value is ConnectionMedium {
  return (
    typeof value === 'string' &&
    (CONNECTION_MEDIUMS as readonly string[]).includes(value)
  );
}

/**
 * Serialize a `SimuViewCircuit` to formatted JSON for saving, sharing, or clipboard export.
 */
export function serializeCircuit(circuit: SimuViewCircuit): string {
  return JSON.stringify(circuit, null, 2);
}

/**
 * Parse and strictly validate a SimuView circuit JSON string against the v1.0 schema
 * and the Thorlabs hardware catalog registry.
 */
export function parseAndValidateCircuit(jsonText: string): CircuitValidationResult {
  if (typeof jsonText !== 'string' || jsonText.trim().length === 0) {
    return { ok: false, error: 'Circuit JSON input is empty.' };
  }

  let raw: unknown;
  try {
    raw = JSON.parse(jsonText);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    return { ok: false, error: `Invalid JSON syntax: ${message}` };
  }

  if (!isRecord(raw)) {
    return { ok: false, error: 'Circuit JSON root must be an object.' };
  }

  if (raw.schemaVersion !== CIRCUIT_SCHEMA_VERSION && raw.schemaVersion !== '1.0') {
    return {
      ok: false,
      error: `Unsupported schemaVersion "${String(raw.schemaVersion)}". Expected "${CIRCUIT_SCHEMA_VERSION}" or "1.0".`,
    };
  }
  const physicsMode: PhysicsMode =
    raw.physicsMode === 'ideal-lossless' ? 'ideal-lossless' : 'realistic';

  if (typeof raw.id !== 'string' || raw.id.trim().length === 0) {
    return { ok: false, error: 'Circuit "id" must be a non-empty string.' };
  }

  if (typeof raw.name !== 'string' || raw.name.trim().length === 0) {
    return { ok: false, error: 'Circuit "name" must be a non-empty string.' };
  }

  const description =
    typeof raw.description === 'string' ? raw.description : '';

  if (
    typeof raw.breadboardPart !== 'string' ||
    raw.breadboardPart.trim().length === 0
  ) {
    return {
      ok: false,
      error: 'Circuit "breadboardPart" must be a valid Thorlabs breadboard part number.',
    };
  }

  const breadboardItem = getCatalogItem(raw.breadboardPart);
  if (!breadboardItem || breadboardItem.category !== 'breadboards') {
    return {
      ok: false,
      error: `Unknown breadboardPart "${raw.breadboardPart}". Expected a breadboard from the Thorlabs catalog (e.g. MB1224, MB1824, MB2436).`,
    };
  }

  let opticalAxisHeightMm = STANDARD_OPTICAL_AXIS_MM;
  if (raw.opticalAxisHeightMm !== undefined) {
    if (
      typeof raw.opticalAxisHeightMm !== 'number' ||
      !Number.isFinite(raw.opticalAxisHeightMm) ||
      raw.opticalAxisHeightMm <= 0
    ) {
      return {
        ok: false,
        error: 'Circuit "opticalAxisHeightMm" must be a positive finite number.',
      };
    }
    opticalAxisHeightMm = raw.opticalAxisHeightMm;
  }

  if (!Array.isArray(raw.nodes)) {
    return { ok: false, error: 'Circuit "nodes" must be an array.' };
  }

  if (!Array.isArray(raw.connections)) {
    return { ok: false, error: 'Circuit "connections" must be an array.' };
  }

  const validatedNodes: CircuitNode[] = [];
  const nodeCatalogMap = new Map<string, ReturnType<typeof getCatalogItem>>();

  for (let i = 0; i < raw.nodes.length; i += 1) {
    const entry = raw.nodes[i];
    if (!isRecord(entry)) {
      return { ok: false, error: `Node at index ${i} must be an object.` };
    }

    if (typeof entry.id !== 'string' || entry.id.trim().length === 0) {
      return {
        ok: false,
        error: `Node at index ${i} is missing a non-empty string "id".`,
      };
    }

    if (nodeCatalogMap.has(entry.id)) {
      return {
        ok: false,
        error: `Duplicate node id "${entry.id}" found at index ${i}.`,
      };
    }

    if (
      typeof entry.partNumber !== 'string' ||
      entry.partNumber.trim().length === 0
    ) {
      return {
        ok: false,
        error: `Node "${entry.id}" is missing a valid "partNumber".`,
      };
    }

    const catalogItem = getCatalogItem(entry.partNumber);
    if (!catalogItem) {
      return {
        ok: false,
        error: `Node "${entry.id}" references unknown catalog partNumber "${entry.partNumber}".`,
      };
    }

    if (
      !isRecord(entry.positionMm) ||
      typeof entry.positionMm.x !== 'number' ||
      !Number.isFinite(entry.positionMm.x) ||
      typeof entry.positionMm.z !== 'number' ||
      !Number.isFinite(entry.positionMm.z)
    ) {
      return {
        ok: false,
        error: `Node "${entry.id}" has invalid "positionMm" (requires finite numeric x and z).`,
      };
    }

    if (
      typeof entry.rotationDeg !== 'number' ||
      !Number.isFinite(entry.rotationDeg)
    ) {
      return {
        ok: false,
        error: `Node "${entry.id}" has invalid "rotationDeg" (requires finite number).`,
      };
    }

    let params: Record<string, number | string | boolean> | undefined;
    if (entry.params !== undefined) {
      if (!isRecord(entry.params)) {
        return {
          ok: false,
          error: `Node "${entry.id}" has invalid "params" (must be a key/value object).`,
        };
      }
      params = {};
      for (const [k, v] of Object.entries(entry.params)) {
        if (
          typeof v === 'number' ||
          typeof v === 'string' ||
          typeof v === 'boolean'
        ) {
          if (typeof v === 'number' && !Number.isFinite(v)) {
            return {
              ok: false,
              error: `Node "${entry.id}" param "${k}" must be a finite number.`,
            };
          }
          params[k] = v;
        } else {
          return {
            ok: false,
            error: `Node "${entry.id}" param "${k}" must be a number, string, or boolean.`,
          };
        }
      }
    }

    const cleanNode: CircuitNode = {
      id: entry.id.trim(),
      partNumber: catalogItem.partNumber,
      positionMm: {
        x: entry.positionMm.x,
        z: entry.positionMm.z,
      },
      rotationDeg: entry.rotationDeg,
      ...(typeof entry.label === 'string' && entry.label.trim().length > 0
        ? { label: entry.label }
        : {}),
      ...(params ? { params } : {}),
    };

    validatedNodes.push(cleanNode);
    nodeCatalogMap.set(cleanNode.id, catalogItem);
  }

  const validatedConnections: CircuitConnection[] = [];
  const seenConnectionIds = new Set<string>();

  for (let i = 0; i < raw.connections.length; i += 1) {
    const entry = raw.connections[i];
    if (!isRecord(entry)) {
      return {
        ok: false,
        error: `Connection at index ${i} must be an object.`,
      };
    }

    if (typeof entry.id !== 'string' || entry.id.trim().length === 0) {
      return {
        ok: false,
        error: `Connection at index ${i} is missing a non-empty string "id".`,
      };
    }

    if (seenConnectionIds.has(entry.id)) {
      return {
        ok: false,
        error: `Duplicate connection id "${entry.id}" found at index ${i}.`,
      };
    }
    seenConnectionIds.add(entry.id);

    if (
      typeof entry.fromNodeId !== 'string' ||
      typeof entry.toNodeId !== 'string'
    ) {
      return {
        ok: false,
        error: `Connection "${entry.id}" requires string "fromNodeId" and "toNodeId".`,
      };
    }

    if (entry.fromNodeId === entry.toNodeId) {
      return {
        ok: false,
        error: `Connection "${entry.id}" cannot connect node "${entry.fromNodeId}" to itself.`,
      };
    }

    const fromItem = nodeCatalogMap.get(entry.fromNodeId);
    if (!fromItem) {
      return {
        ok: false,
        error: `Connection "${entry.id}" references unknown fromNodeId "${entry.fromNodeId}".`,
      };
    }

    const toItem = nodeCatalogMap.get(entry.toNodeId);
    if (!toItem) {
      return {
        ok: false,
        error: `Connection "${entry.id}" references unknown toNodeId "${entry.toNodeId}".`,
      };
    }

    if (
      typeof entry.fromPortId !== 'string' ||
      !fromItem.ports.some((p) => p.id === entry.fromPortId)
    ) {
      return {
        ok: false,
        error: `Connection "${entry.id}" references invalid fromPortId "${String(entry.fromPortId)}" on ${fromItem.partNumber} (valid: ${fromItem.ports.map((p) => p.id).join(', ') || 'none'}).`,
      };
    }

    if (
      typeof entry.toPortId !== 'string' ||
      !toItem.ports.some((p) => p.id === entry.toPortId)
    ) {
      return {
        ok: false,
        error: `Connection "${entry.id}" references invalid toPortId "${String(entry.toPortId)}" on ${toItem.partNumber} (valid: ${toItem.ports.map((p) => p.id).join(', ') || 'none'}).`,
      };
    }

    if (!isConnectionMedium(entry.medium)) {
      return {
        ok: false,
        error: `Connection "${entry.id}" has invalid medium "${String(entry.medium)}". Expected one of: ${CONNECTION_MEDIUMS.join(', ')}.`,
      };
    }

    let waypointsMm: Array<{ x: number; z: number }> | undefined;
    if (entry.waypointsMm !== undefined) {
      if (!Array.isArray(entry.waypointsMm)) {
        return {
          ok: false,
          error: `Connection "${entry.id}" field "waypointsMm" must be an array of { x, z } points.`,
        };
      }
      waypointsMm = [];
      for (let w = 0; w < entry.waypointsMm.length; w += 1) {
        const wp = entry.waypointsMm[w];
        if (
          !isRecord(wp) ||
          typeof wp.x !== 'number' ||
          !Number.isFinite(wp.x) ||
          typeof wp.z !== 'number' ||
          !Number.isFinite(wp.z)
        ) {
          return {
            ok: false,
            error: `Connection "${entry.id}" waypoint at index ${w} must have finite numeric x and z.`,
          };
        }
        waypointsMm.push({ x: wp.x, z: wp.z });
      }
    }

    const defaults = createDefaultTransitionForConnection(fromItem, toItem, entry.medium);
    const fiberConfig =
      entry.medium !== 'free-space'
        ? isRecord(entry.fiberConfig)
          ? (entry.fiberConfig as unknown as CircuitConnection['fiberConfig'])
          : createFiberLinkConfig(entry.medium)
        : undefined;

    validatedConnections.push({
      id: entry.id.trim(),
      fromNodeId: entry.fromNodeId,
      fromPortId: entry.fromPortId,
      toNodeId: entry.toNodeId,
      toPortId: entry.toPortId,
      medium: entry.medium,
      ...(waypointsMm ? { waypointsMm } : {}),
      ...(fiberConfig ? { fiberConfig } : {}),
      transitionStart: isRecord(entry.transitionStart)
        ? (entry.transitionStart as unknown as CircuitConnection['transitionStart'])
        : defaults.transitionStart,
      transitionEnd: isRecord(entry.transitionEnd)
        ? (entry.transitionEnd as unknown as CircuitConnection['transitionEnd'])
        : defaults.transitionEnd,
    });
  }

  return {
    ok: true,
    circuit: {
      schemaVersion: CIRCUIT_SCHEMA_VERSION,
      physicsMode,
      id: raw.id.trim(),
      name: raw.name.trim(),
      description,
      breadboardPart: breadboardItem.partNumber,
      opticalAxisHeightMm,
      nodes: validatedNodes,
      connections: validatedConnections,
    },
  };
}

/**
 * Trigger a browser download of the circuit as a `.simuview.json` file.
 */
export function downloadCircuitJson(circuit: SimuViewCircuit): void {
  if (typeof document === 'undefined' || typeof URL === 'undefined') {
    return;
  }

  const json = serializeCircuit(circuit);
  const blob = new Blob([json], { type: 'application/json;charset=utf-8' });
  const url = URL.createObjectURL(blob);

  const safeSlug =
    circuit.id
      .toLowerCase()
      .replace(/[^a-z0-9-_]+/g, '-')
      .replace(/^-+|-+$/g, '') || 'simuview-circuit';

  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = `${safeSlug}.simuview.json`;
  anchor.style.display = 'none';
  document.body.appendChild(anchor);
  anchor.click();
  document.body.removeChild(anchor);

  setTimeout(() => {
    URL.revokeObjectURL(url);
  }, 1000);
}

/**
 * Persist the active optical circuit to browser localStorage.
 */
export function saveCircuitToStorage(circuit: SimuViewCircuit): void {
  try {
    const storage = globalThis.localStorage;
    if (!storage) return;
    storage.setItem(CIRCUIT_STORAGE_KEY, serializeCircuit(circuit));
  } catch {
    // Ignore storage quota or private-browsing restrictions cleanly.
  }
}

/**
 * Load and validate a previously saved optical circuit from browser localStorage.
 * Returns `null` if nothing is stored or if the stored payload is invalid.
 */
export function loadCircuitFromStorage(): SimuViewCircuit | null {
  try {
    const storage = globalThis.localStorage;
    if (!storage) return null;
    const raw =
      storage.getItem(CIRCUIT_STORAGE_KEY) ??
      storage.getItem(LEGACY_CIRCUIT_STORAGE_KEY);
    if (!raw) return null;
    const parsed = parseAndValidateCircuit(raw);
    return parsed.ok ? parsed.circuit : null;
  } catch {
    return null;
  }
}
