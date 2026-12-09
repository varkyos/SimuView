import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, CheckCircle2, Info } from 'lucide-react';
import { getCatalogItem, type ThorlabsCatalogItem } from '../catalog';
import {
  compileCircuitToScene,
  getCircuitPreset,
  type CircuitConnection,
  type CircuitNode,
  type ConnectionMedium,
  type SimuViewCircuit,
} from '../circuit';
import type { OpticalParams } from '../types/optics';
import { CatalogBrowser } from './CatalogBrowser';
import { CircuitCanvas2D } from './CircuitCanvas2D';
import { DesignerToolbar, type GridSnapMm } from './DesignerToolbar';
import { NodeInspector2D } from './NodeInspector2D';
import './designer.css';

const MAX_HISTORY_ENTRIES = 40;

export interface CircuitDesignerProps {
  circuit: SimuViewCircuit;
  globalParams: OpticalParams;
  onCircuitChange: (circuit: SimuViewCircuit) => void;
  onImportTo3D: (circuit: SimuViewCircuit) => void;
  onOpenPhysicsLab?: (node: CircuitNode) => void;
}

interface ToastState {
  id: number;
  kind: 'success' | 'error' | 'info';
  message: string;
}

function cloneCircuit(circuit: SimuViewCircuit): SimuViewCircuit {
  return {
    ...circuit,
    nodes: circuit.nodes.map((n) => ({
      ...n,
      positionMm: { ...n.positionMm },
      params: n.params ? { ...n.params } : undefined,
    })),
    connections: circuit.connections.map((c) => ({
      ...c,
      waypointsMm: c.waypointsMm
        ? c.waypointsMm.map((wp) => ({ ...wp }))
        : undefined,
    })),
  };
}

function makeUniqueNodeId(partNumber: string, existing: CircuitNode[]): string {
  const base = partNumber.toLowerCase().replace(/[^a-z0-9]+/g, '-');
  const used = new Set(existing.map((n) => n.id));
  for (let i = 1; i < 1000; i += 1) {
    const candidate = `${base}-${i}`;
    if (!used.has(candidate)) return candidate;
  }
  return `${base}-${Date.now()}`;
}

function makeUniqueConnectionId(existing: CircuitConnection[]): string {
  const used = new Set(existing.map((c) => c.id));
  for (let i = 1; i < 10000; i += 1) {
    const candidate = `conn-${i}`;
    if (!used.has(candidate)) return candidate;
  }
  return `conn-${Date.now()}`;
}

function remapPortForSwap(
  oldPortId: string,
  oldItem: ThorlabsCatalogItem | undefined,
  newItem: ThorlabsCatalogItem
): string | null {
  if (newItem.ports.some((p) => p.id === oldPortId)) {
    return oldPortId;
  }
  if (newItem.ports.length === 1) {
    return newItem.ports[0].id;
  }
  const oldSpec = oldItem?.ports.find((p) => p.id === oldPortId);
  if (oldSpec) {
    const sameDirAndType = newItem.ports.find(
      (p) => p.type === oldSpec.type && p.direction === oldSpec.direction
    );
    if (sameDirAndType) return sameDirAndType.id;
    const sameType = newItem.ports.find((p) => p.type === oldSpec.type);
    if (sameType) return sameType.id;
    const sameDir = newItem.ports.find((p) => p.direction === oldSpec.direction);
    if (sameDir) return sameDir.id;
  }
  return null;
}

export const CircuitDesigner: React.FC<CircuitDesignerProps> = ({
  circuit,
  globalParams,
  onCircuitChange,
  onImportTo3D,
  onOpenPhysicsLab,
}) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [selectedConnectionId, setSelectedConnectionId] = useState<string | null>(
    null
  );
  const [gridSnapMm, setGridSnapMm] = useState<GridSnapMm>(12.7);
  const [wiringResetToken, setWiringResetToken] = useState(0);

  // Clean internal Undo/Redo stack (max 40 entries)
  const [past, setPast] = useState<SimuViewCircuit[]>([]);
  const [future, setFuture] = useState<SimuViewCircuit[]>([]);

  // Transient snapshot taken at start of drag so dragging commits 1 undo step
  const dragStartSnapshotRef = useRef<SimuViewCircuit | null>(null);

  // Inline toast notification
  const [toast, setToast] = useState<ToastState | null>(null);
  const toastTimerRef = useRef<number | null>(null);

  const notify = useCallback(
    (kind: 'success' | 'error' | 'info', message: string) => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
      setToast({ id: Date.now(), kind, message });
      toastTimerRef.current = window.setTimeout(() => {
        setToast(null);
        toastTimerRef.current = null;
      }, 4200);
    },
    []
  );

  useEffect(() => {
    return () => {
      if (toastTimerRef.current !== null) {
        window.clearTimeout(toastTimerRef.current);
      }
    };
  }, []);

  // Memoized live optical compilation shared between 2D Canvas and Inspector
  const compiled = useMemo(
    () => compileCircuitToScene(circuit, globalParams),
    [circuit, globalParams]
  );

  // Clear stale selection if selected node/connection no longer exists
  useEffect(() => {
    if (selectedNodeId && !circuit.nodes.some((n) => n.id === selectedNodeId)) {
      setSelectedNodeId(null);
    }
    if (
      selectedConnectionId &&
      !circuit.connections.some((c) => c.id === selectedConnectionId)
    ) {
      setSelectedConnectionId(null);
    }
  }, [circuit.nodes, circuit.connections, selectedNodeId, selectedConnectionId]);

  const commitCircuit = useCallback(
    (next: SimuViewCircuit) => {
      setPast((prev) => {
        const updated = [...prev, cloneCircuit(circuit)];
        return updated.length > MAX_HISTORY_ENTRIES
          ? updated.slice(updated.length - MAX_HISTORY_ENTRIES)
          : updated;
      });
      setFuture([]);
      onCircuitChange(next);
    },
    [circuit, onCircuitChange]
  );

  const handleUndo = useCallback(() => {
    if (past.length === 0) return;
    const previous = past[past.length - 1];
    setPast((prev) => prev.slice(0, prev.length - 1));
    setFuture((prev) => {
      const updated = [cloneCircuit(circuit), ...prev];
      return updated.length > MAX_HISTORY_ENTRIES
        ? updated.slice(0, MAX_HISTORY_ENTRIES)
        : updated;
    });
    onCircuitChange(previous);
  }, [past, circuit, onCircuitChange]);

  const handleRedo = useCallback(() => {
    if (future.length === 0) return;
    const [next, ...rest] = future;
    setFuture(rest);
    setPast((prev) => {
      const updated = [...prev, cloneCircuit(circuit)];
      return updated.length > MAX_HISTORY_ENTRIES
        ? updated.slice(updated.length - MAX_HISTORY_ENTRIES)
        : updated;
    });
    onCircuitChange(next);
  }, [future, circuit, onCircuitChange]);

  // Add part at specific coordinates (or find a clean open spot near center)
  const addPartAt = useCallback(
    (partNumber: string, xMm?: number, zMm?: number) => {
      const item = getCatalogItem(partNumber);
      if (!item) return;

      if (item.category === 'breadboards') {
        commitCircuit({ ...circuit, breadboardPart: item.partNumber });
        notify('info', `Switched optical table to ${item.partNumber}.`);
        return;
      }

      let px = xMm ?? 0;
      let pz = zMm ?? 0;

      if (xMm === undefined || zMm === undefined) {
        // Stagger slightly away from existing nodes near origin
        let offsetStep = 0;
        while (
          circuit.nodes.some(
            (n) =>
              Math.hypot(n.positionMm.x - px, n.positionMm.z - pz) < 22
          ) &&
          offsetStep < 12
        ) {
          offsetStep += 1;
          px = ((offsetStep % 4) - 1.5) * 38.1;
          pz = (Math.floor(offsetStep / 4) - 0.5) * 38.1;
        }
        if (gridSnapMm > 0) {
          px = Math.round(px / gridSnapMm) * gridSnapMm;
          pz = Math.round(pz / gridSnapMm) * gridSnapMm;
        }
      }

      const newNode: CircuitNode = {
        id: makeUniqueNodeId(item.partNumber, circuit.nodes),
        partNumber: item.partNumber,
        label: item.shortName,
        positionMm: { x: px, z: pz },
        rotationDeg: 0,
        ...(item.defaultParams ? { params: { ...item.defaultParams } } : {}),
      };

      commitCircuit({
        ...circuit,
        nodes: [...circuit.nodes, newNode],
      });
      setSelectedConnectionId(null);
      setSelectedNodeId(newNode.id);
    },
    [circuit, commitCircuit, gridSnapMm, notify]
  );

  const handleSelectBreadboard = useCallback(
    (partNumber: string) => {
      if (circuit.breadboardPart === partNumber) return;
      commitCircuit({ ...circuit, breadboardPart: partNumber });
      notify('info', `Optical breadboard set to ${partNumber}.`);
    },
    [circuit, commitCircuit, notify]
  );

  const handleSelectPreset = useCallback(
    (presetId: string) => {
      const preset = getCircuitPreset(presetId);
      if (!preset) return;
      commitCircuit(preset);
      setSelectedNodeId(null);
      setSelectedConnectionId(null);
      setWiringResetToken((t) => t + 1);
      notify('info', `Loaded preset "${preset.name}".`);
    },
    [commitCircuit, notify]
  );

  const handleImportJsonCircuit = useCallback(
    (imported: SimuViewCircuit) => {
      commitCircuit(imported);
      setSelectedNodeId(null);
      setSelectedConnectionId(null);
      setWiringResetToken((t) => t + 1);
    },
    [commitCircuit]
  );

  const handleUpdateNode = useCallback(
    (nodeId: string, patch: Partial<CircuitNode>) => {
      const nextNodes = circuit.nodes.map((n) =>
        n.id === nodeId ? { ...n, ...patch } : n
      );
      commitCircuit({ ...circuit, nodes: nextNodes });
    },
    [circuit, commitCircuit]
  );

  const handleSwapNodePart = useCallback(
    (nodeId: string, newPartNumber: string) => {
      const targetNode = circuit.nodes.find((n) => n.id === nodeId);
      const newItem = getCatalogItem(newPartNumber);
      if (!targetNode || !newItem || targetNode.partNumber === newItem.partNumber) {
        return;
      }

      const oldItem = getCatalogItem(targetNode.partNumber);
      const shouldUpdateLabel =
        !targetNode.label ||
        targetNode.label === oldItem?.shortName ||
        targetNode.label === oldItem?.partNumber;

      const nextNodes = circuit.nodes.map((n) =>
        n.id === nodeId
          ? {
              ...n,
              partNumber: newItem.partNumber,
              label: shouldUpdateLabel ? newItem.shortName : n.label,
              params: newItem.defaultParams
                ? { ...newItem.defaultParams }
                : undefined,
            }
          : n
      );

      // Preserve & remap compatible wires cleanly
      let droppedCount = 0;
      const nextConnections: CircuitConnection[] = [];
      for (const conn of circuit.connections) {
        let nextFromPort = conn.fromPortId;
        let nextToPort = conn.toPortId;
        let nextMedium = conn.medium;

        if (conn.fromNodeId === nodeId) {
          const mapped = remapPortForSwap(conn.fromPortId, oldItem, newItem);
          if (!mapped) {
            droppedCount += 1;
            continue;
          }
          nextFromPort = mapped;
        }
        if (conn.toNodeId === nodeId) {
          const mapped = remapPortForSwap(conn.toPortId, oldItem, newItem);
          if (!mapped) {
            droppedCount += 1;
            continue;
          }
          nextToPort = mapped;

          // If swapping a receiver connected to an OPA facet, keep free-space medium
          const fromNode = nextNodes.find((n) => n.id === conn.fromNodeId);
          const fromItem = fromNode ? getCatalogItem(fromNode.partNumber) : undefined;
          const fromPortSpec = fromItem?.ports.find((p) => p.id === nextFromPort);
          const toPortSpec = newItem.ports.find((p) => p.id === nextToPort);
          if (fromPortSpec?.type === 'opa-facet' || toPortSpec?.type === 'sensor') {
            if (fromPortSpec?.type === 'free-space' || fromPortSpec?.type === 'opa-facet') {
              nextMedium = 'free-space';
            }
          }
        }

        nextConnections.push({
          ...conn,
          fromPortId: nextFromPort,
          toPortId: nextToPort,
          medium: nextMedium,
        });
      }

      commitCircuit({
        ...circuit,
        nodes: nextNodes,
        connections: nextConnections,
      });

      notify(
        'success',
        droppedCount > 0
          ? `Swapped to ${newItem.partNumber} (${droppedCount} incompatible wire removed).`
          : `Swapped to ${newItem.partNumber} — position & links preserved.`
      );
    },
    [circuit, commitCircuit, notify]
  );

  const handleDuplicateNode = useCallback(
    (nodeId: string) => {
      const orig = circuit.nodes.find((n) => n.id === nodeId);
      if (!orig) return;
      const shift = gridSnapMm > 0 ? gridSnapMm * 2 : 25.4;
      const copy: CircuitNode = {
        ...orig,
        id: makeUniqueNodeId(orig.partNumber, circuit.nodes),
        positionMm: {
          x: orig.positionMm.x + shift,
          z: orig.positionMm.z + shift,
        },
        params: orig.params ? { ...orig.params } : undefined,
      };
      commitCircuit({
        ...circuit,
        nodes: [...circuit.nodes, copy],
      });
      setSelectedNodeId(copy.id);
      setSelectedConnectionId(null);
    },
    [circuit, commitCircuit, gridSnapMm]
  );

  const handleDeleteNode = useCallback(
    (nodeId: string) => {
      commitCircuit({
        ...circuit,
        nodes: circuit.nodes.filter((n) => n.id !== nodeId),
        connections: circuit.connections.filter(
          (c) => c.fromNodeId !== nodeId && c.toNodeId !== nodeId
        ),
      });
      setSelectedNodeId(null);
    },
    [circuit, commitCircuit]
  );

  const handleCreateConnection = useCallback(
    (
      fromNodeId: string,
      fromPortId: string,
      toNodeId: string,
      toPortId: string,
      medium: ConnectionMedium
    ) => {
      const newConn: CircuitConnection = {
        id: makeUniqueConnectionId(circuit.connections),
        fromNodeId,
        fromPortId,
        toNodeId,
        toPortId,
        medium,
      };
      commitCircuit({
        ...circuit,
        connections: [...circuit.connections, newConn],
      });
      setSelectedNodeId(null);
      setSelectedConnectionId(newConn.id);
    },
    [circuit, commitCircuit]
  );

  const handleUpdateConnection = useCallback(
    (connectionId: string, patch: Partial<CircuitConnection>) => {
      commitCircuit({
        ...circuit,
        connections: circuit.connections.map((c) =>
          c.id === connectionId ? { ...c, ...patch } : c
        ),
      });
    },
    [circuit, commitCircuit]
  );

  const handleReverseConnection = useCallback(
    (connectionId: string) => {
      commitCircuit({
        ...circuit,
        connections: circuit.connections.map((c) =>
          c.id === connectionId
            ? {
                ...c,
                fromNodeId: c.toNodeId,
                fromPortId: c.toPortId,
                toNodeId: c.fromNodeId,
                toPortId: c.fromPortId,
                waypointsMm: c.waypointsMm
                  ? [...c.waypointsMm].reverse()
                  : undefined,
              }
            : c
        ),
      });
    },
    [circuit, commitCircuit]
  );

  const handleDeleteConnection = useCallback(
    (connectionId: string) => {
      commitCircuit({
        ...circuit,
        connections: circuit.connections.filter((c) => c.id !== connectionId),
      });
      setSelectedConnectionId(null);
    },
    [circuit, commitCircuit]
  );

  const handleUpdateCircuitMeta = useCallback(
    (
      patch: Partial<
        Pick<SimuViewCircuit, 'name' | 'description' | 'breadboardPart'>
      >
    ) => {
      commitCircuit({ ...circuit, ...patch });
    },
    [circuit, commitCircuit]
  );

  // Smooth drag handlers (1 undo snapshot per completed drag)
  const handleBeginNodeDrag = useCallback(() => {
    dragStartSnapshotRef.current = cloneCircuit(circuit);
  }, [circuit]);

  const handleMoveNodePreview = useCallback(
    (nodeId: string, xMm: number, zMm: number) => {
      onCircuitChange({
        ...circuit,
        nodes: circuit.nodes.map((n) =>
          n.id === nodeId ? { ...n, positionMm: { x: xMm, z: zMm } } : n
        ),
      });
    },
    [circuit, onCircuitChange]
  );

  const handleEndNodeDrag = useCallback((didMove: boolean) => {
    const snapshot = dragStartSnapshotRef.current;
    dragStartSnapshotRef.current = null;
    if (didMove && snapshot) {
      setPast((prev) => {
        const updated = [...prev, snapshot];
        return updated.length > MAX_HISTORY_ENTRIES
          ? updated.slice(updated.length - MAX_HISTORY_ENTRIES)
          : updated;
      });
      setFuture([]);
    }
  }, []);

  // Keyboard Shortcuts: R / Shift+R, Delete / Backspace, Ctrl/Cmd+Z, Ctrl/Cmd+Y, Escape
  useEffect(() => {
    const handleKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      const isEditingText =
        target instanceof HTMLInputElement ||
        target instanceof HTMLTextAreaElement ||
        target instanceof HTMLSelectElement ||
        Boolean(target?.isContentEditable);

      if (e.key === 'Escape') {
        setWiringResetToken((t) => t + 1);
        if (!isEditingText) {
          setSelectedNodeId(null);
          setSelectedConnectionId(null);
        }
        return;
      }

      if (isEditingText) return;

      const mod = e.ctrlKey || e.metaKey;
      const lowerKey = e.key.toLowerCase();

      if (mod && lowerKey === 'z' && !e.shiftKey) {
        e.preventDefault();
        handleUndo();
        return;
      }

      if (mod && (lowerKey === 'y' || (lowerKey === 'z' && e.shiftKey))) {
        e.preventDefault();
        handleRedo();
        return;
      }

      if (lowerKey === 'r' && !mod && selectedNodeId) {
        e.preventDefault();
        const node = circuit.nodes.find((n) => n.id === selectedNodeId);
        if (node) {
          const delta = e.shiftKey ? -45 : 45;
          const nextDeg = (((node.rotationDeg + delta) % 360) + 360) % 360;
          handleUpdateNode(selectedNodeId, { rotationDeg: nextDeg });
        }
        return;
      }

      if ((e.key === 'Delete' || e.key === 'Backspace') && !mod) {
        if (selectedNodeId) {
          e.preventDefault();
          handleDeleteNode(selectedNodeId);
        } else if (selectedConnectionId) {
          e.preventDefault();
          handleDeleteConnection(selectedConnectionId);
        }
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [
    circuit.nodes,
    selectedNodeId,
    selectedConnectionId,
    handleUndo,
    handleRedo,
    handleUpdateNode,
    handleDeleteNode,
    handleDeleteConnection,
  ]);

  return (
    <div className="designer-shell">
      <DesignerToolbar
        circuit={circuit}
        gridSnapMm={gridSnapMm}
        canUndo={past.length > 0}
        canRedo={future.length > 0}
        onSelectPreset={handleSelectPreset}
        onGridSnapChange={setGridSnapMm}
        onUndo={handleUndo}
        onRedo={handleRedo}
        onImportJsonCircuit={handleImportJsonCircuit}
        onImportTo3D={onImportTo3D}
        onNotify={notify}
      />

      <div className="designer-workspace">
        <CatalogBrowser
          onAddPart={(partNumber) => addPartAt(partNumber)}
          onSelectBreadboard={handleSelectBreadboard}
          activeBreadboardPart={circuit.breadboardPart}
        />

        <CircuitCanvas2D
          circuit={circuit}
          compiled={compiled}
          globalParams={globalParams}
          gridSnapMm={gridSnapMm}
          selectedNodeId={selectedNodeId}
          selectedConnectionId={selectedConnectionId}
          onSelectNode={setSelectedNodeId}
          onSelectConnection={setSelectedConnectionId}
          onBeginNodeDrag={handleBeginNodeDrag}
          onMoveNodePreview={handleMoveNodePreview}
          onEndNodeDrag={handleEndNodeDrag}
          onDropPartAt={(partNumber, xMm, zMm) => addPartAt(partNumber, xMm, zMm)}
          onCreateConnection={handleCreateConnection}
          wiringResetToken={wiringResetToken}
        />

        <NodeInspector2D
          circuit={circuit}
          compiled={compiled}
          selectedNodeId={selectedNodeId}
          selectedConnectionId={selectedConnectionId}
          onUpdateNode={handleUpdateNode}
          onSwapNodePart={handleSwapNodePart}
          onDuplicateNode={handleDuplicateNode}
          onDeleteNode={handleDeleteNode}
          onUpdateConnection={handleUpdateConnection}
          onReverseConnection={handleReverseConnection}
          onDeleteConnection={handleDeleteConnection}
          onUpdateCircuitMeta={handleUpdateCircuitMeta}
          onOpenPhysicsLab={onOpenPhysicsLab}
        />

        {toast && (
          <div
            key={toast.id}
            className={`designer-toast is-${toast.kind}`}
            role="status"
          >
            {toast.kind === 'success' && <CheckCircle2 size={14} />}
            {toast.kind === 'error' && <AlertTriangle size={14} />}
            {toast.kind === 'info' && <Info size={14} />}
            <span>{toast.message}</span>
          </div>
        )}
      </div>
    </div>
  );
};
