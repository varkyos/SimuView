import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ChevronDown,
  ChevronRight,
  Download,
  Eye,
  EyeOff,
  Layers,
  Maximize2,
  Play,
  Plus,
  RefreshCw,
  Trash2,
} from 'lucide-react';
import {
  getMaterialById,
  listAllMaterials,
  type CrystalCut,
} from '../physics/materials/materialLibrary';
import {
  createDefaultEmObject,
  type EmAxis,
  type EmBoundaryCondition,
  type EmMonitorKind,
  type EmObjectKind,
  type EmSceneObject,
  type EmSourceKind,
  type EmStructureShape,
} from '../physics/solvers/emSceneModel';
import type { FdtdSliceAxis } from '../physics/solvers/fdtd3dGeometry';
import type { Fdtd3dSliceFrame } from '../physics/solvers/webgpuFdtdSolver';
import { EmCad3DPreview } from './EmCad3DPreview';

export interface EmCadWorkbenchPanelProps {
  objects: EmSceneObject[];
  selectedObjectId: string | null;
  onChangeObjects: (next: EmSceneObject[]) => void;
  onSelectObject: (id: string | null) => void;
  onSyncFromSetup: () => void;
  onRunInFdtd: () => void;
  onRunInFde: () => void;
  onExportEmScenePreSim?: () => void;
  onOpenPreSimStudio?: () => void;
  liveSliceFrame?: Fdtd3dSliceFrame | null;
  sliceAxis?: FdtdSliceAxis;
  sliceNormalizedPos?: number;
  onSliceNormalizedPosChange?: (v: number) => void;
  wavelengthNm: number;
}

type ViewportMode = 'split' | 'xy' | 'xz' | 'yz' | '3d';
type OrthoPlane = 'xy' | 'xz' | 'yz';

const TREE_GROUPS: ReadonlyArray<{ kind: EmObjectKind; label: string }> = [
  { kind: 'structure', label: 'Structures' },
  { kind: 'solver-region', label: 'Solver Region' },
  { kind: 'source', label: 'Sources' },
  { kind: 'monitor', label: 'Monitors' },
  { kind: 'mesh-override', label: 'Mesh Overrides' },
];

const BC_OPTIONS: readonly EmBoundaryCondition[] = [
  'PML',
  'PEC',
  'PMC',
  'Periodic',
  'Symmetric',
  'Anti-Symmetric',
];

const SHAPE_OPTIONS: readonly EmStructureShape[] = [
  'rect',
  'waveguide',
  'taper',
  'ring',
  'grating',
  'fiber',
  'electrode',
  'etch',
];

const SOURCE_KINDS: readonly EmSourceKind[] = [
  'mode-source',
  'gaussian-beam',
  'plane-wave',
  'dipole',
];

const MONITOR_KINDS: readonly EmMonitorKind[] = [
  'dft-field-power',
  'mode-expansion',
  'time-monitor',
  'index-monitor',
  'far-field',
];

const INJECTION_AXES: ReadonlyArray<'+x' | '-x' | '+y' | '-y' | '+z' | '-z'> = [
  '+x',
  '-x',
  '+y',
  '-y',
  '+z',
  '-z',
];

function getPlaneCoords(obj: EmSceneObject, plane: OrthoPlane): {
  u: number;
  v: number;
  spanU: number;
  spanV: number;
} {
  if (plane === 'xy') {
    return { u: obj.xUm, v: obj.yUm, spanU: obj.spanXUm, spanV: obj.spanYUm };
  }
  if (plane === 'xz') {
    return { u: obj.xUm, v: obj.zUm, spanU: obj.spanXUm, spanV: obj.spanZUm };
  }
  return { u: obj.zUm, v: obj.yUm, spanU: obj.spanZUm, spanV: obj.spanYUm };
}

function getPlaneLabels(plane: OrthoPlane): { title: string; uLabel: string; vLabel: string } {
  if (plane === 'xy') return { title: 'XY Side View', uLabel: 'X (µm)', vLabel: 'Y (µm)' };
  if (plane === 'xz') return { title: 'XZ Top Plan', uLabel: 'X (µm)', vLabel: 'Z (µm)' };
  return { title: 'YZ Cross-Section', uLabel: 'Z (µm)', vLabel: 'Y (µm)' };
}

interface OrthoCanvasPaneProps {
  plane: OrthoPlane;
  objects: EmSceneObject[];
  selectedObjectId: string | null;
  onSelectObject: (id: string | null) => void;
  onUpdateObject: (id: string, patch: Partial<EmSceneObject>) => void;
  isMaximized: boolean;
  onToggleMaximize: () => void;
}

const OrthoCanvasPane: React.FC<OrthoCanvasPaneProps> = ({
  plane,
  objects,
  selectedObjectId,
  onSelectObject,
  onUpdateObject,
  isMaximized,
  onToggleMaximize,
}) => {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const dragRef = useRef<{
    pointerId: number;
    objId: string;
    startClientX: number;
    startClientY: number;
    origU: number;
    origV: number;
    scaleU: number;
    scaleV: number;
  } | null>(null);

  const labels = getPlaneLabels(plane);

  // Compute view bounds from enabled objects
  const bounds = useMemo(() => {
    let uMin = Infinity;
    let uMax = -Infinity;
    let vMin = Infinity;
    let vMax = -Infinity;
    const active = objects.filter((o) => o.enabled);
    const list = active.length > 0 ? active : objects;
    for (const obj of list) {
      const { u, v, spanU, spanV } = getPlaneCoords(obj, plane);
      uMin = Math.min(uMin, u - spanU * 0.5);
      uMax = Math.max(uMax, u + spanU * 0.5);
      vMin = Math.min(vMin, v - spanV * 0.5);
      vMax = Math.max(vMax, v + spanV * 0.5);
    }
    if (!Number.isFinite(uMin) || !Number.isFinite(uMax)) {
      uMin = -10;
      uMax = 10;
    }
    if (!Number.isFinite(vMin) || !Number.isFinite(vMax)) {
      vMin = -4;
      vMax = 4;
    }
    const uSpan = Math.max(1.5, uMax - uMin);
    const vSpan = Math.max(1.5, vMax - vMin);
    const padU = uSpan * 0.14;
    const padV = vSpan * 0.14;
    return {
      uMin: uMin - padU,
      uMax: uMax + padU,
      vMin: vMin - padV,
      vMax: vMax + padV,
    };
  }, [objects, plane]);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    const padL = 34;
    const padR = 10;
    const padT = 10;
    const padB = 20;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;
    const uSpan = Math.max(1e-4, bounds.uMax - bounds.uMin);
    const vSpan = Math.max(1e-4, bounds.vMax - bounds.vMin);

    const toPxU = (u: number) => padL + ((u - bounds.uMin) / uSpan) * plotW;
    const toPxV = (v: number) => padT + (1 - (v - bounds.vMin) / vSpan) * plotH;

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = '#060a14';
    ctx.fillRect(0, 0, w, h);

    // Subtle grid
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.12)';
    ctx.lineWidth = 1;
    ctx.font = '9px "JetBrains Mono", ui-monospace, monospace';
    ctx.fillStyle = '#64748b';
    for (let i = 0; i <= 4; i += 1) {
      const f = i / 4;
      const x = padL + f * plotW;
      const y = padT + f * plotH;
      ctx.beginPath();
      ctx.moveTo(x, padT);
      ctx.lineTo(x, padT + plotH);
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(padL + plotW, y);
      ctx.stroke();

      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText((bounds.uMin + f * uSpan).toFixed(1), x, padT + plotH + 3);
      ctx.textAlign = 'right';
      ctx.textBaseline = 'middle';
      ctx.fillText((bounds.vMax - f * vSpan).toFixed(1), padL - 4, y);
    }

    // Draw structures sorted by meshOrder descending so lower meshOrder (higher priority) draws on top
    const structures = objects
      .filter((o) => o.enabled && o.kind === 'structure')
      .sort((a, b) => (b.kind === 'structure' ? b.meshOrder : 0) - (a.kind === 'structure' ? a.meshOrder : 0));

    for (const obj of structures) {
      const { u, v, spanU, spanV } = getPlaneCoords(obj, plane);
      const x0 = toPxU(u - spanU * 0.5);
      const x1 = toPxU(u + spanU * 0.5);
      const y0 = toPxV(v + spanV * 0.5);
      const y1 = toPxV(v - spanV * 0.5);
      const mat = obj.kind === 'structure' ? getMaterialById(obj.materialId) : undefined;
      const hex = mat?.visual.colorHex ?? obj.colorHex ?? '#38bdf8';
      const isSel = obj.id === selectedObjectId;

      ctx.fillStyle = `${hex}55`;
      ctx.fillRect(x0, y0, Math.max(2, x1 - x0), Math.max(2, y1 - y0));
      ctx.strokeStyle = isSel ? '#ffffff' : hex;
      ctx.lineWidth = isSel ? 2 : 1;
      ctx.strokeRect(x0, y0, Math.max(2, x1 - x0), Math.max(2, y1 - y0));
    }

    // Draw solver regions, mesh overrides, monitors, sources
    for (const obj of objects) {
      if (!obj.enabled || obj.kind === 'structure') continue;
      const { u, v, spanU, spanV } = getPlaneCoords(obj, plane);
      const x0 = toPxU(u - spanU * 0.5);
      const x1 = toPxU(u + spanU * 0.5);
      const y0 = toPxV(v + spanV * 0.5);
      const y1 = toPxV(v - spanV * 0.5);
      const rw = Math.max(3, x1 - x0);
      const rh = Math.max(3, y1 - y0);
      const isSel = obj.id === selectedObjectId;

      if (obj.kind === 'solver-region') {
        ctx.strokeStyle = isSel ? '#ffffff' : '#22d3ee';
        ctx.lineWidth = isSel ? 2 : 1.4;
        ctx.strokeRect(x0, y0, rw, rh);
        // Amber PML inset
        const inset = Math.min(8, rw * 0.1, rh * 0.1);
        ctx.strokeStyle = 'rgba(245, 158, 11, 0.55)';
        ctx.setLineDash([4, 3]);
        ctx.strokeRect(x0 + inset, y0 + inset, Math.max(2, rw - 2 * inset), Math.max(2, rh - 2 * inset));
        ctx.setLineDash([]);
      } else if (obj.kind === 'mesh-override') {
        ctx.strokeStyle = isSel ? '#ffffff' : '#a855f7';
        ctx.lineWidth = isSel ? 1.8 : 1.1;
        ctx.setLineDash([3, 3]);
        ctx.strokeRect(x0, y0, rw, rh);
        ctx.setLineDash([]);
      } else if (obj.kind === 'monitor') {
        ctx.strokeStyle = isSel ? '#ffffff' : (obj.colorHex ?? '#eab308');
        ctx.lineWidth = isSel ? 2.2 : 1.5;
        ctx.setLineDash([5, 3]);
        ctx.strokeRect(x0, y0, rw, rh);
        ctx.setLineDash([]);
      } else if (obj.kind === 'source') {
        ctx.fillStyle = 'rgba(244, 63, 94, 0.35)';
        ctx.fillRect(x0, y0, rw, rh);
        ctx.strokeStyle = isSel ? '#ffffff' : '#f43f5e';
        ctx.lineWidth = isSel ? 2.2 : 1.6;
        ctx.strokeRect(x0, y0, rw, rh);
        // Injection direction arrow
        const cx = (x0 + x1) * 0.5;
        const cy = (y0 + y1) * 0.5;
        const dir = obj.injectionAxis.startsWith('-') ? -1 : 1;
        ctx.beginPath();
        ctx.moveTo(cx, cy);
        ctx.lineTo(cx + dir * 14, cy);
        ctx.strokeStyle = '#fda4af';
        ctx.lineWidth = 1.8;
        ctx.stroke();
      }
    }
  }, [objects, plane, selectedObjectId, bounds]);

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (e.button !== 0) return;
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const px = ((e.clientX - rect.left) / rect.width) * canvas.width;
    const py = ((e.clientY - rect.top) / rect.height) * canvas.height;

    const padL = 34;
    const padR = 10;
    const padT = 10;
    const padB = 20;
    const plotW = canvas.width - padL - padR;
    const plotH = canvas.height - padT - padB;
    const uSpan = Math.max(1e-4, bounds.uMax - bounds.uMin);
    const vSpan = Math.max(1e-4, bounds.vMax - bounds.vMin);
    const uClick = bounds.uMin + ((px - padL) / plotW) * uSpan;
    const vClick = bounds.vMax - ((py - padT) / plotH) * vSpan;

    // Prefer already-selected object if hit, else hit-test smallest enabled object under cursor
    let hitObj: EmSceneObject | null = null;
    const selected = objects.find((o) => o.id === selectedObjectId && o.enabled);
    if (selected) {
      const c = getPlaneCoords(selected, plane);
      if (
        Math.abs(uClick - c.u) <= Math.max(c.spanU * 0.5, uSpan * 0.04) &&
        Math.abs(vClick - c.v) <= Math.max(c.spanV * 0.5, vSpan * 0.04)
      ) {
        hitObj = selected;
      }
    }
    if (!hitObj) {
      let bestArea = Infinity;
      for (const obj of objects) {
        if (!obj.enabled) continue;
        const c = getPlaneCoords(obj, plane);
        if (
          Math.abs(uClick - c.u) <= Math.max(c.spanU * 0.5, uSpan * 0.03) &&
          Math.abs(vClick - c.v) <= Math.max(c.spanV * 0.5, vSpan * 0.03)
        ) {
          const area = Math.max(0.01, c.spanU * c.spanV);
          if (area < bestArea) {
            bestArea = area;
            hitObj = obj;
          }
        }
      }
    }

    if (hitObj) {
      onSelectObject(hitObj.id);
      const c = getPlaneCoords(hitObj, plane);
      try {
        e.currentTarget.setPointerCapture(e.pointerId);
      } catch {
        // ignore
      }
      dragRef.current = {
        pointerId: e.pointerId,
        objId: hitObj.id,
        startClientX: e.clientX,
        startClientY: e.clientY,
        origU: c.u,
        origV: c.v,
        scaleU: uSpan / (rect.width * (plotW / canvas.width)),
        scaleV: vSpan / (rect.height * (plotH / canvas.height)),
      };
    }
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const drag = dragRef.current;
    if (!drag || drag.pointerId !== e.pointerId) return;
    const du = (e.clientX - drag.startClientX) * drag.scaleU;
    const dv = -(e.clientY - drag.startClientY) * drag.scaleV;
    const nextU = Math.round((drag.origU + du) * 100) / 100;
    const nextV = Math.round((drag.origV + dv) * 100) / 100;

    if (plane === 'xy') {
      onUpdateObject(drag.objId, { xUm: nextU, yUm: nextV });
    } else if (plane === 'xz') {
      onUpdateObject(drag.objId, { xUm: nextU, zUm: nextV });
    } else {
      onUpdateObject(drag.objId, { zUm: nextU, yUm: nextV });
    }
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (dragRef.current?.pointerId === e.pointerId) {
      dragRef.current = null;
      try {
        if (e.currentTarget.hasPointerCapture(e.pointerId)) {
          e.currentTarget.releasePointerCapture(e.pointerId);
        }
      } catch {
        // ignore
      }
    }
  };

  return (
    <div className="em-viewport-pane">
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '4px 8px',
          borderBottom: '1px solid rgba(148, 163, 184, 0.16)',
          fontSize: 10.5,
          color: '#cbd5e1',
        }}
      >
        <span className="hud-mono" style={{ fontWeight: 700 }}>
          {labels.title} ({labels.uLabel} × {labels.vLabel})
        </span>
        <button
          type="button"
          className="ext-mini-btn"
          onClick={onToggleMaximize}
          title={isMaximized ? 'Return to 4-Pane Split' : `Maximize ${labels.title}`}
        >
          <Maximize2 size={10} />
        </button>
      </div>
      <canvas
        ref={canvasRef}
        width={420}
        height={240}
        style={{
          width: '100%',
          height: isMaximized ? 440 : 210,
          display: 'block',
          cursor: 'grab',
        }}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
      />
    </div>
  );
};

export const EmCadWorkbenchPanel: React.FC<EmCadWorkbenchPanelProps> = ({
  objects,
  selectedObjectId,
  onChangeObjects,
  onSelectObject,
  onSyncFromSetup,
  onRunInFdtd,
  onRunInFde,
  onExportEmScenePreSim,
  onOpenPreSimStudio,
  liveSliceFrame = null,
  sliceAxis = 'xz',
  sliceNormalizedPos = 0.5,
  onSliceNormalizedPosChange,
  wavelengthNm,
}) => {
  const [viewportMode, setViewportMode] = useState<ViewportMode>('split');
  const [showLiveWaveSlice, setShowLiveWaveSlice] = useState(true);
  const [localSlicePos, setLocalSlicePos] = useState(sliceNormalizedPos);
  const [collapsedGroups, setCollapsedGroups] = useState<Record<string, boolean>>({});

  const effectiveSlicePos = onSliceNormalizedPosChange ? sliceNormalizedPos : localSlicePos;
  const setSlicePos = (v: number) => {
    const clamped = Math.min(1, Math.max(0, v));
    if (onSliceNormalizedPosChange) onSliceNormalizedPosChange(clamped);
    else setLocalSlicePos(clamped);
  };

  const allMaterials = useMemo(() => listAllMaterials(), []);

  const selectedObject = useMemo(
    () => objects.find((o) => o.id === selectedObjectId) ?? objects[0] ?? null,
    [objects, selectedObjectId],
  );

  const handleUpdateObject = useCallback(
    (id: string, patch: Partial<EmSceneObject>) => {
      onChangeObjects(
        objects.map((o) => (o.id === id ? ({ ...o, ...patch } as EmSceneObject) : o)),
      );
    },
    [objects, onChangeObjects],
  );

  const handleAddObject = (kind: EmObjectKind) => {
    const created = createDefaultEmObject(kind, objects.length);
    onChangeObjects([...objects, created]);
    onSelectObject(created.id);
  };

  const handleDeleteObject = (id: string) => {
    const next = objects.filter((o) => o.id !== id);
    onChangeObjects(next);
    if (selectedObjectId === id) {
      onSelectObject(next[0]?.id ?? null);
    }
  };

  const toggleGroup = (kind: EmObjectKind) => {
    setCollapsedGroups((prev) => ({ ...prev, [kind]: !prev[kind] }));
  };

  const handleExportClick = onExportEmScenePreSim ?? onOpenPreSimStudio;

  return (
    <div className="em-cad-layout">
      {/* Left Dock: Hierarchical Objects Tree + Properties Inspector */}
      <div className="em-tree-dock">
        {/* Objects Tree */}
        <div className="ext-panel" data-testid="em-objects-tree">
          <div
            className="ext-panel-title"
            style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 4 }}
          >
            <span style={{ display: 'inline-flex', alignItems: 'center', gap: 5 }}>
              <Layers size={12} className="hud-accent-cyan" />
              Objects Tree ({objects.length})
            </span>
            <button
              type="button"
              className="ext-mini-btn"
              onClick={onSyncFromSetup}
              title="Rebuild EM Objects Tree from active circuit & material stack"
            >
              <RefreshCw size={10} /> Sync from Setup
            </button>
          </div>

          {/* Quick-Add Buttons */}
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 4, marginBottom: 8 }}>
            <button
              type="button"
              className="ext-mini-btn"
              onClick={() => handleAddObject('structure')}
            >
              <Plus size={10} /> Structure
            </button>
            <button
              type="button"
              className="ext-mini-btn"
              onClick={() => handleAddObject('source')}
            >
              <Plus size={10} /> Source
            </button>
            <button
              type="button"
              className="ext-mini-btn"
              onClick={() => handleAddObject('monitor')}
            >
              <Plus size={10} /> Monitor
            </button>
            <button
              type="button"
              className="ext-mini-btn"
              onClick={() => handleAddObject('mesh-override')}
            >
              <Plus size={10} /> Mesh
            </button>
          </div>

          {/* Collapsible Groups */}
          <div style={{ display: 'flex', flexDirection: 'column', gap: 4, maxHeight: 240, overflowY: 'auto' }}>
            {TREE_GROUPS.map((group) => {
              const items = objects.filter((o) => o.kind === group.kind);
              const isCollapsed = Boolean(collapsedGroups[group.kind]);
              return (
                <div key={group.kind} className="em-tree-group">
                  <button
                    type="button"
                    style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 4,
                      width: '100%',
                      background: 'transparent',
                      border: 'none',
                      color: '#94a3b8',
                      fontSize: 10.5,
                      fontWeight: 700,
                      padding: '3px 4px',
                      cursor: 'pointer',
                      textAlign: 'left',
                    }}
                    onClick={() => toggleGroup(group.kind)}
                  >
                    {isCollapsed ? <ChevronRight size={11} /> : <ChevronDown size={11} />}
                    <span>
                      {group.label} ({items.length})
                    </span>
                  </button>
                  {!isCollapsed &&
                    items.map((obj) => {
                      const isSel = selectedObject?.id === obj.id;
                      return (
                        <div
                          key={obj.id}
                          className={`em-tree-item${isSel ? ' is-selected' : ''}`}
                          onClick={() => onSelectObject(obj.id)}
                          role="button"
                          tabIndex={0}
                          onKeyDown={(e) => {
                            if (e.key === 'Enter' || e.key === ' ') onSelectObject(obj.id);
                          }}
                        >
                          <button
                            type="button"
                            style={{
                              background: 'transparent',
                              border: 'none',
                              color: obj.enabled ? '#38bdf8' : '#475569',
                              cursor: 'pointer',
                              padding: 0,
                              display: 'inline-flex',
                            }}
                            title={obj.enabled ? 'Disable object' : 'Enable object'}
                            onClick={(e) => {
                              e.stopPropagation();
                              handleUpdateObject(obj.id, { enabled: !obj.enabled });
                            }}
                          >
                            {obj.enabled ? <Eye size={11} /> : <EyeOff size={11} />}
                          </button>
                          <span
                            style={{
                              flex: 1,
                              minWidth: 0,
                              overflow: 'hidden',
                              textOverflow: 'ellipsis',
                              whiteSpace: 'nowrap',
                              opacity: obj.enabled ? 1 : 0.45,
                            }}
                          >
                            {obj.name}
                          </span>
                          <button
                            type="button"
                            style={{
                              background: 'transparent',
                              border: 'none',
                              color: '#64748b',
                              cursor: 'pointer',
                              padding: 0,
                              display: 'inline-flex',
                            }}
                            title="Delete object"
                            onClick={(e) => {
                              e.stopPropagation();
                              handleDeleteObject(obj.id);
                            }}
                          >
                            <Trash2 size={11} />
                          </button>
                        </div>
                      );
                    })}
                </div>
              );
            })}
          </div>
        </div>

        {/* Object Properties Inspector */}
        <div className="ext-panel em-props-panel" data-testid="em-object-inspector">
          <div className="ext-panel-title">
            Object Properties {selectedObject ? `(${selectedObject.kind})` : ''}
          </div>
          {selectedObject ? (
            <div style={{ display: 'flex', flexDirection: 'column', gap: 7 }}>
              <div className="designer-field">
                <label className="designer-field-label">Name</label>
                <input
                  type="text"
                  className="designer-input"
                  value={selectedObject.name}
                  onChange={(e) => handleUpdateObject(selectedObject.id, { name: e.target.value })}
                />
              </div>

              {/* Center Coordinates (um) */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 5 }}>
                {(
                  [
                    { key: 'xUm', label: 'X (µm)', val: selectedObject.xUm },
                    { key: 'yUm', label: 'Y (µm)', val: selectedObject.yUm },
                    { key: 'zUm', label: 'Z (µm)', val: selectedObject.zUm },
                  ] as const
                ).map((f) => (
                  <div key={f.key} className="designer-field">
                    <label className="designer-field-label">{f.label}</label>
                    <input
                      type="number"
                      step={0.1}
                      className="designer-input designer-mono"
                      value={f.val}
                      onChange={(e) => {
                        const num = parseFloat(e.target.value);
                        if (Number.isFinite(num)) {
                          handleUpdateObject(selectedObject.id, { [f.key]: num });
                        }
                      }}
                    />
                  </div>
                ))}
              </div>

              {/* Spans (um) */}
              <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 5 }}>
                {(
                  [
                    { key: 'spanXUm', label: 'Span X', val: selectedObject.spanXUm },
                    { key: 'spanYUm', label: 'Span Y', val: selectedObject.spanYUm },
                    { key: 'spanZUm', label: 'Span Z', val: selectedObject.spanZUm },
                  ] as const
                ).map((f) => (
                  <div key={f.key} className="designer-field">
                    <label className="designer-field-label">{f.label}</label>
                    <input
                      type="number"
                      step={0.1}
                      min={0.02}
                      className="designer-input designer-mono"
                      value={f.val}
                      onChange={(e) => {
                        const num = parseFloat(e.target.value);
                        if (Number.isFinite(num) && num > 0) {
                          handleUpdateObject(selectedObject.id, { [f.key]: num });
                        }
                      }}
                    />
                  </div>
                ))}
              </div>

              {/* Structure-specific Properties */}
              {selectedObject.kind === 'structure' && (
                <>
                  <div className="designer-grid-2">
                    <div className="designer-field">
                      <label className="designer-field-label">Shape</label>
                      <select
                        className="designer-select"
                        value={selectedObject.shape}
                        onChange={(e) =>
                          handleUpdateObject(selectedObject.id, {
                            shape: e.target.value as EmStructureShape,
                          })
                        }
                      >
                        {SHAPE_OPTIONS.map((sh) => (
                          <option key={sh} value={sh}>
                            {sh}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="designer-field">
                      <label className="designer-field-label">Mesh Order</label>
                      <input
                        type="number"
                        step={1}
                        min={1}
                        max={10}
                        className="designer-input designer-mono"
                        value={selectedObject.meshOrder}
                        onChange={(e) => {
                          const num = parseInt(e.target.value, 10);
                          if (Number.isFinite(num)) {
                            handleUpdateObject(selectedObject.id, { meshOrder: num });
                          }
                        }}
                      />
                    </div>
                  </div>
                  <div className="designer-field">
                    <label className="designer-field-label">Material (.mdf / Foundry)</label>
                    <select
                      className="designer-select"
                      value={selectedObject.materialId}
                      onChange={(e) => {
                        const mat = getMaterialById(e.target.value);
                        handleUpdateObject(selectedObject.id, {
                          materialId: e.target.value,
                          colorHex: mat?.visual.colorHex ?? selectedObject.colorHex,
                        });
                      }}
                    >
                      {allMaterials.map((mat) => (
                        <option key={mat.id} value={mat.id}>
                          {mat.shortLabel} — {mat.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="designer-field">
                    <label className="designer-field-label">Crystal Cut</label>
                    <select
                      className="designer-select"
                      value={selectedObject.crystalCut ?? 'x-cut'}
                      onChange={(e) =>
                        handleUpdateObject(selectedObject.id, {
                          crystalCut: e.target.value as CrystalCut,
                        })
                      }
                    >
                      <option value="x-cut">x-cut (c-axis in-plane Z)</option>
                      <option value="y-cut">y-cut (c-axis in-plane Z)</option>
                      <option value="z-cut">z-cut (c-axis vertical Y)</option>
                    </select>
                  </div>
                </>
              )}

              {/* Solver Region 6-Face Boundary Conditions */}
              {selectedObject.kind === 'solver-region' && (
                <>
                  <div className="designer-grid-2">
                    <div className="designer-field">
                      <label className="designer-field-label">Solver Type</label>
                      <select
                        className="designer-select"
                        value={selectedObject.solverType}
                        onChange={(e) =>
                          handleUpdateObject(selectedObject.id, {
                            solverType: e.target.value as 'FDTD-3D' | 'FDE-2D' | 'BPM-2.5D',
                          })
                        }
                      >
                        <option value="FDTD-3D">FDTD-3D</option>
                        <option value="FDE-2D">FDE-2D</option>
                        <option value="BPM-2.5D">BPM-2.5D</option>
                      </select>
                    </div>
                    <div className="designer-field">
                      <label className="designer-field-label">Auto-Shutoff</label>
                      <input
                        type="number"
                        step={1e-6}
                        className="designer-input designer-mono"
                        value={selectedObject.autoShutoff}
                        onChange={(e) => {
                          const num = parseFloat(e.target.value);
                          if (Number.isFinite(num) && num > 0) {
                            handleUpdateObject(selectedObject.id, { autoShutoff: num });
                          }
                        }}
                      />
                    </div>
                  </div>
                  <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 5 }}>
                    {(
                      [
                        { key: 'bcXMin', label: 'X Min BC', val: selectedObject.bcXMin },
                        { key: 'bcXMax', label: 'X Max BC', val: selectedObject.bcXMax },
                        { key: 'bcYMin', label: 'Y Min BC', val: selectedObject.bcYMin },
                        { key: 'bcYMax', label: 'Y Max BC', val: selectedObject.bcYMax },
                        { key: 'bcZMin', label: 'Z Min BC', val: selectedObject.bcZMin },
                        { key: 'bcZMax', label: 'Z Max BC', val: selectedObject.bcZMax },
                      ] as const
                    ).map((bc) => (
                      <div key={bc.key} className="designer-field">
                        <label className="designer-field-label">{bc.label}</label>
                        <select
                          className="designer-select"
                          value={bc.val}
                          onChange={(e) =>
                            handleUpdateObject(selectedObject.id, {
                              [bc.key]: e.target.value as EmBoundaryCondition,
                            })
                          }
                        >
                          {BC_OPTIONS.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </select>
                      </div>
                    ))}
                  </div>
                </>
              )}

              {/* Source Properties */}
              {selectedObject.kind === 'source' && (
                <>
                  <div className="designer-grid-2">
                    <div className="designer-field">
                      <label className="designer-field-label">Source Kind</label>
                      <select
                        className="designer-select"
                        value={selectedObject.sourceKind}
                        onChange={(e) =>
                          handleUpdateObject(selectedObject.id, {
                            sourceKind: e.target.value as EmSourceKind,
                          })
                        }
                      >
                        {SOURCE_KINDS.map((sk) => (
                          <option key={sk} value={sk}>
                            {sk}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="designer-field">
                      <label className="designer-field-label">Injection Axis</label>
                      <select
                        className="designer-select"
                        value={selectedObject.injectionAxis}
                        onChange={(e) =>
                          handleUpdateObject(selectedObject.id, {
                            injectionAxis: e.target.value as '+x' | '-x' | '+y' | '-y' | '+z' | '-z',
                          })
                        }
                      >
                        {INJECTION_AXES.map((ax) => (
                          <option key={ax} value={ax}>
                            {ax}
                          </option>
                        ))}
                      </select>
                    </div>
                  </div>
                  <div className="designer-grid-2">
                    <div className="designer-field">
                      <label className="designer-field-label">Polarization</label>
                      <select
                        className="designer-select"
                        value={selectedObject.polarization}
                        onChange={(e) =>
                          handleUpdateObject(selectedObject.id, {
                            polarization: e.target.value as 'TE' | 'TM',
                          })
                        }
                      >
                        <option value="TE">TE</option>
                        <option value="TM">TM</option>
                      </select>
                    </div>
                    <div className="designer-field">
                      <label className="designer-field-label">λ Band (nm)</label>
                      <div className="hud-mono" style={{ fontSize: 11, color: '#cbd5e1', paddingTop: 4 }}>
                        {selectedObject.wavelengthStartNm}–{selectedObject.wavelengthStopNm}
                      </div>
                    </div>
                  </div>
                </>
              )}

              {/* Monitor Properties */}
              {selectedObject.kind === 'monitor' && (
                <>
                  <div className="designer-field">
                    <label className="designer-field-label">Monitor Kind</label>
                    <select
                      className="designer-select"
                      value={selectedObject.monitorKind}
                      onChange={(e) =>
                        handleUpdateObject(selectedObject.id, {
                          monitorKind: e.target.value as EmMonitorKind,
                        })
                      }
                    >
                      {MONITOR_KINDS.map((mk) => (
                        <option key={mk} value={mk}>
                          {mk}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="designer-grid-2">
                    <div className="designer-field">
                      <label className="designer-field-label">Normal Axis</label>
                      <select
                        className="designer-select"
                        value={selectedObject.normalAxis}
                        onChange={(e) =>
                          handleUpdateObject(selectedObject.id, {
                            normalAxis: e.target.value as EmAxis,
                          })
                        }
                      >
                        <option value="x">X</option>
                        <option value="y">Y</option>
                        <option value="z">Z</option>
                      </select>
                    </div>
                    <div className="designer-field">
                      <label className="designer-field-label">Freq Points</label>
                      <input
                        type="number"
                        min={1}
                        max={201}
                        className="designer-input designer-mono"
                        value={selectedObject.freqPoints}
                        onChange={(e) => {
                          const num = parseInt(e.target.value, 10);
                          if (Number.isFinite(num) && num >= 1) {
                            handleUpdateObject(selectedObject.id, { freqPoints: num });
                          }
                        }}
                      />
                    </div>
                  </div>
                </>
              )}

              {/* Mesh Override Properties */}
              {selectedObject.kind === 'mesh-override' && (
                <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: 5 }}>
                  {(
                    [
                      { key: 'dxUm', label: 'dx (µm)', val: selectedObject.dxUm },
                      { key: 'dyUm', label: 'dy (µm)', val: selectedObject.dyUm },
                      { key: 'dzUm', label: 'dz (µm)', val: selectedObject.dzUm },
                    ] as const
                  ).map((f) => (
                    <div key={f.key} className="designer-field">
                      <label className="designer-field-label">{f.label}</label>
                      <input
                        type="number"
                        step={0.005}
                        min={0.005}
                        className="designer-input designer-mono"
                        value={f.val}
                        onChange={(e) => {
                          const num = parseFloat(e.target.value);
                          if (Number.isFinite(num) && num > 0) {
                            handleUpdateObject(selectedObject.id, { [f.key]: num });
                          }
                        }}
                      />
                    </div>
                  ))}
                </div>
              )}
            </div>
          ) : (
            <div className="ext-empty">Select an object in the tree to edit its properties.</div>
          )}
        </div>
      </div>

      {/* Center: 4-Pane CAD Viewport + Action Bar */}
      <div style={{ display: 'flex', flexDirection: 'column', gap: 8, minWidth: 0 }}>
        {/* Header Bar */}
        <div
          className="ext-panel"
          style={{
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
            gap: 8,
            flexWrap: 'wrap',
            padding: '6px 10px',
          }}
        >
          <div style={{ display: 'flex', gap: 5, alignItems: 'center', flexWrap: 'wrap' }}>
            {(
              [
                { id: 'split', label: '4-Pane Split' },
                { id: 'xy', label: 'XY' },
                { id: 'xz', label: 'XZ' },
                { id: 'yz', label: 'YZ' },
                { id: '3d', label: '3D Solid' },
              ] as Array<{ id: ViewportMode; label: string }>
            ).map((m) => (
              <button
                key={m.id}
                type="button"
                className={`ext-mini-btn${viewportMode === m.id ? ' is-bound' : ''}`}
                onClick={() => setViewportMode(m.id)}
              >
                {m.label}
              </button>
            ))}

            {/* Live Wavefield Slice Scrubber */}
            <label
              style={{
                display: 'inline-flex',
                alignItems: 'center',
                gap: 5,
                marginLeft: 6,
                fontSize: 10.5,
                color: '#cbd5e1',
              }}
            >
              <input
                type="checkbox"
                checked={showLiveWaveSlice}
                onChange={(e) => setShowLiveWaveSlice(e.target.checked)}
              />
              <span>3D Wave Slice</span>
              <input
                type="range"
                min={0}
                max={1}
                step={0.02}
                value={effectiveSlicePos}
                disabled={!showLiveWaveSlice}
                onChange={(e) => setSlicePos(parseFloat(e.target.value))}
                style={{ width: 64 }}
                title="Scrub 3D wavefield slice position inside FDTD region"
              />
            </label>
          </div>

          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            <button
              type="button"
              className="ext-mini-btn is-bound"
              data-testid="em-run-custom-fdtd-btn"
              onClick={onRunInFdtd}
            >
              <Play size={11} /> Run Custom Tree in 3D FDTD
            </button>
            <button type="button" className="ext-mini-btn" onClick={onRunInFde}>
              <Play size={11} /> Run in 2D FDE
            </button>
            {handleExportClick && (
              <button type="button" className="ext-mini-btn" onClick={handleExportClick}>
                <Download size={11} /> Export Tree Pre-Sim
              </button>
            )}
          </div>
        </div>

        {/* Synchronized 4-Pane CAD Viewport */}
        <div
          className={`em-viewport-grid${viewportMode !== 'split' ? ' is-single' : ''}`}
          data-testid="em-4pane-viewport"
        >
          {(viewportMode === 'split' || viewportMode === 'xy') && (
            <OrthoCanvasPane
              plane="xy"
              objects={objects}
              selectedObjectId={selectedObject?.id ?? null}
              onSelectObject={onSelectObject}
              onUpdateObject={handleUpdateObject}
              isMaximized={viewportMode === 'xy'}
              onToggleMaximize={() => setViewportMode((prev) => (prev === 'xy' ? 'split' : 'xy'))}
            />
          )}
          {(viewportMode === 'split' || viewportMode === 'xz') && (
            <OrthoCanvasPane
              plane="xz"
              objects={objects}
              selectedObjectId={selectedObject?.id ?? null}
              onSelectObject={onSelectObject}
              onUpdateObject={handleUpdateObject}
              isMaximized={viewportMode === 'xz'}
              onToggleMaximize={() => setViewportMode((prev) => (prev === 'xz' ? 'split' : 'xz'))}
            />
          )}
          {(viewportMode === 'split' || viewportMode === 'yz') && (
            <OrthoCanvasPane
              plane="yz"
              objects={objects}
              selectedObjectId={selectedObject?.id ?? null}
              onSelectObject={onSelectObject}
              onUpdateObject={handleUpdateObject}
              isMaximized={viewportMode === 'yz'}
              onToggleMaximize={() => setViewportMode((prev) => (prev === 'yz' ? 'split' : 'yz'))}
            />
          )}
          {(viewportMode === 'split' || viewportMode === '3d') && (
            <div className="em-viewport-pane">
              <div
                style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  padding: '4px 8px',
                  borderBottom: '1px solid rgba(148, 163, 184, 0.16)',
                  fontSize: 10.5,
                  color: '#cbd5e1',
                }}
              >
                <span className="hud-mono" style={{ fontWeight: 700 }}>
                  3D Solid CAD + Transform Gizmo
                </span>
                <button
                  type="button"
                  className="ext-mini-btn"
                  onClick={() => setViewportMode((prev) => (prev === '3d' ? 'split' : '3d'))}
                  title={viewportMode === '3d' ? 'Return to 4-Pane Split' : 'Maximize 3D Solid View'}
                >
                  <Maximize2 size={10} />
                </button>
              </div>
              <div style={{ width: '100%', height: viewportMode === '3d' ? 440 : 210 }}>
                <EmCad3DPreview
                  objects={objects}
                  selectedObjectId={selectedObject?.id ?? null}
                  onSelectObject={onSelectObject}
                  onUpdateObject={handleUpdateObject}
                  liveSliceFrame={liveSliceFrame}
                  sliceAxis={sliceAxis}
                  sliceNormalizedPos={effectiveSlicePos}
                  showLiveWaveSlice={showLiveWaveSlice}
                  wavelengthNm={wavelengthNm}
                />
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
